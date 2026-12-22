"""The two kinds of dataset, their whitened residuals and the pixel transform.

Conventions (Thompson, Moran & Swenson 2017; virgil's documented conventions page):
``V = sum_p b_p exp(-2 pi i (u East_p + v North_p))`` with ``u, v`` in wavelengths, East and
North in radians; images are row 0 North, column 0 East, centred on the phase centre.

Squared visibilities are Gaussian. Closure phases of one snapshot and channel share baselines:
with ``T`` the triangle-by-baseline matrix and ``R = T T^t / 3`` (Kammerer et al. 2020, A&A 644,
A110), the sines of the residuals are whitened on the column space of ``T``, and each triangle
adds the periodic term ``2 sin^2(d/2) / sigma`` (virgil's conventions page, "Closure phases
with four or more telescopes"). Radio visibilities are Gaussian in each of Re and Im.
"""

from dataclasses import dataclass, field, fields

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MAS = np.pi / 180.0 / 3600.0 / 1000.0  # radians per milliarcsecond


def pixel_offsets(npix, pixel_mas):
    """``(east, north)`` in radians of the columns and of the rows."""
    east = ((npix - 1) / 2.0 - np.arange(npix)) * pixel_mas * MAS
    return east, east.copy()


def transform(u, v, npix, pixel_mas):
    """The matrix taking a row-major image to visibilities at ``(u, v)`` wavelengths."""
    east, north = pixel_offsets(npix, pixel_mas)
    ex = np.exp(-2j * np.pi * np.outer(u, east))
    ey = np.exp(-2j * np.pi * np.outer(v, north))
    return (ey[:, :, None] * ex[:, None, :]).reshape(len(u), npix * npix)


@dataclass
class OIData:
    """V^2 samples and closure phases; ``u, v`` in metres, phases in radians."""

    u: np.ndarray
    v: np.ndarray
    wavel: np.ndarray
    frame: np.ndarray
    vis2: np.ndarray
    d_vis2: np.ndarray
    cp: np.ndarray
    d_cp: np.ndarray
    i1: np.ndarray
    i2: np.ndarray
    i3: np.ndarray
    _groups: list = field(default=None, repr=False)

    kind = "oi"

    @property
    def uv_lambda(self):
        return self.u / self.wavel, self.v / self.wavel

    def groups(self):
        """``[(rows, W)]``: the triangles that share baselines, and the whitener ``W`` of their sines."""
        if self._groups is None:
            n_tri, n_base = len(self.cp), len(self.u)
            legs = np.stack([self.i1, self.i2, self.i3], 1)
            T = np.zeros((n_tri, n_base))
            np.add.at(T, (np.repeat(np.arange(n_tri), 3), legs.ravel()), np.tile([1.0, 1.0, -1.0], n_tri))
            shared = coo_matrix(np.abs(T) @ np.abs(T).T)
            _, label = connected_components(shared, directed=False)
            out = []
            for k in np.unique(label):
                rows = np.flatnonzero(label == k)
                if len(rows) < 2:
                    raise NotImplementedError("an isolated triangle: not one of the planned layouts")
                t = T[rows][:, np.any(T[rows] != 0, axis=0)]
                U, s, _ = np.linalg.svd(t, full_matrices=False)
                U = U[:, s > 1e-10 * s[0]]
                chol = np.linalg.cholesky(U.T @ (t @ t.T / 3.0) @ U)
                W = np.linalg.solve(chol, U.T / self.d_cp[rows])
                out.append((rows, W))
            self._groups = out
        return self._groups

    @property
    def n_independent(self):
        return len(self.vis2) + sum(W.shape[0] for _, W in self.groups())

    @property
    def n_rows(self):
        """Residual rows, the wrap-penalty rows included."""
        return self.n_independent + len(self.cp)


@dataclass
class RadioData:
    """Complex visibilities; ``u, v`` in wavelengths, ``weight = 1 / sigma^2`` of each part."""

    u: np.ndarray
    v: np.ndarray
    vis: np.ndarray
    weight: np.ndarray
    freq: np.ndarray

    kind = "radio"

    @property
    def uv_lambda(self):
        return self.u, self.v

    @property
    def n_independent(self):
        return 2 * len(self.vis)

    n_rows = n_independent


def lambda_over_bmax_mas(data):
    u, v = data.uv_lambda
    return 1.0 / np.hypot(u, v).max() / MAS


class Response:
    """A dataset on a pixel grid: residuals and their derivatives.

    ``model="unit"`` normalizes the image (a softmax ``Image``, or any image in V^2 data);
    ``model="flux"`` takes the pixels in Jy (radio data on a ``LinearImage``). ``scale`` is the
    fitted total flux of a normalized image in radio data (``cal.flux``), else 1.
    """

    def __init__(self, data, npix, pixel_mas):
        self.data, self.npix, self.pixel_mas = data, npix, pixel_mas
        self.A = transform(*data.uv_lambda, npix, pixel_mas)

    def visibility(self, b, model="unit", scale=1.0):
        if model == "unit":
            return scale * (self.A @ b) / b.sum()
        return scale * (self.A @ b)

    def residuals(self, b, model="unit", scale=1.0, jacobian=False):
        """``r`` (chi^2 = |r|^2); with ``jacobian``, also ``dr/db`` and ``dr/dln(scale)``."""
        d = self.data
        if d.kind == "oi":
            scale = 1.0  # V^2 and closure phases do not see the total flux
        v = self.visibility(b, model, scale)
        if not jacobian:
            dv = None
        elif model == "unit":
            dv = scale * (self.A - (v / scale)[:, None]) / b.sum()
        else:
            dv = scale * self.A
        if d.kind == "radio":
            s = np.sqrt(d.weight)
            res = s * (v - d.vis)
            r = np.concatenate([res.real, res.imag])
            if not jacobian:
                return r
            J = s[:, None] * dv
            ju = s * v  # v is proportional to the scale
            return r, np.concatenate([J.real, J.imag]), np.concatenate([ju.real, ju.imag])
        r_v2 = (np.abs(v) ** 2 - d.vis2) / d.d_vis2
        v1, v2, v3 = v[d.i1], v[d.i2], v[d.i3]
        delta = np.angle(v1 * v2 * np.conj(v3)) - d.cp
        sine = np.sin(delta)
        r_sine = [W @ sine[rows] for rows, W in d.groups()]
        r_wrap = 2.0 * np.sin(delta / 2.0) ** 2 / d.d_cp
        r = np.concatenate([r_v2, *r_sine, r_wrap])
        if not jacobian:
            return r
        J_v2 = 2.0 * np.real(np.conj(v)[:, None] * dv) / d.d_vis2[:, None]
        dlog = dv / v[:, None]
        dphi = np.imag(dlog[d.i1] + dlog[d.i2] - dlog[d.i3])
        dsine = np.cos(delta)[:, None] * dphi
        J_sine = [W @ dsine[rows] for rows, W in d.groups()]
        J_wrap = (sine / d.d_cp)[:, None] * dphi
        J = np.concatenate([J_v2, *J_sine, J_wrap])
        return r, J, np.zeros(len(r))

    def gradient(self, b, model="unit", scale=1.0):
        """``(r, d(chi^2/2)/db, d(chi^2/2)/dln(scale))`` without forming the Jacobian."""
        d = self.data
        if d.kind == "oi":
            scale = 1.0
        r = self.residuals(b, model, scale)
        v = self.visibility(b, model, scale)
        if d.kind == "radio":
            res = r[: len(v)] + 1j * r[len(v) :]
            gv = np.sqrt(d.weight) * res  # d(chi^2/2) = Re(conj(gv) dv)
        else:
            n_v2 = len(d.vis2)
            gv = 2.0 * v * r[:n_v2] / d.d_vis2
            delta = np.angle(v[d.i1] * v[d.i2] * np.conj(v[d.i3])) - d.cp
            t = np.sin(delta) / d.d_cp * r[len(r) - len(d.cp) :]
            start = n_v2
            for rows, W in d.groups():
                t[rows] += np.cos(delta[rows]) * (W.T @ r[start : start + len(W)])
                start += len(W)
            leg = 1j * v / np.abs(v) ** 2  # d(arg v) = Re(conj(leg) dv)
            for index, sign in ((d.i1, 1.0), (d.i2, 1.0), (d.i3, -1.0)):
                np.add.at(gv, index, sign * t * leg[index])
        back = np.real(self.A.T @ np.conj(gv)) * scale
        total = float(np.real(np.vdot(gv, v)))
        if model == "unit":
            back = (back - total) / b.sum()
        return r, back, total if d.kind == "radio" else 0.0

    def chi2(self, b, model="unit", scale=1.0):
        r = self.residuals(b, model, scale)
        return float(r @ r)


def arrays(data):
    """The dataset as a dict of arrays, for saving."""
    return {f.name: getattr(data, f.name) for f in fields(data) if not f.name.startswith("_")} | {"kind": data.kind}


def from_arrays(d):
    d = dict(d)
    cls = {"oi": OIData, "radio": RadioData}[str(d.pop("kind"))]
    return cls(**{k: np.asarray(v) for k, v in d.items()})


def save(path, data):
    np.savez(path, **arrays(data))


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return from_arrays({k: f[k] for k in f.files})
