"""Dense restricted maximum likelihood (REML) of white-noise scales: the independent reference of the check N6.

Written from the model of the virgil 0.4.3 design note D-N, section 1.3, and the textbook formulae; nothing is taken
from virgil's code. The residual ``x`` at the quoted errors has covariance ``C(s) = diag(s_g^2) + U U^T`` (white part
scaled per group g; Gaussian nuisances ``U`` at their stated widths, never scaled), and the free parameters enter
linearly with columns ``F`` and no prior. REML (Patterson & Thompson 1971; Harville 1977, JASA 72, 320) maximizes

    ln L = -1/2 [ln|C| + ln|F^T C^-1 F| + x^T P x],   P = C^-1 - C^-1 F (F^T C^-1 F)^-1 F^T C^-1,

whose stationary points satisfy, for every group, ``|(P x)_g|^2 = tr(P_gg)``. The effective number of parameters of a
group is ``gamma_g = N_g - s_g^2 tr(P_gg)`` and the quoted standard error is ``s_g / sqrt(2 (N_g - gamma_g))``.

``build`` makes ``x``, ``U`` and ``F`` from the arrays of an OIFITS file and a binary at (dra, ddec, flux):
V^2 and T3AMP residuals over their errors; closure phases as ``sin(data - model)``, projected on the column space of
the triangle-baseline matrix T and whitened with the correlation ``T T^T / 3`` (Kammerer et al. 2020), which is
``4/3`` times the projector on that space. A log-|V| gain moves V^2 by ``2 V^2`` and a triple amplitude by ``T3AMP``
per leg. Residuals are model minus data or data minus model alike for ``s``; here data minus model.
"""

import numpy as np
from astropy.io import fits
from scipy import linalg, optimize

KINDS = ("vis", "phi", "t3amp")
MAS = np.pi / 180.0 / 3600.0 / 1000.0


def read(path):
    """The arrays of one OIFITS file as written for this check: rows ordered by frame, then baseline or triangle."""
    with fits.open(path) as hdus:
        wavel = np.asarray(hdus["OI_WAVELENGTH"].data["EFF_WAVE"], float)
        vis2, t3 = hdus["OI_VIS2"].data, hdus["OI_T3"].data
        out = {"wavel": wavel}
        for name, table, cols in (
            ("v2", vis2, ("VIS2DATA", "VIS2ERR", "UCOORD", "VCOORD", "STA_INDEX", "MJD")),
            ("t3", t3, ("T3AMP", "T3AMPERR", "T3PHI", "T3PHIERR", "U1COORD", "V1COORD", "U2COORD", "V2COORD", "STA_INDEX", "MJD")),
        ):
            for col in cols:
                out[f"{name}.{col}"] = np.array(table[col], int if col == "STA_INDEX" else float)
    return out


def binary(u, v, wavel, theta):
    """V of a primary at the centre and a companion at (dra East, ddec North; mas) with flux ratio theta[2]."""
    dra, ddec, flux = theta
    phase = np.exp(-2j * np.pi * MAS * (u[:, None] * dra + v[:, None] * ddec) / wavel)
    return (1.0 + flux * phase) / (1.0 + flux)


def _model(d, theta):
    wavel = d["wavel"]
    vis = binary(d["v2.UCOORD"], d["v2.VCOORD"], wavel, theta)
    u1, v1, u2, v2 = (d[f"t3.{k}"] for k in ("U1COORD", "V1COORD", "U2COORD", "V2COORD"))
    t3 = binary(u1, v1, wavel, theta) * binary(u2, v2, wavel, theta) * binary(-u1 - u2, -v1 - v2, wavel, theta)
    return np.abs(vis) ** 2, np.abs(t3), np.angle(t3)


def _frames(d):
    """For every frame: the V^2 rows, the T3 rows, and T (triangle x baseline) from their station indices."""
    out = []
    for mjd in np.unique(d["v2.MJD"]):
        bl = np.flatnonzero(d["v2.MJD"] == mjd)
        tri = np.flatnonzero(d["t3.MJD"] == mjd)
        pairs = [tuple(p) for p in d["v2.STA_INDEX"][bl]]
        t = np.zeros((tri.size, bl.size))
        for k, (a, b, c) in enumerate(d["t3.STA_INDEX"][tri]):
            for leg, sign in (((a, b), 1.0), ((b, c), 1.0), ((a, c), -1.0)):
                t[k, pairs.index(leg)] = sign
        out.append((bl, tri, pairs, t))
    return out


def _closure_whitener(t):
    """W with W (T T^T / 3) W^T = 1 on the column space of T (equal errors on the four triangles)."""
    basis, sv, _ = np.linalg.svd(t)
    rank = int(np.sum(sv > 1e-10 * sv[0]))
    basis, sv = basis[:, :rank], sv[:rank]
    return np.sqrt(3.0) * basis.T / sv[:, None]


def residual(d, theta):
    """``x`` at the quoted errors and the row indices of each kind: V^2, closure phases, triple amplitudes."""
    v2, t3amp, cp = _model(d, theta)
    n_wl = d["wavel"].size
    x_v = (d["v2.VIS2DATA"] - v2) / d["v2.VIS2ERR"]
    x_t = (d["t3.T3AMP"] - t3amp) / d["t3.T3AMPERR"]
    sine = np.sin(np.deg2rad(d["t3.T3PHI"]) - cp)
    err = np.deg2rad(d["t3.T3PHIERR"])
    x_p = []
    for _, tri, _, t in _frames(d):
        if not np.allclose(err[tri], err[tri][0]):
            raise ValueError("closure errors must be equal within a frame and channel")
        w = _closure_whitener(t)
        x_p.append(w @ (sine[tri] / err[tri]))
    x_p = np.concatenate(x_p).reshape(-1, n_wl)
    parts = [x_v.ravel(), x_p.ravel(), x_t.ravel()]
    edges = np.cumsum([0] + [p.size for p in parts])
    return np.concatenate(parts), {k: np.arange(edges[i], edges[i + 1]) for i, k in enumerate(KINDS)}


def nuisances(d, theta, widths):
    """``U`` (rows of ``residual`` x nuisance), at ``theta``. ``widths``: ``gain_telescope``, ``gain_baseline`` (1 sigma
    on log |V|), ``offset_baseline_rad``, ``offset_triangle_rad``."""
    v2, t3amp, _ = _model(d, theta)
    n_wl = d["wavel"].size
    frames = _frames(d)
    rank = _closure_whitener(frames[0][3]).shape[0]
    stations = np.unique(d["v2.STA_INDEX"])
    n_v, n_p, n_t = d["v2.VIS2DATA"].size, len(frames) * rank * n_wl, d["t3.T3AMP"].size
    err_p = np.deg2rad(d["t3.T3PHIERR"])
    columns = []
    for f, (bl, tri, pairs, t) in enumerate(frames):
        # gains: one per telescope and one per baseline; ``legs[k, m]`` is 1 if gain m multiplies |V| of baseline k
        legs = np.array([[float(s in p) for s in stations] + [float(p == q) for q in pairs] for p in pairs])
        width = np.array([widths["gain_telescope"]] * stations.size + [widths["gain_baseline"]] * len(pairs))
        gain = np.zeros((n_v + n_p + n_t, width.size))
        for k, row in enumerate(bl):
            gain[row * n_wl : (row + 1) * n_wl] = (2.0 * v2[row] / d["v2.VIS2ERR"][row])[:, None] * (legs[k] * width)
        for k, row in enumerate(tri):
            start = n_v + n_p + row * n_wl
            gain[start : start + n_wl] = (t3amp[row] / d["t3.T3AMPERR"][row])[:, None] * ((np.abs(t[k]) @ legs) * width)
        columns.append(gain)
        # closure offsets: per baseline (through T) and per triangle, seen only through the whitened projection
        mix = np.hstack([t * widths["offset_baseline_rad"], np.eye(len(tri)) * widths["offset_triangle_rad"]])
        w = _closure_whitener(t)
        offset = np.zeros((n_v + n_p + n_t, mix.shape[1]))
        for c in range(n_wl):
            start = n_v + (f * n_wl) * rank  # this frame's block is (rank x channel), channel fastest
            offset[start + np.arange(rank) * n_wl + c] = w @ (mix / err_p[tri, c][:, None])
        columns.append(offset)
    return np.hstack(columns)


def flat(d, theta, step=1e-5):
    """``F``: minus the derivative of ``residual`` with respect to (dra, ddec, flux), by central differences."""
    cols = []
    for k in range(3):
        h = step * np.eye(3)[k]
        cols.append((residual(d, theta - h)[0] - residual(d, theta + h)[0]) / (2.0 * step))
    return np.column_stack(cols)


def build(path, theta, widths):
    """``x, groups, U, F`` of one file at ``theta``."""
    d = read(path)
    theta = np.asarray(theta, float)
    x, groups = residual(d, theta)
    return x, groups, nuisances(d, theta, widths), flat(d, theta)


def _projected(s, groups, U, F, x):
    """``diag(P)`` and ``P x`` at the scales ``s`` (in the order of ``groups``)."""
    n = x.size
    var = np.empty(n)
    for value, rows in zip(s, groups.values()):
        var[rows] = value**2
    cov = U @ U.T
    cov[np.diag_indices(n)] += var
    inv = linalg.cho_solve(linalg.cho_factor(cov, lower=True), np.eye(n))
    diag, px = np.diag(inv).copy(), inv @ x
    if F.shape[1]:
        a = inv @ F
        gram = linalg.cho_factor(F.T @ a, lower=True)
        diag -= np.einsum("ij,ji->i", a, linalg.cho_solve(gram, a.T))
        px -= a @ linalg.cho_solve(gram, a.T @ x)
    return diag, px


def report(s, x, groups, U, F):
    """Per group at the scales ``s``: ``n``, ``gamma``, ``s_se`` and the score ``(|(Px)_g|^2 - tr P_gg) s_g^2 / N_g``."""
    diag, px = _projected(s, groups, U, F, x)
    out = {}
    for value, (name, rows) in zip(s, groups.items()):
        trace = value**2 * diag[rows].sum()
        gamma = rows.size - trace
        out[name] = {
            "n": int(rows.size),
            "gamma": float(gamma),
            "s_se": float(value / np.sqrt(2.0 * trace)),
            "score": float((value**2 * np.sum(px[rows] ** 2) - trace) / rows.size),
        }
    return out


def solve(x, groups, U, F, start=None):
    """The REML scales ``{group: s}``: the root of the score in ln s."""
    start = np.ones(len(groups)) if start is None else np.asarray(start, float)

    def score(ln_s):
        r = report(np.exp(ln_s), x, groups, U, F)
        return np.array([g["score"] for g in r.values()])

    # a trust region: from a start inflated by the gains, a full Newton step goes to s ~ 0, where C(s) is singular
    bounds = (np.log(start) - 8.0, np.log(start) + 8.0)
    out = optimize.least_squares(score, np.log(start), bounds=bounds, xtol=1e-14, ftol=1e-15, gtol=1e-15)
    worst = np.max(np.abs(score(out.x)))
    if not worst < 1e-8:
        raise RuntimeError(f"REML did not converge: score {worst:.2e} ({out.message})")
    return dict(zip(groups, np.exp(out.x).tolist()))


def log_likelihood(s, x, groups, U, F):
    """The REML log likelihood up to a constant, through an orthonormal basis Q of the null space of ``F^T``."""
    var = np.empty(x.size)
    for value, rows in zip(s, groups.values()):
        var[rows] = value**2
    q = linalg.null_space(F.T) if F.shape[1] else np.eye(x.size)
    cov = q.T @ (np.diag(var) + U @ U.T) @ q
    chol = np.linalg.cholesky(cov)
    z = linalg.solve_triangular(chol, q.T @ x, lower=True)
    return float(-np.sum(np.log(np.diag(chol))) - 0.5 * z @ z)
