"""Numerical reference for the model in SPEC.md (NumPy and SciPy only).

Conventions
-----------
x is East, y is North, in mas.  u, v are in cycles per radian.  The position
angle ``a`` is in degrees, North through East, so n = (sin a, cos a).

(1) Disk of radius R at the origin, minus a disk of radius r < R centred at
    c = -e (R - r) n, all multiplied by g(p) = 1 - f/2 + f (p.n) / (2 R).
(2) Circular Gaussian of unit flux and full width at half maximum w (mas).

Visibilities are V = int B exp(-2 pi i (u x + v y)) dx dy / int B dx dy.

Run this file as a script for the self-checks.
"""

import numpy as np
from scipy.special import j1, jv, roots_legendre

MAS = np.pi / (180.0 * 3600.0 * 1000.0)  # radians per milliarcsecond
_EPS = np.finfo(float).eps
_CHUNK = 2_000_000  # largest (frequencies x nodes) block held at once
_GAUSS_SPAN = 10.0  # Gaussian integration half-width in standard deviations


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
def _check(R, r, e, f):
    if not (R > 0 and 0 <= r < R):
        raise ValueError("need R > 0 and 0 <= r < R")
    if not (0 <= e <= 1 and 0 <= f <= 1):
        raise ValueError("need 0 <= e <= 1 and 0 <= f <= 1")


def unit_vector(a):
    """(East, North) components of n for a position angle a in degrees."""
    t = np.deg2rad(a)
    return np.array([np.sin(t), np.cos(t)])


def _factor(x, y, R, f, n):
    return 1.0 - f / 2.0 + f * (x * n[0] + y * n[1]) / (2.0 * R)


def brightness(x, y, R, r, e, f, a):
    """Brightness (dimensionless) at (x, y) mas; x, y are broadcast together."""
    _check(R, r, e, f)
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    n = unit_vector(a)
    c = -e * (R - r) * n
    inside = (np.hypot(x, y) <= R) & ~(np.hypot(x - c[0], y - c[1]) < r)
    return np.where(inside, _factor(x, y, R, f, n), 0.0)[()]


# ----------------------------------------------------------------------------
# Moments (from the elementary moments of a disk)
# ----------------------------------------------------------------------------
def total_flux(R, r, e, f, a=0.0):
    """Integral of the brightness over the sky, in mas^2 (independent of a)."""
    _check(R, r, e, f)
    g_c = 1.0 - f / 2.0 - f * e * (R - r) / (2.0 * R)  # factor at the hole centre
    return np.pi * (R**2 * (1.0 - f / 2.0) - r**2 * g_c)


def centroid(R, r, e, f, a):
    """Flux-weighted centroid (East, North) in mas."""
    _check(R, r, e, f)
    g_c = 1.0 - f / 2.0 - f * e * (R - r) / (2.0 * R)
    # The first moment lies along n.
    moment = np.pi * (f * (R**4 - r**4) / (8.0 * R) + r**2 * e * (R - r) * g_c)
    east, north = moment / total_flux(R, r, e, f) * unit_vector(a)
    return float(east), float(north)


# ----------------------------------------------------------------------------
# Fourier transform by polar quadrature over each disk
# ----------------------------------------------------------------------------
def _disk_nodes(rho, centre, n_rad, n_az):
    """Nodes and area weights: Gauss-Legendre in radius, trapezium in azimuth."""
    t, wt = roots_legendre(n_rad)
    s = 0.5 * rho * (t + 1.0)
    ws = 0.5 * rho * wt * s
    th = 2.0 * np.pi * np.arange(n_az) / n_az
    x = centre[0] + np.outer(s, np.cos(th))
    y = centre[1] + np.outer(s, np.sin(th))
    w = np.repeat(ws, n_az) * (2.0 * np.pi / n_az)
    return x.ravel(), y.ravel(), w


def _node_counts(k_max, rho):
    """Base (radial, azimuthal) node numbers for phase amplitude 2 pi k rho."""
    z = 2.0 * np.pi * k_max * rho
    return int(np.ceil(z / 2.0)) + 16, int(np.ceil(z)) + 32


def _transform(ku, kv, x, y, w):
    """sum_j w_j exp(-2 pi i (ku x_j + kv y_j)) for 1-D ku, kv (cycles/mas)."""
    out = np.empty(ku.size, complex)
    step = max(1, _CHUNK // w.size)
    for i in range(0, ku.size, step):
        phase = np.outer(ku[i : i + step], x) + np.outer(kv[i : i + step], y)
        out[i : i + step] = np.exp(-2j * np.pi * phase) @ w
    return out


def _crescent_quadrature(ku, kv, R, r, e, f, a, counts_outer, counts_inner):
    """V at (ku, kv) cycles/mas with the given node numbers on each disk."""
    n = unit_vector(a)
    x, y, w = _disk_nodes(R, (0.0, 0.0), *counts_outer)
    if r > 0:
        xi, yi, wi = _disk_nodes(r, -e * (R - r) * n, *counts_inner)
        x = np.concatenate([x, xi])
        y = np.concatenate([y, yi])
        w = np.concatenate([w, -wi])
    w = w * _factor(x, y, R, f, n)
    return _transform(ku, kv, x, y, w) / w.sum()


def _frequencies(u, v):
    u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
    ku, kv = u.ravel() * MAS, v.ravel() * MAS  # cycles per mas
    k_max = float(np.hypot(ku, kv).max()) if ku.size else 0.0
    return u.shape, ku, kv, k_max


def visibility(u, v, R, r, e, f, a, return_error=False):
    """Complex visibility of model (1) at (u, v) cycles per radian.

    With ``return_error=True`` returns (V, err), where err has the shape of V
    and estimates |error| (not a rigorous bound): the change on doubling both
    node numbers on both disks, plus a round-off allowance.  The doubled-node
    value is the one returned.
    """
    _check(R, r, e, f)
    shape, ku, kv, k_max = _frequencies(u, v)
    outer = _node_counts(k_max, R)
    inner = _node_counts(k_max, r)
    args = (ku, kv, R, r, e, f, a)
    coarse = _crescent_quadrature(*args, outer, inner)
    fine = _crescent_quadrature(
        *args, tuple(2 * m for m in outer), tuple(2 * m for m in inner)
    )
    V = fine.reshape(shape)[()]
    if not return_error:
        return V
    floor = 100.0 * _EPS * np.pi * (R**2 + r**2) / total_flux(R, r, e, f)
    err = (np.abs(fine - coarse) + floor).reshape(shape)[()]
    return V, err


def visibility_error(u, v, R, r, e, f, a):
    """Error estimate (absolute, same shape as V) for ``visibility``."""
    return visibility(u, v, R, r, e, f, a, return_error=True)[1]


# ----------------------------------------------------------------------------
# Gaussian
# ----------------------------------------------------------------------------
def gaussian_brightness(x, y, w):
    """Unit-flux circular Gaussian of FWHM w (mas), in mas^-2."""
    if not w > 0:
        raise ValueError("need w > 0")
    q = 4.0 * np.log(2.0) / w**2
    x, y = np.asarray(x, float), np.asarray(y, float)
    return q / np.pi * np.exp(-q * (x**2 + y**2))


def gaussian_visibility(u, v, w):
    """Analytic transform of the Gaussian (V = 1 at the origin)."""
    if not w > 0:
        raise ValueError("need w > 0")
    rho2 = (np.asarray(u, float) ** 2 + np.asarray(v, float) ** 2) * (w * MAS) ** 2
    return (np.exp(-(np.pi**2) * rho2 / (4.0 * np.log(2.0))) + 0j)[()]


def gaussian_visibility_quad(u, v, w, return_error=False):
    """The same transform by Gauss-Legendre quadrature of ``gaussian_brightness``.

    The Gaussian separates, so the 2-D integral is a product of two 1-D ones,
    each over +-10 standard deviations.  Error estimate as in ``visibility``.
    """
    shape, ku, kv, k_max = _frequencies(u, v)
    half = _GAUSS_SPAN * w / np.sqrt(8.0 * np.log(2.0))
    base = int(np.ceil(2.0 * np.pi * k_max * half)) + 64

    def one_axis(k, m):
        t, wt = roots_legendre(m)
        s = half * t
        ws = half * wt * gaussian_brightness(s, 0.0, w)
        return _transform(k, np.zeros_like(k), s, np.zeros_like(s), ws) / ws.sum()

    coarse = one_axis(ku, base) * one_axis(kv, base)
    fine = one_axis(ku, 2 * base) * one_axis(kv, 2 * base)
    V = fine.reshape(shape)[()]
    if not return_error:
        return V
    err = (np.abs(fine - coarse) + 100.0 * _EPS).reshape(shape)[()]
    return V, err


# ----------------------------------------------------------------------------
# Self-checks
# ----------------------------------------------------------------------------
def _airy(z):
    """2 J1(z) / z, equal to 1 at z = 0."""
    z = np.asarray(z, float)
    safe = np.where(z == 0, 1.0, z)
    return np.where(z == 0, 1.0, 2.0 * j1(safe) / safe)


def _j2_over_z(z):
    z = np.asarray(z, float)
    safe = np.where(z == 0, 1.0, z)
    return np.where(z == 0, 0.0, jv(2, safe) / safe)


def _closed_form(u, v, R, r, e, f, a):
    """Bessel-function result derived for the checks only.

    For a disk of radius s at the origin, with z = 2 pi |k| s,
        int exp(-2 pi i k.p)       = pi s^2 2 J1(z)/z,
        int (p.n) exp(-2 pi i k.p) = (i / 2 pi) n.grad_k of the line above
                                   = -i pi s^3 (n.khat) 2 J2(z)/z.
    A disk centred at c follows by p = c + q: phase exp(-2 pi i k.c) and the
    factor g(c + q) = g(c) + f (q.n) / (2 R).
    """
    ku = np.asarray(u, float) * MAS
    kv = np.asarray(v, float) * MAS
    k = np.hypot(ku, kv)
    n = unit_vector(a)
    mu = (ku * n[0] + kv * n[1]) / np.where(k == 0, 1.0, k)

    def disk(s, c):
        if s == 0:
            return 0.0
        z = 2.0 * np.pi * k * s
        g_c = _factor(c[0], c[1], R, f, n)
        body = g_c * _airy(z) - 1j * f * (s / R) * mu * _j2_over_z(z)
        return np.pi * s**2 * np.exp(-2j * np.pi * (ku * c[0] + kv * c[1])) * body

    num = disk(R, np.zeros(2)) - disk(r, -e * (R - r) * n)
    return num / total_flux(R, r, e, f)


def _strip_quadrature(R, r, e, f, a, k=(0.0, 0.0), n_y=200, n_x=60):
    """(int B, int x B, int y B, int B exp) by slicing ``brightness`` in x.

    Each slice is split at the circle crossings and each y interval between
    tangent points is mapped by y = mid + half sin(t), which removes the
    square-root end behaviour.  It shares no code with the polar route.
    """
    n = unit_vector(a)
    c = -e * (R - r) * n
    breaks = [-R, R] + ([c[1] - r, c[1] + r] if r > 0 else [])
    breaks = np.unique(np.clip(breaks, -R, R))
    ty, wy = roots_legendre(n_y)
    tx, wx = roots_legendre(n_x)
    total = np.zeros(4, complex)
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        angle = 0.5 * np.pi * ty
        for y, w_y in zip(
            mid + half * np.sin(angle), wy * 0.5 * np.pi * half * np.cos(angle)
        ):
            edge = np.sqrt(max(R**2 - y**2, 0.0))
            xs = [-edge, edge]
            if r > 0 and abs(y - c[1]) < r:
                hole = np.sqrt(r**2 - (y - c[1]) ** 2)
                xs += [c[0] - hole, c[0] + hole]
            xs = np.unique(np.clip(xs, -edge, edge))
            for x0, x1 in zip(xs[:-1], xs[1:]):
                x = 0.5 * (x0 + x1) + 0.5 * (x1 - x0) * tx
                wB = w_y * 0.5 * (x1 - x0) * wx * brightness(x, y, R, r, e, f, a)
                phase = np.exp(-2j * np.pi * (k[0] * x + k[1] * y))
                total += [wB.sum(), (wB * x).sum(), (wB * y).sum(), (wB * phase).sum()]
    return total


def _frequency_set(R, z_max=30.0, seed=1):
    """Zero, the axes, and random points with 2 pi k R up to z_max, shape (4, 10)."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.0, z_max, 40)
    z[:4] = 0.0, 1e-8, z_max, z_max
    ang = rng.uniform(0.0, 2.0 * np.pi, 40)
    ang[2:4] = 0.0, np.pi / 2
    k = z / (2.0 * np.pi * R * MAS)
    return (k * np.cos(ang)).reshape(4, 10), (k * np.sin(ang)).reshape(4, 10)


def _compare(cases, reference):
    """Worst actual error and worst estimate; fails if estimate < error."""
    worst, worst_est = 0.0, 0.0
    for R, r, e, f, a in cases:
        u, v = _frequency_set(R)
        V, est = visibility(u, v, R, r, e, f, a, return_error=True)
        diff = np.abs(V - reference(u, v, R, r, e, f, a))
        assert V.shape == est.shape == u.shape
        assert diff.max() < 1e-10 and est.max() < 1e-10, (R, r, e, f, a, diff.max())
        assert np.all(diff <= est), (R, r, e, f, a, (diff / est).max())
        worst, worst_est = max(worst, diff.max()), max(worst_est, est.max())
    return worst, worst_est


def _check_disk():
    def ref(u, v, R, *_):
        return _airy(2.0 * np.pi * np.hypot(u, v) * R * MAS)

    cases = [(R, 0.0, e, 0.0, a) for R in (0.1, 3.0, 20.0) for e, a in ((0, 0), (1, 137))]
    return "uniform disk vs 2J1(z)/z: max error %.1e, max estimate %.1e" % _compare(
        cases, ref
    )


def _check_ring():
    def ref(u, v, R, r, *_):
        z = 2.0 * np.pi * np.hypot(u, v) * R * MAS
        return (R**2 * _airy(z) - r**2 * _airy(z * r / R)) / (R**2 - r**2)

    cases = [(R, q * R, 0.0, 0.0, 61.0) for R in (1.0, 20.0) for q in (0.2, 0.5, 0.9)]
    return "uniform ring: max error %.1e, max estimate %.1e" % _compare(cases, ref)


def _check_slash():
    def ref(u, v, R, r, e, f, a):
        ku, kv = u * MAS, v * MAS
        k = np.hypot(ku, kv)
        z = 2.0 * np.pi * k * R
        n = unit_vector(a)
        mu = (ku * n[0] + kv * n[1]) / np.where(k == 0, 1.0, k)
        return _airy(z) - 1j * f / (1.0 - f / 2.0) * mu * _j2_over_z(z)

    cases = [
        (R, 0.0, 0.0, f, a)
        for R in (0.5, 20.0)
        for f in (0.0, 0.3, 1.0)
        for a in (0.0, 90.0, 213.0)
    ]
    return "slash vs derived J1/J2 form: max error %.1e, max estimate %.1e" % _compare(
        cases, ref
    )


def _check_general():
    cases = [
        (R, q * R, e, f, a)
        for R in (2.0, 20.0)
        for q in (0.0, 0.3, 0.9)
        for e in (0.0, 0.4, 1.0)
        for f in (0.0, 0.7, 1.0)
        for a in (-40.0, 115.0)
    ]
    worst = _compare(cases, _closed_form)
    return "general crescent vs shifted-disk form (%d cases): max error %.1e, max estimate %.1e" % (
        len(cases),
        *worst,
    )


def _check_moments():
    cases = [
        (5.0, 0.0, 0.0, 0.0, 0.0),
        (5.0, 0.0, 1.0, 1.0, 30.0),
        (20.0, 6.0, 1.0, 1.0, 115.0),
        (3.0, 2.7, 0.5, 0.8, -70.0),
        (7.0, 3.5, 0.0, 1.0, 180.0),
        (1.0, 0.9, 1.0, 0.0, 250.0),
        (12.0, 5.0, 0.7, 0.4, 0.0),
    ]
    flux_err = cen_err = vis_err = grad_err = 0.0
    for R, r, e, f, a in cases:
        u, v = 6.0 / (2 * np.pi * R * MAS), -9.0 / (2 * np.pi * R * MAS)
        F, Mx, My, Fk = _strip_quadrature(R, r, e, f, a, k=(u * MAS, v * MAS))
        F, Mx, My = F.real, Mx.real, My.real
        east, north = centroid(R, r, e, f, a)
        flux_err = max(flux_err, abs(total_flux(R, r, e, f, a) / F - 1.0))
        cen_err = max(cen_err, np.hypot(east - Mx / F, north - My / F) / R)
        vis_err = max(vis_err, abs(visibility(u, v, R, r, e, f, a) - Fk / F))
        # Centroid again, from the phase slope of V at the origin.
        h = 1e-4 / (2 * np.pi * R * MAS)
        V = visibility(np.array([h, 0.0]), np.array([0.0, h]), R, r, e, f, a)
        slope = -V.imag / (2.0 * np.pi * h * MAS)
        grad_err = max(grad_err, np.hypot(*(slope - (east, north))) / R)
    assert max(flux_err, cen_err, vis_err) < 1e-10, (flux_err, cen_err, vis_err)
    assert grad_err < 1e-7, grad_err
    return (
        "strip integration of brightness(): flux rel. error %.1e, centroid/R error %.1e, "
        "V error %.1e; centroid/R from phase slope %.1e" % (flux_err, cen_err, vis_err, grad_err)
    )


def _check_convergence():
    R, r, e, f, a = 20.0, 9.0, 0.8, 0.9, 33.0
    k = 30.0 / (2.0 * np.pi * R)  # cycles per mas
    ku = k * np.cos(np.linspace(0, np.pi, 7))
    kv = k * np.sin(np.linspace(0, np.pi, 7))
    exact = _closed_form(ku / MAS, kv / MAS, R, r, e, f, a)
    errors = []
    for m in (6, 12, 24, 48, 96):
        V = _crescent_quadrature(ku, kv, R, r, e, f, a, (m, 2 * m), (m, 2 * m))
        errors.append(np.abs(V - exact).max())
    # Below about z azimuthal nodes (the first two entries) the sums are
    # unresolved and need not improve; from there each doubling must.
    assert errors[0] > 1e-3 and errors[1] > 1e-3, errors
    assert errors[2] < 1e-6, errors
    assert max(errors[3:]) < 1e-12, errors
    table = ", ".join("(%d,%d): %.1e" % (m, 2 * m, x) for m, x in zip((6, 12, 24, 48, 96), errors))
    return "convergence at z = 30, (radial, azimuthal) nodes: " + table


def _check_gaussian():
    worst, worst_est = 0.0, 0.0
    for w in (0.05, 1.0, 20.0):
        u, v = _frequency_set(w / 2.0)
        V, est = gaussian_visibility_quad(u, v, w, return_error=True)
        diff = np.abs(V - gaussian_visibility(u, v, w))
        assert np.all(diff <= est) and est.max() < 1e-10, (w, diff.max(), est.max())
        worst, worst_est = max(worst, diff.max()), max(worst_est, est.max())
        # Unit flux of the brightness, by a plain sum on a wide fine grid.
        s = np.linspace(-5 * w, 5 * w, 401)
        x, y = np.meshgrid(s, s)
        flux = gaussian_brightness(x, y, w).sum() * (s[1] - s[0]) ** 2
        assert abs(flux - 1.0) < 1e-12, flux
        half = gaussian_brightness(w / 2.0, 0.0, w) / gaussian_brightness(0.0, 0.0, w)
        assert abs(half - 0.5) < 1e-14, half
    return "Gaussian quadrature vs analytic: max error %.1e, max estimate %.1e; unit flux, FWHM ok" % (
        worst,
        worst_est,
    )


def _check_edges():
    # Scalar in, scalar out; V(0) = 1; r = 0 makes e irrelevant; Hermitian.
    V, est = visibility(0.0, 0.0, 4.0, 1.0, 1.0, 1.0, 10.0, return_error=True)
    assert np.ndim(V) == 0 and np.ndim(est) == 0 and abs(V - 1.0) < 1e-13
    u, v = _frequency_set(4.0)
    A = visibility(u, v, 4.0, 0.0, 0.0, 0.6, 70.0)
    assert np.abs(A - visibility(u, v, 4.0, 0.0, 1.0, 0.6, 70.0)).max() < 1e-13
    assert np.abs(visibility(-u, -v, 4.0, 2.0, 0.5, 0.6, 70.0)
                  - np.conj(visibility(u, v, 4.0, 2.0, 0.5, 0.6, 70.0))).max() < 1e-13
    assert visibility(np.zeros((2, 0, 3)), 0.0, 4.0, 1.0, 0.5, 0.5, 0.0).shape == (2, 0, 3)
    # Orientation: hole opposite to n, bright limb towards n (n = East here).
    assert brightness(-2.0, 0.0, 4.0, 2.0, 1.0, 0.5, 90.0) == 0.0
    assert brightness(3.9, 0.0, 4.0, 2.0, 1.0, 0.5, 90.0) > brightness(
        0.0, 3.9, 4.0, 2.0, 1.0, 0.5, 90.0
    )
    east, north = centroid(4.0, 2.0, 1.0, 0.5, 90.0)
    assert east > 0 and abs(north) < 1e-15
    return "edge cases (scalars, empty arrays, V(0) = 1, r = 0, Hermitian symmetry, orientation) ok"


if __name__ == "__main__":
    for check in (
        _check_disk,
        _check_ring,
        _check_slash,
        _check_general,
        _check_moments,
        _check_convergence,
        _check_gaussian,
        _check_edges,
    ):
        print(check(), flush=True)
    print("all self-checks passed")
