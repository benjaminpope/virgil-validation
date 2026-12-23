"""Independent numerical reference written from SPEC.md (NumPy and SciPy only).

SPEC.md and the self-check scripts named at the foot of this file (check_r12.py, check_r3.py) were the author's working
files and are not in this repository. design/trust_specs/tc10_orbit_cells_truth.md describes this module and its sources.

Orbit:  Ddec = A X + F Y,  DRA = B X + G Y,  X = cos E - e,  Y = sqrt(1-e^2) sin E.
u = (A+G) + i(B-F) = a(1+cos i) e^{i(w+O)},  V = (A-G) - i(B+F) = a(1-cos i) e^{i(w-O)}.

Public: thiele_innes, uv_from_abfg, abfg_from_uv, kepler_bisect          (orbit)
        decode                                                          (R1)
        log_prior_x, symmetry_group, mixture_constants, log_mixture,
        t_conditional, t_conditional_variance                           (R2)
        Peak, Night, log_prior_abfg, log_integrand, best_peaks,
        log_evidence                                                    (R3)

State vectors are ordered (DRA, Ddec, DRA rate, Ddec rate, ln f).
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy import special

__all__ = [
    "thiele_innes", "uv_from_abfg", "abfg_from_uv", "kepler_bisect", "decode",
    "Decoded", "log_prior_x", "symmetry_group", "mixture_constants",
    "log_mixture", "t_conditional", "t_conditional_variance", "Peak", "Night",
    "log_prior_abfg", "log_integrand", "best_peaks", "log_evidence",
]

_TWOPI = 2.0 * np.pi

# ----------------------------------------------------------------- orbit ------


def thiele_innes(a, i, omega, Omega):
    """(A, B, F, G) from semi-major axis, inclination, omega, Omega."""
    cw, sw = np.cos(omega), np.sin(omega)
    cO, sO, ci = np.cos(Omega), np.sin(Omega), np.cos(i)
    A = a * (cw * cO - sw * sO * ci)
    B = a * (cw * sO + sw * cO * ci)
    F = a * (-sw * cO - cw * sO * ci)
    G = a * (-sw * sO + cw * cO * ci)
    return A, B, F, G


def uv_from_abfg(A, B, F, G):
    """Complex (u, V)."""
    return (A + G) + 1j * (B - F), (A - G) - 1j * (B + F)


def abfg_from_uv(u, V):
    """Inverse of uv_from_abfg."""
    u, V = np.asarray(u), np.asarray(V)
    return ((u.real + V.real) / 2, (u.imag - V.imag) / 2,
            -(u.imag + V.imag) / 2, (u.real - V.real) / 2)


def kepler_bisect(M, e, iterations=56):
    """Solve E - e sin E = M for E by bisection (0 <= e < 1, any M)."""
    M, e = np.broadcast_arrays(np.asarray(M, float), np.asarray(e, float))
    turns = np.round(M / _TWOPI)
    m = M - turns * _TWOPI
    lo, hi = m - e, m + e
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        low = mid - e * np.sin(mid) < m
        lo = np.where(low, mid, lo)
        hi = np.where(low, hi, mid)
    return 0.5 * (lo + hi) + turns * _TWOPI


def _basis(M, e, n):
    """X, Y and their time derivatives at mean anomaly M, mean motion n."""
    E = kepler_bisect(M, e)
    cE, sE = np.cos(E), np.sin(E)
    beta = np.sqrt((1.0 - e) * (1.0 + e))
    Edot = n / (1.0 - e * cE)
    return cE - e, beta * sE, -sE * Edot, beta * cE * Edot


# ------------------------------------------------------------------- R1 -------


@dataclass
class Decoded:
    """Result of decode().

    Conventions where a quantity is not defined by the data:
      e = 0        periastron is undefined: tau, omega (and M_a) are
                   conventional. M_a = 0, tau = t_a, omega is measured to the
                   position at t_a.
      i = 0        only omega+Omega is defined; Omega = 0 is returned.
      i = pi       only omega-Omega is defined; Omega = 0 is returned.
      0 < i < pi   astrometry cannot tell (omega, Omega) from
                   (omega+pi, Omega+pi); Omega in [0, pi) is returned, so
                   'the node at which the secondary recedes' is NOT determined.
    """

    P: float
    a: float
    e: float
    cos_i: float
    omega: float
    Omega: float
    tau: float
    M_a: float
    t_a: float
    ln_f: float
    ln_s: np.ndarray
    J: object  # float or None
    u: complex
    V: complex
    A: float
    B: float
    F: float
    G: float

    def position(self, t):
        """(DRA, Ddec, dDRA/dt, dDdec/dt) at times t (any shape)."""
        t = np.asarray(t, float)
        n = _TWOPI / self.P
        M = self.M_a + np.mod(n * (t - self.t_a), _TWOPI)
        X, Y, dX, dY = _basis(M, self.e, n)
        return (self.B * X + self.G * Y, self.A * X + self.F * Y,
                self.B * dX + self.G * dY, self.A * dX + self.F * dY)


def decode(x, *, t_a, P_lo, P_hi, a_lo, a_hi, e_max, f_min, S,
           J_lo=None, J_hi=None):
    """R1. x = (w_P, y1..y4, w_a, q1, q2, w_f, w_s[1..G][, w_J]).

    w_J is taken to be the last element exactly when J_lo and J_hi are given;
    G is then len(x) - 10, otherwise len(x) - 9. y = 0 is not decodable.
    """
    x = np.asarray(x, float)
    has_J = J_lo is not None
    if has_J != (J_hi is not None):
        raise ValueError("give both J_lo and J_hi, or neither")
    G = x.size - 9 - int(has_J)
    if x.ndim != 1 or G < 0:
        raise ValueError("x has the wrong length")
    sig = special.expit
    P = np.exp(np.log(P_lo) + sig(x[0]) * np.log(P_hi / P_lo))
    a = np.exp(np.log(a_lo) + sig(x[5]) * np.log(a_hi / a_lo))
    y = x[1:5]
    big = np.max(np.abs(y))
    if not big > 0:
        raise ValueError("y = 0 has no direction")
    y = y / big
    z = np.sqrt(2 * a) * y / np.linalg.norm(y)
    up = complex(z[0], z[1]) ** 2
    Vp = complex(z[2], z[3]) ** 2
    q1, q2 = x[6], x[7]
    rq = np.hypot(q1, q2)
    e = e_max * (rq / np.hypot(1.0, rq)) ** 2
    M_a = 0.0 if e == 0 else float(np.mod(2 * np.arctan2(q2, q1), _TWOPI))
    rot = np.exp(-1j * M_a)
    u, V = up * rot, Vp * rot
    mu, mV = z[0] ** 2 + z[1] ** 2, z[2] ** 2 + z[3] ** 2
    cos_i = (mu - mV) / (mu + mV)
    if mV == 0:
        Omega, omega = 0.0, np.angle(u)
    elif mu == 0:
        Omega, omega = 0.0, np.angle(V)
    else:
        omega = 0.5 * (np.angle(u) + np.angle(V))
        Omega = np.mod(0.5 * (np.angle(u) - np.angle(V)), _TWOPI)
        if Omega >= np.pi:
            Omega -= np.pi
            omega -= np.pi
    A, B, F, Gc = (float(v) for v in abfg_from_uv(u, V))
    ln_f = (1 - sig(x[8])) * np.log(f_min)
    ln_s = (2 * sig(x[9:9 + G]) - 1) * np.log(S)
    J = None
    if has_J:
        J = float(np.exp(np.log(J_lo) + sig(x[-1]) * np.log(J_hi / J_lo)))
    return Decoded(P=float(P), a=float(a), e=float(e), cos_i=float(cos_i),
                   omega=float(np.mod(omega, _TWOPI)), Omega=float(Omega),
                   tau=float(t_a - P * M_a / _TWOPI), M_a=M_a, t_a=float(t_a),
                   ln_f=float(ln_f), ln_s=ln_s, J=J, u=u, V=V,
                   A=A, B=B, F=F, G=Gc)


# ------------------------------------------------------------------- R2 -------


def log_prior_x(x, xp=np):
    """ln of the prior density of x (shape (..., d)); traceable."""
    w = xp.concatenate([x[..., 0:1], x[..., 5:6], x[..., 8:]], axis=-1)
    logistic = -xp.sum(xp.logaddexp(0.0, w) + xp.logaddexp(0.0, -w), axis=-1)
    y = x[..., 1:5]
    normal = -0.5 * xp.sum(y * y, axis=-1) - 2.0 * np.log(_TWOPI)
    q = x[..., 6:8]
    disc = -2.0 * xp.log1p(xp.sum(q * q, axis=-1)) - np.log(np.pi)
    return logistic + normal + disc


def symmetry_group(d):
    """The 16 signed-permutation matrices acting on x of length d, (16,d,d)."""
    I = np.eye(d)
    g1 = I.copy()
    g1[1, 1] = g1[2, 2] = -1
    g2 = I.copy()
    g2[3, 3] = g2[4, 4] = -1
    g3 = I.copy()
    g3[6, 6] = g3[7, 7] = -1
    g4 = I.copy()
    for k in (1, 3):  # (y_k, y_k+1) -> (-y_k+1, y_k)
        g4[k, k] = g4[k + 1, k + 1] = 0
        g4[k, k + 1] = -1
        g4[k + 1, k] = 1
    elements = [I]
    frontier = [I]
    while frontier:
        new = []
        for a in frontier:
            for g in (g1, g2, g3, g4):
                b = g @ a
                if not any(np.array_equal(b, c) for c in elements):
                    elements.append(b)
                    new.append(b)
        frontier = new
    return np.array(elements)


def mixture_constants(means, covs, heights, nu=5.0, prior_weight=0.1):
    """NumPy constants for log_mixture from modes (x_m, C_m, h_m)."""
    means = np.atleast_2d(np.asarray(means, float))
    covs = np.asarray(covs, float).reshape(means.shape + (means.shape[1],))
    heights = np.atleast_1d(np.asarray(heights, float))
    d = means.shape[1]
    chol = np.linalg.cholesky(covs)
    logdet = 2 * np.sum(np.log(np.diagonal(chol, axis1=1, axis2=2)), axis=1)
    ell = heights + 0.5 * d * np.log(_TWOPI) + 0.5 * logdet
    ln_w = ell - special.logsumexp(ell)
    norm = (special.gammaln((nu + d) / 2) - special.gammaln(nu / 2)
            - 0.5 * d * np.log(nu * np.pi) - 0.5 * logdet)
    return dict(group=symmetry_group(d), means=means, linv=np.linalg.inv(chol),
                ln_coef=ln_w + norm - np.log(16.0), ln_w=ln_w, nu=float(nu),
                d=d, ln_prior_weight=float(np.log(prior_weight)),
                ln_mix_weight=float(np.log1p(-prior_weight)))


def log_mixture(x, constants, xp=np):
    """ln q(x) for x of shape (..., d); xp is numpy or jax.numpy."""
    c = constants
    G, mu = xp.asarray(c["group"]), xp.asarray(c["means"])
    linv, ln_coef = xp.asarray(c["linv"]), xp.asarray(c["ln_coef"])
    nu, d = c["nu"], c["d"]
    # t(x; g m, g C g^T) = t(g^T x; m, C)
    y = xp.einsum("...i,gij->...gj", x, G)
    diff = y[..., None, :, :] - mu[:, None, :]           # (..., m, g, d)
    r = xp.einsum("mkj,...mgj->...mgk", linv, diff)
    maha = xp.sum(r * r, axis=-1)
    lt = ln_coef[:, None] - 0.5 * (nu + d) * xp.log1p(maha / nu)
    big = xp.max(lt, axis=(-2, -1))
    mix = big + xp.log(xp.sum(xp.exp(lt - big[..., None, None]), axis=(-2, -1)))
    return xp.logaddexp(c["ln_prior_weight"] + log_prior_x(x, xp),
                        c["ln_mix_weight"] + mix)


def t_conditional(nu, mean, scale, fixed_index, fixed_values):
    """Conditional of a multivariate t given some coordinates.

    With f fixed (p of them) and r free, delta = (x_f-mu_f)' C_ff^-1 (x_f-mu_f):
      x_r | x_f ~ t_{nu+p}( mu_r + C_rf C_ff^-1 (x_f-mu_f),
                            (nu+delta)/(nu+p) (C_rr - C_rf C_ff^-1 C_fr) ).
    Returns (free_index, dof, mean, scale).
    """
    mean, scale = np.asarray(mean, float), np.asarray(scale, float)
    fix = np.atleast_1d(np.asarray(fixed_index, int))
    val = np.atleast_1d(np.asarray(fixed_values, float))
    free = np.setdiff1d(np.arange(mean.size), fix)
    Cff = scale[np.ix_(fix, fix)]
    Crf = scale[np.ix_(free, fix)]
    dev = val - mean[fix]
    sol = np.linalg.solve(Cff, dev) if fix.size else dev
    gain = np.linalg.solve(Cff, Crf.T).T if fix.size else Crf
    delta = float(dev @ sol)
    dof = nu + fix.size
    cmean = mean[free] + Crf @ sol
    cscale = (nu + delta) / dof * (scale[np.ix_(free, free)] - gain @ Crf.T)
    return free, dof, cmean, cscale


def t_conditional_variance(nu, mean, scale, fixed_index, fixed_values, b):
    """Var(b . x_free | x_fixed); b is ordered as the free indices (ascending).

    Equals dof/(dof-2) * b' scale_cond b; infinite if 1 < dof <= 2.
    """
    _, dof, _, cscale = t_conditional(nu, mean, scale, fixed_index, fixed_values)
    b = np.asarray(b, float)
    if dof <= 2:
        return np.inf
    return float(dof / (dof - 2) * b @ cscale @ b)


# ------------------------------------------------------------------- R3 -------


@dataclass
class Peak:
    """One peak: m = (DRA, Ddec, DRA', Ddec', ln f), 5x5 cov, log height L,
    and n, c of the error-scale block."""

    m: np.ndarray
    cov: np.ndarray
    L: float
    n: float
    c: float


@dataclass
class Night:
    """A night: time t, outlier log-likelihood b, sequence of Peak (may be empty)."""

    t: float
    b: float
    peaks: tuple = ()


def log_prior_abfg(A, B, F, G, a_lo, a_hi):
    """ln density of the isotropic, ln-a-uniform prior in (A, B, F, G)."""
    u, V = uv_from_abfg(np.asarray(A, float), B, F, G)
    ru, rv = np.abs(u), np.abs(V)
    tot = ru + rv
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = (-np.log(np.pi ** 2 * np.log(a_hi / a_lo))
              - 2 * np.log(tot) - np.log(ru) - np.log(rv))
    return np.where((tot >= 2 * a_lo) & (tot <= 2 * a_hi), lp, -np.inf)


def _peak_logliks(nights, sign, t_a, P, e, M_a, A, B, F, G, ln_f, ln_s):
    """List over nights of arrays (..., n_peaks) of peak log-likelihoods."""
    P, e, M_a, A, B, F, G, ln_f, ln_s = np.broadcast_arrays(
        *[np.asarray(v, float) for v in (P, e, M_a, A, B, F, G, ln_f, ln_s)])
    t = np.array([nt.t for nt in nights], float)
    n = (_TWOPI / P)[..., None]
    M = M_a[..., None] + np.mod(n * (t - t_a), _TWOPI)
    X, Y, dX, dY = _basis(M, e[..., None], n)
    A_, B_, F_, G_ = (v[..., None] for v in (A, B, F, G))
    state = np.stack([sign * (B_ * X + G_ * Y), sign * (A_ * X + F_ * Y),
                      sign * (B_ * dX + G_ * dY), sign * (A_ * dX + F_ * dY),
                      np.broadcast_to(ln_f[..., None], X.shape)], axis=-1)
    s2 = np.exp(2 * ln_s)
    out = []
    for k, night in enumerate(nights):
        ll = np.empty(P.shape + (len(night.peaks),))
        for j, pk in enumerate(night.peaks):
            r = state[..., k, :] - np.asarray(pk.m, float)
            quad = np.einsum("...i,ij,...j->...", r,
                             np.linalg.inv(np.asarray(pk.cov, float)), r)
            ll[..., j] = (pk.L - pk.n * ln_s - 0.5 * pk.c * (1 / s2 - 1)
                          - 0.5 * quad / s2)
        out.append(ll)
    return out


def _ln_eps_weights(K):
    """ln B(1+K-n, 9+n)/B(1, 9) for n = 0..K inliers."""
    n = np.arange(K + 1)
    return special.betaln(1 + K - n, 9 + n) - special.betaln(1, 9)


def log_integrand(nights, *, t_a, P, e, M_a, A, B, F, G, ln_f, ln_s):
    """R3(i): ln 1/2 sum_signs int de Beta(e;1,9) prod_k [(1-e)L_k + e e^{b_k}].

    The prior pi(theta) is NOT included. M_a is the mean anomaly at t_a.
    Parameters may be broadcastable arrays. The eps integral is exact: the sum
    over inlier sets is accumulated by set size (elementary symmetric sums).
    """
    K = len(nights)
    w = _ln_eps_weights(K)
    per_sign = []
    for sign in (1.0, -1.0):
        lls = _peak_logliks(nights, sign, t_a, P, e, M_a, A, B, F, G, ln_f, ln_s)
        shape = np.broadcast(P, e, M_a, A, B, F, G, ln_f, ln_s).shape
        poly = np.full(shape + (K + 1,), -np.inf)
        poly[..., 0] = 0.0
        for k, night in enumerate(nights):
            lnL = (special.logsumexp(lls[k], axis=-1) if night.peaks
                   else np.full(shape, -np.inf))
            new = poly + night.b
            new[..., 1:] = np.logaddexp(new[..., 1:],
                                        poly[..., :-1] + lnL[..., None])
            poly = new
        per_sign.append(special.logsumexp(poly + w, axis=-1))
    return np.logaddexp(*per_sign) - np.log(2.0)


def best_peaks(nights, sign, *, t_a, P, e, M_a, A, B, F, G, ln_f, ln_s):
    """R3(ii): (index, loglike, exceeds_b), each of shape (..., K).

    index = -1, loglike = -inf, exceeds_b = False for a night with no peaks.
    """
    lls = _peak_logliks(nights, float(sign), t_a, P, e, M_a, A, B, F, G,
                        ln_f, ln_s)
    shape = np.broadcast(P, e, M_a, A, B, F, G, ln_f, ln_s).shape
    idx = np.full(shape + (len(nights),), -1)
    val = np.full(shape + (len(nights),), -np.inf)
    for k, night in enumerate(nights):
        if night.peaks:
            idx[..., k] = np.argmax(lls[k], axis=-1)
            val[..., k] = np.max(lls[k], axis=-1)
    b = np.array([nt.b for nt in nights])
    return idx, val, val > b


# -------------------------------------------------- R3(iii) internals ---------

# zeta = (Re u, Im u, Re V, Im V) = _T beta, beta = (A, B, F, G); _T _T' = 2 I
_T = np.array([[1, 0, 0, 1], [0, 1, -1, 0], [1, 0, 0, -1], [0, -1, -1, 0]], float)


@lru_cache(maxsize=None)
def _leggauss(n):
    return np.polynomial.legendre.leggauss(n)


def _gl(n, lo, hi):
    x, w = _leggauss(n)
    return 0.5 * (hi + lo) + 0.5 * (hi - lo) * x, 0.5 * (hi - lo) * w


def _chol_inv(Lam):
    """Batched SPD inverse and log-determinant (elementwise, small matrices)."""
    n = Lam.shape[-1]
    C = [[None] * n for _ in range(n)]
    Ci = [[None] * n for _ in range(n)]
    logdet = 0.0
    for j in range(n):
        d = Lam[:, j, j] - sum(C[j][k] ** 2 for k in range(j))
        C[j][j] = np.sqrt(d)
        logdet = logdet + np.log(d)
        for i in range(j + 1, n):
            C[i][j] = (Lam[:, i, j]
                       - sum(C[i][k] * C[j][k] for k in range(j))) / C[j][j]
    for j in range(n):
        Ci[j][j] = 1.0 / C[j][j]
        for i in range(j + 1, n):
            Ci[i][j] = -sum(C[i][k] * Ci[k][j] for k in range(j, i)) / C[i][i]
    inv = np.empty_like(Lam)
    for i in range(n):
        for j in range(i + 1):
            v = sum(Ci[k][i] * Ci[k][j] for k in range(i, n))
            inv[:, i, j] = inv[:, j, i] = v
    return inv, logdet


def _night_normals(lnP, e, M, times, t_ref, data):
    """Per night: Lambda_k (N,5,5) and g_k (N,5) of the whitened least squares."""
    n = _TWOPI * np.exp(-lnP)
    out = []
    for t, (Pm5, Pmm) in zip(times, data):
        X, Y, dX, dY = _basis(M + np.mod(n * (t - t_ref), _TWOPI), e, n)
        H = np.zeros(lnP.shape + (4, 4))
        H[:, 0, 1], H[:, 0, 3] = X, Y      # DRA  = B X + G Y
        H[:, 1, 0], H[:, 1, 2] = X, Y      # Ddec = A X + F Y
        H[:, 2, 1], H[:, 2, 3] = dX, dY
        H[:, 3, 0], H[:, 3, 2] = dX, dY
        Ht = np.swapaxes(H, 1, 2)
        Lam = np.empty(lnP.shape + (5, 5))
        Lam[:, :4, :4] = Ht @ (Pm5[:4, :4] @ H)
        cross = Ht @ Pm5[:4, 4]
        Lam[:, :4, 4] = cross
        Lam[:, 4, :4] = cross
        Lam[:, 4, 4] = Pm5[4, 4]
        g = np.empty(lnP.shape + (5,))
        g[:, :4] = Ht @ Pmm[:4]
        g[:, 4] = Pmm[4]
        out.append((Lam, g))
    return out


def _s_top(D, nu, lnS):
    """Position and value of the maximum of -nu t - D e^{-2t}/2 on [-lnS, lnS]."""
    if nu > 0:
        with np.errstate(divide="ignore"):
            top = np.clip(0.5 * np.log(D / nu), -lnS, lnS)
    else:
        top = np.full(D.shape, lnS)
    return top, -nu * top - 0.5 * D * np.exp(-2 * top)


def _s_rule(D, nu, C, lnS, n):
    """ln (1/2lnS) int exp(f) dt, f = -nu t - D e^{-2t}/2 + C/2, plus the nodes
    v = e^{2t} and normalised weights. Window: f within 40 of its maximum."""
    def f(t):
        return -nu * t - 0.5 * D * np.exp(-2 * t)
    lo_end = np.full(D.shape, -lnS)
    hi_end = np.full(D.shape, lnS)
    top, ftop = _s_top(D, nu, lnS)
    target = ftop - 40.0

    def edge(end):
        out_, in_ = end.copy(), top.copy()
        for _ in range(24):
            mid = 0.5 * (out_ + in_)
            inside = f(mid) >= target
            in_ = np.where(inside, mid, in_)
            out_ = np.where(inside, out_, mid)
        return np.where(f(end) >= target, end, out_)

    lo, hi = edge(lo_end), edge(hi_end)
    x, w = _leggauss(n)
    half = 0.5 * (hi - lo)
    t = (0.5 * (hi + lo))[:, None] + half[:, None] * x
    ft = -nu * t - 0.5 * D[:, None] * np.exp(-2 * t)
    big = ft.max(axis=1)
    p = np.exp(ft - big[:, None]) * w
    tot = p.sum(axis=1)
    ln_int = big + np.log(tot * half) + 0.5 * C - np.log(2 * lnS)
    return ln_int, np.exp(2 * t), p / tot[:, None]


def _compress(v, p, m):
    """m-point Gauss rule for the discrete measure (v, p) on each row."""
    mean = np.sum(p * v, axis=1)
    sd = np.sqrt(np.sum(p * (v - mean[:, None]) ** 2, axis=1))
    y = (v - mean[:, None]) / sd[:, None]
    J = np.zeros((v.shape[0], m, m))
    prev, cur, nprev = np.zeros_like(y), np.ones_like(y), None
    beta = 0.0
    for j in range(m):
        nj = np.sum(p * cur * cur, axis=1)
        alpha = np.sum(p * y * cur * cur, axis=1) / nj
        J[:, j, j] = alpha
        if j:
            beta = nj / nprev
            J[:, j, j - 1] = J[:, j - 1, j] = np.sqrt(beta)
        nxt = (y - alpha[:, None]) * cur
        if j:
            nxt = nxt - beta[:, None] * prev
        prev, cur, nprev = cur, nxt, nj
    val, vec = np.linalg.eigh(J)
    return mean[:, None] + sd[:, None] * val, vec[:, 0, :] ** 2


def _phi_diff(a, b):
    """Phi(b) - Phi(a), accurate in both tails."""
    flip = a > 0
    return special.ndtr(np.where(flip, -a, b)) - special.ndtr(np.where(flip, -b, a))


def _ln_phi_diff(a, b):
    flip = a > 0
    a, b = np.where(flip, -b, a), np.where(flip, -a, b)
    lb, la = special.log_ndtr(b), special.log_ndtr(a)
    with np.errstate(divide="ignore"):
        return lb + np.log(-np.expm1(np.minimum(la - lb, 0.0)))


def _sym_eig2(M):
    """(largest, smallest) eigenvalue of (...,2,2) symmetric matrices."""
    a, b, c = M[..., 0, 0], M[..., 0, 1], M[..., 1, 1]
    hi = 0.5 * (a + c) + np.hypot(0.5 * (a - c), b)
    return hi, np.maximum(a * c - b * b, 0.0) / hi


class _Set:
    """Constants of one inlier set."""

    def __init__(self, ks, peaks, cfg):
        self.ks = ks
        pk = [peaks[k] for k in ks]
        self.sumL = sum(p["L"] for p in pk)
        self.N = sum(p["n"] for p in pk)
        self.C = sum(p["c"] for p in pk)
        self.yy = sum(p["mPm"] for p in pk)
        self.cfg = cfg


def _solve_set(st, normals):
    """Least squares for the set, at each grid point."""
    Lam = sum(normals[k][0] for k in st.ks)
    g = sum(normals[k][1] for k in st.ks)
    cov, logdet = _chol_inv(Lam)
    th = np.einsum("nij,nj->ni", cov, g)
    Q = np.maximum(st.yy - np.einsum("ni,ni->n", g, th), 0.0)
    beta = th[:, :4]
    Sb = cov[:, :4, :4]
    zeta = beta @ _T.T
    Sz = _T @ Sb @ _T.T
    lll = Lam[:, 4, 4]
    return dict(beta=beta, lhat=th[:, 4], Q=Q, logdet=logdet, Sb=Sb, zeta=zeta,
                Sz=Sz, gain=-Lam[:, 4, :4] / lll[:, None],
                sl=1.0 / np.sqrt(lll), slm=np.sqrt(cov[:, 4, 4]))


def _screen(st, sol):
    """Cheap estimate and upper bound of ln F (inner integral over beta, ln f,
    ln s) at each grid point, and the flag 'needs the polar rule'."""
    c = st.cfg
    lnS, a_lo, a_hi, lnfmin = c["lnS"], c["a_lo"], c["a_hi"], c["lnfmin"]
    Q = sol["Q"]
    const = 2.5 * np.log(_TWOPI) - 0.5 * sol["logdet"] - np.log(-lnfmin)
    lu_hi, lu_lo = _sym_eig2(sol["Sz"][:, :2, :2])
    lv_hi, lv_lo = _sym_eig2(sol["Sz"][:, 2:, 2:])
    # E[pi] <= (E 1/|u| + E 1/|V|)/(4 pi^2 ln(a_hi/a_lo) a_lo^3)
    lnEb = (0.5 * np.log(np.pi / 2) - np.log(4 * np.pi ** 2 * c["La"] * a_lo ** 3)
            + np.log(1 / np.sqrt(lu_lo) + 1 / np.sqrt(lv_lo)))
    if lnS == 0:
        ln_main = -0.5 * Q
        s_mid = s_hi = np.ones_like(Q)
        ln_bound = -0.5 * Q + np.minimum(const + lnEb, 0.0)
    else:
        D = st.C + Q
        # s^-nu exp(-D/2s^2 + C/2): Laplace width for the estimate, maximum
        # over s (>= its prior average) for the bound
        top, ftop = _s_top(D, st.N - 5, lnS)
        curv = 2 * D * np.exp(-2 * top)
        slope = np.abs(D * np.exp(-2 * top) - (st.N - 5))
        width = np.minimum(np.sqrt(_TWOPI / np.maximum(curv, 1e-300)),
                           1 / np.maximum(slope, 1e-300))
        width = np.minimum(width, 2 * lnS)
        ln_main = ftop + 0.5 * st.C + np.log(width / (2 * lnS))
        s_mid = np.exp(top)
        s_hi = np.exp(np.minimum(top + 2 * width, lnS))
        b1 = _s_top(D, st.N - 4, lnS)[1] + 0.5 * st.C + const + lnEb
        b2 = _s_top(D, st.N, lnS)[1] + 0.5 * st.C
        ln_bound = np.minimum(b1, b2)
    zeta = sol["zeta"]
    ru = np.hypot(zeta[:, 0], zeta[:, 1])
    rv = np.hypot(zeta[:, 2], zeta[:, 3])
    a = 0.5 * (ru + rv)
    # gradient of a with respect to zeta, and its standard deviation
    ga = 0.5 * np.concatenate([zeta[:, :2] / np.maximum(ru, 1e-300)[:, None],
                               zeta[:, 2:] / np.maximum(rv, 1e-300)[:, None]], 1)
    sa = np.sqrt(np.einsum("ni,nij,nj->n", ga, sol["Sz"], ga))
    sa_max = 0.5 * (np.sqrt(lu_hi) + np.sqrt(lv_hi))
    # E 1/|x| for an isotropic 2-d Gaussian: sqrt(pi/2)/sd e^-h I0(h), h = m^2/4sd^2
    lnE1 = 0.0
    spread = []
    for r_, lhi, llo in ((ru, lu_hi, lu_lo), (rv, lv_hi, lv_lo)):
        var = s_mid ** 2 * 0.5 * (lhi + llo)
        lnE1 = lnE1 + 0.5 * np.log(np.pi / (2 * var)) + np.log(special.i0e(r_ * r_ / (4 * var)))
        spread.append(np.sqrt(r_ * r_ + var))
    a_eff = 0.5 * (spread[0] + spread[1])
    lnpi = (-np.log(np.pi ** 2 * c["La"]) - 2 * np.log(2 * np.clip(a_eff, a_lo, a_hi))
            + lnE1)
    lnpi = np.minimum(lnpi, -2 * np.log(_TWOPI) - 4 * np.log(s_mid)
                      + np.log(sol["sl"]) + 0.5 * sol["logdet"])
    # probability that a, and ln f, are inside their limits (approximate; never
    # below the tail bound of the distance from the least-squares point)
    over = np.maximum(a - a_hi, 0) / (s_hi * sa)
    under = np.maximum(a_lo - a, 0) / (s_hi * sa_max)
    with np.errstate(divide="ignore", invalid="ignore"):
        lnPa = _ln_phi_diff((a_lo - a_eff) / (s_mid * sa), (a_hi - a_eff) / (s_mid * sa))
    lnPa = np.fmax(lnPa, -0.5 * (over ** 2 + under ** 2) - 3.0)
    lhat, slm = sol["lhat"], sol["slm"]
    lnT = _ln_phi_diff((lnfmin - lhat) / (s_mid * slm), -lhat / (s_mid * slm))
    out_f = np.maximum(np.maximum(lnfmin - lhat, lhat), 0) / (s_hi * slm)
    lnT = np.fmax(lnT, -0.5 * out_f ** 2 - 3.0)
    ln_est = st.sumL + ln_main + const + lnpi + lnPa + lnT
    k = c["kappa"]
    near = ((ru < k * s_hi * np.sqrt(lu_hi)) | (rv < k * s_hi * np.sqrt(lv_hi))
            | (a_hi - a < k * s_hi * sa) | (a - a_lo < k * s_hi * sa_max))
    return ln_est, st.sumL + ln_bound, near


def _gh_nodes(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / np.sqrt(_TWOPI)
    z = np.stack(np.meshgrid(x, x, x, x, indexing="ij"), -1).reshape(-1, 4)
    ww = np.einsum("i,j,k,l->ijkl", w, w, w, w).ravel()
    return z, ww


def _E_gauss_hermite(sol, idx, s, cfg):
    """ln E[pi(beta) P(ln f in range | beta)], beta ~ N(beta_hat, s^2 Sb)."""
    z, ww = cfg["gh"]
    lnfmin = cfg["lnfmin"]
    R = np.linalg.cholesky(sol["Sb"][idx]) * s[:, None, None]
    gain, sl, lhat = sol["gain"][idx], s * sol["sl"][idx], sol["lhat"][idx]
    flat = np.max(np.abs(gain), initial=0.0) < 1e-12
    out = np.empty(len(idx))
    step = max(1, 300000 // len(ww))
    for i0 in range(0, len(idx), step):
        j = slice(i0, i0 + step)
        d = z @ np.swapaxes(R[j], 1, 2)                    # (p, nz, 4)
        b = sol["beta"][idx[j]][:, None, :] + d
        A, B, F, G = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
        ru = np.sqrt((A + G) ** 2 + (B - F) ** 2)
        rv = np.sqrt((A - G) ** 2 + (B + F) ** 2)
        tot = ru + rv
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.where((tot >= 2 * cfg["a_lo"]) & (tot <= 2 * cfg["a_hi"])
                           & (ru * rv > 0), 1.0 / (tot * tot * ru * rv), 0.0)
        if not flat:
            mu = lhat[j][:, None] + np.einsum("pnk,pk->pn", d, gain[j])
            val = val * _phi_diff((lnfmin - mu) / sl[j][:, None],
                                  -mu / sl[j][:, None])
        with np.errstate(divide="ignore"):
            out[j] = np.log(val @ ww)
    if flat:
        out += _ln_phi_diff((lnfmin - lhat) / sl, -lhat / sl)
    return out - np.log(np.pi ** 2 * cfg["La"])


def _polar_nodes(mu, cov, rmin, rmax, n_r, n_t, K=6.0, split=None):
    """Nodes for int dr dtheta N2(x; mu, cov) h(x), x = r (cos, sin), with
    rmin <= r <= rmax. Returns r (...,n_r), x1, x2, weight (...,n_r,n_t).
    split: a radius at which h has a kink; the radial rule is then composite."""
    m = np.hypot(mu[..., 0], mu[..., 1])
    safe = np.where(m > 0, m, 1.0)
    cr = np.where(m > 0, mu[..., 0] / safe, 1.0)
    sr = np.where(m > 0, mu[..., 1] / safe, 0.0)
    a, b, c = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
    a, b, c, m = np.broadcast_arrays(a, b, c, m)
    crr = a * cr * cr + 2 * b * cr * sr + c * sr * sr
    ctt = a * sr * sr - 2 * b * cr * sr + c * cr * cr
    crt = (c - a) * cr * sr + b * (cr * cr - sr * sr)
    lmax = _sym_eig2(cov)[0]
    lmax = np.broadcast_to(lmax, m.shape)
    far = m > 1.3 * K * np.sqrt(lmax)
    safe = np.where(m > 0, m, 1.0)
    lo = np.where(far, m - K * np.sqrt(crr), 0.0)
    hi = np.where(far, m + K * np.sqrt(crr) + K * K * ctt / (2 * safe),
                  m + K * np.sqrt(lmax))
    lo = np.maximum(lo, rmin)
    hi = np.maximum(np.minimum(hi, rmax), lo)
    if split is not None and np.any((lo < split) & (hi > split)):
        cut = np.where((lo < split) & (hi > split), split, 0.5 * (lo + hi))
        xr, wr = _leggauss((2 * n_r + 2) // 3)
        r, w_r = [], []
        for left, right in ((lo, cut), (cut, hi)):
            half = 0.5 * (right - left)
            r.append((0.5 * (right + left))[..., None] + half[..., None] * xr)
            w_r.append(half[..., None] * wr)
        r, w_r = np.concatenate(r, -1), np.concatenate(w_r, -1)
    else:
        xr, wr = _leggauss(n_r)
        half = 0.5 * (hi - lo)
        r = (0.5 * (hi + lo))[..., None] + half[..., None] * xr
        w_r = half[..., None] * wr
    # angle relative to the direction of mu
    xt, wt = _leggauss(n_t)
    alpha = r - m[..., None] - (0.5 * ctt / safe)[..., None]
    centre = np.arctan2((crt / crr)[..., None] * alpha,
                        np.maximum(m[..., None] + alpha, 1e-12))
    width = np.minimum((K + 1) * np.sqrt(np.maximum(ctt - crt ** 2 / crr, 0))[..., None]
                       / np.maximum(r, 1e-12), np.pi)
    uniform = -np.pi + (np.arange(n_t) + 0.5) * _TWOPI / n_t
    isfar = far[..., None, None]
    th = np.where(isfar, centre[..., None] + width[..., None] * xt, uniform)
    w_t = np.where(isfar, width[..., None] * wt, _TWOPI / n_t)
    ct, stn = np.cos(th), np.sin(th)
    cr_, sr_ = cr[..., None, None], sr[..., None, None]
    x1 = r[..., None] * (ct * cr_ - stn * sr_)
    x2 = r[..., None] * (stn * cr_ + ct * sr_)
    det = a * c - b * b
    d1 = x1 - mu[..., 0][..., None, None]
    d2 = x2 - mu[..., 1][..., None, None]
    q = ((c / det)[..., None, None] * d1 * d1
         - 2 * (b / det)[..., None, None] * d1 * d2
         + (a / det)[..., None, None] * d2 * d2)
    W = w_r[..., None] * w_t * np.exp(-0.5 * q) / (_TWOPI * np.sqrt(det))[..., None, None]
    return r, x1, x2, W


def _E_polar(sol, idx, s, cfg):
    """Same expectation, integrated in polar coordinates of u and V, where the
    1/|u||V| singularities cancel and the limits on a are limits on |u|+|V|.
    Where the Gaussian is broad compared with a_hi (sd > a_hi/4) it needs less
    resolution and the order is reduced to 5/8 of n_polar (at least 10)."""
    lmin = np.minimum(_sym_eig2(sol["Sz"][idx][:, :2, :2])[1],
                      _sym_eig2(sol["Sz"][idx][:, 2:, 2:])[1])
    broad = s * np.sqrt(lmin) > cfg["a_hi"] / 4
    out = np.empty(len(idx))
    for flag, n in ((False, cfg["n_polar"]), (True, min(cfg["n_polar"], max(10, 5 * cfg["n_polar"] // 8)))):
        j = np.flatnonzero(broad == flag)
        if len(j):
            out[j] = _polar_rule(sol, idx[j], s[j], cfg, n)
    return out


def _polar_rule(sol, idx, s, cfg, n):
    lnfmin, a_lo, a_hi = cfg["lnfmin"], cfg["a_lo"], cfg["a_hi"]
    mu = sol["zeta"][idx]
    cov = sol["Sz"][idx] * (s * s)[:, None, None]
    ru = np.hypot(mu[:, 0], mu[:, 1])
    rv = np.hypot(mu[:, 2], mu[:, 3])
    swap = (rv / np.sqrt(_sym_eig2(cov[:, 2:, 2:])[0])
            < ru / np.sqrt(_sym_eig2(cov[:, :2, :2])[0]))
    perm = np.where(swap[:, None], np.array([2, 3, 0, 1]), np.arange(4))
    mup = np.take_along_axis(mu, perm, 1)
    covp = np.take_along_axis(np.take_along_axis(cov, perm[:, :, None], 1),
                              perm[:, None, :], 2)
    Coo, Cio = covp[:, :2, :2], covp[:, 2:, :2]
    reg = Cio @ np.linalg.inv(Coo)
    Sc = covp[:, 2:, 2:] - reg @ np.swapaxes(Cio, 1, 2)
    Sc = 0.5 * (Sc + np.swapaxes(Sc, 1, 2))
    gain, sl, lhat = sol["gain"][idx], s * sol["sl"][idx], sol["lhat"][idx]
    beta = sol["beta"][idx]
    flat = np.max(np.abs(gain), initial=0.0) < 1e-12
    out = np.empty(len(idx))
    for i0 in range(0, len(idx), 4):
        j = slice(i0, i0 + 4)
        p = len(out[j])
        r1, x1, x2, W1 = _polar_nodes(mup[j, :2], Coo[j], 0.0, 2 * a_hi, n, 2 * n,
                                      split=2 * a_lo)
        x = np.stack([x1, x2], -1).reshape(p, -1, 2)          # (p, M, 2)
        r1f = np.broadcast_to(r1[..., None], x1.shape).reshape(p, -1)
        W1f = W1.reshape(p, -1)
        cm = mup[j, 2:][:, None, :] + (x - mup[j, :2][:, None, :]) @ np.swapaxes(reg[j], 1, 2)
        S_ = Sc[j][:, None, :, :]
        m2 = np.hypot(cm[..., 0], cm[..., 1])
        lmax = _sym_eig2(Sc[j])[0][:, None]
        nt = n if np.all(m2 > 1.3 * 6.0 * np.sqrt(lmax)) else 2 * n
        r2, y1, y2, W2 = _polar_nodes(cm, S_, np.maximum(2 * a_lo - r1f, 0.0),
                                      np.maximum(2 * a_hi - r1f, 0.0), n, nt)
        tot = r1f[..., None] + r2                              # (p, M, n)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(tot > 0, 1.0 / (tot * tot), 0.0)
        if flat:
            val = np.sum(W1f * np.sum(np.sum(W2, -1) * inv, -1), -1)
        else:
            o1 = np.broadcast_to(x[:, :, None, None, 0], y1.shape)
            o2 = np.broadcast_to(x[:, :, None, None, 1], y1.shape)
            sw = swap[j][:, None, None, None]
            z0 = np.where(sw, y1, o1)
            z1 = np.where(sw, y2, o2)
            z2 = np.where(sw, o1, y1)
            z3 = np.where(sw, o2, y2)
            # beta = T' zeta / 2
            gz = gain[j] @ _T.T / 2
            g0, g1, g2, g3 = (gz[:, k][:, None, None, None] for k in range(4))
            base = lhat[j] - np.sum(gain[j] * beta[j], 1)
            mu_l = base[:, None, None, None] + g0 * z0 + g1 * z1 + g2 * z2 + g3 * z3
            sg = sl[j][:, None, None, None]
            T = _phi_diff((lnfmin - mu_l) / sg, -mu_l / sg)
            val = np.sum(W1f * np.sum(np.sum(W2 * T, -1) * inv, -1), -1)
        with np.errstate(divide="ignore"):
            out[j] = np.log(val)
    if flat:
        out += _ln_phi_diff((lnfmin - lhat) / sl, -lhat / sl)
    return out - np.log(np.pi ** 2 * cfg["La"])


def _full(st, sol, idx, rule):
    """ln F at the grid points idx of sol."""
    cfg = st.cfg
    const = 2.5 * np.log(_TWOPI) - 0.5 * sol["logdet"][idx] - np.log(-cfg["lnfmin"])
    if cfg["lnS"] == 0:
        return st.sumL - 0.5 * sol["Q"][idx] + const + rule(sol, idx, np.ones(len(idx)), cfg)
    ln_int, v, p = _s_rule(st.C + sol["Q"][idx], st.N - 5, st.C, cfg["lnS"], cfg["n_s"])
    v, p = _compress(v, p, cfg["n_sE"])
    terms = np.stack([rule(sol, idx, np.sqrt(v[:, k]), cfg) for k in range(cfg["n_sE"])], 1)
    with np.errstate(divide="ignore"):
        lnE = special.logsumexp(terms + np.log(p), axis=1)
    return st.sumL + ln_int + const + lnE


class _Grid:
    """Product grid: Gauss-Legendre in ln P and e, periodic in M. Weights are
    normalised by the FULL prior ranges."""

    def __init__(self, sizes, box_P, box_e, full_P, e_max):
        nP, ne, nM = sizes
        self.P, wP = _gl(nP, *box_P)
        self.e, we = _gl(ne, *box_e)
        self.M = np.arange(nM) * _TWOPI / nM
        self.lwP = np.log(wP / (full_P[1] - full_P[0]))
        self.lwe = np.log(we / e_max)
        self.shape = (nP, ne, nM)
        self.size = nP * ne * nM

    def points(self, flat):
        i, j, k = np.unravel_index(flat, self.shape)
        return (self.P[i], self.e[j], self.M[k],
                self.lwP[i] + self.lwe[j] - np.log(self.shape[2]))


def _screen_grid(sets, grid, times, t_ref, data, chunk=30000):
    """Screen all sets on a grid: arrays (nsets, grid.size) float32 of
    ln(weight F_est), ln(weight F_bound), near flag."""
    est = np.empty((len(sets), grid.size), np.float32)
    bnd = np.empty((len(sets), grid.size), np.float32)
    near = np.empty((len(sets), grid.size), bool)
    used = sorted({k for st in sets for k in st.ks})
    for i0 in range(0, grid.size, chunk):
        flat = np.arange(i0, min(i0 + chunk, grid.size))
        lnP, e, M, lw = grid.points(flat)
        nn = _night_normals(lnP, e, M, [times[k] for k in used], t_ref,
                            [data[k] for k in used])
        normals = dict(zip(used, nn))
        for s, st in enumerate(sets):
            a, b, c = _screen(st, _solve_set(st, normals))
            est[s, flat] = a + lw
            bnd[s, flat] = b + lw
            near[s, flat] = c
    return est, bnd, near


def _systematic(ln_p, m):
    """Systematic sample of size m proportional to exp(ln_p): indices, counts."""
    p = np.exp(ln_p - ln_p.max())
    cdf = np.cumsum(p)
    pos = (np.arange(m) + 0.5) / m * cdf[-1]
    return np.unique(np.searchsorted(cdf, pos), return_counts=True)


def _integrate_set(st, grid, est, near, times, t_ref, data, max_gh, max_polar):
    """ln int F over the grid for one set, with diagnostics."""
    cfg = st.cfg
    est = est.astype(float)
    top = est.max()
    sel = np.flatnonzero(est > top - cfg["cut"])
    lse = special.logsumexp(est[sel])
    p = np.exp(est[sel] - lse)
    info = dict(n_selected=len(sel), n_effective=float(1.0 / np.sum(p * p)))
    parts, errs = [], []
    for flag, rule, cap, name in ((False, _E_gauss_hermite, max_gh, "gh"),
                                  (True, _E_polar, max_polar, "polar")):
        ids = sel[near[sel] == flag]
        info["n_" + name] = 0
        if not len(ids):
            continue
        ls = special.logsumexp(est[ids])
        if ls < lse - 16:          # group carries < 1e-7 of the estimate
            parts.append(ls)
            continue
        if len(ids) > cap:
            pick, count = _systematic(est[ids], cap)
        else:
            pick, count = np.arange(len(ids)), None
        use = ids[pick]
        lnF = np.empty(len(use))
        for i0 in range(0, len(use), 4000):
            sub = use[i0:i0 + 4000]
            lnP, e, M, lw = grid.points(sub)
            uk = list(st.ks)
            normals = dict(zip(uk, _night_normals(
                lnP, e, M, [times[k] for k in uk], t_ref, [data[k] for k in uk])))
            sol = _solve_set(st, normals)
            lnF[i0:i0 + len(sub)] = _full(st, sol, np.arange(len(sub)), rule) + lw
        info["n_" + name] = len(use)
        if count is None:
            parts.append(special.logsumexp(lnF))
        else:
            ratio = lnF - est[use]
            mean = special.logsumexp(ratio, b=count / count.sum())
            parts.append(ls + mean)
            # standard error as for independent samples (systematic sampling
            # does at least as well on a smooth ratio)
            var = np.sum(count * (np.exp(ratio - mean) - 1) ** 2) / count.sum()
            errs.append((parts[-1], np.sqrt(var / count.sum())))
    total = special.logsumexp(parts)
    info["sampling_se"] = float(np.sqrt(sum(
        (np.exp(a - total) * b) ** 2 for a, b in errs)))
    return total, info


def _box(est, grid, cut, full_P, e_max):
    """Bounding box in (ln P, e) of the points within cut of the maximum."""
    m = est.reshape(grid.shape)
    on = m > m.max() - cut
    out = []
    for axis, nodes, lo, hi in ((0, grid.P, *full_P), (1, grid.e, 0.0, e_max)):
        other = tuple(a for a in range(3) if a != axis)
        ii = np.flatnonzero(on.any(axis=other))
        i0, i1 = ii[0], ii[-1]
        out.append((lo if i0 <= 1 else nodes[i0 - 2],
                    hi if i1 >= len(nodes) - 2 else nodes[i1 + 2]))
    return out


def log_evidence(nights, *, P_lo, P_hi, a_lo, a_hi, e_max, f_min, S,
                 n_P=96, n_e=32, n_M=128, n_H=5, n_s=24, n_sE=3, n_polar=16,
                 tol_left=1e-3, cut=25.0, kappa=4.0, max_gh=12000,
                 max_polar=1200, zoom=True, screen_sizes=None, minor_fraction=1e-3, verbose=False):
    """R3(iii): ln Z for nights with at most one peak each.

    nights : sequence of Night(t, b, peaks) with len(peaks) 0 or 1;
             peaks[0] = Peak(m=(DRA, Ddec, DRA', Ddec', ln f), cov=5x5, L, n, c).
    Grid sizes: n_P, n_e, n_M (ln P, e, mean anomaly at the mean night time),
    n_H (Gauss-Hermite order per axis of A,B,F,G), n_s (ln s rule; unused when
    S = 1), n_sE (ln s nodes at which the A,B,F,G integral is re-evaluated),
    n_polar (order of the polar rule used near i = 0, pi or a limit on a).
    tol_left: sets left out have a summed upper bound below tol_left * Z.
    cut: grid points more than cut (ln units) below the set's maximum are
    dropped. max_gh, max_polar: sample budgets, shared between sets in
    proportion to their estimated share of Z (at least 600 and 100 each); above
    its budget a set's sum is estimated from a systematic sample proportional to
    the cheap estimate.
    zoom: integrate each kept set on its own ln P, e box.
    screen_sizes: (n_P, n_e, n_M) of the first pass over all sets, which finds
    the boxes and bounds the sets; default (n_P, n_e/2, n_M/2).
    minor_fraction: kept sets whose cheap estimate is below this fraction of Z
    are integrated on the first-pass grid.

    The result does not depend on any anchor time. Both label signs give the
    same integral (pi is even in A,B,F,G), so only + is computed.
    Returns a dict: ln_Z, ln_Z_all_outlier, sets (per-set diagnostics, with
    n_effective = effective number of grid points carrying the set: below about
    50 the grid is too coarse), sampling_se (standard error from max_gh /
    max_polar sampling, 0 if none), n_left_out, left_out_bound
    (upper limit on the increase of ln Z from the sets left out; the bound is
    analytic in A,B,F,G, ln f, ln s and a grid quadrature in ln P, e, M).
    """
    K = len(nights)
    if any(len(nt.peaks) > 1 for nt in nights):
        raise ValueError("one peak per night at most")
    if not (0 < f_min < 1 and S >= 1 and 0 < e_max < 1):
        raise ValueError("need 0 < f_min < 1, S >= 1, 0 < e_max < 1")
    cfg = dict(a_lo=a_lo, a_hi=a_hi, La=np.log(a_hi / a_lo), lnfmin=np.log(f_min),
               lnS=np.log(S), n_s=n_s, n_sE=n_sE, n_polar=n_polar, cut=cut,
               kappa=kappa, gh=_gh_nodes(n_H))
    have = [k for k, nt in enumerate(nights) if nt.peaks]
    times = [nights[k].t for k in have]
    t_ref = float(np.mean(times)) if times else 0.0
    data, peaks = [], []
    for k in have:
        pk = nights[k].peaks[0]
        Pm = np.linalg.inv(np.asarray(pk.cov, float))
        Pm = 0.5 * (Pm + Pm.T)
        m = np.asarray(pk.m, float)
        data.append((Pm, Pm @ m))
        peaks.append(dict(L=pk.L, n=pk.n, c=pk.c, mPm=float(m @ Pm @ m)))
    ln_eps = _ln_eps_weights(K)
    sum_b = sum(nt.b for nt in nights)
    ln_out = ln_eps[0] + sum_b
    sets = [_Set(ks, peaks, cfg) for r in range(1, len(have) + 1)
            for ks in combinations(range(len(have)), r)]
    ln_w = np.array([ln_eps[len(st.ks)] + sum_b - sum(nights[have[k]].b for k in st.ks)
                     for st in sets])
    result = dict(ln_Z_all_outlier=float(ln_out), sets=[], n_left_out=0,
                  left_out_bound=0.0, sampling_se=0.0)
    if not sets:
        result["ln_Z"] = float(ln_out)
        return result
    full_P = (np.log(P_lo), np.log(P_hi))
    sizes = (n_P, n_e, n_M)
    if screen_sizes is None:
        screen_sizes = (n_P, max(n_e // 2, 4), max(n_M // 2, 8))
    grid = _Grid(screen_sizes, full_P, (0.0, e_max), full_P, e_max)
    est, bnd, near = _screen_grid(sets, grid, times, t_ref, data)
    ln_est = ln_w + special.logsumexp(est.astype(float), axis=1)
    ln_bnd = ln_w + special.logsumexp(bnd.astype(float), axis=1)
    del bnd
    ln_total_est = special.logsumexp(np.append(ln_est, ln_out))
    order = np.argsort(ln_bnd)
    cum = np.logaddexp.accumulate(ln_bnd[order])
    n_drop = int(np.sum(cum < np.log(tol_left) + ln_total_est))
    keep = sorted(order[n_drop:])
    contributions = [ln_out]
    # sample budgets are shared between sets in proportion to their estimates
    share = np.exp(ln_est - ln_total_est)
    for s in keep:
        st = sets[s]
        g, e_s, near_s = grid, est[s], near[s]
        # a set whose estimate is below 1e-3 of Z stays on the screening grid
        major = ln_est[s] > ln_total_est + np.log(minor_fraction)
        box_P, box_e = (_box(est[s], grid, cut, full_P, e_max)
                        if zoom and major else (full_P, (0.0, e_max)))
        if major and (screen_sizes != sizes or box_P != full_P
                      or box_e != (0.0, e_max)):
            g = _Grid(sizes, box_P, box_e, full_P, e_max)
            e2, _, n2 = _screen_grid([st], g, times, t_ref, data)
            e_s, near_s = e2[0], n2[0]
        ln_I, info = _integrate_set(st, g, e_s, near_s, times, t_ref, data,
                                    max(int(max_gh * share[s]), min(max_gh, 600)),
                                    max(int(max_polar * share[s]), min(max_polar, 100)))
        info["major"] = bool(major)
        contributions.append(ln_w[s] + ln_I)
        info.update(box_lnP=(float(box_P[0]), float(box_P[1])),
                    box_e=(float(box_e[0]), float(box_e[1])))
        info.update(nights=tuple(have[k] for k in st.ks), ln_Z_set=float(ln_I),
                    ln_contribution=float(ln_w[s] + ln_I))
        result["sets"].append(info)
        if verbose:
            print("   set", info["nights"], "ln_contr %.4f" % info["ln_contribution"],
                  "sel %d neff %.0f gh %d polar %d" % (
                      info["n_selected"], info["n_effective"], info["n_gh"],
                      info["n_polar"]), flush=True)
    ln_Z = special.logsumexp(contributions)
    result["ln_Z"] = float(ln_Z)
    result["sampling_se"] = float(np.sqrt(sum(
        (np.exp(i["ln_contribution"] - ln_Z) * i["sampling_se"]) ** 2
        for i in result["sets"])))
    result["n_left_out"] = n_drop
    if n_drop:
        result["left_out_bound"] = float(np.log1p(np.exp(cum[n_drop - 1] - ln_Z)))
    for info in result["sets"]:
        info["fraction"] = float(np.exp(info["ln_contribution"] - ln_Z))
    return result


# check_r12.py and check_r3.py, named below, are not in this repository (see the module docstring).
if __name__ == "__main__":
    print("Self-checks are in check_r12.py and check_r3.py (run them separately).")
