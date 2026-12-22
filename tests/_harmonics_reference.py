"""Independent reference implementation of SPEC.md (NumPy + SciPy only).

Conventions shared by every function
------------------------------------
* f(theta) = sum_m I_m exp(+i m theta), so I_m = (1/2pi) int f exp(-i m theta).
  Only m >= 0 is stored: an array ``I`` of shape (M+1,), complex, I[m] = I_m,
  with I_{-m} = conj(I_m) implied.  A mean-1 profile has I[0] = 1.
* h(z) = sum_j h_j z**j, array ``h`` of shape (M+1,), ASCENDING powers,
  h[0] = 1.  (numpy.roots wants h[::-1].)
* k: array of shape (M,), k[j-1] = k_j, j = 1..M (order 1 first).
* c, s: real arrays of shape (M,), c[m-1] = c_m, s[m-1] = s_m, m = 1..M.
* Angles are in radians.
"""

import numpy as np
from scipy.linalg import toeplitz
from scipy.special import ive

__all__ = [
    "k_from_w", "w_from_k",
    "h_from_k", "k_from_h", "k_from_h_toeplitz", "reflections_from_autocorrelation",
    "I_from_h",
    "cs_from_I", "I_from_cs",
    "von_mises_I",
    "truncation_degree",
    "h_from_I",
]


# ---------------------------------------------------------------- (1)
def k_from_w(w):
    """(1) k = w tanh|w| / |w|, elementwise; k = 0 at w = 0.

    Parameters: w, complex scalar or array of any shape.
    Returns: complex array of the same shape; arg k = arg w, |k| = tanh|w|.
    Route: direct evaluation.  Full relative precision for tiny |w| (1e-12 and
    below).  For |w| > ~19, tanh|w| rounds to 1 exactly.
    """
    w = np.asarray(w, dtype=complex)
    r = np.abs(w)
    safe = np.where(r == 0, 1.0, r)
    return w * np.where(r == 0, 1.0, np.tanh(safe) / safe)


def w_from_k(k):
    """(1, inverse) w = k artanh|k| / |k|, elementwise; w = 0 at k = 0.

    Parameters: k, complex scalar or array with |k| < 1 (ValueError otherwise).
    Returns: complex array of the same shape.
    Conditioning: d|w|/d|k| = 1/(1-|k|^2), so one rounding error in k becomes
    about 1e-16 * cosh(|w|)^2 in w: ~6e-13 at |w| = 5, ~3e-8 at |w| = 10.
    """
    k = np.asarray(k, dtype=complex)
    r = np.abs(k)
    if np.any(r >= 1):
        raise ValueError("w_from_k needs |k| < 1")
    safe = np.where(r == 0, 0.5, r)
    return k * np.where(r == 0, 1.0, np.arctanh(safe) / safe)


# ---------------------------------------------------------------- (2)
def h_from_k(k):
    """(2) Polynomial from reflection (PARCOR) coefficients.

    Parameters: k, shape (M,), k[j-1] = k_j.
    Returns: h, shape (M+1,), ascending powers, h[0] = 1, h[M] = k_M.
    Update for j = 1..M, i = 0..j (with h^(j-1)_j = 0):
        h^(j)_i = h^(j-1)_i + k_j * conj(h^(j-1)_{j-i}).
    All |k_j| < 1 <=> all roots of h(z) lie outside the unit circle.
    Route: the defining update itself.  Errors are ~1e-16 * max|h| per entry
    (max|h| can reach ~2**M when |k_j| are near 1).
    """
    h = np.ones(1, dtype=complex)
    for kj in np.atleast_1d(np.asarray(k, dtype=complex)):
        prev = np.append(h, 0)
        h = prev + kj * np.conj(prev[::-1])
    return h


def k_from_h(h):
    """(2, inverse) Reflection coefficients of h by undoing the order update.

    Parameters: h, shape (M+1,), ascending powers, h[0] = 1.
    Returns: k, shape (M,), k[j-1] = k_j.
    Route: at each order j = M..1, k_j = h^(j)_j and h^(j-1)_1..j-1 solves the
    real-linear system a_i + k_j conj(a_{j-i}) = h^(j)_i, written as a dense
    real 2(j-1) system (numpy.linalg.solve).  ValueError if some |k_j| = 1.

    Float64 limit (inherent in the map h -> k, not in the route): each order
    magnifies errors by up to (1+|k_j|)/(1-|k_j|) = exp(2|w_j|).  Worst-case
    |dk| over 200 random draws (|w| uniform in [0, wmax], random phase):
        wmax 0.5: 1e-14 at M = 20
        wmax 1  : 8e-14 at M = 10, 3e-10 at M = 20
        wmax 2  : 3e-12 at M = 5,  2e-7 at M = 10, no correct digits at M = 20
        wmax 5  : 7e-13 at M = 2,  1e-3 at M = 5,  no correct digits at M = 10
    """
    a = np.asarray(h, dtype=complex).copy()
    if a.ndim != 1 or abs(a[0] - 1) > 1e-12:
        raise ValueError("h must be 1-D with h[0] = 1")
    M = a.size - 1
    k = np.zeros(M, dtype=complex)
    for j in range(M, 0, -1):
        kj = a[j]
        k[j - 1] = kj
        if j == 1:
            break
        if abs(abs(kj) - 1) < 1e-15:
            raise ValueError(f"|k_{j}| = 1: order reduction is singular")
        n = j - 1
        J = np.eye(n)[::-1]
        A = np.block([[np.eye(n) + kj.real * J, kj.imag * J],
                      [kj.imag * J, np.eye(n) - kj.real * J]])
        rhs = np.concatenate([a[1:j].real, a[1:j].imag])
        x = np.linalg.solve(A, rhs)
        a = np.concatenate([[1], x[:n] + 1j * x[n:]])
    return k


def reflections_from_autocorrelation(r):
    """Reflection coefficients of an autocorrelation by dense Toeplitz solves.

    Parameters: r, shape (M+1,), r[m] = (1/2pi) int F exp(-i m theta) for a
    positive spectrum F (the I_m convention); r[-m] = conj(r[m]) implied.
    Returns: k, shape (M,).
    Route: for each order j, T_{nl} = r_{n-l} (first column r_0..r_j, first row
    conj of it), solve T x = (1, 0, ..., 0) and take k_j = x_j / x_0.
    Sign/conjugation: matches h_from_k, i.e. x / x_0 = h_from_k(k_1..k_j).
    """
    r = np.asarray(r, dtype=complex)
    M = r.size - 1
    k = np.zeros(M, dtype=complex)
    for j in range(1, M + 1):
        T = toeplitz(r[: j + 1], np.conj(r[: j + 1]))
        e = np.zeros(j + 1)
        e[0] = 1
        x = np.linalg.solve(T, e)
        k[j - 1] = x[j] / x[0]
    return k


def _max_reciprocal_root(h):
    """Largest |1/z_j| over the roots z_j of h (h ascending, h[0] = 1); 0 if none.

    < 1 exactly when all roots of h are outside the unit circle.  numpy.roots(h)
    roots the reversed polynomial w^M h(1/w), whose leading coefficient is
    h[0] = 1, so zero or rounding-level top coefficients of h only add roots
    near w = 0.  (numpy.roots(h[::-1]) would divide by h[M] instead and can
    then report roots that are not there.)
    """
    w = np.roots(h)
    return float(np.max(np.abs(w))) if w.size else 0.0


def k_from_h_toeplitz(h):
    """(2, independent route) k from the Toeplitz normal equations.

    Parameters: h, shape (M+1,), ascending powers, h[0] = 1, all roots strictly
    outside the unit circle (ValueError otherwise).
    Returns: k, shape (M,).

    The autocorrelation used is that of the autoregressive spectrum
    F = 1/|h(e^{i theta})|^2, whose order-M prediction polynomial is h.  (The
    autocorrelation of |h|^2 does not give these k: for h = 1 + a z it gives
    k_1 = -a/(1+|a|^2), not a.)

    Route: r_m by the trapezoid rule in theta (point count chosen from the root
    nearest the circle), then reflections_from_autocorrelation.  Error is about
    1e-16 * cond(T), cond(T) <= max F / min F, so it degrades quickly when many
    |k_j| are near 1 (LinAlgError or large errors possible).  ValueError if a
    root is closer than ~1e-5 to the circle (more than 2**22 points needed).
    For degree 20 with random |w| <= wmax this covers: all of 50 draws at
    wmax 0.5 (max error 8e-15); 27 of 50 at wmax 1 (max error 3e-12, the rest
    raise); 1 of 50 at wmax 1.5; none at wmax >= 2.
    """
    h = np.asarray(h, dtype=complex)
    M = h.size - 1
    rmax = _max_reciprocal_root(h)
    if rmax >= 1:
        raise ValueError("h has a root on or inside the unit circle")
    decay = int(np.ceil(45 / -np.log(rmax))) if rmax > 0 else 0
    need = max(4096, 8 * (M + 1), decay)
    if need > 2**22:
        raise ValueError("root too close to the unit circle for the quadrature")
    N = 2 ** int(np.ceil(np.log2(need)))
    values = np.fft.ifft(h, N) * N                  # h(e^{+2 pi i n / N})
    r = np.fft.fft(1 / np.abs(values) ** 2) / N     # mean of F e^{-i m theta}
    r = r[: M + 1]
    r[0] = r[0].real
    return reflections_from_autocorrelation(r)


# ---------------------------------------------------------------- (3)
def I_from_h(h, mmax=None):
    """(3) Fourier coefficients of f = |h(e^{i theta})|^2 / sum_j |h_j|^2.

    Parameters: h, shape (M+1,), ascending powers (any roots; h not all zero).
        mmax: highest m returned, default M.
    Returns: I, shape (mmax+1,), I[m] = I_m; I[0] = 1; I_m = 0 for m > M.
    Route: trapezoid rule on N >= 2*max(M, mmax)+2 equally spaced theta, which
    is exact for a trigonometric polynomial; explicit DFT sum.  Errors ~1e-15.
    """
    h = np.asarray(h, dtype=complex)
    M = h.size - 1
    mmax = M if mmax is None else int(mmax)
    N = max(64, 2 * max(M, mmax) + 2)
    nj = np.outer(np.arange(N), np.arange(M + 1)) % N
    values = np.exp(2j * np.pi * nj / N) @ h
    f = np.abs(values) ** 2 / np.sum(np.abs(h) ** 2)
    nm = np.outer(np.arange(mmax + 1), np.arange(N)) % N
    I = np.exp(-2j * np.pi * nm / N) @ f / N
    I[0] = I[0].real
    return I


# ---------------------------------------------------------------- (4)
def cs_from_I(I):
    """(4) (c_m, s_m), m = 1..M, from I_0..I_M.

    Derivation: f = sum_{m=-M..M} I_m e^{i m th}, I_{-m} = conj(I_m)
        = I_0 + sum_{m>=1} [I_m e^{i m th} + conj(I_m e^{i m th})]
        = I_0 + sum_{m>=1} 2 Re[I_m e^{i m th}]
        = I_0 + sum_{m>=1} [2 Re(I_m) cos m th - 2 Im(I_m) sin m th].
    Matching f = 1 + sum [c_m cos m th + s_m sin m th] gives I_0 = 1,
        c_m = 2 Re I_m,  s_m = -2 Im I_m,  and  I_m = (c_m - i s_m)/2.

    Parameters: I, shape (M+1,), I[0] included (must equal 1).
    Returns: (c, s), two real arrays of shape (M,).
    """
    I = np.asarray(I, dtype=complex)
    if abs(I[0] - 1) > 1e-10:
        raise ValueError("I[0] must be 1 (mean-1 profile)")
    return 2 * I[1:].real, -2 * I[1:].imag


def I_from_cs(c, s):
    """(4, inverse) I_0..I_M from (c_m, s_m): I_0 = 1, I_m = (c_m - i s_m)/2.

    Parameters: c, s: real arrays of shape (M,), index m-1 holds harmonic m.
    Returns: I, complex, shape (M+1,).  Derivation in cs_from_I.
    """
    c = np.asarray(c, dtype=float)
    s = np.asarray(s, dtype=float)
    return np.concatenate([[1.0 + 0j], (c - 1j * s) / 2])


# ---------------------------------------------------------------- (5)
def von_mises_I(kappa, theta0, mmax):
    """(5) I_m of exp[kappa cos(theta - theta0)] divided by its mean.

    I_m = (I_m^Bessel(kappa) / I_0^Bessel(kappa)) * exp(-i m theta0).

    Parameters: kappa >= 0 (scalar); theta0, any real (the float64 value is
    taken as exact and reduced mod 2 pi by sin/cos before multiplying by m);
    mmax >= 0.
    Returns: complex array of shape (mmax+1,), index m.
    Route: scipy.special.ive ratios.  kappa = 0 gives (1, 0, 0, ...).  Values
    below ~1e-300 may underflow to 0.
    """
    if kappa < 0:
        raise ValueError("kappa must be >= 0")
    m = np.arange(int(mmax) + 1)
    phase = np.arctan2(np.sin(theta0), np.cos(theta0))
    return ive(m, kappa) / ive(0, kappa) * np.exp(-1j * m * phase)


# ---------------------------------------------------------------- (6)
def truncation_degree(kappa, tol):
    """(6) Smallest degree M such that |I_m| < tol for every m > M.

    I_m as in (5); |I_m| does not depend on theta0.
    Parameters: kappa >= 0; 0 < tol <= 1.
    Returns: int M >= 0.  |I_M| >= tol (or M = 0) and |I_{M+1}| < tol.
    Route: |I_m| = ive(m, kappa)/ive(0, kappa) is non-increasing in m, so M is
    the last m with the ratio >= tol; evaluated in blocks of m until it drops
    below tol.  Only if a ratio equals tol to ~1e-13 relative can rounding
    move M by one.
    """
    if kappa < 0 or not 0 < tol <= 1:
        raise ValueError("need kappa >= 0 and 0 < tol <= 1")
    size = 64
    while True:
        m = np.arange(size)
        ratio = ive(m, kappa) / ive(0, kappa)
        if ratio[-1] < tol:
            above = np.nonzero(ratio >= tol)[0]
            return int(above[-1]) if above.size else 0
        size *= 2


# ---------------------------------------------------------------- (7)
def _autocorr(a, b):
    """sum_l a[l+m] conj(b[l]) for m = 0..len(a)-1."""
    return np.correlate(a, b, "full")[a.size - 1:]


def h_from_I(I):
    """(7) Spectral factor: h with h_0 = 1, roots outside |z| = 1, |h|^2 ~ f.

    Parameters: I, shape (M+1,), I_0..I_M of a strictly positive profile
    f = sum_{|m|<=M} I_m e^{i m theta} (I_0 real > 0, need not be 1).
    Returns: h, shape (M+1,), ascending powers, h[0] = 1.  Trailing entries are
    0 (to rounding) if the true degree is below M.  Then
    |h(e^{i th})|^2 / sum|h|^2 = f / I_0.

    Route: (a) numpy.roots of z^M sum_{m=-M..M} I_m z^m (leading terms below
    1e-15 I_0 dropped for this step), keep the roots outside the circle, form
    h(z) = prod(1 - z/z_j) from its values at roots of unity; (b) polish with
    Newton steps (dense real solve) on sum_l a_{l+m} conj(a_l) = I_m.  If the
    result fails the tests, (a) is repeated dropping terms below 1e-12, then
    1e-9, as a different seed for (b).
    ValueError if f is not positive on the test grid, or the residual stays
    above 1e-8 I_0, or a root is not outside the circle.

    Float64 limits.  The error grows with how close f comes to 0.  Isolated or
    well separated roots at |z| = 1.01 are accurate.  Clusters of several
    roots at the same point near the circle lose digits: worst |dh| for an
    n-fold root at |z| = 1.01 is 6e-14 (n=1), 9e-10 (n=2), 8e-5 (n=3), and
    n >= 4 raises (the profile minimum is below rounding).  Random k of
    degree 20 and the von Mises limit are in the LIMITS printed by the
    self-check.  A truncated von Mises series is
    not positive when its truncation error exceeds min f ~ exp(-2 kappa)
    (roughly kappa > ln(1/tol)/2), and then raises.
    """
    I = np.asarray(I, dtype=complex)
    M = I.size - 1
    if not (I[0].real > 0 and abs(I[0].imag) <= 1e-12 * I[0].real):
        raise ValueError("I[0] must be real and positive")
    target = I / I[0].real
    target[0] = 1.0
    if M == 0:
        return np.ones(1, dtype=complex)

    Ngrid = 2 ** int(np.ceil(np.log2(max(4096, 16 * (M + 1)))))
    half = np.zeros(Ngrid, dtype=complex)
    half[: M + 1] = target
    f = 2 * (np.fft.ifft(half) * Ngrid).real - 1
    if f.min() <= 0:
        raise ValueError(f"profile is not positive (min f / I_0 = {f.min():.3g})")

    def unpack(x):
        return np.concatenate([x[:1], x[1: M + 1] + 1j * x[M + 1:]])

    def flatten(r):
        return np.concatenate([r.real, r[1:].imag])

    goal = flatten(target)
    basis = [unpack(e) for e in np.eye(2 * M + 1)]
    tried = set()
    # Rounding-level top I_m make numpy.roots(p) badly scaled and the seed can
    # pick a wrong root, so a failed attempt is repeated dropping more of them.
    # Only the seed changes: Newton and the tests always use every I_m.
    for drop in (1e-15, 1e-12, 1e-9):
        deg = int(np.nonzero(np.abs(target) > drop)[0][-1])
        if deg in tried:
            continue
        tried.add(deg)
        h = np.zeros(M + 1, dtype=complex)
        h[0] = 1
        if deg:
            p = np.concatenate([target[deg:0:-1], [1.0], np.conj(target[1: deg + 1])])
            z = np.roots(p)
            z = z[np.argsort(-np.abs(z))][:deg]
            N = 2 ** int(np.ceil(np.log2(2 * (deg + 1))))
            unit = np.exp(2j * np.pi * np.arange(N) / N)
            values = np.prod(1 - unit[:, None] / z[None, :], axis=1)
            h[: deg + 1] = (np.fft.fft(values) / N)[: deg + 1]
            h[0] = 1

        a = h * np.sqrt(1 / np.sum(np.abs(h) ** 2))
        x = np.concatenate([a.real, a[1:].imag])
        res = flatten(_autocorr(a, a)) - goal
        for _ in range(30):
            a = unpack(x)
            jac = np.array([flatten(_autocorr(e, a) + _autocorr(a, e))
                            for e in basis]).T
            try:
                trial = x - np.linalg.solve(jac, res)
            except np.linalg.LinAlgError:
                break
            b = unpack(trial)
            new = flatten(_autocorr(b, b)) - goal
            if not np.max(np.abs(new)) < np.max(np.abs(res)):
                break
            x, res = trial, new
        a = unpack(x)
        h = a / a[0]
        if np.max(np.abs(res)) <= 1e-8 and _max_reciprocal_root(h) < 1:
            return h
    raise ValueError("spectral factorisation failed (profile too close to 0)")


# ================================================================ self-checks
def _check(name, err, bound):
    print(f"  {name:<62s} err = {err:9.2e}  (bound {bound:.0e})")
    assert np.isfinite(err) and err <= bound, f"FAILED: {name}: {err} > {bound}"


def _max(x):
    x = np.abs(np.asarray(x))
    return float(x.max()) if x.size else 0.0


def _random_w(rng, M, wmax):
    return rng.uniform(0, wmax, M) * np.exp(2j * np.pi * rng.uniform(size=M))


def _poly_from_roots(z):
    """prod(1 - x/z_j), ascending powers (test helper)."""
    h = np.ones(1, dtype=complex)
    for zj in z:
        h = np.convolve(h, [1, -1 / zj])
    return h


def _quad_I(profile, mmax, N=8192):
    theta = 2 * np.pi * np.arange(N) / N
    f = profile(theta)
    return (np.fft.fft(f) / N)[: mmax + 1] / f.mean()


def _self_check():
    rng = np.random.default_rng(12345)
    e = np.exp

    print("(1) k <-> w")
    k_true = 0.5 * e(0.7j)
    w = np.arctanh(0.5) * e(0.7j)
    _check("closed form |k| = 1/2", abs(k_from_w(w) - k_true), 1e-15)
    _check("closed form inverse", abs(w_from_k(k_true) - w), 1e-15)
    _check("w = 0", abs(k_from_w(0)) + abs(w_from_k(0)), 0)
    tiny = 1e-12 * e(2.1j)
    _check("tiny |w| = 1e-12, relative", abs(k_from_w(tiny) - tiny) / 1e-12, 1e-15)
    _check("tiny inverse, relative", abs(w_from_k(tiny) - tiny) / 1e-12, 1e-15)
    ws = np.linspace(0, 5, 501) * e(1j * np.linspace(0, 40, 501))
    _check("round trip |w| <= 5", _max(w_from_k(k_from_w(ws)) - ws), 3e-12)

    print("(2) h <-> k")
    k1, k2 = 0.6 * e(0.4j), 0.8 * e(-2.0j)
    h2 = np.array([1, k1 + k2 * np.conj(k1), k2])
    _check("M=2 closed form h", _max(h_from_k([k1, k2]) - h2), 1e-15)
    _check("M=2 closed form k (step-down)", _max(k_from_h(h2) - [k1, k2]), 1e-14)
    _check("M=2 closed form k (Toeplitz)", _max(k_from_h_toeplitz(h2) - [k1, k2]), 1e-12)
    a = 1 / 1.01
    _check("root at |z|=1.01, step-down", _max(k_from_h([1, a]) - a), 1e-15)
    _check("root at |z|=1.01, Toeplitz", _max(k_from_h_toeplitz([1, a]) - a), 1e-12)
    lit = reflections_from_autocorrelation(I_from_h([1, k1]))
    _check("|h|^2 autocorrelation gives -k/(1+|k|^2), not k",
           _max(lit - (-k1 / (1 + abs(k1) ** 2))), 1e-14)
    # complex k, degrees 1, 2, 5, 20: Toeplitz route against step-down route
    for M, wmax, bound in [(1, 2.0, 1e-12), (2, 2.0, 1e-11), (5, 1.0, 1e-11),
                           (20, 0.5, 1e-11), (40, 0.2, 1e-11), (20, 1e-12, 1e-15)]:
        k = k_from_w(_random_w(rng, M, wmax))
        h = h_from_k(k)
        down, toep = k_from_h(h), k_from_h_toeplitz(h)
        _check(f"complex k, M={M} |w|<={wmax:g}: Toeplitz vs step-down",
               _max(toep - down), bound)
        _check(f"complex k, M={M} |w|<={wmax:g}: step-down vs true k",
               _max(down - k), bound)
        assert np.min(np.abs(np.roots(h[::-1]))) > 1

    print("(3) I_m from h")
    b = 0.7 * e(1.3j)
    _check("h = 1 + b z: I_1 = b/(1+|b|^2), I_2 = 0",
           _max(I_from_h([1, b], mmax=3) - [1, b / (1 + abs(b) ** 2), 0, 0]), 1e-15)
    h = h_from_k(k_from_w(_random_w(rng, 40, 5)))
    exact = _autocorr(h, h) / np.sum(np.abs(h) ** 2)
    _check("M=40 |w|<=5: quadrature vs coefficient autocorrelation",
           _max(I_from_h(h) - exact), 1e-13)

    print("(4) I <-> (c, s)")
    c, s = np.array([0.3, -0.2, 0.05]), np.array([-0.1, 0.25, 0.02])
    f = lambda t: 1 + sum(c[m] * np.cos((m + 1) * t) + s[m] * np.sin((m + 1) * t)
                          for m in range(3))
    _check("I from (c,s) vs quadrature of f", _max(I_from_cs(c, s) - _quad_I(f, 3)), 1e-15)
    cc, ss = cs_from_I(_quad_I(f, 3))
    _check("(c,s) from I", _max(np.concatenate([cc - c, ss - s])), 1e-15)

    print("(5) von Mises I_m")
    _check("kappa = 0", _max(von_mises_I(0, 1.0, 5) - np.eye(6)[0]), 0)
    _check("kappa = 1e-12: I_1 = kappa/2 e^{-i th0}, relative",
           abs(von_mises_I(1e-12, 0.9, 1)[1] / (5e-13 * e(-0.9j)) - 1), 1e-14)
    for kappa in [1e-3, 1.0, 5.0, 30.0, 200.0]:
        for th0 in [0.0, -2.5, 1234.5678]:
            prof = lambda t: np.exp(kappa * (np.cos(t - th0) - 1))
            _check(f"kappa={kappa:g} th0={th0:g} vs quadrature",
                   _max(von_mises_I(kappa, th0, 100) - _quad_I(prof, 100)), 3e-13)

    print("(6) truncation degree (error = mismatch in degree)")
    for kappa, tol, want in [(0, 1e-10, 0), (1e-12, 1e-10, 0), (1e-3, 1e-4, 1),
                             (1e-3, 1e-10, 2)]:
        _check(f"small-kappa series: kappa={kappa:g} tol={tol:g}",
               abs(truncation_degree(kappa, tol) - want), 0)
    for kappa in [0.5, 5, 50, 200]:
        q = np.abs(_quad_I(lambda t: np.exp(kappa * (np.cos(t) - 1)), 300))
        for tol in [1e-4, 1e-7, 1e-10]:
            brute = int(np.nonzero(q >= tol)[0][-1])
            got = truncation_degree(kappa, tol)
            _check(f"kappa={kappa:g} tol={tol:g}: M={got} vs quadrature",
                   abs(got - brute), 0)

    print("(7) spectral factor")
    r, phi = 0.9, 2.2
    mag = (1 - np.sqrt(1 - r * r)) / r
    I = I_from_cs([r * np.cos(phi)], [r * np.sin(phi)])
    _check("f = 1 + r cos(th - phi)", _max(h_from_I(I) - [1, mag * e(-1j * phi)]), 1e-14)
    _check("root at |z| = 1.01 (M=1)",
           _max(h_from_I([1, a / (1 + a * a)]) - [1, a]), 1e-12)
    _check("uniform profile, M=5", _max(h_from_I(np.eye(6)[0]) - np.eye(6)[0]), 0)
    for kappa, th0, M in [(1e-12, 0.3, 20), (0.5, -1.0, 20), (3.0, 2.0, 30),
                          (5.0, 0.4, 40)]:
        j = np.arange(M + 1)
        fact = np.cumprod(np.concatenate([[1.0], j[1:]]))
        exact = (kappa / 2 * e(-1j * th0)) ** j / fact   # exp((kappa/2) e^{-i th0} z)
        got = h_from_I(von_mises_I(kappa, th0, M))
        _check(f"von Mises kappa={kappa:g} M={M}: h_j = (k e^-ith0/2)^j/j!",
               _max(got - exact), 1e-10)
    h = h_from_k(k_from_w(_random_w(rng, 20, 0.5)))
    _check("M=20 |w|<=0.5 round trip", _max(h_from_I(I_from_h(h)) - h), 1e-11)
    padded = np.concatenate([h, np.zeros(5)])
    _check("same, padded with 5 zero degrees",
           _max(h_from_I(I_from_h(padded)) - padded), 1e-11)
    z = np.concatenate([[1.01 * e(0.5j)],
                        rng.uniform(1.3, 2.0, 19)
                        * e(1j * (0.5 + 2 * np.pi * np.arange(1, 20) / 20))])
    h = _poly_from_roots(z)
    _check("M=20, one root at |z|=1.01, others spread (relative)",
           _max(h_from_I(I_from_h(h)) - h) / _max(h), 1e-10)
    z = 1.01 * e(2j * np.pi * np.arange(20) / 20)
    h = _poly_from_roots(z)
    _check("M=20, all 20 roots on |z|=1.01, equally spaced",
           _max(h_from_I(I_from_h(h)) - h), 1e-10)
    try:
        h_from_I(von_mises_I(50, 0, truncation_degree(50, 1e-4)))
    except ValueError as err:
        print(f"  truncated kappa=50 series correctly rejected: {err}")
    else:
        raise AssertionError("non-positive profile was accepted")

    print("(7)/(2) lower true degree than M: zero or rounding-level top entries")
    k = [0.09716706954714013 - 0.05678548328585965j,
         -0.3480015043988099 + 0.2851967329879123j,
         -0.05812037813118326 - 0.4803048747493961j,
         -0.08512234647055832 + 0.21769604669352266j,
         -0.12859492401932165 + 0.13930490622386277j]
    h = np.convolve(h_from_k(k[:-1]), [1, -e(-1.9j) / 1.01])
    I = np.append(I_from_h(h), [0, 0, 0])
    _check("reported case: 3 zero degrees", _max(h_from_I(I) - np.append(h, [0, 0, 0])),
           1e-12)
    pads = np.random.default_rng(1)
    for tail, bound in [(0, 1e-10), (1e-300, 1e-10), (1e-100, 1e-10), (1e-34, 1e-10),
                        (1e-18, 1e-10), (2e-15, 1e-9), (1e-14, 1e-8)]:
        worst = 0.0
        for draw in range(100):
            n = int(pads.integers(1, 16))
            h = h_from_k(k_from_w(_random_w(pads, n, 0.5)))
            if draw % 2:                       # add a root at |z| = 1.01
                h = np.convolve(h, [1, -e(2j * np.pi * pads.uniform()) / 1.01])
            pad = int(pads.integers(1, 12))
            top = tail * (pads.normal(size=pad) + 1j * pads.normal(size=pad))
            got = h_from_I(np.append(I_from_h(h), top))     # must not raise
            worst = max(worst, _max(got - np.append(h, np.zeros(pad))))
        _check(f"h_from_I, 100 padded draws, top I_m ~ {tail:g}", worst, bound)
    for tail in [0, 1e-34]:
        worst = 0.0
        for draw in range(100):
            n = int(pads.integers(1, 16))
            k = k_from_w(_random_w(pads, n, 0.5))
            pad = int(pads.integers(1, 8))
            want = np.append(k, tail * np.ones(pad))
            worst = max(worst, _max(k_from_h_toeplitz(h_from_k(want)) - want))
        _check(f"k_from_h_toeplitz, 100 padded draws, top k = {tail:g}", worst, 1e-9)
    # ill-conditioned draws (min f down to ~1e-12) with noisy top I_m: one of
    # these (draw 83) has a positive profile whose first seed picks a wrong root
    hard = np.random.default_rng(3)
    worst = 0.0
    for draw in range(84):
        n = int(hard.integers(1, 26))
        h = h_from_k(k_from_w(_random_w(hard, n, [0.3, 0.5, 1.0][draw % 3])))
        for _ in range(draw % 3):
            h = np.convolve(h, [1, -e(2j * np.pi * hard.uniform()) / 1.01])
        I = I_from_h(h)
        try:
            h_from_I(I)
        except ValueError:
            continue
        pad = int(hard.integers(1, 20))
        tail = [0, 1e-34, 9e-16, 1.1e-15, 3e-15, 1e-14, 1e-13][draw % 7]
        I = np.append(I, tail * (hard.normal(size=pad) + 1j * hard.normal(size=pad)))
        got = h_from_I(I)                                   # must not raise
        a = got * np.sqrt(1 / np.sum(np.abs(got) ** 2))
        worst = max(worst, _max(_autocorr(a, a) - I))
        assert _max_reciprocal_root(got) < 1
    _check("ill-conditioned padded draws: autocorrelation residual", worst, 1e-9)
    bad = [("dips below zero", [1, 0.6]),
           ("touches zero", [1, 0.5]),
           ("dips below zero, degree 2", [1, 0.2j, 0.45])]
    for name, I in bad:
        for top in [np.zeros(4), np.full(4, 1e-34)]:
            try:
                h_from_I(np.append(I, top))
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted non-positive profile: {name}")
    print("  padded non-positive profiles still rejected")

    print("LIMITS (measured, not asserted)")
    print("  k_from_h(h_from_k(k)) worst |dk| over 200 draws:")
    lim = np.random.default_rng(7)
    for wmax in [0.5, 1, 2, 5]:
        row = []
        for M in [2, 5, 10, 20]:
            worst = 0.0
            for _ in range(200):
                k = k_from_w(_random_w(lim, M, wmax))
                try:
                    worst = max(worst, _max(k_from_h(h_from_k(k)) - k))
                except (ValueError, np.linalg.LinAlgError):
                    worst = np.inf
            row.append(f"M={M}: {worst:8.1e}")
        print(f"    wmax={wmax:<4g} " + "  ".join(row))
    print("  h_from_I, n-fold root at |z|=1.01, worst |dh| over 8 angles:")
    for n in [1, 2, 3, 4, 5, 6]:
        worst, failed = 0.0, 0
        for ang in np.linspace(0, 6, 8):
            h = _poly_from_roots([1.01 * e(1j * ang)] * n)
            try:
                worst = max(worst, _max(h_from_I(I_from_h(h)) - h))
            except ValueError:
                failed += 1
        print(f"    n={n}: {worst:8.1e}" + (f"   ({failed}/8 raised)" if failed else ""))
    print("  degree 20, random |w| <= wmax, worst max|d| over 50 draws:")
    for wmax in [0.5, 1, 1.5, 2, 3, 5]:
        out = []
        for name in ["Toeplitz k", "h_from_I h (relative)"]:
            lim = np.random.default_rng(11)
            worst, failed = 0.0, 0
            for _ in range(50):
                k = k_from_w(_random_w(lim, 20, wmax))
                h = h_from_k(k)
                try:
                    if name == "Toeplitz k":
                        d = _max(k_from_h_toeplitz(h) - k)
                    else:
                        d = _max(h_from_I(I_from_h(h)) - h) / _max(h)
                    worst = max(worst, d)
                except (ValueError, np.linalg.LinAlgError):
                    failed += 1
            out.append(f"{name}: {worst:8.1e} ({failed}/50 raised)")
        print(f"    wmax={wmax:<4g} " + "   ".join(out))
    print("  h_from_I on von Mises truncated at |I_m| < 1e-17, max|dh| vs closed form:")
    for kappa in [5, 8, 10, 12, 15, 20]:
        M = truncation_degree(kappa, 1e-17)
        j = np.arange(M + 1)
        exact = (kappa / 2) ** j / np.cumprod(np.concatenate([[1.0], j[1:]]))
        try:
            d = _max(h_from_I(von_mises_I(kappa, 0, M)) - exact)
            print(f"    kappa={kappa:<3g} M={M:<3d} {d:8.1e}  (max|h| {_max(exact):.1e})")
        except ValueError as err:
            print(f"    kappa={kappa:<3g} M={M:<3d} raised: {err}")
    print("ALL ASSERTED CHECKS PASSED")


if __name__ == "__main__":
    _self_check()
