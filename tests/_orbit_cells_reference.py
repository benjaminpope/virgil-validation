"""Independent reference implementations of the four items in SPEC.md.

Written from SPEC.md alone, using NumPy and ``fractions`` only.

Public functions
----------------
1. ``weighted_quantile(pairs, q)``
2. ``grouped_weights(log_weights, shares)``
3. ``chi2_per_n(residuals, covariances, extra=None, s=0.0, per="component")``
4. ``min_mahalanobis_sq(x, mean, cov, maps)``

Running this file runs the hand-worked self-checks. No random numbers are used.
"""

from fractions import Fraction

import numpy as np


# ---------------------------------------------------------------------------
# (1) Weighted quantile
# ---------------------------------------------------------------------------

def _exact(number):
    """Return ``number`` as a Fraction.

    Fractions, ints and NumPy integers are taken exactly.  A float is read as
    the shortest decimal that round-trips to it (so ``0.1`` means 1/10).
    """
    if isinstance(number, Fraction):
        return number
    if isinstance(number, (int, np.integer)):
        return Fraction(int(number))
    number = float(number)
    if not np.isfinite(number):
        raise ValueError(f"expected a finite number, got {number!r}")
    return Fraction(repr(number))


def weighted_quantile(pairs, q):
    """Smallest value whose cumulative normalized weight is at least ``q``.

    Parameters
    ----------
    pairs : iterable of (value, weight)
        In any order.  Weights are finite and >= 0, with a positive sum; they
        need not be normalized.  Values may be +-inf but not NaN.
    q : float or Fraction
        In [0, 1].

    Returns
    -------
    One of the input values (the original object; no interpolation).

    Conventions (not fixed by the spec)
    -----------------------------------
    * The sums and the comparison ``cumulative >= q`` are exact rational
      arithmetic, with floats read as their shortest round-trip decimal (see
      ``_exact``).  So a hand-worked tie such as weights (0.1, 0.2, 0.7),
      q = 0.3 counts as reached at the second value.  A floating-point cumsum
      can land one item away from this, only when a cumulative weight equals
      ``q`` to rounding error.
    * Equal values may be listed separately; the result is the same.
    * Zero-weight items are kept in the list.  This matters only at q = 0,
      where the answer is the smallest listed value whatever its weight.

    Raises
    ------
    ValueError
        Empty list, negative or non-finite weight, zero total weight, NaN
        value, or ``q`` outside [0, 1].
    """
    pairs = list(pairs)
    if not pairs:
        raise ValueError("empty list")
    q_exact = _exact(q)
    if not 0 <= q_exact <= 1:
        raise ValueError("q must lie in [0, 1]")
    items = []
    for value, weight in pairs:
        if value != value:
            raise ValueError("NaN value")
        w = _exact(weight)
        if w < 0:
            raise ValueError("negative weight")
        items.append((value, w))
    total = sum((w for _, w in items), Fraction(0))
    if total == 0:
        raise ValueError("total weight is zero")
    target = q_exact * total
    cumulative = Fraction(0)
    for value, w in sorted(items, key=lambda item: item[0]):
        cumulative += w
        if cumulative >= target:
            return value
    raise AssertionError("unreachable: the full cumulative weight is >= q")


# ---------------------------------------------------------------------------
# (2) Grouped weights
# ---------------------------------------------------------------------------

def grouped_weights(log_weights, shares):
    """Normalized item weights with group ``i`` carrying ``p_i / sum(p)``.

    Parameters
    ----------
    log_weights : sequence of array-like
        One entry per group: that group's log weights (natural log), each
        group known only up to an additive constant of its own.  Groups may
        have different sizes, including zero.
    shares : sequence of float
        ``p_i``, one per group, finite and >= 0; need not sum to 1.

    Returns
    -------
    list of ndarray
        Same order and shapes as ``log_weights``.  All entries together sum to
        1.  Dropped groups are all zeros (not removed, so indices still line
        up).

    A group is dropped if ``p_i == 0`` or it has no finite log weight.
    ``sum(p)`` runs over the kept groups only, so a dropped group's share is
    redistributed in proportion to the others.

    Conventions (not fixed by the spec)
    -----------------------------------
    Inside a kept group, every non-finite entry (-inf, NaN and also +inf) gets
    weight zero.

    Raises
    ------
    ValueError
        Length mismatch, a negative or non-finite share, or no group left.
    """
    groups = [np.asarray(g, dtype=float) for g in log_weights]
    p = np.asarray(shares, dtype=float)
    if p.ndim != 1 or len(p) != len(groups):
        raise ValueError("need exactly one share per group")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("shares must be finite and non-negative")
    finite = [np.isfinite(g) for g in groups]
    kept = [i for i in range(len(groups)) if p[i] > 0 and finite[i].any()]
    if not kept:
        raise ValueError("every group is dropped")
    scale = max(p[i] for i in kept)  # guards sum(p) against overflow
    total = sum(p[i] / scale for i in kept)
    out = [np.zeros(g.shape) for g in groups]
    for i in kept:
        values = groups[i][finite[i]]
        w = np.exp(values - values.max())
        out[i][finite[i]] = (p[i] / scale / total) * (w / w.sum())
    return out


# ---------------------------------------------------------------------------
# (3) chi^2 / N
# ---------------------------------------------------------------------------

def _check_covariance(c, n, name):
    """Require a finite, symmetric, positive-definite ``n`` x ``n`` matrix."""
    if c.shape != (n, n):
        raise ValueError(f"{name} must have shape {(n, n)}, got {c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError(f"{name} is not finite")
    diag = np.sqrt(np.abs(np.diag(c)))
    if np.any(np.abs(c - c.T) > 1e-10 * np.outer(diag, diag)):
        raise ValueError(f"{name} is not symmetric")
    try:
        np.linalg.cholesky(c)
    except np.linalg.LinAlgError as err:
        raise ValueError(f"{name} is not positive definite") from err


def chi2_per_n(residuals, covariances, extra=None, s=0.0, per="component"):
    """``sum_k r_k^T M_k^-1 r_k / N`` for M_k = C_k and C_k + s^2 D_k.

    Parameters
    ----------
    residuals : sequence of array-like
        ``r_k``, each of length 2 or 4 (lengths may differ between k).
    covariances : sequence of array-like
        ``C_k``, symmetric positive definite, matching ``r_k``.
    extra : sequence of array-like, optional
        ``D_k``, same shape as ``C_k``.  Each D_k need not be positive
        definite, but ``C_k + s^2 D_k`` must be symmetric positive definite.
    s : float
        Scalar, shared by all k; only ``s**2`` enters.
    per : {"component", "vector"}
        The spec does not define N.  Default ``"component"``: N is the total
        number of scalar residuals, ``sum_k len(r_k)``.  ``"vector"``: N is
        the number of residual vectors.  No fitted parameters are subtracted.

    Returns
    -------
    float
        If ``extra`` is None: chi^2/N with C_k.
    (float, float)
        Otherwise: (chi^2/N with C_k, chi^2/N with C_k + s^2 D_k).

    Each term is a dense ``numpy.linalg.solve``; no log-determinant term.

    Raises
    ------
    ValueError
        Empty input, length or shape mismatch, dimension other than 2 or 4,
        non-finite input, or a matrix that is not symmetric positive definite.
    """
    residuals = [np.asarray(r, dtype=float) for r in residuals]
    covariances = [np.asarray(c, dtype=float) for c in covariances]
    if not residuals or len(residuals) != len(covariances):
        raise ValueError("need matching, non-empty residuals and covariances")
    if extra is not None:
        extra = [np.asarray(d, dtype=float) for d in extra]
        if len(extra) != len(residuals):
            raise ValueError("need one D_k per residual")
        if not np.isfinite(s):
            raise ValueError("s must be finite")
    if per not in ("component", "vector"):
        raise ValueError("per must be 'component' or 'vector'")

    plain = inflated = 0.0
    count = 0
    for k, (r, c) in enumerate(zip(residuals, covariances)):
        if r.ndim != 1 or r.size not in (2, 4) or not np.all(np.isfinite(r)):
            raise ValueError(f"r[{k}] must be a finite vector of length 2 or 4")
        _check_covariance(c, r.size, f"C[{k}]")
        plain += r @ np.linalg.solve(c, r)
        if extra is not None:
            if extra[k].shape != c.shape:
                raise ValueError(f"D[{k}] has the wrong shape")
            m = c + float(s) ** 2 * extra[k]
            _check_covariance(m, r.size, f"C[{k}] + s^2 D[{k}]")
            inflated += r @ np.linalg.solve(m, r)
        count += r.size if per == "component" else 1
    if extra is None:
        return float(plain / count)
    return float(plain / count), float(inflated / count)


# ---------------------------------------------------------------------------
# (4) Mahalanobis distance minimized over linear maps
# ---------------------------------------------------------------------------

def min_mahalanobis_sq(x, mean, cov, maps):
    """``min_A (A x - mean)^T cov^-1 (A x - mean)`` over the listed maps.

    Parameters
    ----------
    x : array-like, shape (n,)
        The vector.  The maps act on it, not on ``mean`` or ``cov``.
    mean : array-like, shape (m,)
    cov : array-like, shape (m, m)
        Symmetric positive definite.
    maps : sequence of array-like, each shape (m, n)
        Candidate linear maps.  The identity is *not* added; include it if
        wanted.

    Returns
    -------
    (distance_sq, index)
        The squared distance (no square root) and the position in ``maps`` of
        the minimizing map; ties go to the lowest index.

    Raises
    ------
    ValueError
        No maps, shape mismatch, non-finite input, or ``cov`` not symmetric
        positive definite.
    """
    x = np.asarray(x, dtype=float)
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    maps = [np.asarray(a, dtype=float) for a in maps]
    if x.ndim != 1 or mean.ndim != 1:
        raise ValueError("x and mean must be vectors")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(mean))):
        raise ValueError("x and mean must be finite")
    _check_covariance(cov, mean.size, "cov")
    if not maps:
        raise ValueError("empty list of maps")
    distances = []
    for i, a in enumerate(maps):
        if a.shape != (mean.size, x.size) or not np.all(np.isfinite(a)):
            raise ValueError(f"maps[{i}] must be finite, shape {(mean.size, x.size)}")
        d = a @ x - mean
        distances.append(float(d @ np.linalg.solve(cov, d)))
    index = int(np.argmin(distances))
    return distances[index], index


# ---------------------------------------------------------------------------
# Self-checks against hand-worked cases
# ---------------------------------------------------------------------------

_COUNT = {"passed": 0, "failed": 0}


def _check(name, ok):
    _COUNT["passed" if ok else "failed"] += 1
    print(("PASS " if ok else "FAIL ") + name)


def _close(got, want):
    want = np.asarray(want, dtype=float)
    got = np.asarray(got, dtype=float)
    return got.shape == want.shape and np.allclose(got, want, rtol=1e-12, atol=1e-12)


def _raises(func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except ValueError:
        return True
    return False


def check_quantile():
    # sorted: 1 (weight 1), 2 (weight 2), 3 (weight 1) -> cdf 1/4, 3/4, 1
    pairs = [(3.0, 1.0), (1.0, 1.0), (2.0, 2.0)]
    for q, want in [(0.0, 1), (0.25, 1), (0.26, 2), (0.5, 2), (0.75, 2),
                    (0.76, 3), (1.0, 3)]:
        _check(f"quantile q={q} -> {want}", weighted_quantile(pairs, q) == want)
    # cdf 1/10, 3/10, 1: an exact tie at q = 0.3 is reached at value 2
    tie = [(1, 0.1), (2, 0.2), (3, 0.7)]
    _check("quantile decimal tie q=0.3", weighted_quantile(tie, 0.3) == 2)
    ten = [(i, 1.0) for i in range(1, 11)]
    _check("quantile ten equal weights q=0.1", weighted_quantile(ten, 0.1) == 1)
    _check("quantile Fraction q=1/3",
           weighted_quantile([(1, 1), (2, 1), (3, 1)], Fraction(1, 3)) == 1)
    # repeated value 5: weights 1 + 2 = 3 of 4
    rep = [(5, 1), (7, 1), (5, 2)]
    _check("quantile repeated values", weighted_quantile(rep, 0.75) == 5)
    zero = [(0, 0), (1, 1), (2, 1), (9, 0)]
    _check("quantile zero weight q=0", weighted_quantile(zero, 0) == 0)
    _check("quantile zero weight q=0.1", weighted_quantile(zero, 0.1) == 1)
    _check("quantile zero weight q=1", weighted_quantile(zero, 1) == 2)
    _check("quantile errors",
           _raises(weighted_quantile, [], 0.5)
           and _raises(weighted_quantile, [(1, 0)], 0.5)
           and _raises(weighted_quantile, [(1, -1), (2, 2)], 0.5)
           and _raises(weighted_quantile, [(1, 1)], 1.5)
           and _raises(weighted_quantile, [(float("nan"), 1)], 0.5))


def check_groups():
    ln3 = np.log(3.0)
    logs = [
        [1000.0, 1000.0 + ln3],     # relative 1 : 3, share 1
        [-5000.0, -5000.0, -np.inf],  # relative 1 : 1 : 0, share 3
        [0.0, 2.0],                 # share 0: dropped
        [-np.inf, np.nan],          # nothing finite: dropped
        [],                         # empty: dropped
    ]
    got = grouped_weights(logs, [1.0, 3.0, 0.0, 5.0, 2.0])
    # kept shares 1 and 3 -> 1/4 and 3/4
    want = [[1 / 16, 3 / 16], [3 / 8, 3 / 8, 0], [0, 0], [0, 0], []]
    for i, (g, w) in enumerate(zip(got, want)):
        _check(f"grouped weights, group {i}", _close(g, w))
    _check("grouped weights sum to 1", _close(sum(g.sum() for g in got), 1.0))
    shifted = grouped_weights([[0.0, ln3], [7.0, 7.0]], [2.0, 6.0])
    _check("grouped weights: offsets and share scale do not matter",
           _close(shifted[0], want[0]) and _close(shifted[1], [3 / 8, 3 / 8]))
    _check("grouped weights errors",
           _raises(grouped_weights, [[0.0]], [0.0])
           and _raises(grouped_weights, [[-np.inf]], [1.0])
           and _raises(grouped_weights, [[0.0]], [-1.0])
           and _raises(grouped_weights, [[0.0]], [1.0, 1.0]))


def check_chi2():
    # r=(1,2), C=[[2,1],[1,2]]: C^-1 = [[2,-1],[-1,2]]/3 -> chi2 = 2
    # r=(3,0), C=diag(9,4) -> chi2 = 1
    r = [[1.0, 2.0], [3.0, 0.0]]
    c = [[[2.0, 1.0], [1.0, 2.0]], np.diag([9.0, 4.0])]
    _check("chi2 2D per component = 3/4", _close(chi2_per_n(r, c), 0.75))
    _check("chi2 2D per vector = 3/2", _close(chi2_per_n(r, c, per="vector"), 1.5))
    # s=2: first M=[[6,1],[1,6]] -> (6-4+24)/35 = 26/35;
    # second D=diag(0,1) -> M=diag(9,8) -> 1
    d = [np.eye(2), np.diag([0.0, 1.0])]
    want = [0.75, float((Fraction(26, 35) + 1) / 4)]
    _check("chi2 2D with s^2 D", _close(chi2_per_n(r, c, d, s=2.0), want))
    _check("chi2 negative s same as positive",
           _close(chi2_per_n(r, c, d, s=-2.0), want))
    _check("chi2 s=0 leaves C", _close(chi2_per_n(r, c, d, s=0.0), [0.75, 0.75]))
    # 4D tridiagonal C, r = C (1,1,1,1) = (3,4,4,3) -> chi2 = sum(r) = 14
    tri = 2 * np.eye(4) + np.eye(4, k=1) + np.eye(4, k=-1)
    _check("chi2 4D correlated = 14/4",
           _close(chi2_per_n([[3, 4, 4, 3]], [tri]), 3.5))
    # 4D blocks: 2 + 2^2/4 + 5^2/25 = 4; with s=1, D=I: 11/8 + 4/5 + 25/26
    block = np.zeros((4, 4))
    block[:2, :2] = [[2, 1], [1, 2]]
    block[2:, 2:] = np.diag([4, 25])
    want = [1.0, float((Fraction(11, 8) + Fraction(4, 5) + Fraction(25, 26)) / 4)]
    _check("chi2 4D blocks with s^2 D",
           _close(chi2_per_n([[1, 2, 2, 5]], [block], [np.eye(4)], s=1.0), want))
    # mixed dimensions: (2 + 4) / (2 + 4)
    _check("chi2 mixed 2D and 4D",
           _close(chi2_per_n([[1, 2], [1, 2, 2, 5]], [c[0], block]), 1.0))
    _check("chi2 errors",
           _raises(chi2_per_n, [], [])
           and _raises(chi2_per_n, [[1, 2, 3]], [np.eye(3)])
           and _raises(chi2_per_n, [[1, 2]], [[[1, 2], [2, 1]]])
           and _raises(chi2_per_n, [[1, 2]], [[[2, 1], [0, 2]]]))


def check_mahalanobis():
    identity = np.eye(2)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    x, mean, cov = [1.0, 0.0], [0.0, 1.0], np.diag([4.0, 1.0])
    # identity: 1/4 + 1; swap: 0; negation: 1/4 + 1
    d, i = min_mahalanobis_sq(x, mean, cov, [identity, swap, -identity])
    _check("mahalanobis swap gives 0", _close(d, 0.0) and i == 1)
    d, i = min_mahalanobis_sq(x, mean, cov, [identity, -identity])
    _check("mahalanobis tie goes to lowest index", _close(d, 1.25) and i == 0)
    # correlated: x=(1,2) -> 2; flipped (1,-2) -> (2+4+8)/3 = 14/3
    cov = [[2.0, 1.0], [1.0, 2.0]]
    flip = np.diag([1.0, -1.0])
    d, i = min_mahalanobis_sq([1, 2], [0, 0], cov, [flip])
    _check("mahalanobis correlated, one map = 14/3", _close(d, 14 / 3) and i == 0)
    d, i = min_mahalanobis_sq([1, 2], [0, 0], cov, [flip, identity])
    _check("mahalanobis correlated, minimum = 2", _close(d, 2.0) and i == 1)
    # 4D: swapping the two pairs takes (1,2,3,4) onto (3,4,1,2)
    pair_swap = np.eye(4)[[2, 3, 0, 1]]
    d, i = min_mahalanobis_sq([1, 2, 3, 4], [3, 4, 1, 2], np.eye(4), [np.eye(4)])
    _check("mahalanobis 4D identity = 16", _close(d, 16.0))
    d, i = min_mahalanobis_sq([1, 2, 3, 4], [3, 4, 1, 2], np.eye(4),
                              [np.eye(4), pair_swap])
    _check("mahalanobis 4D pair swap = 0", _close(d, 0.0) and i == 1)
    # rectangular map (m=1, n=2): (x0 + x1 - 1)^2 / 4 = 1
    d, i = min_mahalanobis_sq([1, 2], [1], [[4.0]], [[[1.0, 1.0]]])
    _check("mahalanobis rectangular map", _close(d, 1.0))
    _check("mahalanobis errors",
           _raises(min_mahalanobis_sq, x, mean, identity, [])
           and _raises(min_mahalanobis_sq, x, mean, identity, [np.eye(3)])
           and _raises(min_mahalanobis_sq, x, mean, -identity, [identity]))


if __name__ == "__main__":
    check_quantile()
    check_groups()
    check_chi2()
    check_mahalanobis()
    print(f"{_COUNT['passed']} passed, {_COUNT['failed']} failed")
    raise SystemExit(1 if _COUNT["failed"] else 0)
