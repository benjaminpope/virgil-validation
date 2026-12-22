"""The exact decrement: the largest decrease of the quadratic model inside the pixel box.

``max -(g.y + y.H.y / 2)`` over ``b + y >= 0``, with ``sum(y) = 0`` where the flux is fixed
(every box of the plan is ``[0, inf)``). ``H`` is positive definite for the three penalties.
A dense primal-dual interior-point solve (Mehrotra 1992), Jacobi scaled, then an active-set
solve on the face it found. The answer comes with a bracket: the value at a feasible point,
and the dual bound ``r.H^-1.r / 2 + z.b``.
"""

from typing import NamedTuple

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve


class Unconverged(RuntimeError):
    """A number the check would need is not settled."""


class Solution(NamedTuple):
    y: np.ndarray
    lower: float  # the decrease at the feasible point b + y
    upper: float  # no feasible point decreases the model by more


def _value(H, g, y):
    return float(-(g @ y + 0.5 * y @ (H @ y)))


def _equality_solve(factor, rhs, a):
    """``x, nu`` with ``M x + nu a = rhs`` and ``a.x = 0``; ``a=None`` drops the constraint."""
    x = cho_solve(factor, rhs, check_finite=False)
    if a is None:
        return x, 0.0
    w = cho_solve(factor, a, check_finite=False)
    nu = (a @ x) / (a @ w)
    return x - nu * w, float(nu)


def _interior_point(H, q, a, total, x, max_iter=200):
    """``min x.H.x/2 + q.x`` over ``x >= 0`` (and ``a.x = total``); returns ``x, z, nu``."""
    n = len(q)
    nu = 0.0
    z = np.maximum(np.abs(H @ x + q), np.mean(x))
    size = 1.0 + np.max(np.abs(q))
    for _ in range(max_iter):
        rd = H @ x + q - z + (0.0 if a is None else nu * a)
        rp = 0.0 if a is None else a @ x - total
        mu = x @ z / n
        if mu * n < 1e-11 and np.max(np.abs(rd)) < 1e-9 * size and abs(rp) <= 1e-12 * max(1.0, abs(total)):
            break
        M = H + np.diag(z / x)
        try:
            factor = cho_factor(M, check_finite=False)
        except LinAlgError:
            break
        w = None if a is None else cho_solve(factor, a, check_finite=False)

        def newton(rc):
            dx = cho_solve(factor, -rd - rc / x, check_finite=False)
            dnu = 0.0
            if a is not None:
                dnu = (a @ dx + rp) / (a @ w)
                dx = dx - dnu * w
            return dx, -(rc + z * dx) / x, dnu

        def longest(v, dv):
            shrink = dv < 0
            return min(1.0, float(np.min(-v[shrink] / dv[shrink]))) if shrink.any() else 1.0

        dx, dz, _ = newton(x * z)
        alpha = min(longest(x, dx), longest(z, dz))
        centre = ((x + alpha * dx) @ (z + alpha * dz) / n / mu) ** 3
        dx, dz, dnu = newton(x * z + dx * dz - centre * mu)
        alpha = 0.99 * min(longest(x, dx), longest(z, dz))
        x, z, nu = x + alpha * dx, z + alpha * dz, nu + alpha * dnu
        if alpha < 1e-13:
            break
    return x, z, nu


def decrement(H, g, b, fixed_flux):
    """The box-constrained quadratic model's largest decrease from ``b``."""
    b, g = np.asarray(b, float), np.asarray(g, float)
    scale = np.sqrt(np.diag(H))
    Hs = H / np.outer(scale, scale)
    gs = g / scale
    a = 1.0 / scale if fixed_flux else None
    try:
        factor_H = cho_factor(Hs, check_finite=False)
    except LinAlgError:  # numerically semidefinite: a feasible bound, and no dual one
        factor_H = None

    if factor_H is not None:
        y, _ = _equality_solve(factor_H, -gs, a)
        y = y / scale
        if np.all(b + y >= 0.0):
            value = _value(H, g, y)
            return Solution(y, value, value)

    total = float(b.sum())
    kappa = max(1e-3, float(np.sqrt(np.mean(gs**2))))
    start = np.maximum(scale * b, kappa)
    xs, zs, nu = _interior_point(Hs, gs - Hs @ (scale * b), a, total, start)

    def feasible(x):
        x = np.maximum(x, 0.0)
        if fixed_flux:
            if not x.sum() > 0.0:
                return np.zeros_like(b)
            x = x * (total / x.sum())
        return x - b

    best, lower = np.zeros_like(b), 0.0  # staying put is feasible
    candidate = feasible(xs / scale)
    if _value(H, g, candidate) > lower:
        best, lower = candidate, _value(H, g, candidate)

    # the face the interior point found, solved exactly
    free = xs > zs
    if free.any():
        y_face = -b.copy()
        rhs = -(g + H @ np.where(free, 0.0, -b))
        try:
            sub = cho_factor(Hs[np.ix_(free, free)], check_finite=False)
            move, _ = _equality_solve(sub, (rhs / scale)[free], None if a is None else a[free])
            if a is not None:  # a.y_free must cancel the pinned pixels' flux
                w = cho_solve(sub, a[free], check_finite=False)
                nu_face = (a[free] @ cho_solve(sub, (rhs / scale)[free]) - b[~free].sum()) / (a[free] @ w)
                move = cho_solve(sub, (rhs / scale)[free] - nu_face * a[free])
            y_face[free] = move / scale[free]
            if np.min(b + y_face) >= -1e-12 * max(total, 1e-30):
                y_face = feasible(b + y_face)
                value = _value(H, g, y_face)
                if value >= lower:
                    best, lower = y_face, value
        except LinAlgError:
            pass

    # dual bound: H y = -(g - z + nu 1), in scaled variables
    if factor_H is None:
        return Solution(best, lower, np.inf)
    r = gs - zs + (0.0 if a is None else nu * a)
    upper = float(0.5 * r @ cho_solve(factor_H, r, check_finite=False) + zs @ (scale * b))
    return Solution(best, lower, max(upper, lower))
