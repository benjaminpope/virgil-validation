"""The exact decrement: the largest decrease of the quadratic model inside the pixel box.

``max -(g.y + y.H.y / 2)`` over ``b + y >= 0``, with ``sum(y) = 0`` where the flux is fixed
(every box of the plan is ``[0, inf)``). ``H`` is positive definite for the three penalties, but not
always in double precision: where it is numerically singular there is no decrement (``Unconverged``),
only the decrease at the best feasible point found.
Given ``H``'s parts, ``H = J^T J + P``, ``y.H.y`` is taken as ``|J y|^2 + y.P.y``, which cannot lose its
sign to cancellation in the assembled matrix.
A dense primal-dual interior-point solve (Mehrotra 1992), Jacobi scaled, then an active-set
solve on the face it found. Mehrotra's corrector has no convergence proof and can cycle; a solve that
does not meet its stop is repeated as a plain centred Newton iteration, and where that does not meet it
either there is no decrement (``Unconverged``). The answer comes with a bracket: the value at a feasible point,
and the dual bound ``r.H^-1.r / 2 + z.b``.
"""

from typing import NamedTuple

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.linalg.lapack import dpocon


class Unconverged(RuntimeError):
    """A number the check would need is not settled.

    ``lower`` is a feasible point's decrease, where known, and ``y`` that point's step.
    """

    def __init__(self, message, lower=None, y=None):
        super().__init__(message)
        self.lower, self.y = lower, y


class Solution(NamedTuple):
    y: np.ndarray
    lower: float  # the decrease at the feasible point b + y
    upper: float  # no feasible point decreases the model by more


def _value(H, g, y, parts=None):
    if parts is None:
        return float(-(g @ y + 0.5 * y @ (H @ y)))
    J, P = parts
    Jy = J @ y
    return float(-(g @ y + 0.5 * (Jy @ Jy + y @ (P @ y))))


def _factor(Hs):
    """The Cholesky factor of the Jacobi-scaled ``H``, and None where ``H`` is numerically singular.

    Singular: no factor, or LAPACK's estimate of 1/cond not above n * eps, the relative size of the
    round-off in the eigenvalues of an n x n matrix (the default rank cut of ``numpy.linalg.matrix_rank``).
    """
    try:
        factor = cho_factor(Hs, check_finite=False)
    except LinAlgError:
        return None
    # LAPACK's estimate of the reciprocal condition number, from the triangle cho_factor filled
    rcond, _ = dpocon(factor[0], np.linalg.norm(Hs, 1), uplo="L" if factor[1] else "U")
    return factor if rcond > len(Hs) * np.finfo(float).eps else None


def _equality_solve(factor, rhs, a):
    """``x, nu`` with ``M x + nu a = rhs`` and ``a.x = 0``; ``a=None`` drops the constraint."""
    x = cho_solve(factor, rhs, check_finite=False)
    if a is None:
        return x, 0.0
    w = cho_solve(factor, a, check_finite=False)
    nu = (a @ x) / (a @ w)
    return x - nu * w, float(nu)


def _interior_point(H, q, a, total, x, max_iter=200, corrector=True):
    """``min x.H.x/2 + q.x`` over ``x >= 0`` (and ``a.x = total``); returns ``x, z, nu, converged``.

    ``corrector=False``: no predictor or second-order term, a centring parameter of 0.1 throughout.
    """
    n = len(q)
    nu = 0.0
    z = np.maximum(np.abs(H @ x + q), np.mean(x))
    size = 1.0 + np.max(np.abs(q))

    def residuals():
        rd = H @ x + q - z + (0.0 if a is None else nu * a)
        rp = 0.0 if a is None else a @ x - total
        return rd, rp, x @ z / n

    def solved(rd, rp, mu):
        return bool(mu * n < 1e-11 and np.max(np.abs(rd)) < 1e-9 * size and abs(rp) <= 1e-12 * max(1.0, abs(total)))

    for _ in range(max_iter):
        rd, rp, mu = residuals()
        if solved(rd, rp, mu):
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

        if corrector:
            dx, dz, _ = newton(x * z)
            alpha = min(longest(x, dx), longest(z, dz))
            centre = ((x + alpha * dx) @ (z + alpha * dz) / n / mu) ** 3
            dx, dz, dnu = newton(x * z + dx * dz - centre * mu)
        else:
            dx, dz, dnu = newton(x * z - 0.1 * mu)
        alpha = 0.99 * min(longest(x, dx), longest(z, dz))
        x, z, nu = x + alpha * dx, z + alpha * dz, nu + alpha * dnu
        if alpha < 1e-13:
            break
    return x, z, nu, solved(*residuals())


def decrement(H, g, b, fixed_flux, parts=None):
    """The box-constrained quadratic model's largest decrease from ``b``; ``parts`` is ``(J, P)``."""
    b, g = np.asarray(b, float), np.asarray(g, float)
    scale = np.sqrt(np.diag(H))
    Hs = H / np.outer(scale, scale)
    gs = g / scale
    a = 1.0 / scale if fixed_flux else None
    factor_H = _factor(Hs)
    if factor_H is not None:
        y, _ = _equality_solve(factor_H, -gs, a)
        y = y / scale
        if np.all(b + y >= 0.0):
            value = _value(H, g, y, parts)
            return Solution(y, value, value)

    total = float(b.sum())
    kappa = max(1e-3, float(np.sqrt(np.mean(gs**2))))
    start = np.maximum(scale * b, kappa)
    singular = "H is numerically singular: no decrement of it can be trusted"

    def feasible(x):
        x = np.maximum(x, 0.0)
        if fixed_flux:
            if not x.sum() > 0.0:
                return np.zeros_like(b)
            x = x * (total / x.sum())
        return x - b

    def primal(xs, zs):
        """``(lower, best)``: feasible steps are lower bounds whether or not the dual settled."""
        best, lower = np.zeros_like(b), 0.0  # staying put is feasible
        candidate = feasible(xs / scale)
        value = _value(H, g, candidate, parts)
        if value > lower:
            best, lower = candidate, value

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
                    value = _value(H, g, y_face, parts)
                    if value >= lower:
                        best, lower = y_face, value
            except LinAlgError:
                pass

        return lower, best

    try:
        q = gs - Hs @ (scale * b)
        xs, zs, nu, converged = _interior_point(Hs, q, a, total, start)
        lower, best = primal(xs, zs)
        if not converged:
            xs, zs, nu, converged = _interior_point(Hs, q, a, total, start, corrector=False)
            again = primal(xs, zs)
            if again[0] > lower or converged:
                lower, best = again
    except LinAlgError:
        if factor_H is None:
            raise Unconverged(singular, y=np.zeros_like(b)) from None
        raise

    if factor_H is None:  # without the parts, the value is only as good as H
        raise Unconverged(singular, lower if parts is not None else None, best)
    if not converged:  # its dual point bounds nothing tightly
        raise Unconverged("the interior point did not converge: the decrement is not settled", lower, best)

    # dual bound: H y = -(g - z + nu 1), in scaled variables
    r = gs - zs + (0.0 if a is None else nu * a)
    upper = float(0.5 * r @ cho_solve(factor_H, r, check_finite=False) + zs @ (scale * b))
    return Solution(best, lower, max(upper, lower))


def free_total(H, g, g_penalty, b, parts, target):
    """``(decrease, y)`` at a feasible step of a unit-sum image whose total is free, as virgil's guard takes it.

    ``H, g, parts`` are those of :func:`decrement` at fixed total. With the total free the model gains the
    direction ``b``: the data's Gauss-Newton does not see it and the penalty, of ``b / sum(b)``, has
    ``H b = -g_penalty`` there, so ``y = z + a b`` with ``sum(z) = 0`` decreases the model by what ``z`` does with
    gradient ``g - a g_penalty`` in the box of ``(1 + a) b``. That has no upper limit, so the search over ``a``
    stops at the first step that reaches ``target``, or returns the best one tried.
    """
    best = (0.0, np.zeros_like(b))
    for a in (-0.5, 0.5, *(10.0**k for k in range(13))):
        slope = g - a * g_penalty
        try:
            found = decrement(H, slope, (1.0 + a) * b, True, parts)
            z, value = found.y, found.lower
        except Unconverged as err:
            if err.y is None or err.lower is None:
                continue
            z, value = err.y, err.lower
        if value > best[0]:
            best = (value, z + a * b)
        if best[0] >= target:
            break
    return best
