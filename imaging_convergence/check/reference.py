"""The float64 reference optimum b* on convex cells (radio data on a ``LinearImage``).

Newton steps, each an exact active-set solve of the quadratic model, for TSV and TV (primal-dual for TV). The MEM optimum is strictly
positive and spans a hundred decades and more: Newton on the dual finds it, and primal Newton
steps in ``u = ln b``, which never divide by a pixel, finish it.
"""

from typing import NamedTuple

import numpy as np
from scipy import sparse
from scipy.linalg import LinAlgError, cho_factor, cho_solve

from .decrement import Unconverged, decrement
from .penalties import flipped_differences

REFERENCE_NATS = 1e-6  # what the quadratic model may still offer at b*, by its upper bound


class Reference(NamedTuple):
    b: np.ndarray
    sigma: np.ndarray  # marginal, from the face-reduced inverse of H; inf off the face
    residual: float  # an upper bound on the decrease the quadratic model still offers at b, nats


def _mem(problem, max_iter):
    """Newton on the dual (Gull & Skilling), then on the primal from there.

    With ``r = K b - y`` and ``lam = w / F0``, the optimum is ``b = (F0/n) exp(-K^t nu / lam)`` at the
    ``nu`` that minimizes ``|nu|^2/2 + nu.y + lam sum(b)``: a strongly convex problem in data space.
    The primal steps then take the relative change ``db / b = -(g + G db) / lam``.
    """
    n, F0 = problem.n, problem.reference_flux
    lam = problem.penalty.weight / F0
    y = -problem.response.residuals(np.zeros(n), problem.model)
    _, K, _ = problem.response.residuals(np.full(n, F0 / n), problem.model, jacobian=True)

    def pixels(nu):
        return np.exp(np.minimum(np.log(F0 / n) - K.T @ nu / lam, 100.0))

    def dual(nu):
        return 0.5 * nu @ nu + nu @ y + lam * pixels(nu).sum()

    nu = np.zeros(len(y))
    now = dual(nu)
    for _ in range(max_iter * 5):
        b = pixels(nu)
        grad = nu + y - K @ b
        M = (K * b) @ K.T / lam
        M[np.diag_indices_from(M)] += 1.0
        step = -cho_solve(cho_factor(M, check_finite=False), grad, check_finite=False)
        slope = float(grad @ step)
        if -slope < 1e-22:
            break
        alpha = 1.0
        while alpha > 1e-12:
            trial = dual(nu + alpha * step)
            # near the optimum the decrease is below the round-off of the value
            if trial <= now + 1e-4 * alpha * slope or (-slope < 1e-10 and alpha == 1.0):
                break
            alpha *= 0.5
        else:
            break
        nu, now = nu + alpha * step, trial

    u = np.log(F0 / n) - K.T @ nu / lam
    G = K.T @ K
    for _ in range(3):
        b = np.exp(u)
        g = K.T @ (K @ b - y) + lam * (u - np.log(F0 / n))
        x = np.sqrt(b)
        M = G * np.outer(x, x)
        M[np.diag_indices_from(M)] += lam
        s = -cho_solve(cho_factor(M, check_finite=False), x * g, check_finite=False)
        step = -(g + G @ (x * s)) / lam
        trial = u + step
        if not problem.value(np.exp(np.minimum(trial, 100.0))) <= problem.value(b):
            break
        u = trial
    return np.exp(u)


def mem_factor(problem, b):
    """``x, M`` with ``H^-1 = X M^-1 X``, ``X = diag(x)``, for MEM's Hessian at the floored ``b``.

    ``M = X G X + (w / F0) I`` is well conditioned where ``H``, whose diagonal spans many decades, is not.
    """
    _, J, _, _, _ = problem.linearize(b)
    x = np.sqrt(problem.floored(b))
    M = (J.T @ J) * np.outer(x, x)
    M[np.diag_indices_from(M)] += problem.penalty.weight / problem.reference_flux
    return x, M


def _pivot(H, c, free, max_iter=100):
    """``argmin x.H.x/2 + c.x`` over ``x >= 0`` by block principal pivoting; None if it does not settle.

    Judice and Pires's active-set method with Murty's single exchange as the backup: exact in a
    finite number of steps for positive definite ``H``, fast from a good guess ``free`` at the face.
    """
    tolerance = 1e-12 * max(1.0, float(np.max(np.abs(c))))
    free = free.copy()
    fewest, chances = len(c) + 1, 3
    for _ in range(max_iter):
        x = np.zeros_like(c)
        if free.any():
            factor = cho_factor(H[np.ix_(free, free)], check_finite=False)
            x[free] = -cho_solve(factor, c[free], check_finite=False)
        wrong = np.where(free, x < 0.0, H @ x + c < -tolerance)
        count = int(wrong.sum())
        if not count:
            return x
        if count < fewest:
            fewest, chances = count, 3
        elif chances:
            chances -= 1
        else:
            last = int(np.flatnonzero(wrong)[-1])
            wrong = np.zeros_like(wrong)
            wrong[last] = True
        free ^= wrong
    return None


def _box_quadratic(H, g, b):
    """The pixel fluxes that minimize the quadratic model at ``b`` over ``x >= 0``, exact zeros and all.

    Jacobi scaled. The face starts at that of ``b``, and at the interior point's where pivoting from
    there does not settle.
    """
    s = np.sqrt(np.diag(H))
    Hs, cs = H / np.outer(s, s), (g - H @ b) / s
    x = _pivot(Hs, cs, b > 0.0)
    if x is None:
        try:
            inner = b + decrement(H, g, b, False).y
        except Unconverged as err:  # only a hint for the face; the best feasible step will do
            inner = b + err.y
        x = _pivot(Hs, cs, inner > 1e-9 * inner.max())
    if x is None:
        raise Unconverged("the active-set solve did not settle")
    return x / s


def _tv_terms(penalty, beta):
    for Dx, Dy in flipped_differences(penalty.npix):
        u, v = Dx @ beta, Dy @ beta
        yield Dx, Dy, u, v, np.sqrt(u**2 + v**2 + penalty.floor**2)


def _tv_system(problem, b, duals):
    """``(H, g)`` with the primal-dual Hessian of the smoothed TV (Chan, Golub & Mulet 1999).

    It is the exact Hessian where the duals are the normalized gradients, and positive definite for any
    duals of length at most 1. The exact one overshoots far from the optimum, so that a line search on
    plain Newton steps crawls.
    """
    _, J, _, g, _ = problem.linearize(b)
    penalty, H = problem.penalty, 0
    for (Dx, Dy, u, v, s), (p, q) in zip(_tv_terms(penalty, b / problem.reference_flux), duals):
        cross = Dx.T @ sparse.diags(-(p * v + q * u) / (2.0 * s**2)) @ Dy
        H = H + Dx.T @ sparse.diags((1.0 - p * u / s) / s) @ Dx
        H = H + Dy.T @ sparse.diags((1.0 - q * v / s) / s) @ Dy + cross + cross.T
    return J.T @ J + (penalty.scale / 4.0 / problem.reference_flux**2) * H.toarray(), g


def _tv_duals(problem, b, step, duals):
    """The duals after ``step`` from ``b``, shortened to length 1 where longer."""
    penalty, out = problem.penalty, []
    for (Dx, Dy, u, v, s), (p, q) in zip(_tv_terms(penalty, b / problem.reference_flux), duals):
        du, dv = Dx @ (step / problem.reference_flux), Dy @ (step / problem.reference_flux)
        along = (u * du + v * dv) / s**2
        p, q = (u + du) / s - p * along, (v + dv) / s - q * along
        length = np.maximum(np.hypot(p, q), 1.0)
        out.append((p / length, q / length))
    return out


def _projected_newton(problem, max_iter):
    b = np.full(problem.n, problem.reference_flux / problem.n)
    now = problem.value(b)
    tv = problem.penalty.kind == "tv"
    duals = [(0.0, 0.0)] * 4
    for _ in range(max_iter):
        H, g = _tv_system(problem, b, duals) if tv else problem.model_system(b)
        x = _box_quadratic(H, g, b)
        step = x - b
        if -float(g @ step + 0.5 * step @ (H @ step)) < 1e-11:
            return x if problem.value(x) <= now + 1e-10 * max(1.0, abs(now)) else b
        alpha = 1.0
        while alpha > 1e-10:
            trial_b = x if alpha == 1.0 else b + alpha * step  # the full step keeps its exact zeros
            trial = problem.value(trial_b)
            if trial <= now + 1e-4 * alpha * float(g @ step):
                break
            alpha *= 0.5
        else:
            break
        if tv:
            duals = _tv_duals(problem, b, trial_b - b, duals)
        b, now = trial_b, trial
    return b


def upper_bound(problem, b, H, g):
    """The dual bound on the box model's decrease from ``b``, free total flux: any ``z >= 0`` gives one.

    Two choices, the smaller kept: ``z = 0`` (the unconstrained decrement), and ``z = g`` on the pixels
    that a Newton step would take past zero.
    """
    if problem.penalty.kind == "mem":
        x, M = mem_factor(problem, b)
        factor, scale = cho_factor(M, check_finite=False), x
    else:
        s = np.sqrt(np.diag(H))
        try:
            factor, scale = cho_factor(H / np.outer(s, s), check_finite=False), 1.0 / s
        except LinAlgError:  # numerically semidefinite: no dual bound
            return np.inf

    def bound(z):
        u = scale * (g - z)
        return float(0.5 * u @ cho_solve(factor, u, check_finite=False) + z @ b)

    crossing = (g > 0.0) & (b * np.diag(H) <= g)
    return min(bound(np.zeros_like(g)), bound(np.where(crossing, g, 0.0)))


def widths(problem, b):
    """The marginal sigma of every pixel at ``b``; infinite off the face, which the multipliers define.

    A pixel is off the face where it is zero and its gradient pushes it down by more than the round-off
    that the free pixels' gradients show. MEM has no face.
    """
    if problem.penalty.kind == "mem":
        x, M = mem_factor(problem, b)
        return x * np.sqrt(np.diag(cho_solve(cho_factor(M, check_finite=False), np.eye(problem.n))))
    H, g = problem.model_system(b)
    noise = 10.0 * float(np.max(np.abs(g[b > 0.0]), initial=0.0))
    face = (b > 0.0) | (g <= noise)
    sigma = np.full(problem.n, np.inf)
    sub = H[np.ix_(face, face)]
    d = np.sqrt(np.diag(sub))
    inverse = cho_solve(cho_factor(sub / np.outer(d, d), check_finite=False), np.eye(len(d)))
    sigma[face] = np.sqrt(np.diag(inverse)) / d
    return sigma


def reference_optimum(problem, max_iter=200):
    """``b*``, its marginal widths and what the quadratic model has left; raises if that is not tiny."""
    if not (problem.response.data.kind == "radio" and problem.image in ("linear", "sqrt")):
        raise ValueError("b* is defined on convex cells: radio data on a LinearImage")
    b = _mem(problem, max_iter) if problem.penalty.kind == "mem" else _projected_newton(problem, max_iter)
    H, g = problem.model_system(b)
    left = upper_bound(problem, b, H, g)
    if not left <= REFERENCE_NATS:
        raise Unconverged(f"b* has not converged: the quadratic model may still offer {left:.3g} nats")
    return Reference(b, widths(problem, b), left)
