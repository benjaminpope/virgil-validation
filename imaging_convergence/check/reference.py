"""The float64 reference optimum b* on convex cells (radio data on a ``LinearImage``).

Dense projected Newton for TSV (quadratic, so one box solve) and TV. The MEM optimum is strictly
positive and spans a hundred decades and more: Newton on the dual finds it, and primal Newton
steps in ``u = ln b``, which never divide by a pixel, finish it.
"""

from typing import NamedTuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .decrement import decrement


class Reference(NamedTuple):
    b: np.ndarray
    sigma: np.ndarray  # marginal, from the face-reduced inverse of H (MEM: unfloored); inf off the face
    residual: float  # the decrease the quadratic model still offers at b, nats
    sigma_floored: np.ndarray | None = None  # MEM: with the certificate's floor, reported beside sigma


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


def mem_factor(problem, b, floored=False):
    """``x, M`` with ``H^-1 = X M^-1 X``, ``X = diag(x)``, for MEM's Hessian ``w / (F0 b)`` plus data.

    The entropy has no floor; ``floored`` adds the certificate's ``1e-12 max b``.

    ``M = X G X + (w / F0) I`` is well conditioned where ``H``, whose diagonal spans many decades, is not.
    """
    _, J, _, _, _ = problem.linearize(b)
    x = np.sqrt(problem.floored(b) if floored else b)
    M = (J.T @ J) * np.outer(x, x)
    M[np.diag_indices_from(M)] += problem.penalty.weight / problem.reference_flux
    return x, M


def _mem_sigma(x, M):
    return x * np.sqrt(np.diag(cho_solve(cho_factor(M, check_finite=False), np.eye(len(x)))))


def _projected_newton(problem, max_iter):
    b = np.full(problem.n, problem.reference_flux / problem.n)
    now = problem.value(b)
    for _ in range(max_iter):
        H, g = problem.model_system(b)
        step = decrement(H, g, b, False)
        if step.lower < 1e-11:
            break
        alpha = 1.0
        while alpha > 1e-10:
            trial_b = np.maximum(b + alpha * step.y, 0.0)
            trial = problem.value(trial_b)
            if trial <= now + 1e-4 * alpha * float(g @ step.y):
                break
            alpha *= 0.5
        else:
            break
        b, now = trial_b, trial
    return b


def reference_optimum(problem, max_iter=200):
    """``b*``, its marginal widths and what the quadratic model has left."""
    if not (problem.response.data.kind == "radio" and problem.image in ("linear", "sqrt")):
        raise ValueError("b* is defined on convex cells: radio data on a LinearImage")
    b = _mem(problem, max_iter) if problem.penalty.kind == "mem" else _projected_newton(problem, max_iter)
    H, g = problem.model_system(b)
    floored = None
    if problem.penalty.kind == "mem":
        sigma, floored = (_mem_sigma(*mem_factor(problem, b, f)) for f in (False, True))
    else:
        face = b > 0.0
        sigma = np.full(problem.n, np.inf)
        sub = H[np.ix_(face, face)]
        d = np.sqrt(np.diag(sub))
        inverse = cho_solve(cho_factor(sub / np.outer(d, d), check_finite=False), np.eye(len(d)))
        sigma[face] = np.sqrt(np.diag(inverse)) / d
    return Reference(b, sigma, decrement(H, g, b, False).lower, floored)
