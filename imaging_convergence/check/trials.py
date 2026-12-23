"""The H2 perturbations of b* and their eligibility, as the criteria define them.

Each takes a convex ``Problem``, its ``b*`` and the trial type's generator, and returns the
perturbed image, or None where the optimum is not eligible.
"""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from .certificate import certificate
from .decrement import Unconverged, decrement

TYPES = ("optimum", "one_pixel", "zeroed", "softest", "ln_b")  # types 0 to 4
TRIALS_PER_TYPE = 100
Z_DISPLACED = 0.5
DECREMENT_NATS = 2.0


def generator(entropy, trial_type):
    """``default_rng(SeedSequence(entropy, spawn_key=(t,)))``."""
    return np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(TYPES.index(trial_type),)))


def draw(rng, n_optima, eligible, trials=TRIALS_PER_TYPE):
    """The optima of one type: a permutation first, then the eligible ones in its order."""
    out = []
    for k in rng.permutation(n_optima):
        if len(out) == trials:
            break
        if eligible(int(k)):
            out.append(int(k))
    return out


def one_pixel(problem, b, rng):
    """One pixel, drawn from all, raised until its own ``z`` is 0.5."""
    j = int(rng.integers(len(b)))

    def excess(t):
        trial = b.copy()
        trial[j] += t
        return certificate(problem, trial)["z"][j] - Z_DISPLACED

    if excess(0.0) >= 0.0:
        return None
    step = 1e-6 * problem.reference_flux
    while excess(step) < 0.0:
        step *= 2.0
        if step > 1e6 * problem.reference_flux:
            return None
    t = brentq(excess, 0.0, step, xtol=1e-15 * problem.reference_flux, rtol=1e-12)
    out = b.copy()
    out[j] += t
    return out


def lit_pixels(problem, b):
    H = certificate(problem, b)["H_data"]
    return np.flatnonzero(b * np.sqrt(H) >= 1.0)


def zeroed(problem, b, rng):
    """1% (rounded up) of the lit pixels set to zero."""
    lit = lit_pixels(problem, b)
    if len(lit) == 0:
        return None
    chosen = rng.choice(lit, size=(len(lit) + 99) // 100, replace=False)
    out = b.copy()
    out[chosen] = 0.0
    return out


def softest_mode(problem, b):
    """The eigenvector of H at b* with the smallest eigenvalue, on the pixels with ``b* > 0``.

    For MEM, H is the Hessian at b* itself (``w / (F0 b)`` unfloored), and the components of
    faint pixels are recomputed from ``v_j = -b_j (G v)_j / (w/F0 - mu b_j)``, which keeps
    their relative precision. Signed so the largest component is positive.
    """
    on = np.flatnonzero(b > 0.0)
    _, J, _, _, _ = problem.linearize(b)
    G = J[:, on].T @ J[:, on]
    if problem.penalty.kind == "mem":
        lam = problem.penalty.weight / problem.reference_flux
        root = np.sqrt(b[on])
        M = G * np.outer(root, root)
        M[np.diag_indices_from(M)] += lam
        inverse = np.linalg.inv(M) * np.outer(root, root)  # H^-1 = X M^-1 X: no division by b
        mu_inv, vec = eigh(inverse, subset_by_index=[len(on) - 1, len(on) - 1])
        v = vec[:, 0]
        mu = 1.0 / mu_inv[0]
        faint = b[on] * (2.0 * mu) < lam
        v[faint] = -b[on][faint] * (G @ v)[faint] / (lam - mu * b[on][faint])
    else:
        H = G + problem.penalty_hessian(b)[np.ix_(on, on)]
        _, vec = eigh(H, subset_by_index=[0, 0])
        v = vec[:, 0]
    v = v / np.linalg.norm(v)
    v *= np.sign(v[np.argmax(np.abs(v))])
    out = np.zeros_like(b)
    out[on] = v
    return out


def ln_b_mode(problem, b):
    """``v_j = b*_j (-1)^(row + column)``."""
    npix = problem.response.npix
    row, column = np.divmod(np.arange(npix * npix), npix)
    return b * (-1.0) ** (row + column)


def along_mode(problem, b, v, nats=DECREMENT_NATS, rtol=1e-6):
    """``b* + s v`` at the first ``s`` where the exact decrement reaches ``nats``.

    None where a pixel reaches its bound first. The decrement need not rise with ``s`` near a
    bound, so the steps are capped there and the first crossing is the one bisected.
    """
    if np.any((v < 0.0) & (b <= 0.0)):
        return None
    falling = v < 0.0
    s_bound = float(np.min(-b[falling] / v[falling])) if falling.any() else np.inf

    def offered(s):
        trial = b + s * v
        H, g, parts = problem.model_parts(trial)
        try:
            out = decrement(H, g, trial, False, parts)
        except Unconverged as err:
            if err.lower is not None and err.lower >= nats:  # a feasible point is already there
                return err.lower
            raise
        if out.lower < nats <= out.upper and out.upper - out.lower > rtol * nats:
            raise Unconverged(f"the decrement is only known to lie in [{out.lower:.6g}, {out.upper:.6g}] nats")
        return out.lower

    # where the quadratic model at b* would put it
    H, _ = problem.model_system(b)
    curvature = float(v @ (H @ v))
    guess = np.sqrt(2.0 * nats / curvature)
    low, step = 0.0, 0.25 * guess
    while True:
        if np.isfinite(s_bound):
            step = min(step, s_bound / 16.0, 0.5 * (s_bound - low))
        s = low + step
        if offered(s) >= nats:
            break
        if s_bound - s <= 1e-6 * s_bound or s > 1e9 * guess:
            return None
        low, step = s, 2.0 * step
    high = s
    while high - low > rtol * high:
        mid = 0.5 * (low + high)
        low, high = (low, mid) if offered(mid) >= nats else (mid, high)
    return b + high * v
