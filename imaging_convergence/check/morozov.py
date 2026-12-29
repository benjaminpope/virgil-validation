"""Morozov's weight: the ``w`` at which the MAP image has raw chi^2 / N = 1.

The image is a unit-flux image (with a free total flux in radio data), solved here with
SciPy's L-BFGS-B in ``sqrt(p)`` from the fixed ``moments`` starts of the case table. The root of ``ln(chi^2 / N)`` in ``log10 w`` is bracketed by steps of one decade (shorter
past a weight that fails, of which nothing is read) and closed with Brent's method; without a root in the bracket the end nearest the target is returned, flagged,
as is any weight whose chi^2 / N misses the tolerance. A solve has converged only if SciPy says so and its
gradient is small; otherwise it is restarted, and one that stays failed is never read as the answer's chi^2.
To bracket the root, a solve whose every restart stopped at the iteration limit, its gradient still small, may
show which side of the target a weight lies on, if every start agrees and misses by more than the tolerance.
"""

from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq, minimize, nnls

from .data import MAS, Response, pixel_offsets
from .penalties import Penalty

MIN_START_VISIBILITY = 1e-10  # below this a closure phase is round-off
RESTARTS = 5  # a fresh L-BFGS memory often gets a failed line search going again
MAX_GRADIENT = 1.0  # in x, p = x^2 / n: minima are reached to ~1e-3, stalled solves stop above ~1e2
FAILED_SLACK = 0.01  # nats by which a failed solve may undercut the best converged one
MIN_STEP = 1 / 16  # decades: the shortest bracketing step tried toward a weight that fails
ANCHOR_WIDTH = 0.1  # holds the total of an image that V^2 and closure phases cannot see


class UnitFlux(Response):
    """Complex visibilities of a unit-flux image: no flux is fitted, and chi^2 is convex in the image."""

    def residuals(self, b, model="unit", scale=1.0, jacobian=False):
        return super().residuals(b, "unit", 1.0, jacobian)

    def gradient(self, b, model="unit", scale=1.0):
        return super().gradient(b, "unit", 1.0)


def free_flux(response):
    """Whether the data set the image's total: radio visibilities, unless the flux is fixed at 1."""
    return response.data.kind == "radio" and not isinstance(response, UnitFlux)


class Morozov(NamedTuple):
    weight: float
    chi2_red: float
    flagged: bool
    image: np.ndarray  # pixel flux of the fit at that weight
    evaluations: int
    failures: int = 0  # solves that stayed failed, none of them the lowest at the returned weight


class SolveFailed(RuntimeError):
    """No converged solve to read a chi^2 from."""


class Solve(NamedTuple):
    image: np.ndarray
    value: float  # the objective
    converged: bool
    message: str
    limited: bool = False  # unconverged only because every restart reached max_iter; the gradient is small


def lowest_chi2_red(response):
    """The lowest chi^2/N that non-negative pixels of unit sum reach on complex visibilities.

    On the unit-sum image chi^2 is ``|C b|^2``, convex. The minimum over ``u >= 0`` of
    ``|C u|^2 + N (sum u - 1)^2`` is reached at ``u = s b*``, so non-negative least squares gives ``b*``
    exactly; its Frank-Wolfe gap bounds how far it is from the minimum.
    """
    data = response.data
    N = data.n_independent
    s = np.sqrt(data.weight)
    C = s[:, None] * (response.A - data.vis[:, None])
    C = np.concatenate([C.real, C.imag])
    A = np.vstack([C, np.full((1, C.shape[1]), np.sqrt(N))])
    u, _ = nnls(A, np.append(np.zeros(len(C)), np.sqrt(N)), maxiter=20 * len(C))
    b = u / u.sum()
    r = C @ b
    gradient = 2.0 * (C.T @ r)
    gap = float(gradient @ b - gradient.min())  # chi^2 is at most this above its minimum
    if not gap <= 1e-3 * N:
        raise SolveFailed(f"the lowest chi^2 is known only to {gap:.2g}")
    return float(r @ r) / N


def moments_image(npix, pixel_mas, fwhm_mas, flux=1.0):
    """A circular Gaussian of the given FWHM, centred, holding ``flux``."""
    east, north = pixel_offsets(npix, pixel_mas)
    sigma = fwhm_mas * MAS / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    image = np.exp(-0.5 * (north[:, None] ** 2 + east[None, :] ** 2) / sigma**2).ravel()
    return flux * image / image.sum()


def check_start(response, start):
    """Raise where V^2 and closure data start from an image whose phases are round-off."""
    if response.data.kind == "oi":
        smallest = float(np.abs(response.visibility(start, "unit", 1.0)).min())
        if smallest < MIN_START_VISIBILITY:
            raise ValueError(f"the start's smallest |V| is {smallest:.1e}: its closure phases are undefined")


def solve(response, penalty, start, max_iter=20000):
    """The MAP pixel fluxes at one weight from one start, held as ``p = x^2 / n`` to stay positive."""
    radio = free_flux(response)
    model = "flux" if radio else "unit"
    n = penalty.n

    def objective(x):
        p = x * x / n + 1e-300
        total = p.sum()
        r, gradient, _ = response.gradient(p, model, 1.0)
        beta = p / total
        gp = penalty.gradient(np.maximum(beta, 1e-300))
        gradient = gradient + (gp - beta @ gp) / total
        value = 0.5 * float(r @ r) + penalty.value(beta)
        if not radio:
            value += 0.5 * ((total - 1.0) / ANCHOR_WIDTH) ** 2
            gradient = gradient + (total - 1.0) / ANCHOR_WIDTH**2
        return value, gradient * (2.0 * x / n)

    x = np.sqrt(n * np.maximum(start, 1e-12))
    at_limit = True
    for _ in range(RESTARTS):
        out = minimize(
            objective, x, jac=True, method="L-BFGS-B",
            options={"maxiter": max_iter, "maxfun": 2 * max_iter, "maxcor": 50, "ftol": 1e-13, "gtol": 1e-7},
        )  # fmt: skip
        x = out.x
        # a restart after a failed line search can take one tiny step and report success far from a minimum
        value, gradient = objective(x)
        largest = float(np.abs(gradient).max())
        converged = bool(out.success) and largest < MAX_GRADIENT
        at_limit = at_limit and getattr(out, "status", None) == 1 and out.nit >= max_iter  # 1 is also maxfun
        if converged:
            break
    limited = at_limit and not converged and largest < MAX_GRADIENT
    return Solve(x * x / n, float(value), converged, f"{out.message}, maximum gradient {largest:.1e}", limited)


def morozov_weight(
    response, kind, start, *, beam_mas=None, epsilon=1e-2, bracket=(1e-4, 1e10), tolerance=0.01, max_iter=20000,
    target=1.0,
):
    """``w_D`` with ``|ln(chi^2 / N / target)| <= tolerance``; ``target`` is 1 but for a stand-in that cannot reach 1.

    ``start`` is one image or a stack of them. V^2 and closure phases have several minima, so each
    weight is solved from every start of the same fixed set and the lowest converged objective is kept.
    Where that fails, the weight may still bracket the root (see the module), never be the one returned.
    """
    N = response.data.n_independent
    model = "flux" if free_flux(response) else "unit"
    starts = np.atleast_2d(np.asarray(start, float))
    for one in starts:
        check_start(response, one)
    seen, failures = {}, []

    def excess(log_w):
        if log_w not in seen:
            penalty = Penalty(kind, 10.0**log_w, response.npix, response.pixel_mas, beam_mas, epsilon)
            solves = [solve(response, penalty, one, max_iter) for one in starts]
            good = [s for s in solves if s.converged]
            lowest = min(solves, key=lambda s: s.value)
            refused = None
            if not good or lowest.value < min(s.value for s in good) - FAILED_SLACK:
                refused = f"w = {10.0**log_w:g}: the lowest objective is from a failed solve ({lowest.message})"
                misses = [float(np.log(response.chi2(s.image, model, 1.0) / N / target)) for s in solves]
                one_side = all(m > tolerance for m in misses) or all(m < -tolerance for m in misses)
                if not (one_side and all(s.converged or s.limited for s in solves)):
                    raise SolveFailed(refused)
            failures.extend(s.message for s in solves if not s.converged)
            image = (lowest if refused else min(good, key=lambda s: s.value)).image
            value = float(np.log(response.chi2(image, model, 1.0) / N / target))
            seen[log_w] = (0.0 if abs(value) <= tolerance else value, value, image, refused)
        return seen[log_w][0]

    lo, hi = np.log10(bracket[0]), np.log10(bracket[1])
    a = float(np.clip(np.log10(N), lo, hi))
    fa = excess(a)
    b, fb, step = a, fa, 1.0
    while fb != 0.0 and np.sign(fb) == np.sign(fa):
        a, fa = b, fb
        b = float(np.clip(b - step * np.sign(fb), lo, hi))  # chi^2 rises with the weight
        if b == a:
            break
        try:
            fb = excess(b)
        except SolveFailed:  # nothing is read from it: a shorter step from the last solved weight
            if step <= MIN_STEP:
                raise
            b, step = a, step / 2
    if fb == 0.0:
        root = b
    elif np.sign(fb) != np.sign(fa):
        root = brentq(excess, min(a, b), max(a, b), xtol=1e-4)
        excess(root)
    else:
        # the walk stopped at an end; chi^2 rises with the weight, so that is the end nearest 1, and the
        # other one, which may have no solve at all, is not tried
        root = b
    _, value, image, refused = seen[root]
    if refused:
        raise SolveFailed(refused)  # the returned weight needs a converged solve
    chi2_red = float(target * np.exp(value))
    # Brent also closes on a jump between two minima, where there is no root
    flagged = bool(not abs(value) <= tolerance)
    return Morozov(float(10.0**root), chi2_red, flagged, image, len(seen), len(failures))
