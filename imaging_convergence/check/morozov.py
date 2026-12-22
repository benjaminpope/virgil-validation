"""Morozov's weight: the ``w`` at which the MAP image has raw chi^2 / N = 1.

The image is a unit-flux image (with a free total flux in radio data), solved here with
SciPy's L-BFGS-B in ``sqrt(p)`` from the fixed ``moments`` starts of the case table. The root of ``ln(chi^2 / N)`` in ``log10 w`` is bracketed by steps of one decade and
closed with Brent's method; without a root in the bracket the end nearest 1 is returned, flagged.
"""

from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq, minimize

from .data import MAS, pixel_offsets
from .penalties import Penalty

MIN_START_VISIBILITY = 1e-10
ANCHOR_WIDTH = 0.1  # holds the total of an image that V^2 and closure phases cannot see


class Morozov(NamedTuple):
    weight: float
    chi2_red: float
    flagged: bool
    image: np.ndarray  # pixel flux of the fit at that weight
    evaluations: int


def moments_image(npix, pixel_mas, fwhm_mas, flux=1.0):
    """A circular Gaussian of the given FWHM, centred, holding ``flux``."""
    east, north = pixel_offsets(npix, pixel_mas)
    sigma = fwhm_mas * MAS / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    image = np.exp(-0.5 * (north[:, None] ** 2 + east[None, :] ** 2) / sigma**2).ravel()
    return flux * image / image.sum()


def solve(response, penalty, start, max_iter=20000):
    """The MAP pixel fluxes at one weight from one start, held as ``p = x^2 / n`` to stay positive."""
    return _solve(response, penalty, start, max_iter)[0]


def check_start(response, start):
    """Raise where V^2 and closure data start from an image whose phases are round-off."""
    if response.data.kind == "oi":
        smallest = float(np.abs(response.visibility(start, "unit", 1.0)).min())
        if smallest < MIN_START_VISIBILITY:
            raise ValueError(f"the start's smallest |V| is {smallest:.1e}: its closure phases are undefined")


def _solve(response, penalty, start, max_iter):
    radio = response.data.kind == "radio"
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

    out = minimize(
        objective, np.sqrt(n * np.maximum(start, 1e-12)), jac=True, method="L-BFGS-B",
        options={"maxiter": max_iter, "maxfun": 2 * max_iter, "maxcor": 50, "ftol": 1e-13, "gtol": 1e-7},
    )  # fmt: skip
    return out.x * out.x / n, float(out.fun)


def morozov_weight(
    response, kind, start, *, beam_mas=None, epsilon=1e-2, bracket=(1e-4, 1e10), tolerance=0.01, max_iter=20000
):
    """``w_D`` with ``|ln(chi^2 / N)| <= tolerance``.

    ``start`` is one image or a stack of them. V^2 and closure phases have several minima, so each
    weight is solved from every start of the same fixed set and the lowest objective is kept.
    """
    starts = np.atleast_2d(np.asarray(start, float))
    for one in starts:
        check_start(response, one)
    N = response.data.n_independent
    model = "flux" if response.data.kind == "radio" else "unit"
    seen = {}

    def excess(log_w):
        if log_w not in seen:
            penalty = Penalty(kind, 10.0**log_w, response.npix, response.pixel_mas, beam_mas, epsilon)
            solutions = [_solve(response, penalty, one, max_iter) for one in starts]
            image = min(solutions, key=lambda s: s[1])[0]
            value = float(np.log(response.chi2(image, model, 1.0) / N))
            seen[log_w] = (0.0 if abs(value) <= tolerance else value, value, image)
        return seen[log_w][0]

    lo, hi = np.log10(bracket[0]), np.log10(bracket[1])
    a = float(np.clip(np.log10(N), lo, hi))
    fa = excess(a)
    b, fb = a, fa
    while fb != 0.0 and np.sign(fb) == np.sign(fa):
        a, fa = b, fb
        b = float(np.clip(b - np.sign(fb), lo, hi))  # chi^2 rises with the weight
        if b == a:
            break
        fb = excess(b)
    flagged = False
    if fb == 0.0:
        root = b
    elif np.sign(fb) != np.sign(fa):
        root = brentq(excess, min(a, b), max(a, b), xtol=1e-4)
        excess(root)
    else:
        flagged = True
        ends = (lo, hi)
        for end in ends:
            excess(end)
        root = min(ends, key=lambda x: abs(np.expm1(seen[x][1])))
    _, value, image = seen[root]
    return Morozov(float(10.0**root), float(np.exp(value)), flagged, image, len(seen))
