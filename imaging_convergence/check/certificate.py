"""The objective J and the Level 1 certificate of the criteria file ("The certificate under test").

``J = chi^2 / 2 + penalty`` in nats. Three images, all with a flat prior on their pixels:

- ``"softmax"``: a unit-sum image (fixed flux). In radio data its total flux is the fitted
  nuisance ``cal.flux``, scored in ``ln F`` with the box of its LogUniform prior.
- ``"linear"``: pixel fluxes with the box ``[0, inf)``.
- ``"sqrt"``: pixel fluxes held as their square roots; the same objective, never on a bound.

Softmax and sqrt images are differentiated at ``b + 1e-12 max(b)``.
"""

from dataclasses import dataclass

import numpy as np

from .data import Response
from .penalties import Penalty

Z_TOL = 0.1
GUARD_NATS = 0.5
LEVEL2_NATS = 0.005
Z_AGREE = 1e-6
FLOOR = 1e-12
FLUX_BOX = (1e-4, 1e2)  # the default LogUniform prior of cal.flux, Jy


@dataclass
class Problem:
    """One fit's objective: a dataset on a grid, one regularizer and an image type."""

    response: Response
    penalty: Penalty
    image: str  # "softmax", "linear" or "sqrt"
    reference_flux: float = 1.0

    def __post_init__(self):
        if self.image not in ("softmax", "linear", "sqrt"):
            raise ValueError(self.image)
        radio = self.response.data.kind == "radio"
        self.fixed_flux = self.image == "softmax"
        self.model = "flux" if (radio and self.image != "softmax") else "unit"
        self.has_scale = radio and self.image == "softmax"

    @property
    def n(self):
        return self.penalty.n

    def floored(self, b):
        b = np.asarray(b, float)
        return b if self.image == "linear" else b + FLOOR * b.max()

    def _beta(self, b):
        return b / b.sum() if self.image == "softmax" else b / self.reference_flux

    def value(self, b, scale=1.0):
        """J at the pixel fluxes ``b`` themselves (no floor)."""
        r = self.response.residuals(b, self.model, scale if self.has_scale else 1.0)
        return 0.5 * float(r @ r) + self.penalty.value(self._beta(b))

    def linearize(self, b, scale=1.0):
        """``r, J, ju, g, gu`` at the floored image: ``g`` and ``gu`` are dJ/db and dJ/dln(scale)."""
        bf = self.floored(b)
        r, J, ju = self.response.residuals(bf, self.model, scale if self.has_scale else 1.0, jacobian=True)
        g = J.T @ r
        gp = self.penalty.gradient(self._beta(bf))
        if self.image == "softmax":
            s = bf.sum()
            g = g + (gp - (bf / s) @ gp) / s
        else:
            g = g + gp / self.reference_flux
        return r, J, ju, g, float(ju @ r)

    def penalty_hessian(self, b):
        """The penalty's Hessian in pixel flux. For a softmax image it holds on directions of zero net flux."""
        bf = self.floored(b)
        unit = bf.sum() if self.image == "softmax" else self.reference_flux
        return self.penalty.hessian(self._beta(bf)) / unit**2

    def model_parts(self, b, scale=1.0):
        """``(H, g, (J, P))`` of the pixel block, ``H = J^T J + P``: the data's Gauss-Newton and the penalty."""
        _, J, _, g, _ = self.linearize(b, scale)
        P = self.penalty_hessian(b)
        H = J.T @ J
        H += P
        return H, g, (J, P)

    def model_system(self, b, scale=1.0):
        """``(H, g)`` of the pixel block, nuisances fixed."""
        return self.model_parts(b, scale)[:2]

    def chi2_red(self, b, scale=1.0):
        return self.response.chi2(b, self.model, scale if self.has_scale else 1.0) / self.response.data.n_independent


def certificate(problem, b, scale=1.0):
    """``z`` of every free coordinate at ``b``, and ``z_max`` (NaN if anything is not finite)."""
    b = np.asarray(b, float)
    r, J, ju, g, gu = problem.linearize(b, scale)
    H = np.einsum("ij,ij->j", J, J)  # J b = 0 for a unit image, so this is also along e_j - b/F
    # at fixed flux g is the derivative through the normalization at the floored image, so mu is already out
    d = g
    with np.errstate(divide="ignore", invalid="ignore"):
        step = b - np.clip(b - d / H, 0.0, np.inf)
        z = step * np.sqrt(H)
    worst = [np.max(np.abs(z))]
    z_scale = None
    if problem.has_scale:
        h, u = float(ju @ ju), np.log(scale)
        z_scale = (u - np.clip(u - gu / h, *np.log(FLUX_BOX))) * np.sqrt(h)
        worst.append(abs(z_scale))
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(d))):
        worst.append(np.nan)
    z_max = float(np.max(worst))
    no_free = problem.image == "linear" and bool(np.all((b == 0.0) & (d > 0.0)))
    return {"z_max": z_max, "z": z, "z_scale": z_scale, "d": d, "H_data": H, "no_free_pixel": no_free}


def agrees(checker, reported, rtol=Z_AGREE):
    """H1a: ``|checker - reported| <= rtol max(1, checker)``; a non-finite value only agrees with the same."""
    checker, reported = float(checker), float(reported)
    if not (np.isfinite(checker) and np.isfinite(reported)):
        return (np.isnan(checker) and np.isnan(reported)) or checker == reported
    return abs(checker - reported) <= rtol * max(1.0, abs(checker))


def verdict(z_max, decrement_lower, *, no_free_pixel=False, decrement_upper=None, level=1, non_finite=False):
    """The criteria's H1a verdict from a report's own numbers. ``decrement_lower=None``: the guard was skipped."""
    bounds = [x for x in (decrement_lower, decrement_upper) if x is not None]
    ok = not non_finite and all(np.isfinite(x) for x in bounds)
    ok &= bool(np.isfinite(z_max) and z_max <= Z_TOL)
    ok &= no_free_pixel if decrement_lower is None else bool(decrement_lower <= GUARD_NATS)
    if level == 2:
        ok &= decrement_upper is not None and bool(decrement_upper <= LEVEL2_NATS)
    return bool(ok)
