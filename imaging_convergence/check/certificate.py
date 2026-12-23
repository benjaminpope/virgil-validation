"""The objective J and the Level 1 certificate of the criteria file ("The certificate under test").

``J = chi^2 / 2 + penalty`` in nats. Three images, all with a flat prior on their pixels:

- ``"softmax"``: a unit-sum image (fixed flux). In radio data its total flux is the fitted
  nuisance ``cal.flux``, scored in ``ln F`` with the box of its LogUniform prior, which is flat there and so is
  left out of J.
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
NULL_V = 1e-3  # Level 1 (c): the smallest |V| a closure phase may sit on, of the dataset's largest
FLOOR = 1e-12
FLOOR_MOVE = 1e-6  # Level 1 (d): the most the pixel floor may move J, of max(1, |J|)
FLUX_BOX = (1e-4, 1e2)  # the default LogUniform prior of cal.flux, Jy
EDGE = 1e-3  # a cal.flux this close to a bound of its prior, in ln F, is flagged


@dataclass
class Problem:
    """One fit's objective: a dataset on a grid, one regularizer and an image type."""

    response: Response
    penalty: Penalty
    image: str  # "softmax", "linear", "sqrt", or "normalized": pixels >= 0, penalty on b / sum(b)
    reference_flux: float = 1.0

    def __post_init__(self):
        if self.image not in ("softmax", "linear", "sqrt", "normalized"):
            raise ValueError(self.image)
        radio = self.response.data.kind == "radio"
        if radio and self.image == "normalized":
            raise ValueError("radio data set the total flux: a normalized image is for optical data")
        # J does not see the pixels' total: the box step is taken at fixed total, and there is no mu
        self.fixed_flux = self.image in ("softmax", "normalized")
        self.model = "flux" if (radio and not self.fixed_flux) else "unit"
        self.has_scale = radio and self.image == "softmax"

    @property
    def n(self):
        return self.penalty.n

    def floored(self, b):
        b = np.asarray(b, float)
        return b if self.image in ("linear", "normalized") else b + FLOOR * b.max()

    def _beta(self, b):
        return b / b.sum() if self.fixed_flux else b / self.reference_flux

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
        if self.fixed_flux:
            s = bf.sum()
            g = g + (gp - (bf / s) @ gp) / s
        else:
            g = g + gp / self.reference_flux
        return r, J, ju, g, float(ju @ r)

    def penalty_hessian(self, b):
        """The penalty's Hessian in pixel flux. For a unit-sum penalty it holds on directions of zero net flux."""
        bf = self.floored(b)
        unit = bf.sum() if self.fixed_flux else self.reference_flux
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


def prior_terms(dp, d2p, dx, d2x):
    """What a nuisance's elementwise prior adds to ``d`` and ``H_jj`` in its fitted coordinate v.

    ``dp, d2p``: derivatives of -ln p at x; ``dx, d2x``: derivatives of x(v). No Jacobian term. The
    bend of the map, max(0, dp d2x), is no width of the prior, and the curvature is never negative.
    A prior flat in v (a LogUniform fitted in ln x) is left out of J, so is not passed here. Scoring passes
    none yet: the only nuisance a run fits is cal.flux, and scoring refuses any other.
    """
    c = d2p * dx**2 + dp * d2x - max(0.0, dp * d2x)
    return float(dp * dx), float(c) if np.isfinite(c) and c > 0.0 else 0.0


def nuisance_z(v, d_data, h_data, box, prior=(0.0, 0.0)):
    """z of one nuisance in its coordinate v, from the data's gradient and Gauss-Newton curvature."""
    d, h = d_data + prior[0], h_data + prior[1]
    return float((v - np.clip(v - d / h, *box)) * np.sqrt(h))


def closure_null(problem, b):
    """Level 1 (c): a sample of a fitted closure phase has model |V| below ``NULL_V`` of the dataset's largest.

    False for radio data, and V^2 alone says nothing. The checker's data carry no flags, so every closure phase
    in them is fitted. An amplitude that is not a number counts as a null.
    """
    data = problem.response.data
    if data.kind != "oi":
        return False
    amplitude = np.abs(problem.response.visibility(np.asarray(b, float)))
    used = amplitude[np.unique(np.concatenate([data.i1, data.i2, data.i3]).astype(int))]
    return not bool(np.all(used >= NULL_V * amplitude.max()))


def floor_moves_j(problem, b, scale=1.0):
    """Level 1 (d): J at b + 1e-12 max b differs from J at b by more than ``FLOOR_MOVE`` max(1, |J|).

    False for a linear or normalized image, which have no floor: nothing is evaluated at the moved point. A J that is not a
    number counts.
    """
    if problem.image in ("linear", "normalized"):
        return False
    b = np.asarray(b, float)
    here = problem.value(b, scale)
    moved = abs(problem.value(b + FLOOR * b.max(), scale) - here)
    return not bool(moved <= FLOOR_MOVE * max(1.0, abs(here)))


def flux_at_bound(scale, d, h):
    """cal.flux at a bound of its prior, or stepping past one, where virgil's z (no box) can differ. A flag only."""
    v, (lo, hi) = np.log(scale), np.log(FLUX_BOX)
    with np.errstate(divide="ignore", invalid="ignore"):
        to = v - np.float64(d) / h
    return bool(min(v - lo, hi - v) <= EDGE or not lo <= to <= hi)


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
    z_scale, at_bound = None, False
    if problem.has_scale:
        # cal.flux in the criteria's coordinate, ln F, where LogUniform is flat, with the prior's box. virgil's
        # lm, lbfgs and adam fit logit(u), u the CDF position in ln F, with no box. Neither has a prior term and
        # d / sqrt(H) does not depend on the coordinate, so the two z differ only where d / H passes an edge.
        z_scale = nuisance_z(np.log(scale), gu, float(ju @ ju), np.log(FLUX_BOX))
        worst.append(abs(z_scale))
        at_bound = flux_at_bound(scale, gu, float(ju @ ju))
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(d))):
        worst.append(np.nan)
    z_max = float(np.max(worst))
    no_free = problem.image == "linear" and bool(np.all((b == 0.0) & (d > 0.0)))
    return {"z_max": z_max, "z": z, "z_scale": z_scale, "d": d, "H_data": H, "no_free_pixel": no_free, "closure_null": closure_null(problem, b),
            "floor_moves_J": floor_moves_j(problem, b, scale), "flux_at_bound": at_bound}  # fmt: skip


def agrees(checker, reported, rtol=Z_AGREE):
    """H1a: ``|checker - reported| <= rtol max(1, checker)``; a non-finite value only agrees with the same."""
    checker, reported = float(checker), float(reported)
    if not (np.isfinite(checker) and np.isfinite(reported)):
        return (np.isnan(checker) and np.isnan(reported)) or checker == reported
    return abs(checker - reported) <= rtol * max(1.0, abs(checker))


def verdict(z_max, decrement_lower, *, no_free_pixel=False, decrement_upper=None, level=1, non_finite=False, closure_null=False,
            floor_moves_J=False):
    """The criteria's H1a verdict from a report's own numbers. ``decrement_lower=None``: the guard was skipped."""
    bounds = [x for x in (decrement_lower, decrement_upper) if x is not None]
    ok = not non_finite and all(np.isfinite(x) for x in bounds)
    ok &= bool(np.isfinite(z_max) and z_max <= Z_TOL) and not closure_null and not floor_moves_J
    ok &= no_free_pixel if decrement_lower is None else bool(decrement_lower <= GUARD_NATS)
    if level == 2:
        ok &= decrement_upper is not None and bool(decrement_upper <= LEVEL2_NATS)
    return bool(ok)
