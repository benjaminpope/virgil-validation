"""H1 on one fit: the checker's numbers beside the reported ones.

A report is ``{"certified", "converged", "level", "path", "z_max", "guard_skipped",
"non_finite", "decrement_lower", "decrement_upper"}``; a missing ``converged`` is not judged
(the new ``kkt_report`` of a 0.4.2 fit). ``certified`` and ``converged`` must be booleans, and a
report without a ``z_max`` fails. On path 3 (Hutchinson) ``z_max`` is not reproduced, and
``z_checked`` is False.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigvalsh

from .certificate import GUARD_NATS, LEVEL2_NATS, agrees, certificate, verdict
from .decrement import decrement
from .reference import mem_factor

FIRING_RTOL = 1e-6


def check_fit(problem, b, scale, report):
    """The checker's ``z_max`` and exact decrement, the verdict of the reported numbers, and what H1a finds wrong."""
    b = np.asarray(b, float)
    cert = certificate(problem, b, scale)
    failures = []
    exact = None
    if np.isfinite(cert["z_max"]):
        H, g = problem.model_system(b, scale)
        exact = decrement(H, g, b, problem.fixed_flux)

    path = report.get("path")
    reported_z = report.get("z_max")
    z_checked = reported_z is not None and path != "hutchinson"
    if reported_z is None:
        failures.append("no z_max reported")
    elif z_checked and not agrees(cert["z_max"], reported_z):
        failures.append(f"z_max: checker {cert['z_max']:.9g}, reported {float(reported_z):.9g}")

    low = report.get("decrement_lower")
    skipped = bool(report.get("guard_skipped"))
    if skipped:
        low = None
    if low is not None and np.isfinite(low) and low > GUARD_NATS:
        # correct only if the checker has a feasible point at least as good (the dual bound does not count)
        if exact is None or not exact.lower >= low * (1.0 - FIRING_RTOL):
            found = None if exact is None else exact.lower
            failures.append(f"guard: reported lower bound {low:.9g}, checker's best feasible point gives {found}")

    level = int(report.get("level", 1))
    upper = report.get("decrement_upper")
    expected = low is not None or skipped  # a report with neither number cannot certify
    ours = expected and verdict(
        np.nan if reported_z is None else float(reported_z),
        low,
        no_free_pixel=cert["no_free_pixel"],
        decrement_upper=upper,
        level=level,
        non_finite=bool(report.get("non_finite")),
    )
    # a Level 2 bound that certifies, beaten by a feasible point of the checker's
    if upper is not None and np.isfinite(upper) and exact is not None:
        if exact.lower > LEVEL2_NATS and exact.lower > upper * (1.0 + FIRING_RTOL):
            failures.append(f"decrement_upper {upper:.9g} is below a feasible point's {exact.lower:.9g}")
    for key in ("certified", "converged"):
        if key in report and not (isinstance(report[key], (bool, np.bool_)) and bool(report[key]) == ours):
            failures.append(f"{key} reported {report[key]!r}, the numbers give {ours}")

    return {
        "z_max": cert["z_max"],
        "z_checked": bool(z_checked),
        "verdict_from_report": bool(ours),
        "no_free_pixel": cert["no_free_pixel"],
        "decrement_lower": None if exact is None else exact.lower,
        "decrement_upper": None if exact is None else exact.upper,
        "above_half_nat": bool(exact is not None and exact.lower > GUARD_NATS),
        # not a rule of the criteria: a lower bound above the dual bound, at any size
        "lower_bound_overstated": bool(
            exact is not None and low is not None and low > exact.upper * (1.0 + FIRING_RTOL) + 1e-9
        ),
        "failures": failures,
    }


def kappa_s(problem, b):
    """H1c: the condition number of ``D^-1/2 H D^-1/2`` on the free pixels, ``D = diag(H^d)``.

    For MEM the smallest eigenvalue comes from the largest of the inverse, ``D^1/2 X M^-1 X D^1/2``:
    taken directly it is lost to round-off.
    """
    H, _ = problem.model_system(b)
    cert = certificate(problem, b)
    free = ~((b == 0.0) & (cert["d"] > 0.0))
    d = np.sqrt(cert["H_data"][free])
    w = eigvalsh(H[np.ix_(free, free)] / np.outer(d, d))
    if problem.penalty.kind != "mem" or not free.all():
        return float(w[-1] / w[0])
    x, M = mem_factor(problem, b)
    inverse = cho_solve(cho_factor(M, check_finite=False), np.diag(x * d))
    inverse = (x * d)[:, None] * inverse
    return float(w[-1] * eigvalsh(0.5 * (inverse + inverse.T))[-1])


def distance(b, reference):
    """H1b and H1c: ``max |b - b*| / sigma``; infinite for any change off the face of b*, which has no width."""
    off = ~np.isfinite(reference.sigma)
    if np.any(b[off] != reference.b[off]):
        return float(np.inf)
    return float(np.max(np.abs(b - reference.b) / reference.sigma))
