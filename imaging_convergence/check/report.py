"""H1 on one fit: the checker's numbers beside the reported ones.

A report is ``{"certified", "converged", "level", "path", "z_max", "guard_skipped",
"non_finite", "decrement_lower", "decrement_upper", "guard_convex"}``, every key present (a bound may be None).
Only the new ``kkt_report`` of a 0.4.2 fit has no ``converged``, and the caller says so.
``certified``, ``converged`` and the two flags must be booleans, ``path`` and ``level`` known values, a bound
not negative, and a report without a ``z_max`` fails. ``guard_convex`` is False on a unit-sum image, True on any
other, and None where the guard is skipped. Path 3
(Hutchinson) is allowed only above 1024 coordinates and data rows; there ``z_max`` is not
reproduced, and ``z_checked`` is False.

Numbers must agree on every fit but one kind (Ben, 2026-12-23, narrowed): virgil refuses it (``certified`` and
``converged`` are False) and the checker's **own** image is on a closure null or has a J that the pixel floor
moves, Level 1 (c) and (d). There differences in z_max, the guard and the decrement bounds are ``listed``, not
failures. A malformed or self-contradicting report fails either way. Where the floor moves J by more than half a
nat virgil gives no numbers at all, only its refusal and a ``z_max`` of NaN; that report is accepted only where the
checker's own floor moves J by more than that.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigvalsh

from .certificate import GUARD_NATS, LEVEL2_NATS, agrees, certificate, verdict
from .decrement import Unconverged, decrement, free_total
from .reference import mem_factor, widths

FIRING_RTOL = 1e-6
EXACT_UP_TO = 1024  # paths 1 and 2: min(coordinates, data rows)
PATHS = ("linear", "exact", "hutchinson")
KEYS = ("certified", "level", "path", "z_max", "guard_skipped", "non_finite", "decrement_lower", "decrement_upper", "guard_convex")


# what a report carries beside its verdict and z_max
NUMBERS = ("level", "path", "guard_skipped", "non_finite", "decrement_lower", "decrement_upper", "guard_convex")


def check_fit(problem, b, scale, report, has_converged=True):
    """The checker's ``z_max`` and exact decrement, the verdict of the reported numbers, and what H1a finds wrong."""
    b = np.asarray(b, float)
    cert = certificate(problem, b, scale)
    keys = KEYS + (("converged",) if has_converged else ())
    lacking = [k for k in keys if k not in report]
    failures = [f"the report lacks {', '.join(lacking)}"] if lacking else []
    differences = []  # between the checker's numbers and the reported ones
    exact, unsettled, feasible = None, None, None
    if np.isfinite(cert["z_max"]):
        H, g, parts = problem.model_parts(b, scale)
        try:
            exact = decrement(H, g, b, problem.fixed_flux, parts)
            feasible = exact.lower
        except Unconverged as err:
            unsettled, feasible = str(err), err.lower

    path = report.get("path")
    if "path" in report and path not in PATHS:
        failures.append(f"path reported {path!r}")
    for key in ("guard_skipped", "non_finite"):
        if key in report and not isinstance(report[key], (bool, np.bool_)):
            failures.append(f"{key} reported {report[key]!r}")
    for key in ("decrement_lower", "decrement_upper"):
        if report.get(key) is not None and report[key] < 0.0:  # both bound a decrease
            failures.append(f"{key} reported negative: {report[key]!r}")
    if "guard_convex" in report and "guard_skipped" in report:
        convex = report["guard_convex"]
        # the guard leaves a unit-sum image's total free, and virgil says it is not a convex problem there
        wanted = None if report["guard_skipped"] else problem.image != "normalized"
        if not (convex is None if wanted is None else isinstance(convex, (bool, np.bool_)) and convex == wanted):
            failures.append(f"guard_convex reported {convex!r}, expected {wanted}")
    reported_z = report.get("z_max")
    coordinates = b.size + int(problem.has_scale)
    rows = problem.response.residuals(problem.floored(b), problem.model, scale if problem.has_scale else 1.0).size
    hutchinson = path == "hutchinson" and min(coordinates, rows) > EXACT_UP_TO
    if path == "hutchinson" and not hutchinson:
        failures.append(f"path hutchinson with {coordinates} coordinates and {rows} rows")
    z_checked = reported_z is not None and not hutchinson
    if reported_z is None:
        failures.append("no z_max reported")
    elif z_checked and not agrees(cert["z_max"], reported_z):
        differences.append(f"z_max: checker {cert['z_max']:.9g}, reported {float(reported_z):.9g}")

    low = report.get("decrement_lower")
    skipped = bool(report.get("guard_skipped"))
    if skipped:
        low = None
    if low is not None and np.isfinite(low) and low > GUARD_NATS:
        # correct only if the checker has a feasible point at least as good (the dual bound does not count)
        if problem.image == "normalized" and np.isfinite(cert["z_max"]):
            # virgil's guard leaves a unit-sum image's total free, so any such feasible point serves
            free = free_total(H, g, problem.penalty_gradient(b), b, parts, low * (1.0 - FIRING_RTOL))[0]
            feasible = free if feasible is None else max(feasible, free)
        if feasible is None or not feasible >= low * (1.0 - FIRING_RTOL):
            open_ = exact is not None and exact.upper >= low * (1.0 - FIRING_RTOL)
            what = "guard undecided, re-solve" if open_ else "guard"
            what = f"guard undecided ({unsettled})" if unsettled else what
            differences.append(f"{what}: reported lower bound {low:.9g}, checker's best feasible point gives {feasible}")

    level = report.get("level")
    upper = report.get("decrement_upper")
    expected = low is not None or skipped  # a report with neither number cannot certify
    ours = not lacking and level in (1, 2) and expected and verdict(
        np.nan if reported_z is None else float(reported_z),
        low,
        no_free_pixel=cert["no_free_pixel"],
        decrement_upper=upper,
        level=level,
        non_finite=bool(report.get("non_finite")),
        closure_null=cert["closure_null"],
        floor_moves_J=cert["floor_moves_J"],
    )
    # a Level 2 bound that certifies, beaten by a feasible point of the checker's or by MEM's Newton decrement
    if upper is not None and np.isfinite(upper):
        def beats(x):
            return x is not None and x > LEVEL2_NATS and x > upper * (1.0 + FIRING_RTOL)

        if beats(feasible):
            differences.append(f"decrement_upper {upper:.9g} is below a feasible point's {feasible:.9g}")
        elif level == 2 and problem.penalty.kind == "mem" and not problem.fixed_flux and np.isfinite(cert["z_max"]):
            # Level 2 bounds the decrement without b >= 0, which can exceed every feasible point's
            newton = newton_decrement(problem, b, scale)
            if beats(newton):
                differences.append(f"decrement_upper {upper:.9g} is below the Newton decrement {newton:.9g}")
    if "level" in report and (isinstance(level, (bool, np.bool_)) or level not in (1, 2)):
        failures.append(f"level reported {level!r}")
    for key in ("certified", "converged"):
        if key in report and not (isinstance(report[key], (bool, np.bool_)) and bool(report[key]) == ours):
            failures.append(f"{key} reported {report[key]!r}, the numbers give {ours}")

    refuses = bool(cert["closure_null"] or cert["floor_moves_J"])  # the two cases with ill-defined numbers
    claims = [report.get(key) for key in ("certified", "converged") if key in keys]
    both = refuses and all(isinstance(c, (bool, np.bool_)) and not c for c in claims)
    shift = abs(problem.value(problem.floored(b), scale) - problem.value(b, scale))
    no_z = reported_z is not None and np.isnan(reported_z)
    if shift > GUARD_NATS and no_z and not any(key in report for key in NUMBERS):  # virgil's refusal at the floor
        failures = [f"{key} reported {report.get(key)!r}, the numbers give False" for key in ("certified", "converged")
                    if key in keys and not (isinstance(report.get(key), (bool, np.bool_)) and not report[key])]  # fmt: skip
        differences = [f"virgil gave no numbers: the pixel floor moves J by {shift:.3g} nats"]
        ours, z_checked, both = False, False, not failures
    if not both:
        failures += differences

    return {
        "refused_by_both": both,
        "listed": differences if both else [],
        "z_max": cert["z_max"],
        "z_checked": bool(z_checked),
        "verdict_from_report": bool(ours),
        "no_free_pixel": cert["no_free_pixel"],
        "closure_null": cert["closure_null"],
        "floor_moves_J": cert["floor_moves_J"],
        "flux_at_bound": cert["flux_at_bound"],
        "decrement_lower": None if exact is None else exact.lower,
        "decrement_upper": None if exact is None else exact.upper,
        "decrement_feasible": feasible,  # a feasible point's decrease, settled or not
        # by the upper bound: a fit is listed unless the decrement is shown to be below
        "above_half_nat": bool(unsettled is not None or (exact is not None and exact.upper > GUARD_NATS)),
        "decrement_unsettled": unsettled,
        # not a rule of the criteria: a lower bound above the dual bound, at any size
        "lower_bound_overstated": bool(
            exact is not None and low is not None and low > exact.upper * (1.0 + FIRING_RTOL) + 1e-9
        ),
        "failures": failures,
    }


def newton_decrement(problem, b, scale=1.0):
    """``g.H^-1.g / 2`` of MEM's pixel block, without the bounds: what Level 2 bounds from above."""
    x, M = mem_factor(problem, b)
    q = x * problem.linearize(b, scale)[3]
    return 0.5 * float(q @ cho_solve(cho_factor(M, check_finite=False), q, check_finite=False))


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


def widest_distance(problem, b, reference):
    """H1b: ``max |b - b*| / sigma``, sigma the larger of the marginal widths at b* and at ``b``.

    A pixel off the face of ``b`` has no width there, so the one at b* is used. Any change off the face of b* is
    still infinite: neither may excuse a displacement.
    """
    at_fit = widths(problem, b)
    sigma = np.where(np.isfinite(at_fit), np.maximum(reference.sigma, at_fit), reference.sigma)
    return distance(b, reference._replace(sigma=sigma))


def fitted_distance(problem, b, reference):
    """``max |b - b*| / sigma`` with sigma at the fitted image ``b`` alone, recorded beside H1b."""
    sigma = widths(problem, b)
    on = np.isfinite(sigma) & (sigma > 0.0)
    if np.any(b[~on] != reference.b[~on]):
        return float(np.inf)
    return float(np.max(np.abs(b[on] - reference.b[on]) / sigma[on]))
