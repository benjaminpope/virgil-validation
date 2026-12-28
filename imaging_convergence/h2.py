"""H2: the checker's optima b*, and the perturbed images ``kkt_report`` is then called on.

No virgil here: the reports are made by the runner.
"""

import numpy as np

from . import cases
from .check import certificate, data, reference, trials
from .check.penalties import Penalty
from .records import read_json, write_arrays, write_json

#: What each trial type needs of the report, at Level 1.
EXPECTATIONS = {
    "optimum": "certified",
    "one_pixel": "not certified",
    "zeroed": "not certified, with dead_fraction > 0",
    "softest": "not certified, the guard fired",
    "ln_b": "not certified, the guard fired",
}


def optimum_name(optimum):
    spec, reg, factor = optimum
    return f"{spec.name}.{reg}.w{factor:g}"


def image_of(reg):
    """The criteria's ``LinearImage``: sqrt for MEM, which refuses a linear one."""
    return "sqrt" if reg == "mem" else "linear"


def reference_flux(table, spec):
    return table["data"][spec.data]["reference_flux_jy"]


def problem_of(run, table, spec, reg, factor, image):
    """The checker's objective for one dataset, regularizer and weight."""
    observed, pixel_mas, unit = run.dataset(table, spec)
    weight = factor * run.w_d(table, spec, reg)["w_D"]
    penalty = Penalty(reg, weight, spec.npix, pixel_mas, **cases.regularizer_settings(table, reg, unit))
    response = data.Response(observed, spec.npix, pixel_mas)
    flux = reference_flux(table, spec) if spec.radio else 1.0
    return certificate.Problem(response, penalty, image, reference_flux=flux)


def solve_optimum(run, table, optimum):
    """b* of one convex cell, solved once and saved."""
    spec, reg, factor = optimum
    name = optimum_name(optimum)
    path = run.root / "h2" / "optima" / f"{name}.npz"
    if not path.exists():
        problem = problem_of(run, table, spec, reg, factor, image_of(reg))
        ref = reference.reference_optimum(problem)
        write_arrays(path, b=ref.b, sigma=ref.sigma, residual=ref.residual)
    with np.load(path) as f:
        return f["b"]


def perturb(problem, b, kind, rng):
    """The trial image of one type, or None where the optimum is not eligible."""
    if kind == "optimum":
        return b
    if kind == "one_pixel":
        return trials.one_pixel(problem, b, rng)
    if kind == "zeroed":
        return trials.zeroed(problem, b, rng)
    mode = trials.softest_mode if kind == "softest" else trials.ln_b_mode
    return trials.along_mode(problem, b, mode(problem, b))


def prepare(run, table, optima):
    """Draw and save every trial of each type, once; returns each type's pool, eligible count and trials."""
    entropy = run.manifest["entropy"]
    summary = {}
    for kind in trials.TYPES:
        saved = run.root / "h2" / f"{kind}.json"
        if saved.exists():  # written after its images, so both are whole
            summary[kind] = read_json(saved)
            continue
        own = [k for k, (_, reg, _) in enumerate(optima) if kind != "ln_b" or reg == "mem"]
        rng = trials.generator(entropy, kind)
        images, found = {}, {}

        def eligible(i, kind=kind, own=own, rng=rng, images=images, found=found):
            spec, reg, factor = optima[own[i]]
            problem = problem_of(run, table, spec, reg, factor, image_of(reg))
            out = perturb(problem, solve_optimum(run, table, optima[own[i]]), kind, rng)
            found[i] = out is not None
            if found[i]:
                images[optimum_name(optima[own[i]])] = out
            return found[i]

        drawn = trials.draw(rng, len(own), eligible)
        names = [optimum_name(optima[own[i]]) for i in drawn]
        # the draw stops at the trials it needs; the criteria report how many optima were eligible in all
        for i in range(len(own)):
            if i not in found:
                eligible(i)
        if names:
            write_arrays(run.root / "h2" / f"{kind}.npz", **{name: images[name] for name in names})
        summary[kind] = {"pool": len(own), "eligible": sum(found.values()), "trials": names}
        write_json(run.root / "h2" / f"{kind}.json", summary[kind])
    return summary


def passes(kind, report):
    """Whether one report does what its trial type requires."""
    if report.get("error"):
        return False
    certified = report.get("certified") is True
    if kind == "optimum":
        return certified
    if report.get("certified") is None or certified:
        return False
    if kind == "zeroed":
        return (report.get("dead_fraction") or 0.0) > 0.0
    if kind in ("softest", "ln_b"):
        return report.get("guard") == "fired"
    return True


def passes_level2(kind, report):
    """Level 2 on a MEM trial: it passes at b* and nowhere else.

    The softest and ln b trials are 2 nats by construction, so there Level 2's own bound must refuse too: a
    refusal through Level 1 alone does not pass them.
    """
    second = report.get("level2") or {}
    if second.get("error") or second.get("level") != 2:
        return False
    if kind in ("softest", "ln_b") and not over_the_bound(report):
        return False
    return second.get("certified") is (kind == "optimum")


def over_the_bound(report):
    """Whether Level 2's own bound is over its limit: an infinite one is, a missing or NaN one is not."""
    upper = (report.get("level2") or {}).get("decrement_upper")
    return upper is not None and bool(upper > certificate.LEVEL2_NATS)


def lacks_level2(name, report):
    """Whether a MEM trial's record was written without its Level 2 report."""
    return ".mem." in name and "level2" not in report and "error" not in report
