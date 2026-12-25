"""The pilot's comparison of fit start widths: main-arm fits from each, beside the check's best objective.

Records are in ``starts/``, which H1-H4 never read; a held-out run is refused. ``J`` is the check's
objective throughout, so that a fit and the check's own solve are on one scale.
"""

import numpy as np
from scipy.optimize import minimize

from . import cases, commits, h2
from .check import morozov
from .records import read_json, write_json

FOLDER = "starts"


def widths(table):
    return table["pilot"]["fit_start_widths_units"]


def key(fit, width):
    return f"{fit.name}.fwhm{width:g}"


def at_width(table, width):
    """The case table with the ``moments`` start of another width."""
    return table | {"start": table["start"] | {"fwhm_units": width}}


def refuse_held_out(manifest):
    if manifest["held_out"]:
        raise commits.Refused("a held-out run has one start width: the comparison is the pilot's")


def on_the_objective(problem, b):
    """A radio ``LinearImage`` penalizes ``b / F0``, not the unit-sum image of the w_D solve: minimize its own J."""
    out = minimize(lambda x: (problem.value(x), problem.linearize(x)[3]), b, jac=True, method="L-BFGS-B",
                   bounds=[(0.0, None)] * b.size,
                   options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-13, "gtol": 1e-7})  # fmt: skip
    return out.x


def best(run, table, fit):
    """The check's lowest objective at the fit's weight, over the w_D starts and the compared widths."""
    path = run.root / FOLDER / f"{fit.name}.best.json"
    if not path.exists():
        problem = h2.problem_of(run, table, fit.dataset, fit.reg, fit.factor, fit.image)
        _, pixel_mas, unit = run.dataset(table, fit.dataset)
        solves = {}
        for width in sorted(set(widths(table)) | set(table["morozov"]["start_widths_units"])):
            start = morozov.moments_image(fit.dataset.npix, pixel_mas, width * unit)
            out = morozov.solve(problem.response, problem.penalty, start, table["morozov"]["max_iter"])
            image = out.image
            if fit.dataset.radio and fit.image == "linear":
                image = on_the_objective(problem, image)
            flux = image.sum()  # the total flux of radio data; V^2 and closure phases do not see it
            solves[f"{width:g}"] = {
                "J": problem.value(image, flux),
                "chi2_red": problem.chi2_red(image, flux),
                "converged": out.converged,
            }
        lowest = min(solves.values(), key=lambda s: s["J"] if np.isfinite(s["J"]) else np.inf)
        write_json(path, lowest | {"solves": solves})
    return read_json(path)


def row(run, table, fit, width):
    """One fit from one width, as the report shows it: no verdict in a weak cell (``cases.weak_cell``)."""
    out = {"entropy": run.manifest["entropy"], "fit": fit.name, "width": width, "status": "missing"}
    record_path = run.record_path(key(fit, width), FOLDER)
    best_path = run.root / FOLDER / f"{fit.name}.best.json"
    if best_path.exists():
        lowest = read_json(best_path)
        out |= {"best_J": lowest["J"], "best_chi2_red": lowest["chi2_red"], "best_converged": lowest["converged"]}
    if not record_path.exists():
        return out
    record = read_json(record_path)
    out["status"] = record["status"]
    weights = run.root / "wd" / f"{fit.dataset.name}.{fit.reg}.json"
    weak = weights.exists() and cases.weak_cell(table, read_json(weights))
    if record["status"] == "ok":
        info = record["info"]
        certificate = info.get("certificate") or {}
        out["chi2_red"] = record["chi2_red_raw"]
        if not weak:
            out |= {
                "certified": certificate.get("certified") is True,
                "stalled": info.get("stop") == "stalled",
                "converged": info.get("converged") is True,
            }
        if "best_J" in out:
            out["above_best"] = record["checker_J"] - out["best_J"]
    return out


def report(rows):
    """A Markdown table of the rows, then each width's counts."""
    columns = ["entropy", "fit", "width", "status", "certified", "stalled", "converged", "chi2_red",
               "above_best", "best_J", "best_chi2_red", "best_converged"]  # fmt: skip

    def text(value):
        if isinstance(value, bool):
            return "yes" if value else "no"
        return f"{value:.6g}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(text(r.get(c, "-")) for c in columns) + " |" for r in rows]
    lines.append("")
    for width in sorted({r["width"] for r in rows}):
        own = [r for r in rows if r["width"] == width]
        counts = ", ".join(f"{sum(r.get(c) is True for r in own)} {c}" for c in ("certified", "stalled", "converged"))
        unrun = sum(r["status"] == "missing" for r in own)
        lines.append(f"width {width:g}: of {len(own)} fits, {counts}, {unrun} missing")
    return "\n".join(lines)


def planned_rows(runs, table, planned):
    """The rows of several pilot runs; ``planned(manifest, table, arms)`` is the runner's."""
    out = []
    for run in runs:
        refuse_held_out(run.manifest)
        out += [row(run, table, fit, w) for fit in planned(run.manifest, table, ("main",)) for w in widths(table)]
    return out
