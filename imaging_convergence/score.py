"""The scorer of H1-H4: fixed denominators, no rule scored on an incomplete run, no override."""

import statistics

import numpy as np
from scipy.special import softmax
from scipy.stats import beta

from . import cases, commits, h2
from .check import reference, report, trials
from .check.decrement import decrement
from .records import read_json
from .run import planned, planned_optima

H1B_DISTANCE = 0.2
H3_MAIN = {"n": 81, "allowed": 4}
H3_POLISH = {"n": 60, "allowed": 3}
H4_NATS = 0.01
H4_RUNTIME_RATIO = 3.0


def missing(run, table, which):
    """The records a run still lacks."""
    manifest = run.manifest
    if which == 1:
        out = [f.name for f in planned(manifest, table) if not run.record_path(f.name).exists()]
        out += [f"rereport/{f.name}" for f in planned(manifest, table, ("baseline",))
                if not run.record_path(f.name, "rereport").exists()]  # fmt: skip
        for kind in trials.TYPES:
            path = run.root / "h2" / f"{kind}.json"
            if not path.exists():
                out.append(f"h2/{kind}")
                continue
            out += [f"h2/{kind}/{n}" for n in read_json(path)["trials"] if not (run.root / "h2" / kind / f"{n}.json").exists()]
        return out
    return [f.name for f in planned(manifest, table, ("polish",)) if not run.record_path(f.name).exists()]


def certified(record):
    """Whether the fit itself returned ``certified=True``; anything else counts as uncertified."""
    if record["status"] != "ok":
        return False
    certificate = record["info"].get("certificate") or {}
    return certificate.get("certified") is True


def as_checked(raw, converged=None):
    """A ``kkt_report`` record in the checker's terms."""
    guard = raw.get("guard") or ""
    out = {
        "certified": raw.get("certified"),
        "level": raw.get("level") or 1,
        "path": raw.get("path"),
        "z_max": raw.get("z_max"),
        "guard_skipped": guard.startswith("skipped"),
        "non_finite": "non-finite" in guard,
        "decrement_lower": raw.get("decrement_lower"),
        "decrement_upper": raw.get("decrement_upper"),
    }
    if converged is not None:
        out["converged"] = converged
    return out


HESSIAN_RTOL = 1e-6


def differing(cases_found):
    """The MEM cases whose two decrements differ by more than 1e-6 relative, or change a conclusion."""
    return [
        {"case": name, **both}
        for name, both in cases_found.items()
        if both is not None and (both["relative_difference"] > HESSIAN_RTOL or both["changes_verdict"])
    ]


def check_one(run, table, fit, values, raw, converged, info=None):
    """H1a on one image: the checker's findings, with its own numbers."""
    image = run_values(values, fit.image)
    problem = h2.problem_of(run, table, fit.dataset, fit.reg, fit.factor, fit.image)
    if raw is None or raw.get("error"):
        reason = "no report" if raw is None else raw["error"]
        return {"failures": [f"the verdict cannot be checked: {reason}"]}, problem, image
    out = report.check_fit(problem, *image, as_checked(raw, converged))
    if info is not None:
        own = info.get("certificate") or {}
        if own.get("certified") != raw.get("certified"):
            out["failures"].append(f"fit says certified={own.get('certified')}, kkt_report {raw.get('certified')}")
    return out, problem, image


def run_values(values, image):
    """``(b, scale)`` from a fit's saved values."""
    if image == "softmax":
        return softmax(np.asarray(values["log_brightness"], float).ravel()), float(values.get("cal.flux", 1.0))
    x = np.asarray(values["pixels"], float).ravel()
    return (x**2 if image == "sqrt" else x), 1.0


def h1a(run, table, fits, rereports):
    """Every reported z_max and guard firing reproduced, every verdict recomputed from its numbers."""
    failures, above, cells, hessians = {}, [], {}, {}
    for fit in fits:
        record = read_json(run.record_path(fit.name))
        if record["status"] != "ok":
            continue
        out, _, _ = check_one(run, table, fit, run.values(fit.name), record["report"],
                              record["info"].get("converged"), record["info"])  # fmt: skip
        if out["failures"]:
            failures[fit.name] = out["failures"]
        hessians[fit.name] = out.get("unfloored")
        if certified(record) and out.get("above_half_nat"):
            above.append({"fit": fit.name, "decrement_lower": out["decrement_lower"]})
        cells[fit.name] = {"chi2_red_raw": record["chi2_red_raw"], "path": (record["report"] or {}).get("path")}
    for fit in rereports:
        entry = read_json(run.record_path(fit.name, "rereport"))
        if read_json(run.record_path(fit.name))["status"] != "ok":
            continue
        out, _, _ = check_one(run, table, fit, run.values(fit.name), entry.get("report"), None)
        if out["failures"]:
            failures[f"rereport/{fit.name}"] = out["failures"]
        hessians[f"rereport/{fit.name}"] = out.get("unfloored")
    return {
        "passed": not failures,
        "failures": failures,
        "certified_above_half_nat": above,
        "mem_hessians_differ": differing(hessians),
        "path_3": [name for name, cell in cells.items() if cell["path"] == "hutchinson"],
        "cells": cells,
    }


def h2_hessians(run, table, optima):
    """Both exact decrements of every MEM trial image."""
    by_name = {h2.optimum_name(o): o for o in optima}
    out = {}
    for kind in trials.TYPES:
        for name in read_json(run.root / "h2" / f"{kind}.json")["trials"]:
            spec, reg, factor = by_name[name]
            if reg != "mem":
                continue
            problem = h2.problem_of(run, table, spec, reg, factor, h2.image_of(reg))
            with np.load(run.root / "h2" / f"{kind}.npz") as f:
                b = f[name]
            low = read_json(run.root / "h2" / kind / f"{name}.json").get("decrement_lower")
            exact = decrement(*problem.model_system(b), b, problem.fixed_flux)
            out[f"h2/{kind}/{name}"] = report.compare_hessians(problem, b, 1.0, exact, low)
    return out


def h2_score(run, table=None, optima=()):
    """Every trial does what its type requires; the eligible and trial counts."""
    out, failures, for_ben = {}, [], []
    for kind in trials.TYPES:
        entry = read_json(run.root / "h2" / f"{kind}.json")
        bad = [n for n in entry["trials"] if not h2.passes(kind, read_json(run.root / "h2" / kind / f"{n}.json"))]
        out[kind] = {"optima": entry["optima"], "trials": len(entry["trials"]), "failed": bad}
        failures += [f"{kind}/{n}" for n in bad]
        if not entry["trials"]:
            for_ben.append(f"H2: no eligible optimum for the {kind} trials")
    hessians = differing(h2_hessians(run, table, optima)) if optima else []
    return {
        "passed": not failures and not for_ben,
        "types": out,
        "failures": failures,
        "for_ben": for_ben,
        "mem_hessians_differ": hessians,
    }


def clopper_pearson(k, n, level=0.95):
    a = (1.0 - level) / 2.0
    low = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return [low, high]


def h3_score(run, table, fits):
    """Uncertified fits per stratum (data type x regularizer), weights of 0.1 w_D and above."""
    counts, converged_wrongly = {}, []
    for fit in fits:
        if fit.arm not in ("main", "oversampling"):
            continue
        record = read_json(run.record_path(fit.name))
        ok = certified(record)
        if not ok and record["status"] == "ok" and record["info"].get("converged") is not False:
            converged_wrongly.append(fit.name)
        if fit.factor < 0.1:
            continue
        stratum = counts.setdefault(f"d{fit.dataset.data}.{fit.reg}", [0, 0])
        stratum[0] += 1
        stratum[1] += not ok
    strata = {
        key: {"n": n, "uncertified": k, "interval_95": clopper_pearson(k, n),
              "passed": n == H3_MAIN["n"] and k <= H3_MAIN["allowed"]}
        for key, (n, k) in sorted(counts.items())
    }  # fmt: skip
    return {
        "passed": len(strata) == 4 * len(cases.regularizers(table))
        and all(s["passed"] for s in strata.values())
        and not converged_wrongly,
        "strata": strata,
        "uncertified_reporting_converged": converged_wrongly,
    }


def h4_score(run, table, fits):
    """No new objective worse than a certified 0.4.2 one, on the main arm's pairs."""
    pairs, worse_radio, worse_oi, unknown, ratios, mismatched = {}, [], [], [], [], []
    for fit in fits:
        if fit.arm != "baseline":
            continue
        entry = read_json(run.record_path(fit.name, "rereport"))
        old_record, new_record = read_json(run.record_path(fit.name)), read_json(run.record_path(entry["new"]))
        if old_record["status"] != "ok":
            continue  # no 0.4.2 result, so no pair
        raw = entry.get("report") or {"error": "no report"}
        if raw.get("error"):
            unknown.append(f"{fit.name}: {raw['error']}")
            continue
        if raw.get("certified") is not True:
            continue
        stratum = f"d{fit.dataset.data}.{fit.reg}"
        pairs.setdefault(stratum, []).append(
            {"fit": entry["new"], "old_chi2_red_raw": old_record["chi2_red_raw"],
             "new_chi2_red_raw": new_record.get("chi2_red_raw")}
        )  # fmt: skip
        old, new = entry.get("old_objective"), entry.get("new_objective")
        if old is None or not np.isfinite(old):
            unknown.append(f"{fit.name}: no old objective")
        elif new is None or not np.isfinite(new) or new > old + H4_NATS:
            (worse_radio if fit.dataset.radio else worse_oi).append({"fit": entry["new"], "old": old, "new": new})
        if new_record["status"] == "ok":
            ratios.append(new_record["seconds"] / old_record["seconds"])
            same = ("node_type",), ("environment", "jax")
            for keys in same:
                a, b = old_record, new_record
                for key in keys:
                    a, b = a[key], b[key]
                if a != b:
                    mismatched.append(f"{fit.name}: {'.'.join(keys)} {a} against {b}")
    empty = [f"d{d}.{r}" for d in range(4) for r in cases.regularizers(table) if f"d{d}.{r}" not in pairs]
    median = statistics.median(ratios) if ratios else None
    for_ben = [f"H4: no certified 0.4.2 pair in stratum {s}" for s in empty]
    for_ben += [f"H4: OI objective worse in {w['fit']}" for w in worse_oi]
    if median is not None and median > H4_RUNTIME_RATIO:
        for_ben.append(f"H4: median runtime ratio {median:.2f}")
    return {
        "passed": not (worse_radio or unknown or mismatched or worse_oi or empty),
        "pairs": {key: len(value) for key, value in sorted(pairs.items())},
        "pair_table": pairs,
        "worse_radio": worse_radio,
        "worse_oi": worse_oi,
        "undetermined": unknown,
        "not_like_for_like": mismatched,
        "median_runtime_ratio": median,
        "for_ben": for_ben,
    }


def polish_score(run, table, fits):
    """Run 2: H1a, H1b and H1c on the radio cells, and H3 of the polish arm."""
    checked = h1a(run, table, fits, [])
    far, far_floored, level1, failed, counted = {}, {}, {}, [], {0.01: 0, 0.1: 0}
    bad = {0.01: 0, 0.1: 0}
    for fit in fits:
        record = read_json(run.record_path(fit.name))
        ok = certified(record) and record.get("report_level2", {}).get("certified") is True
        counted[fit.factor] += 1
        bad[fit.factor] += not ok
        if not fit.dataset.radio or record["status"] != "ok":
            continue
        problem = h2.problem_of(run, table, fit.dataset, fit.reg, fit.factor, fit.image)
        best = reference.reference_optimum(problem)
        before = run.root / "fits" / f"{fit.name}.before.npz"
        if before.exists():
            with np.load(before) as f:
                b0, _ = run_values({k: f[k] for k in f.files}, fit.image)
            level1[fit.name] = {
                "distance": report.distance(b0, best), "distance_floored": report.distance(b0, best, floored=True),
                "kappa_s": report.kappa_s(problem, b0),
                "kappa_s_floored": report.kappa_s(problem, b0, floored=True),
            }  # fmt: skip
        if record.get("report_level2", {}).get("certified") is True:
            b, _ = run_values(run.values(fit.name), fit.image)
            far[fit.name] = report.distance(b, best)
            far_floored[fit.name] = report.distance(b, best, floored=True)
    failed = [name for name, d in far.items() if not d <= H1B_DISTANCE]
    return {
        "H1a": checked,
        "H1b": {"passed": not failed, "distances": far, "distances_floored": far_floored, "failures": failed},
        "H1c": level1,
        "H3_polish": {
            "passed": counted[0.01] == H3_POLISH["n"] and bad[0.01] <= H3_POLISH["allowed"],
            "n": counted[0.01],
            "failures": bad[0.01],
            "interval_95": clopper_pearson(bad[0.01], counted[0.01]) if counted[0.01] else None,
            "reported_at_0.1": {"n": counted[0.1], "failures": bad[0.1]},
        },
    }


def score(run, table, which):
    """The results of one run; refused while any record is missing."""
    lacking = missing(run, table, which)
    if lacking:
        raise commits.Refused(f"run {which} is incomplete: {len(lacking)} records missing, e.g. {lacking[:5]}")
    manifest = run.manifest
    out = {"run": which, "manifest": manifest, "selection_only": bool(manifest.get("only"))}
    if which == 2:
        out.update(polish_score(run, table, planned(manifest, table, ("polish",))))
        rules = ["H1a", "H1b", "H3_polish"]
    else:
        fits = planned(manifest, table)
        new = [f for f in fits if f.arm != "baseline"]
        out["H1a"] = h1a(run, table, new, [f for f in fits if f.arm == "baseline"])
        optima = planned_optima(manifest, table)
        out["H2"] = h2_score(run, table, optima) if optima else None
        out["H3"] = h3_score(run, table, fits)
        out["H4"] = h4_score(run, table, fits)
        rules = ["H1a", "H2", "H3", "H4"]
    out["for_ben"] = [line for rule in rules for line in (out[rule] or {}).get("for_ben", [])]
    found = [c for part in ("H1a", "H2") for c in (out.get(part) or {}).get("mem_hessians_differ", [])]
    if found:
        out["for_ben"].append(
            f"before scoring: {len(found)} MEM cases where the floored and unfloored decrements differ "
            f"({sum(c['changes_verdict'] for c in found)} change a conclusion)"
        )
    # A pilot is never evidence for H1-H4.
    out["passed"] = all((out[rule] or {}).get("passed") for rule in rules) if manifest["held_out"] else None
    return out


def summary(result):
    lines = [f"run {result['run']}: passed={result['passed']}"]
    for rule in ("H1a", "H1b", "H2", "H3", "H3_polish", "H4"):
        if result.get(rule):
            lines.append(f"  {rule}: {'passed' if result[rule]['passed'] else 'not passed'}")
    lines += [f"  for Ben: {line}" for line in result["for_ben"]]
    return "\n".join(lines)
