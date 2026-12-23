"""The scorer of H1-H4: fixed denominators, no rule scored on an incomplete run, no override."""

import hashlib
import statistics

import numpy as np
from scipy.special import softmax
from scipy.stats import beta

from . import cases, commits, h2
from .cases import ROOT, planned, planned_optima
from .check import reference, report, trials
from .records import read_json, write_json

H1B_DISTANCE = 0.2
H1B_NATS = 0.01  # 2 epsilon: the most J(b) may exceed J(b*)
H3_MAIN = {"n": 81, "allowed": 4}
H3_POLISH = {"n": 60, "allowed": 3}
H4_NATS = 0.01
H4_RUNTIME_RATIO = 3.0


def missing_trials(run, level2=False):
    """The H2 records not yet made; with ``level2``, also the MEM records without their Level 2 report."""
    out = []
    for kind in trials.TYPES:
        path = run.root / "h2" / f"{kind}.json"
        if not path.exists():
            out.append(f"h2/{kind}")
            continue
        for name in read_json(path)["trials"]:
            record = run.root / "h2" / kind / f"{name}.json"
            if not record.exists() or (level2 and h2.lacks_level2(name, read_json(record))):
                out.append(f"h2/{kind}/{name}")
    return out


def missing(run, table, which):
    """The records a run still lacks."""
    manifest = run.manifest
    if which == 1:
        out = [f.name for f in planned(manifest, table) if not run.record_path(f.name).exists()]
        out += [f"rereport/{f.name}" for f in planned(manifest, table, ("baseline",))
                if not run.record_path(f.name, "rereport").exists()]  # fmt: skip
        return out + missing_trials(run)
    out = [f.name for f in planned(manifest, table, ("polish",)) if not run.record_path(f.name).exists()]
    return out + missing_trials(run, level2=True)


def certified(record):
    """Whether the fit itself returned ``certified=True``; anything else counts as uncertified."""
    if record["status"] != "ok":
        return False
    certificate = record["info"].get("certificate") or {}
    return certificate.get("certified") is True


# the method of the polish arm's first fit, as the criteria and the case table name it
POLISH_METHOD = "lbfgsb"

# the guard of a Level 2 report whose point virgil refuses without numbers
REFUSED = "skipped: the point is refused"

# every string virgil's soft-mode guard reports (0dbc62ff)
GUARDS = ("passed", "fired", "skipped: no free pixel", "skipped: a penalty that is not convex",
          "skipped: non-finite Hessian-vector product")  # fmt: skip


def as_checked(raw, converged=None):
    """A ``kkt_report`` record in the checker's terms; an unknown guard string is passed on, to be refused."""
    guard = raw.get("guard") or ""
    z = raw.get("z_max")
    if guard == REFUSED and z is not None and np.isnan(z) and raw.get("decrement_lower") is None \
            and raw.get("decrement_upper") == np.inf:  # no numbers: the checker sees only the refusal  # fmt: skip
        out = {key: raw[key] for key in ("certified", "z_max") if key in raw}
        return out if converged is None else out | {"converged": converged}
    # a key the report lacks stays missing: the check fails it, rather than filling in a default
    keys = ("certified", "level", "path", "z_max", "decrement_lower", "decrement_upper", "guard_convex")
    out = {key: raw[key] for key in keys if key in raw}
    if guard:
        known = guard in GUARDS
        out |= {"guard_skipped": guard.startswith("skipped") if known else guard,
                "non_finite": "non-finite" in guard if known else guard}  # fmt: skip
    if converged is not None:
        out["converged"] = converged
    return out


def check_one(run, table, fit, values, raw, converged, info=None, has_converged=None):
    """H1a on one image: the checker's findings, with its own numbers."""
    problem = h2.problem_of(run, table, fit.dataset, fit.reg, fit.factor, fit.image)
    method = (info or {}).get("method")
    if problem.has_scale and method not in (None, "lm", "lbfgs", "adam"):
        raise ValueError(f"the checker scores cal.flux in ln F, not as {method} fits it")
    image = run_values(values, fit.image, problem.has_scale)
    if raw is None or raw.get("error"):
        reason = "no report" if raw is None else raw["error"]  # no error is a refusal
        return {"failures": [f"the verdict cannot be checked: {reason}"]}, problem, image
    # only the report on a 0.4.2 fit (no ``info``) has no ``converged`` to judge
    has_converged = info is not None if has_converged is None else has_converged
    out = report.check_fit(problem, *image, as_checked(raw, converged), has_converged=has_converged)
    if info is not None:
        own = info.get("certificate") or {}
        if own.get("certified") != raw.get("certified"):
            out["failures"].append(f"fit says certified={own.get('certified')}, kkt_report {raw.get('certified')}")
    return out, problem, image


def run_values(values, image, has_scale):
    """``(b, scale)`` from a fit's saved values; ``has_scale``: the data fit ``cal.flux``, which must be there.

    The checker takes the model to be these pixels at the data's own u, v. It refuses any other fitted
    parameter (a wavelength scale or offset, a north angle) rather than leaving it out without a word.
    """
    modelled = {"log_brightness" if image == "softmax" else "pixels"} | ({"cal.flux"} if has_scale else set())
    if set(values) - modelled:
        raise ValueError(f"the checker does not model the fitted {', '.join(sorted(set(values) - modelled))}")
    if has_scale and "cal.flux" not in values:
        raise ValueError("no fitted cal.flux: the checker will not take the total flux as 1")
    if image == "softmax":
        b = softmax(np.asarray(values["log_brightness"], float).ravel())
        return b, float(values["cal.flux"]) if has_scale else 1.0
    x = np.asarray(values["pixels"], float).ravel()
    return (x**2 if image == "sqrt" else x), 1.0


def check_polished(run, table, fit, record):
    """H1a on a polished image: the Level 2 report against the fit's own verdict, and the Level 1 report."""
    values, info = run.values(fit.name), record["info"]
    method = (record.get("before") or {}).get("method")
    if method != POLISH_METHOD:  # a fault of the runner's, not a failing of virgil's: refused, not scored
        raise ValueError(f"{fit.name}: the fit before newton_polish used method {method!r}, not {POLISH_METHOD!r}")
    second, first = record.get("report_level2"), record.get("report")
    out, _, _ = check_one(run, table, fit, values, second, info.get("converged"), info)
    said = (first or {}).get("converged")
    one, _, _ = check_one(run, table, fit, values, first, said, has_converged=True)
    out["failures"] += [f"Level 1: {what}" for what in one["failures"]]
    out["refused_by_both"] = bool(out.get("refused_by_both") or one.get("refused_by_both"))
    if one.get("listed"):
        out["listed"] = out.get("listed", []) + [f"Level 1: {what}" for what in one["listed"]]
    for raw, level in ((first, 1), (second, 2)):
        got = (raw or {}).get("level", level)  # a refusal without numbers may carry none
        if got != level:
            out["failures"].append(f"the Level {level} report says level {got!r}")
    return out


def to_check(fits):
    """What H1a checks: ``(fit, False)`` for a fit's own report, ``(fit, True)`` for the new one on a 0.4.2 fit."""
    new = [(f, False) for f in fits if f.arm != "baseline"]
    return new + [(f, True) for f in fits if f.arm == "baseline"]


def checked(run, table, fit, rereport):
    """``check_one`` of a recorded fit, saved; None where the fit returned no result.

    A saved check is used again only by the same checker commit on the same record and image.
    """
    record = read_json(run.record_path(fit.name))
    if record["status"] != "ok":
        return None
    used = [run.record_path(fit.name), run.root / "fits" / f"{fit.name}.npz"]
    used += [run.record_path(fit.name, "rereport")] if rereport else []
    key = [commits.git(ROOT, "rev-parse", "HEAD")] + [hashlib.sha256(path.read_bytes()).hexdigest() for path in used]
    path = run.root / "checked" / f"{fit.name}.json"
    if path.exists():
        saved = read_json(path)
        if saved["key"] == key:
            return saved["check"]
    if fit.arm == "polish":
        out = check_polished(run, table, fit, record)
    elif rereport:
        raw = read_json(run.record_path(fit.name, "rereport")).get("report")
        out, _, _ = check_one(run, table, fit, run.values(fit.name), raw, None)
    else:
        out, _, _ = check_one(run, table, fit, run.values(fit.name), record["report"],
                              record["info"].get("converged"), record["info"])  # fmt: skip
    write_json(path, {"key": key, "check": out})
    return out


def per_arm(names):
    """How many of the fits named ``arm.d...`` or ``rereport/...`` fall in each arm and stratum."""
    out = {}
    for name, fit in names:
        key = f"{fit.arm}.d{fit.dataset.data}.{fit.reg}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def h1a(run, table, fits, rereports):
    """Every reported z_max and guard firing reproduced, every verdict recomputed from its numbers."""
    failures, above, path_3, at_bound, cells, listed, excused = {}, [], [], [], {}, {}, []
    weak = weak_cells(run, table)
    for fit, rereport in to_check([*fits, *rereports]):
        name = f"rereport/{fit.name}" if rereport else fit.name
        record = read_json(run.record_path(fit.name))
        out = checked(run, table, fit, rereport)
        if out is None:
            cells[name] = {"status": record["status"]}
            continue
        if out["failures"]:
            failures[name] = out["failures"]
        if out.get("listed"):
            listed[name] = out["listed"]
        if out.get("refused_by_both"):
            excused.append((name, fit))
        raw = read_json(run.record_path(fit.name, "rereport")).get("report") if rereport else record["report"]
        raw = raw or {}
        is_certified = raw.get("certified") is True if rereport else certified(record)
        numbers = {"decrement_lower": out.get("decrement_lower"), "decrement_upper": out.get("decrement_upper")}
        blind = not run.manifest["held_out"] and f"{fit.dataset.name}.{fit.reg}" in weak
        if is_certified and out.get("above_half_nat") and not blind:
            above.append({"fit": name, **numbers})
        if "hutchinson" in (raw.get("path"), (record.get("report_level2") or {}).get("path")):
            path_3.append(name)
        if out.get("flux_at_bound"):
            at_bound.append(name)
        cells[name] = {"status": "ok", "chi2_red_raw": record["chi2_red_raw"], "path": raw.get("path"), **numbers}
    for_ben = [f"H1a: certified, and the decrement is not shown to be below half a nat: {a['fit']}" for a in above]
    for_ben += [f"H1a: path 3 taken: {name}" for name in path_3]
    for_ben += [f"H1a: cal.flux at a bound of its prior (1e-4 or 100 Jy): {name}" for name in at_bound]
    for_ben += [f"H1a: refused by both, the numbers differ: {name}: {'; '.join(what)}" for name, what in listed.items()]
    return {
        "passed": not failures,
        "failures": failures,
        "certified_above_half_nat": above,
        "path_3": path_3,
        "flux_at_bound": at_bound,
        "refused_by_both": listed,
        "excused": per_arm(excused),  # beside the verdict: a pass can rest on many refusals by both
        "for_ben": for_ben,
        "cells": cells,
    }


def h2_score(run):
    """Every trial does what its type requires; the eligible and trial counts."""
    out, failures, for_ben = {}, [], []
    for kind in trials.TYPES:
        entry = read_json(run.root / "h2" / f"{kind}.json")
        bad = [n for n in entry["trials"] if not h2.passes(kind, read_json(run.root / "h2" / kind / f"{n}.json"))]
        out[kind] = {"pool": entry["pool"], "eligible": entry["eligible"], "trials": len(entry["trials"]), "failed": bad}
        failures += [f"{kind}/{n}" for n in bad]
        if not entry["trials"]:
            for_ben.append(f"H2: no eligible optimum for the {kind} trials")
    return {
        "passed": not failures and not for_ben,
        "types": out,
        "failures": failures,
        "for_ben": for_ben,
    }


def bare_score(run, table, fits):
    """The bare optical shapes: each must be refused and reported as not converged. In no H3 stratum and no
    H4 pair. One that does not fails if the checker's own (c) or (d) fires on it, or if it raised, crashed or
    cannot be checked; otherwise it is listed for Ben, and H1a still judges it."""
    out, failed, listed = {}, [], []
    for fit in fits:
        if fit.arm != "bare":
            continue
        record = read_json(run.record_path(fit.name))
        info = record.get("info") or {}
        refused = record["status"] == "ok" and (info.get("certificate") or {}).get("certified") is False
        refused = refused and info.get("converged") is False
        check = checked(run, table, fit, False) or {}  # None: no result to check
        fired = {key: check.get(key) for key in ("closure_null", "floor_moves_J")}
        out[fit.name] = {"status": record["status"], "refused": refused, **fired}
        if refused:
            continue
        if record["status"] != "ok" or None in fired.values() or any(fired.values()):
            failed.append(fit.name)
        else:
            listed.append(fit.name)
    return {
        "passed": not failed,
        "n": len(out),
        "fits": out,
        "failures": failed,
        "listed": listed,
        "for_ben": [f"bare: not refused, though neither (c) nor (d) fires: {name}" for name in listed],
    }


def clopper_pearson(k, n, level=0.95):
    a = (1.0 - level) / 2.0
    low = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return [low, high]


def weak_cells(run, table):
    """The cells with no weight that gives chi^2/N = 1 (``cases.weak_cell``)."""
    cells = {path.stem: read_json(path) for path in sorted((run.root / "wd").glob("*.json"))}
    return {name for name, cell in cells.items() if cases.weak_cell(table, cell)}


def h3_score(run, table, fits):
    """Uncertified fits per stratum (data type x regularizer), weights of 0.1 w_D and above.

    The fits of weak cells are counted like the rest; each stratum is shown with and without them. A pilot
    counts no certification in a weak cell, so there a stratum that holds one is not judged.
    """
    counts, converged_wrongly, reported = {}, [], {"at_0.01": {}, "flat": {}}
    weak = weak_cells(run, table)
    pilot = not run.manifest["held_out"]
    for fit in fits:
        if fit.arm not in ("main", "oversampling", "flat"):
            continue
        record = read_json(run.record_path(fit.name))
        key = f"d{fit.dataset.data}.{fit.reg}"
        in_weak = f"{fit.dataset.name}.{fit.reg}" in weak
        ungated = "flat" if fit.arm == "flat" else "at_0.01" if fit.factor < 0.1 else None
        stratum = None
        if not ungated:
            stratum = counts.setdefault(key, {"n": 0, "uncertified": 0, "weak": 0, "weak_uncertified": 0})
            stratum["n"] += 1
            stratum["weak"] += in_weak
        if pilot and in_weak:
            continue
        ok = certified(record)
        if ungated:  # reported, not gated
            entry = reported[ungated].setdefault(key, {"n": 0, "uncertified": 0})
            entry["n"] += 1
            entry["uncertified"] += not ok
        if fit.arm == "flat":
            continue
        if not ok and record["status"] == "ok" and record["info"].get("converged") is not False:
            converged_wrongly.append(fit.name)
        if stratum:
            stratum["uncertified"] += not ok
            stratum["weak_uncertified"] += in_weak and not ok
    strata = {}
    for key, s in sorted(counts.items()):
        n, weak_n = s["n"], s["weak"]
        k = None if pilot and weak_n else s["uncertified"]
        strata[key] = {
            "n": n,
            "uncertified": k,
            "interval_95": None if k is None else clopper_pearson(k, n),
            "weak": weak_n,
            "without_weak": {"n": n - weak_n, "uncertified": s["uncertified"] - s["weak_uncertified"]},
            "passed": None if k is None else n == H3_MAIN["n"] and k <= H3_MAIN["allowed"],
        }
    complete = len(strata) == 4 * len(cases.regularizers(table))
    verdicts = [s["passed"] for s in strata.values()]
    if not complete or converged_wrongly or False in verdicts:
        passed = False
    else:
        passed = None if None in verdicts else True
    return {
        "passed": passed,
        "strata": strata,
        "uncertified_reporting_converged": converged_wrongly,
        "reported_at_0.01": dict(sorted(reported["at_0.01"].items())),
        "reported_flat": dict(sorted(reported["flat"].items())),
    }


def h4_score(run, table, fits):
    """No new objective worse than a certified 0.4.2 one, on the main arm's pairs."""
    pairs, worse_radio, worse_oi, unknown, ratios, mismatched = {}, [], [], [], [], []
    disagrees = []  # the criteria gate on virgil's J; the check's own is reported beside it
    weak = set() if run.manifest["held_out"] else weak_cells(run, table)  # a pilot counts none of theirs
    old_failed = []  # 0.4.2 fits that give no pair, though not for being uncertified
    not_counted = 0
    for fit in fits:
        if fit.arm != "baseline":
            continue
        entry = read_json(run.record_path(fit.name, "rereport"))
        old_record, new_record = read_json(run.record_path(fit.name)), read_json(run.record_path(entry["new"]))
        if old_record["status"] != "ok":
            old_failed.append(fit.name)  # no 0.4.2 result, so no pair
            continue
        if f"{fit.dataset.name}.{fit.reg}" in weak:
            not_counted += 1
            continue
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
        ours = entry.get("checker_old_J"), entry.get("checker_new_J")
        theirs = old, new
        if None not in ours + theirs and (ours[1] > ours[0] + H4_NATS) != (theirs[1] > theirs[0] + H4_NATS):
            disagrees.append({"fit": entry["new"], "virgil": theirs, "checker": ours})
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
        "passed": False if worse_radio or unknown or mismatched or worse_oi else
        None if not_counted else not empty,
        "not_counted_in_weak_cells": not_counted,
        "old_fit_failed": old_failed,
        "pairs": {key: len(value) for key, value in sorted(pairs.items())},
        "pair_table": pairs,
        "worse_radio": worse_radio,
        "worse_oi": worse_oi,
        "undetermined": unknown,
        "checker_disagrees": disagrees,
        "not_like_for_like": mismatched,
        "median_runtime_ratio": median,
        "for_ben": for_ben,
    }


def polished_certified(record):
    """``newton_polish`` returned it certified, and both reports say so."""
    said = (record.get(key) or {} for key in ("report", "report_level2"))
    return certified(record) and all(report_.get("certified") is True for report_ in said)


def h2_level2(run):
    """Level 2 on the MEM trials of H2."""
    out, failures, for_ben = {}, [], []
    for kind in trials.TYPES:
        names = [n for n in read_json(run.root / "h2" / f"{kind}.json")["trials"] if ".mem." in n]
        reports = {n: read_json(run.root / "h2" / kind / f"{n}.json") for n in names}
        bad = [n for n in names if not h2.passes_level2(kind, reports[n])]
        out[kind] = {"trials": len(names), "failed": bad}
        if kind != "optimum":  # a trial can fail Level 2 through Level 1 alone, so say where the bound did not
            out[kind]["not_over_the_bound"] = [n for n in names if not h2.over_the_bound(reports[n])]
        failures += [f"{kind}/{n}" for n in bad]
        if not names:
            for_ben.append(f"H2: no MEM trial of the {kind} type for Level 2")
    return {"passed": not failures and not for_ben, "types": out, "failures": failures, "for_ben": for_ben}


def h3_polish(run, table, fits):
    """Polish fits not certified at both levels: gated at 0.01 w_D, reported at 0.1 w_D.

    Weak cells are counted like the rest and shown apart; a pilot counts none of their certifications.
    """
    weak = weak_cells(run, table)
    pilot = not run.manifest["held_out"]
    counts = {factor: {"n": 0, "uncertified": 0, "weak": 0, "weak_uncertified": 0} for factor in (0.01, 0.1)}
    converged_wrongly = []
    for fit in fits:
        record = read_json(run.record_path(fit.name))
        entry = counts[fit.factor]
        in_weak = f"{fit.dataset.name}.{fit.reg}" in weak
        entry["n"] += 1
        entry["weak"] += in_weak
        if pilot and in_weak:
            continue
        ok = polished_certified(record)
        entry["uncertified"] += not ok
        entry["weak_uncertified"] += in_weak and not ok
        if not ok and record["status"] == "ok" and record["info"].get("converged") is not False:
            converged_wrongly.append(fit.name)

    def shown(entry):
        n, weak_n = entry["n"], entry["weak"]
        k = None if pilot and weak_n else entry["uncertified"]
        rest = {"n": n - weak_n, "uncertified": entry["uncertified"] - entry["weak_uncertified"]}
        interval = None if k is None or not n else clopper_pearson(k, n)
        return {"n": n, "failures": k, "interval_95": interval, "weak": weak_n, "without_weak": rest}

    gated = shown(counts[0.01])
    k = gated["failures"]
    passed = None if k is None else gated["n"] == H3_POLISH["n"] and k <= H3_POLISH["allowed"]
    if converged_wrongly or gated["n"] != H3_POLISH["n"]:
        passed = False
    return {
        "passed": passed,
        **gated,
        "reported_at_0.1": shown(counts[0.1]),
        "uncertified_reporting_converged": converged_wrongly,
    }


def h1b_passes(distance, excess):
    """One Level-2-certified fit's H1b; a number that is not one fails."""
    return bool(distance <= H1B_DISTANCE and excess <= H1B_NATS)


def polish_score(run, table, fits):
    """H1b and H1c on the polish arm's radio cells: distances to b* after and before the polish.

    H1b is on the excess of the checker's J over its value at b*, and on the distance with each pixel's larger
    width; the distances with either width alone are recorded beside them.
    """
    weak = set() if run.manifest["held_out"] else weak_cells(run, table)  # a pilot shows none of theirs
    far, excess, at_reference, at_fit, level1 = {}, {}, {}, {}, {}
    for fit in fits:
        record = read_json(run.record_path(fit.name))
        if not fit.dataset.radio or record["status"] != "ok":
            continue
        problem = h2.problem_of(run, table, fit.dataset, fit.reg, fit.factor, fit.image)
        best = reference.reference_optimum(problem)
        with np.load(run.root / "fits" / f"{fit.name}.before.npz") as f:
            b0, _ = run_values({k: f[k] for k in f.files}, fit.image, problem.has_scale)
        level1[fit.name] = {"distance": report.distance(b0, best), "kappa_s": report.kappa_s(problem, b0)}
        level2 = (record.get("report_level2") or {}).get("certified") is True
        if level2 and f"{fit.dataset.name}.{fit.reg}" not in weak:
            b, _ = run_values(run.values(fit.name), fit.image, problem.has_scale)
            far[fit.name] = report.widest_distance(problem, b, best)
            excess[fit.name] = problem.value(b) - problem.value(best.b)
            at_reference[fit.name] = report.distance(b, best)  # recorded, not gated
            at_fit[fit.name] = report.fitted_distance(problem, b, best)  # likewise
    failed = [name for name, d in far.items() if not h1b_passes(d, excess[name])]
    h1b = {"passed": not failed, "distances": far, "excess_J": excess, "failures": failed,
           "distances_sigma_at_reference": at_reference, "distances_sigma_at_fit": at_fit}  # fmt: skip
    return {"H1b": h1b, "H1c": level1}


def w_d_report(run):
    """Each cell's w_D: the flags, and the solves that failed above the best objective. Reported, not gated."""
    cells = {path.stem: read_json(path) for path in sorted((run.root / "wd").glob("*.json"))}
    return {
        "cells": len(cells),
        "failed_solves": {name: cell["failures"] for name, cell in cells.items() if cell["failures"]},
        "flagged": [name for name, cell in cells.items() if cell["flagged"]],
        "fallback": sorted(name for name, cell in cells.items() if cell.get("fallback")),
    }


def score(run, table, which):
    """The results of one run; refused while any record is missing."""
    lacking = missing(run, table, which)
    if lacking:
        raise commits.Refused(f"run {which} is incomplete: {len(lacking)} records missing, e.g. {lacking[:5]}")
    manifest = run.manifest
    out = {"run": which, "manifest": manifest, "selection_only": bool(manifest.get("only")), "w_D": w_d_report(run)}
    if which == 2:
        fits = planned(manifest, table, ("polish",))
        out["H1a"] = h1a(run, table, fits, [])
        out |= polish_score(run, table, fits)
        out["H2_level2"] = h2_level2(run) if planned_optima(manifest, table) else None
        out["H3_polish"] = h3_polish(run, table, fits)
        return finish(run, out, fits, ["H1a", "H1b", "H2_level2", "H3_polish"])
    fits = planned(manifest, table)
    new = [f for f in fits if f.arm != "baseline"]
    out["H1a"] = h1a(run, table, new, [f for f in fits if f.arm == "baseline"])
    optima = planned_optima(manifest, table)
    out["H2"] = h2_score(run) if optima else None
    out["H3"] = h3_score(run, table, fits)
    out["H4"] = h4_score(run, table, fits)
    out["bare"] = bare_score(run, table, fits)
    return finish(run, out, fits, ["H1a", "H2", "H3", "H4", "bare"])


def finish(run, out, fits, rules):
    """What both runs list beside their rules, and the run's verdict."""
    manifest = run.manifest
    out["compiler_aborts"] = [f.name for f in fits if read_json(run.record_path(f.name))["status"] == "compiler-abort"]
    out["for_ben"] = [line for rule in rules for line in (out[rule] or {}).get("for_ben", [])]
    out["killed_by_signal"] = {}
    for fit in fits:
        status = read_json(run.record_path(fit.name))["status"]
        if status in ("killed", "crash"):  # beside the compiler's aborts
            out["killed_by_signal"][fit.name] = status
    # every cell with no root; its fits are scored like any other
    for cell in sorted({*out["w_D"]["flagged"], *out["w_D"]["fallback"]}):
        used = [f.name for f in fits if f"{f.dataset.name}.{f.reg}" == cell]
        what = "the fallback weight" if cell in out["w_D"]["fallback"] else "no root for the weight"
        out["for_ben"].append(f"w_D: {what} in {cell}, used by {', '.join(used)}")
    # A pilot is never evidence for H1-H4.
    out["passed"] = all((out[rule] or {}).get("passed") for rule in rules) if manifest["held_out"] else None
    return out


def summary(result):
    lines = [f"run {result['run']}: passed={result['passed']}"]
    for rule in ("H1a", "H1b", "H2", "H2_level2", "H3", "H3_polish", "H4", "bare"):
        if result.get(rule):
            verdict = {True: "passed", False: "not passed", None: "not judged"}[result[rule]["passed"]]
            lines.append(f"  {rule}: {verdict}")
    wd = result["w_D"]
    lines.append(
        f"  w_D: {sum(wd['failed_solves'].values())} failed solves above the best objective, "
        f"in {len(wd['failed_solves'])} of {wd['cells']} cells; {len(wd['flagged'])} cells flagged"
    )
    for key, s in (result.get("H3") or {}).get("strata", {}).items():
        rest = s["without_weak"]
        whole = "not counted" if s["uncertified"] is None else f"{s['n'] - s['uncertified']} of {s['n']} certified"
        lines.append(
            f"  H3 {key}: {whole}; without its {s['weak']} fits in weak cells, "
            f"{rest['n'] - rest['uncertified']} of {rest['n']}"
        )
    polished = result.get("H3_polish")
    if polished:
        k, rest = polished["failures"], polished["without_weak"]
        whole = "not counted" if k is None else f"{polished['n'] - k} of {polished['n']} certified"
        lines.append(f"  H3 polish at 0.01 w_D: {whole}; without its {polished['weak']} fits in weak cells, "
                     f"{rest['n'] - rest['uncertified']} of {rest['n']}")  # fmt: skip
    away = [t for kind, t in (result.get("H2_level2") or {}).get("types", {}).items() if kind != "optimum"]
    if away:
        total = sum(t["trials"] for t in away)
        over = total - sum(len(t["not_over_the_bound"]) for t in away)
        lines.append(f"  H2 Level 2 away from b*: {over} of {total} MEM trials over the decrement bound (not gated)")
    for name, count in (result.get("H1a") or {}).get("excused", {}).items():
        lines.append(f"  H1a excused, refused by both: {count} in {name}")
    lines += [f"  compiler abort, counted as uncertified: {name}" for name in result.get("compiler_aborts", [])]
    for name, status in result.get("killed_by_signal", {}).items():
        lines.append(f"  ended by a signal ({status}), counted as uncertified: {name}")
    names = (result.get("H4") or {}).get("old_fit_failed")
    if names:
        lines.append(f"  H4: {len(names)} 0.4.2 fits give no pair because the fit failed: {', '.join(names)}")
    lines += [f"  for Ben: {line}" for line in result["for_ben"]]
    return "\n".join(lines)
