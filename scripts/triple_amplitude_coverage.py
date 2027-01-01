#!/usr/bin/env python
"""Coverage of virgil's two routes to OI_T3 amplitudes: the bispectrum block, and closure phases beside T3AMP
(``design/triple_amplitude_coverage.md``).

    triple_amplitude_coverage.py cells
    triple_amplitude_coverage.py run --seeds practice --virgil-commit SHA --out DIR [--cells 0,5] [--replicates 0:4]
    triple_amplitude_coverage.py aggregate DIR [DIR ...] --seeds heldout --out FILE    (also lists the cells still to run)

``run`` writes one JSON per cell and replicate range, and skips those already there, so it can be stopped and resumed.
Only the practice seeds run while the criteria list something pending. The scored seeds run the routes, the virgil commit
and the order of ``heldout_run``: no other cell starts until its first ones have all passed.
"""

import argparse
import itertools
import json
import pathlib
import time

import numpy as np
import yaml
from scipy import stats

from crosscheck import triple_product_sim as sim
from crosscheck import precision, sky
from crosscheck.preregistration import criteria_commit, require_same_commit

ROOT = pathlib.Path(__file__).resolve().parents[1]
CRITERIA_FILE = ROOT / "design" / "triple_amplitude_coverage.yml"


def criteria():
    return yaml.safe_load(CRITERIA_FILE.read_text())


def cells(crit):
    """Every cell, numbered in the order of the criteria file."""
    out = []
    for block, axes in crit["blocks"].items():
        names = list(axes)
        for n_tel, *values in itertools.product((4, 6), *axes.values()):
            cell = {"channels": "many", "errors": "equal", "t3amperr": "abs", "q": crit["default_q"], "rotation_rad": 0.0,
                    "error_factor": 1.0, "errors_from": "separate_draws", "block": block, "n_tel": n_tel, **dict(zip(names, values))}  # fmt: skip
            cell["noise_name"], cell["noise"] = cell["noise"], crit["noise"][cell["noise"]]
            cell["n_channels"] = crit["geometry"]["n_channels"][cell["channels"]][n_tel]
            cell["noisy_station"] = crit["noisy_station"][cell["errors"]]
            cell["scale_error"], cell["scale_prior"] = crit["scale_error"], crit["scale_prior"]
            # T3AMP has no q; closure phases of a centred disk are 0 or pi and do not fix its diameter
            cell["routes"] = ["bispectrum"] if cell["q"] != crit["default_q"] or block in crit["bispectrum_only"] else ["bispectrum", "t3amp", "closure"]
            if crit["scenes"][cell["scene"]]["kind"] == "disk":
                cell["routes"].remove("closure")
            out.append(cell)
    return out


def require_allowed(crit, seeds):
    """The criteria commit; refuses a scored seed set while something is pending."""
    commit = criteria_commit(CRITERIA_FILE)
    if seeds != "practice" and crit["pending"]:
        raise SystemExit("not started: waiting for " + "; ".join(crit["pending"]))
    return commit


def require_order(args, crit, numbers):
    """Refuses another virgil commit, and any held-out cell outside ``first`` until all of those have passed."""
    plan = crit["heldout_run"]
    if args.virgil_commit != plan["virgil_commit"]:
        raise SystemExit(f"the criteria name virgil {plan['virgil_commit']}")
    if args.seeds == "heldout" and not set(numbers) <= set(plan["first"]):
        rows = score_cells(read([args.out]), "heldout", crit)
        passed = {r["number"] for r in rows if set(r["verdicts"].values()) == {"pass"}}
        if not set(plan["first"]) <= passed:
            raise SystemExit(f"not started: cells {sorted(set(plan['first']) - passed)} have not passed")


def one_replicate(rng, cell, geo, vis, truth, errors):
    """Every route of one dataset. A crash or a refusal is recorded as a failed fit, never skipped."""
    import virgil_bridge.triple_amplitude as bridge

    data, record = sim.draw(rng, vis, geo, cell, errors), {}
    for route in cell["routes"]:
        try:
            fitted, converged, scales = bridge.analyse(geo, data, route, truth, cell)
            record[route] = {"fit": fitted, "converged": converged, "scales": scales}
        except NotImplementedError:  # the bridge is not connected: no result at all, rather than a failure
            raise
        except Exception as error:
            record[route] = {"error": f"{type(error).__name__}: {error}"[:300], "converged": False}
    return record


def run(args):
    crit = criteria()
    commit = require_allowed(crit, args.seeds)
    seeds, todo = crit["seeds"][args.seeds], cells(crit)
    numbers = [int(x) for x in args.cells.split(",")] if args.cells else range(len(todo))
    if args.seeds != "practice":
        require_order(args, crit, numbers)
        for cell in todo:
            cell["routes"] = [r for r in cell["routes"] if r in crit["heldout_run"]["routes"]]
    first, last = (int(x) for x in args.replicates.split(":")) if args.replicates else (0, seeds["replicates"])
    if not 0 <= first < last <= seeds["replicates"]:
        raise SystemExit(f"replicates must lie in 0:{seeds['replicates']}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for number in numbers:
        target = out / f"cell{number:03d}_{first:04d}.json"
        if target.exists():
            continue
        cell = todo[number]
        geo = sim.geometry(cell["n_tel"], crit["geometry"]["n_frames"][cell["n_tel"]], cell["n_channels"], crit["geometry"])
        cloud, truth = sim.source(crit["scenes"][cell["scene"]], geo)
        vis = sky.visibility(cloud, geo["u"], geo["v"], geo["wavel"])
        # the same quoted errors for every part of a cell; a replicate's key has three entries, so this is a separate stream
        reference = np.random.default_rng([seeds["root"], number, 0, 1])
        errors = sim.reference_errors(reference, vis, geo, cell, crit["reference_draws"])
        lowest_snr = float(np.min(np.abs(sim.triple(vis, geo["legs"])) / errors[0]))
        records, seconds = [], []
        for replicate in range(first, last):
            start = time.time()
            rng = np.random.default_rng([seeds["root"], number, replicate])
            records.append(one_replicate(rng, cell, geo, vis, truth, errors))
            seconds.append(round(time.time() - start, 4))
        target.write_text(json.dumps({
            "criteria_commit": commit, "virgil_commit": args.virgil_commit, "seeds": args.seeds, "number": number, "cell": cell,
            "truth": truth, "lowest_snr": lowest_snr, "first": first, "last": last, "seconds": seconds, "records": records,
        }) + "\n")  # fmt: skip
        print(f"cell {number}: first {seconds[0]:.2f} s, median {np.median(seconds):.3f} s", flush=True)


# ---------------------------------------------------------------- scoring


def coverage_limits(crit):
    """{level: (lowest, highest) acceptable coverage}: that of Gaussian intervals with the allowed error-bar scales."""
    low, high = crit["coverage"]["error_bar_scale"]
    return {name: tuple(2 * stats.norm.cdf(z * s) - 1 for s in (low, high)) for name, z in crit["coverage"]["levels"].items()}


def score_arm(records, arm, truth, crit):
    """Coverage of every quantity, and whether all of it is shown to lie inside the limits."""
    true = truth if "diam" not in truth else {"diameter": truth["diam"]}
    if "dra" in truth:
        true = {"flux_ratio": truth["flux"], "separation": float(np.hypot(truth["dra"], truth["ddec"]))}
    used = [r[arm] for r in records if arm in r]
    if not used:
        return None
    n, limits, alpha = len(used), coverage_limits(crit), crit["coverage"]["alpha"]

    def z_of(record, name):
        value, sigma = record["fit"][name] if record["converged"] else (np.nan, np.nan)
        return (value - true[name]) / sigma if np.isfinite(value) and np.isfinite(sigma) and sigma > 0 else np.nan

    out = {"n": n, "quantities": {}}
    z = {name: np.array([z_of(r, name) for r in used]) for name in true}
    failed = np.any([~np.isfinite(x) for x in z.values()], axis=0)
    out["failed_fits"] = float(failed.mean())
    ok = out["failed_fits"] <= crit["coverage"]["max_failed_fits"]
    for name, x in z.items():
        fine = x[np.isfinite(x)]  # bias and scatter in quoted errors, for the report only
        entry = {"bias": float(fine.mean()), "scatter": float(fine.std())} if fine.size else {"bias": None, "scatter": None}
        for level, half in crit["coverage"]["levels"].items():
            k = int(np.sum(np.abs(np.where(np.isfinite(x), x, np.inf)) <= half))
            lo, hi = precision.cp_interval(k, n, alpha)
            inside = bool(limits[level][0] <= lo and hi <= limits[level][1])
            entry[level] = {"coverage": k / n, "bounds": [lo, hi], "pass": inside}
            ok &= inside
        out["quantities"][name] = entry
    return {**out, "pass": bool(ok)}


def verdicts(records, truth, crit, excuse=True):
    """({route: score}, {route: ``pass``, ``fail`` or ``untestable``}).

    A route that passes on the first look keeps that result; otherwise it is scored on every draw there is. ``t3amp`` is
    ``untestable`` if closure phases alone fail on the same draws. The bispectrum replaces the closure-phase likelihood, so
    a failure of that is no excuse for it.
    Nor is there one (``excuse``) for errors estimated from the averaged frames, which can spoil both fits and are what is tested.
    """
    scores, out = {}, {}
    for route in ("bispectrum", "t3amp"):
        for part in (records[: crit["coverage"]["first_look"]], records):
            score, control = score_arm(part, route, truth, crit), score_arm(part, "closure", truth, crit)
            if score is None or score["pass"]:
                break
        if score is None:
            continue
        scores[route], out[route] = score, "pass" if score["pass"] else "fail"
        if route == "t3amp" and control:
            scores["closure"] = control
            if excuse and not score["pass"] and not control["pass"]:
                out[route] = "untestable"
    return scores, out


def outstanding(rows, wanted, crit):
    """What is still to run, as (cell, first replicate, last replicate): a cell is settled once every route passes on the first
    look or it has all its replicates."""
    look, full = crit["coverage"]["first_look"], crit["seeds"]["heldout"]["replicates"]
    done = {r["number"]: r for r in rows}
    settled = {n for n, r in done.items() if set(r["verdicts"].values()) == {"pass"} or r["n"] == full}
    return [(n, look, full) if n in done else (n, 0, look) for n in wanted if n not in settled]


def condition(cell):
    """What a user knows about the data besides how close the bispectrum comes to zero."""
    return (f"{cell['n_tel']} telescopes, {cell['noise_name']}, {cell['channels']} channels, {cell['errors']} noise, "
            f"T3AMPERR {cell['t3amperr']}, q {cell['q']}, rotation {cell['rotation_rad']}, error factor {cell['error_factor']}, "
            f"errors from {cell['errors_from'].replace('_', ' ')}")


def decide(rows, route, crit):
    """The registered decision for one route, from ``rows`` of {number, cell, lowest_snr, verdicts}.

    A condition is validated down to the smallest |B| / T3AMPERR at which it and every larger one pass.
    """
    groups = {}
    for r in rows:
        if route in r["verdicts"]:
            groups.setdefault(condition(r["cell"]), []).append(r)
    validated, confirm = {}, []
    for name, group in groups.items():
        bad = max((r["lowest_snr"] for r in group if r["verdicts"][route] != "pass"), default=-np.inf)
        good = [r for r in group if r["lowest_snr"] > bad]
        validated[name] = min((r["lowest_snr"] for r in good), default=None)
        if bad > -np.inf:
            confirm += [r["number"] for r in good]
    out = {"validated_down_to_snr": validated}
    failed = {r["number"]: r["cell"]["block"] for r in rows if r["verdicts"].get(route, "pass") != "pass"}
    repair = [r["number"] for r in rows if r["verdicts"].get(route) == "fail" and r["cell"]["block"] in crit["decision"]["repair"][route]]
    if repair:
        return {"decision": "recommend to Ben: repair", "because": repair, **out}
    if failed:
        return {"decision": "narrow, then confirm", "not_passed": failed, "confirm": sorted(confirm), **out}
    return {"decision": "validated in every condition tested", **out}


def read(dirs):
    return [json.loads(p.read_text()) for d in dirs for p in sorted(pathlib.Path(d).glob("cell*.json"))]


def score_cells(files, seeds, crit):
    """One row of scores and verdicts for every cell in ``files``."""
    todo, rows = cells(crit), []
    looks = (crit["coverage"]["first_look"], crit["seeds"][seeds]["replicates"])
    for number, cell in enumerate(todo):
        parts = sorted((f for f in files if f["number"] == number), key=lambda f: f["first"])
        covered = [i for f in parts for i in range(f["first"], f["last"])]
        if not parts:
            continue
        if seeds != "practice" and covered not in [list(range(n)) for n in looks]:
            raise SystemExit(f"cell {number}: a look has 0:{looks[0]} or 0:{looks[1]}, without gaps")
        records = [r for f in parts for r in f["records"]]
        scores, verdict = verdicts(records, parts[0]["truth"], crit, excuse=cell["errors_from"] == "separate_draws")
        # the control on the draws that scored the bispectrum, which may be fewer than those that scored t3amp
        control = score_arm(records[: scores["bispectrum"]["n"]], "closure", parts[0]["truth"], crit) if "bispectrum" in scores else None
        rows.append({"number": number, "cell": cell, "lowest_snr": parts[0]["lowest_snr"], "n": len(records),
                     "scores": scores, "control_of_bispectrum": control, "verdicts": verdict})
    return rows


def still_to_run(rows, seeds, wanted, crit):
    """Held-out: the first cells until all are settled, then the others, or nothing more if one of the first failed."""
    first = crit["heldout_run"]["first"]
    if seeds != "heldout":
        return outstanding(rows, wanted, crit)
    left = outstanding(rows, first, crit)
    failed = any(r["number"] in first and set(r["verdicts"].values()) != {"pass"} for r in rows)
    return left if left or failed else outstanding(rows, wanted, crit)


def aggregate(args):
    crit = criteria()
    require_allowed(crit, args.seeds)
    files = read(args.dirs)
    commit = require_same_commit(files)
    if len({f["virgil_commit"] for f in files}) != 1 or {f["seeds"] for f in files} != {args.seeds}:
        raise SystemExit("runs come from different virgil commits or seed sets")
    rows, left = score_cells(files, args.seeds, crit), None
    if args.seeds != "practice":
        wanted = [int(x) for x in args.cells.split(",")] if args.cells else range(len(cells(crit)))
        left = still_to_run(rows, args.seeds, wanted, crit)
    routes = [r for r in ("bispectrum", "t3amp") if any(r in row["verdicts"] for row in rows)]  # a route not run gets no decision
    result = {r: decide(rows, r, crit) for r in routes} if left == [] else {"decision": None, "still_to_run": left}
    summary = {"criteria_commit": commit, "virgil_commit": files[0]["virgil_commit"], "seeds": args.seeds, **result, "cells": rows}
    pathlib.Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
    pathlib.Path(args.out).with_suffix(".md").write_text(beside_control(rows))
    print(json.dumps(result))


def beside_control(rows):
    """Markdown: each bispectrum result beside the closure phases alone on the same draws. For the reader; no decision uses it.

    The note compares the 68 % coverages: ``worse`` or ``better`` is a distance from 68.3 % that differs by more than two
    standard errors, ``conservative`` (error bars too large, never called worse) a 95 % lower bound above 68.3 %.
    """
    nominal = 0.6827
    lines = ["| Cell | Data | Quantity | Bispectrum: 68 / 95 %, bias, scatter | Closure phases | Closure phases are |", "|---|---|---|---|---|---|"]

    def shown(e):
        if e["bias"] is None:
            return "no fit"
        return f"{100 * e['68']['coverage']:.1f} / {100 * e['95']['coverage']:.1f}, {e['bias']:+.2f}, {e['scatter']:.2f}"

    for r in rows:
        if "bispectrum" not in r["scores"]:
            continue
        score, control = r["scores"]["bispectrum"], r["control_of_bispectrum"]
        for name, e in score["quantities"].items():
            text, note = "not run", ""
            if control:
                c = control["quantities"][name]
                (k, n), text = (c["68"]["coverage"], control["n"]), shown(c)
                further = abs(k - nominal) - abs(e["68"]["coverage"] - nominal)
                clear = abs(further) > 2 * np.sqrt(2 * nominal * (1 - nominal) / n)
                note = "no clear difference" if not clear else "worse" if further > 0 else "better"
                if precision.cp_interval(round(k * n), n, 0.05)[0] > nominal:
                    note = "better, conservative" if note == "better" else "conservative"  # too wide is not called worse
            data = f"{r['cell']['block']}, {r['cell']['scene']}, {r['cell']['noise_name']}, {r['cell']['n_tel']} telescopes"
            lines.append(f"| {r['number']} | {data} | {name.replace('_', ' ')} | {shown(e)} | {text} | {note} |")
    return "\n".join(lines) + "\n"


def list_cells(args):
    for number, c in enumerate(cells(criteria())):
        print(number, f"{c['block']}: {c['scene']},", condition(c), "|", " ".join(c["routes"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    seeds = dict(choices=("practice", "heldout", "confirmation"), required=True)
    p = sub.add_parser("cells")
    p.set_defaults(call=list_cells)
    p = sub.add_parser("run")
    p.add_argument("--seeds", **seeds)
    p.add_argument("--virgil-commit", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cells")
    p.add_argument("--replicates")
    p.set_defaults(call=run)
    p = sub.add_parser("aggregate")
    p.add_argument("dirs", nargs="+")
    p.add_argument("--cells", help="the cells to confirm, with the confirmation seeds")
    p.add_argument("--seeds", **seeds)
    p.add_argument("--out", required=True)
    p.set_defaults(call=aggregate)
    args = parser.parse_args(argv)
    args.call(args)


if __name__ == "__main__":
    main()
