#!/usr/bin/env python
"""Coverage of closure phases beside virgil's T3AMP block (``design/triple_amplitude_coverage.md``).

    triple_amplitude_coverage.py cells
    triple_amplitude_coverage.py run --seeds practice --virgil-commit SHA --out DIR [--cells 0,5] [--replicates 0:4]
    triple_amplitude_coverage.py aggregate DIR [DIR ...] --seeds heldout --out FILE    (also lists the cells still to run)

``run`` writes one JSON per cell and replicate range, and skips those already there, so it can be stopped and resumed.
Only the practice seeds run while the criteria list something pending.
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
    noise, out = crit["noise"], []
    names = ("n_tel", "errors", "shape", "n_channels")
    for block, axes in crit["blocks"].items():
        for scene, *values, level in itertools.product(crit["scenes"], *(axes[n] for n in names), axes["levels_rad"]):
            cell = dict(zip(names, values), scene=scene, block=block, phase_error=level)
            if cell["shape"] == "phase" and level <= noise["precise_amplitude"]:
                continue
            cell["amplitude_error"] = noise["precise_amplitude"] if cell["shape"] == "phase" else level
            cell["n_average"] = noise["n_average"] if cell["shape"] == "averaged" else 1
            cell["noisy_station"] = noise["noisy_station"][cell["errors"]]
            out.append(cell)
    return out


def require_allowed(crit, seeds):
    """The criteria commit; refuses a scored seed set while something is pending."""
    commit = criteria_commit(CRITERIA_FILE)
    if seeds != "practice" and crit["pending"]:
        raise SystemExit("not started: waiting for " + "; ".join(crit["pending"]))
    return commit


def one_replicate(rng, cell, geo, vis, truth):
    """Both arms of one dataset. A crash or a refusal is recorded as a failed fit, never skipped."""
    import virgil_bridge.triple_amplitude as bridge

    data = sim.draw(rng, vis, geo, cell)
    record = {"lowest_snr": float(np.min(data["t3amp"] / data["d_t3amp"]))}
    # closure phases of a centred disk are 0 or pi: alone they do not fix its diameter, so it has no control
    for arm in ("t3amp", "closure") if cell["scene"] == "binary" else ("t3amp",):
        try:
            fitted, converged = bridge.intervals(bridge.load(geo, data, arm), truth)
            record[arm] = {"fit": fitted, "converged": converged}
        except Exception as error:
            record[arm] = {"error": f"{type(error).__name__}: {error}"[:300], "converged": False}
    return record


def run(args):
    crit = criteria()
    commit = require_allowed(crit, args.seeds)
    seeds, todo = crit["seeds"][args.seeds], cells(crit)
    first, last = (int(x) for x in args.replicates.split(":")) if args.replicates else (0, seeds["replicates"])
    if not 0 <= first < last <= seeds["replicates"]:
        raise SystemExit(f"replicates must lie in 0:{seeds['replicates']}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for number in [int(x) for x in args.cells.split(",")] if args.cells else range(len(todo)):
        target = out / f"cell{number:03d}_{first:04d}.json"
        if target.exists():
            continue
        cell = todo[number]
        geo = sim.geometry(cell["n_tel"], crit["geometry"]["n_frames"][cell["n_tel"]], cell["n_channels"], crit["geometry"])
        cloud, truth = sim.source(crit["scenes"][cell["scene"]], geo)
        vis = sky.visibility(cloud, geo["u"], geo["v"], geo["wavel"])
        records, seconds = [], []
        for replicate in range(first, last):
            start = time.time()
            rng = np.random.default_rng([seeds["root"], number, replicate])
            records.append(one_replicate(rng, cell, geo, vis, truth))
            seconds.append(round(time.time() - start, 4))
        target.write_text(json.dumps({
            "criteria_commit": commit, "virgil_commit": args.virgil_commit, "seeds": args.seeds, "number": number, "cell": cell,
            "truth": truth, "first": first, "last": last, "seconds": seconds, "records": records,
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
        entry = {"bias": float(np.nanmean(x)) if np.isfinite(x).any() else None}
        for level, half in crit["coverage"]["levels"].items():
            k = int(np.sum(np.abs(np.where(np.isfinite(x), x, np.inf)) <= half))
            lo, hi = precision.cp_interval(k, n, alpha)
            inside = bool(limits[level][0] <= lo and hi <= limits[level][1])
            entry[level] = {"coverage": k / n, "bounds": [lo, hi], "pass": inside}
            ok &= inside
        out["quantities"][name] = entry
    return {**out, "pass": bool(ok)}


def verdict(scores):
    """``pass``, ``fail``, or ``untestable`` if the closure-phase control fails too (then neither is charged)."""
    if scores["t3amp"]["pass"]:
        return "pass"
    control = scores.get("closure")
    return "untestable" if control and not control["pass"] else "fail"


def outstanding(rows, wanted, crit):
    """What is still to run, as (cell, first replicate, last replicate): a cell is settled once it passes on the first look or
    has all its replicates."""
    look, full = crit["coverage"]["first_look"], crit["seeds"]["heldout"]["replicates"]
    done = {r["number"]: r for r in rows}
    settled = {n for n, r in done.items() if r["verdict"] == "pass" or r["n"] == full}
    return [(n, look, full) if n in done else (n, 0, look) for n in wanted if n not in settled]


def condition(cell):
    """What a user knows about the data besides the size of the errors."""
    return f"{cell['n_tel']} telescopes, {cell['errors']} errors, {cell['shape']} noise, {cell['n_channels']} channels"


def decide(rows, crit):
    """The registered decision from ``rows`` of {number, cell, verdict}.

    A condition is validated up to the largest phase error at which it and every smaller one pass, for both sources.
    """
    groups = {}
    for r in rows:
        groups.setdefault(condition(r["cell"]), []).append(r)
    validated, confirm = {}, []
    for name, group in groups.items():
        bad = min((r["cell"]["phase_error"] for r in group if r["verdict"] != "pass"), default=np.inf)
        good = [r for r in group if r["cell"]["phase_error"] < bad]
        validated[name] = max((r["cell"]["phase_error"] for r in good), default=None)
        if bad < np.inf:
            confirm += [r["number"] for r in good]
    repair = [r["number"] for r in rows if r["verdict"] == "fail" and r["cell"]["errors"] == "equal"
              and r["cell"]["phase_error"] <= crit["decision"]["repair_level_rad"]]
    if repair:
        return {"decision": "recommend to Ben: repair", "because": repair, "validated_to_rad": validated}
    if any(r["verdict"] != "pass" for r in rows):
        return {"decision": "narrow, then confirm", "validated_to_rad": validated, "confirm": sorted(confirm)}
    return {"decision": "validated in every condition tested", "validated_to_rad": validated}


def aggregate(args):
    crit = criteria()
    require_allowed(crit, args.seeds)
    files = [json.loads(p.read_text()) for d in args.dirs for p in sorted(pathlib.Path(d).glob("cell*.json"))]
    commit = require_same_commit(files)
    if len({f["virgil_commit"] for f in files}) != 1 or {f["seeds"] for f in files} != {args.seeds}:
        raise SystemExit("runs come from different virgil commits or seed sets")
    todo, rows, left = cells(crit), [], None
    looks = (crit["coverage"]["first_look"], crit["seeds"][args.seeds]["replicates"])
    for number, cell in enumerate(todo):
        parts = sorted((f for f in files if f["number"] == number), key=lambda f: f["first"])
        covered = [i for f in parts for i in range(f["first"], f["last"])]
        if not parts:
            continue
        if args.seeds != "practice" and covered not in [list(range(n)) for n in looks]:
            raise SystemExit(f"cell {number}: a look has 0:{looks[0]} or 0:{looks[1]}, without gaps")
        records = [r for f in parts for r in f["records"]]
        scores = {a: score_arm(records, a, parts[0]["truth"], crit) for a in (("t3amp", "closure"))}
        scores = {a: s for a, s in scores.items() if s}
        rows.append({"number": number, "cell": cell, "n": len(records), "scores": scores, "verdict": verdict(scores)})
    if args.seeds != "practice":
        wanted = [int(x) for x in args.cells.split(",")] if args.cells else range(len(todo))
        left = outstanding(rows, wanted, crit)
    result = decide(rows, crit) if left == [] else {"decision": None, "still_to_run": left}
    summary = {"criteria_commit": commit, "virgil_commit": files[0]["virgil_commit"], "seeds": args.seeds, **result, "cells": rows}
    pathlib.Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(result))


def list_cells(args):
    for number, c in enumerate(cells(criteria())):
        print(number, c["block"], c["scene"], f"{c['n_tel']}T", c["errors"], c["shape"], f"{c['n_channels']}ch", c["phase_error"])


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
