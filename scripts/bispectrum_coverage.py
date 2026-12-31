#!/usr/bin/env python
"""Coverage of virgil's bispectrum likelihood, and one image against BSMEM (``design/bispectrum_coverage.md``).

    bispectrum_coverage.py cells
    bispectrum_coverage.py run --seeds practice --virgil-commit SHA --out DIR [--cells 0,5] [--replicates 0:4]
    bispectrum_coverage.py aggregate DIR [DIR ...] --seeds heldout --out FILE    (also lists the cells still to run)
    bispectrum_coverage.py pilot-table DIR [DIR ...]
    bispectrum_coverage.py image-data --seeds practice --out DIR
    bispectrum_coverage.py image-score --truth FILE --virgil FILE --bsmem FILE --out FILE

``run`` writes one JSON per cell and replicate range. Only the practice seeds run while the criteria list something pending.
Not written yet (needs a BSMEM build, see the design): the OIFITS input of BSMEM with its parameter table, and the search
for virgil's entropy weight.
"""

import argparse
import itertools
import json
import pathlib
import time

import numpy as np
import yaml
from scipy import stats

from crosscheck import bispectrum_sim as sim
from crosscheck import image_metrics, precision, sky
from crosscheck.preregistration import criteria_commit, require_same_commit

ROOT = pathlib.Path(__file__).resolve().parents[1]
CRITERIA_FILE = ROOT / "design" / "bispectrum_coverage.yml"
IMAGE_CELL = 9000


def criteria():
    return yaml.safe_load(CRITERIA_FILE.read_text())


def cells(crit):
    """Every cell, numbered in the order of the criteria file."""
    noise, out = crit["noise"], []
    for scored, blocks in ((True, crit["blocks"]), (False, crit["reported_blocks"])):
        for block, axes in blocks.items():
            levels = noise["levels_rad"] if axes["levels_rad"] == "all" else axes["levels_rad"]
            names = ("n_tel", "errors", "shape", "v2", "n_channels")
            for scene, *values, level in itertools.product(crit["scenes"], *(axes[n] for n in names), levels):
                cell = dict(zip(names, values), scene=scene, block=block, scored=scored, phase_error=level)
                if cell["shape"] == "phase" and level <= noise["precise_amplitude"]:
                    continue
                cell["amplitude_error"] = noise["precise_amplitude"] if cell["shape"] == "phase" else level
                cell["n_average"] = noise["n_average"] if cell["shape"] == "averaged" else 1
                cell["noisy_station"] = noise["noisy_station"][cell["errors"]]
                cell["v2_error"] = noise["v2_error"][cell["v2"]]
                cell["v2_same_frames"] = axes.get("v2_same_frames", False)
                out.append(cell)
    return out


def require_allowed(crit, seeds):
    """The criteria commit; refuses a scored seed set while something is pending."""
    commit = criteria_commit(CRITERIA_FILE)
    if seeds != "practice" and crit["pending"]:
        raise SystemExit("not started: waiting for " + "; ".join(crit["pending"]))
    return commit


def one_replicate(rng, cell, geo, vis, truth, crit, untrimmed, pilot_arms=()):
    """The arms of one dataset. A crash or a refusal is recorded as a failed fit, never skipped."""
    import virgil_bridge.bispectrum as bridge

    data = sim.draw(rng, vis, geo, cell)
    keep = sim.accepted(data, crit["noise"]["min_snr"])
    v2 = cell["v2"] != "missing"
    record = {"kept": float(keep.mean()), "Q": sim.tangent_offset({k: data[k][keep] for k in ("t3amp", "d_t3amp", "d_t3phi")})}
    arms = {"bispectrum": ("bispectrum", keep, crit["noise"]["min_snr"])}
    if cell["scene"] == "binary" or v2:  # closure phases of a centred disk are 0 or pi: alone they do not fix its diameter
        arms["closure"] = ("closure", keep, None)
    if untrimmed:
        arms["untrimmed"] = ("bispectrum", np.ones_like(keep), 0.0)
    if pilot_arms:
        arms = {name: (name, keep, crit["noise"]["min_snr"]) for name in pilot_arms}
    for name, (kind, rows, min_snr) in arms.items():
        try:
            fitted, converged = bridge.intervals(bridge.load(geo, data, rows, kind, v2, min_snr), truth)
            record[name] = {"fit": fitted, "converged": converged}
        except Exception as error:
            record[name] = {"error": f"{type(error).__name__}: {error}"[:300], "converged": False}
    return record


def run(args):
    crit = criteria()
    commit = require_allowed(crit, args.seeds)
    seeds, todo = crit["seeds"][args.seeds], cells(crit)
    pilot_arms = tuple(crit["pilot"]["separate_arms"]) if args.pilot_arms else ()
    if pilot_arms and args.seeds != "practice":
        raise SystemExit("the separate arms belong to the pilot: practice seeds only")
    first, last = (int(x) for x in args.replicates.split(":")) if args.replicates else (0, seeds["replicates"])
    if not 0 <= first < last <= seeds["replicates"]:
        raise SystemExit(f"replicates must lie in 0:{seeds['replicates']}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for number in [int(x) for x in args.cells.split(",")] if args.cells else [n for n in range(len(todo)) if n not in crit["cut"]]:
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
            records.append(one_replicate(rng, cell, geo, vis, truth, crit, replicate < crit["untrimmed_replicates"], pilot_arms))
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


def verdict(cell, scores):
    """``pass``, ``fail``, or ``untestable`` if the closure-phase control fails too (then neither is charged)."""
    if scores["bispectrum"]["pass"]:
        return "pass"
    control = scores.get("closure")
    return "untestable" if control and not control["pass"] else "fail"


def can_drop(cell, crit):
    """Whether a failure of this cell alone leads to the recommendation to drop."""
    rule = crit["decision"]
    level = {"core": rule["drop_level_rad"], "many_channels": rule["drop_level_many_channels_rad"]}.get(cell["block"], 0.0)
    return cell["phase_error"] <= level


def outstanding(rows, todo, crit, typical_q):
    """The cells still to run, smallest Q first, as (number, first replicate, last replicate).

    A cell is settled once it passes on the first look or has all its replicates. The cells that can lead to `drop` come
    first and end the study if one fails; after them, a cell with Q above that of a failed cell cannot change the decision.
    """
    look, full = crit["coverage"]["first_look"], crit["seeds"]["heldout"]["replicates"]
    done = {r["number"]: r for r in rows}
    settled = {n: r for n, r in done.items() if r["verdict"] == "pass" or r["n"] == full}
    fails = [r for r in settled.values() if r["verdict"] == "fail"]
    if any(can_drop(r["cell"], crit) for r in fails):
        return []
    left = [n for n, c in enumerate(todo) if n not in settled and n not in crit["cut"] and c["scored"]]
    first = [n for n in left if can_drop(todo[n], crit)]
    limit = min((r["Q"] for r in fails), default=np.inf)
    chosen = first or [n for n in left if typical_q(n) < limit]
    return [(n, look, full) if n in done else (n, 0, look) for n in sorted(chosen, key=typical_q)]


def decide(rows, crit):
    """The registered decision from ``rows`` of {cell, verdict, Q}."""
    scored = [r for r in rows if r["cell"]["scored"]]
    fails = [r for r in scored if r["verdict"] == "fail"]
    passes = [r for r in scored if r["verdict"] == "pass"]

    if any(can_drop(r["cell"], crit) for r in fails):
        return {"decision": "recommend to Ben: drop or repair", "because": [r["cell"] for r in fails if can_drop(r["cell"], crit)]}
    if not fails:
        return {"decision": "keep the accepted range"}
    below = min(r["Q"] for r in fails)
    allowed = [r["Q"] for r in passes if r["Q"] < below]
    if not allowed:
        return {"decision": "recommend to Ben: drop or repair", "because": "no cell passes below the smallest failing Q"}
    return {"decision": "narrow, then confirm", "max_Q": max(allowed), "smallest_failing_Q": below}


def typical_q(number, cell, crit, draws=20):
    """Median Q of a cell from practice draws: it follows from the quoted errors, without any fit."""
    geo = sim.geometry(cell["n_tel"], crit["geometry"]["n_frames"][cell["n_tel"]], cell["n_channels"], crit["geometry"])
    cloud, _ = sim.source(crit["scenes"][cell["scene"]], geo)
    vis = sky.visibility(cloud, geo["u"], geo["v"], geo["wavel"])
    out = []
    for i in range(draws):
        data = sim.draw(np.random.default_rng([crit["seeds"]["practice"]["root"], number, i]), vis, geo, cell)
        keep = sim.accepted(data, crit["noise"]["min_snr"])
        out.append(sim.tangent_offset({k: data[k][keep] for k in ("t3amp", "d_t3amp", "d_t3phi")}))
    return float(np.median(out))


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
        scores = {a: score_arm(records, a, parts[0]["truth"], crit) for a in ("bispectrum", "closure", "untrimmed")}
        scores = {a: s for a, s in scores.items() if s}
        rows.append({"number": number, "cell": cell, "n": len(records), "scores": scores, "verdict": verdict(cell, scores),
                     "Q": float(np.median([r["Q"] for r in records])), "kept": float(np.mean([r["kept"] for r in records]))})
    if args.seeds != "practice":
        left = outstanding(rows, todo, crit, lambda n: typical_q(n, todo[n], crit))
    result = decide(rows, crit) if left == [] else {"decision": None, "still_to_run": left}
    summary = {"criteria_commit": commit, "virgil_commit": files[0]["virgil_commit"], "seeds": args.seeds, **result, "cells": rows}
    pathlib.Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(result))


def pilot_table(args):
    """Every arm of the pilot on the same draws: mean error in quoted errors, coverage, and errors relative to the bispectrum's."""
    crit, merged = criteria(), {}
    for path in sorted(p for d in args.dirs for p in pathlib.Path(d).glob("cell*.json")):
        part = json.loads(path.read_text())
        if part["seeds"] != "practice" or part["first"] != 0:
            raise SystemExit("the pilot is on the practice seeds, from replicate 0")
        whole = merged.setdefault(part["number"], part)
        for record, new in zip(whole["records"], part["records"], strict=True):
            if record["Q"] != new["Q"]:
                raise SystemExit("the arms were not fitted to the same draws")
            record.update(new)
    print("cell Q channels shape level quantity arm | bias 68% 95% | quoted error, scatter relative to bispectrum | failed")
    for number, part in merged.items():
        cell, records = part["cell"], part["records"]
        label = [number, f"{np.median([r['Q'] for r in records]):.2f}", cell["n_channels"], cell["shape"], cell["phase_error"]]
        for name in records[0]["bispectrum"]["fit"]:
            def column(arm, k):
                return np.array([r[arm]["fit"][name][k] if r[arm]["converged"] else np.nan for r in records])
            for arm in [a for a, v in records[0].items() if isinstance(v, dict) and a != "untrimmed"]:
                score = score_arm(records, arm, part["truth"], crit)
                entry = score["quantities"][name]
                quoted = np.nanmedian(column(arm, 1) / column("bispectrum", 1))
                scatter = np.nanstd(column(arm, 0)) / np.nanstd(column("bispectrum", 0))
                print(*label, name, arm, "|", f"{entry['bias']:+.2f} {100 * entry['68']['coverage']:.1f} {100 * entry['95']['coverage']:.1f}",
                      "|", f"{quoted:.2f} {scatter:.2f}", "|", score["failed_fits"])


# ---------------------------------------------------------------- image


def image_geometry(crit):
    spec = crit["image"]
    geo = sim.geometry(spec["n_tel"], spec["n_frames"], 1, crit["geometry"])
    unit = np.min(geo["wavel"] / np.hypot(geo["u"], geo["v"])) / sky.MAS
    return spec, geo, unit


def image_truth(crit):
    """(cloud, truth on the pixel grid, pixel scale in mas): a disk with an off-centre spot, and a companion."""
    spec, geo, unit = image_geometry(crit)
    spot, comp = spec["spot"], spec["companion"]
    parts = [
        sky.uniform_disk(spec["disk_diameter"] * unit),
        sky.elliptical_gaussian(spot["fwhm"] * unit, dra=spot["offset"][0] * unit, ddec=spot["offset"][1] * unit),
        sky.point(comp["offset"][0] * unit, comp["offset"][1] * unit),
    ]
    cloud = sky.mix(parts, [1.0, spot["flux"], comp["flux"]])
    n, h = spec["npix"], spec["pixel"] * unit
    edges = (np.arange(n + 1) - n / 2) * h
    grid, *_ = np.histogram2d(cloud.north, cloud.east, bins=[edges, edges], weights=cloud.weight)
    return cloud, grid[::-1, ::-1], h  # row 0 North, column 0 East


def image_data(args):
    crit = criteria()
    commit = require_allowed(crit, args.seeds)
    spec, geo, _ = image_geometry(crit)
    cloud, truth, pixel = image_truth(crit)
    vis = sky.visibility(cloud, geo["u"], geo["v"], geo["wavel"])
    cell = {"phase_error": spec["phase_error"], "amplitude_error": spec["phase_error"], "n_average": 1, "noisy_station": 1.0, "v2_error": None}
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "truth.npz", image=truth, pixel_mas=pixel, criteria_commit=commit)
    for draw in range(spec["draws"] if args.draws is None else args.draws):
        rng = np.random.default_rng([crit["seeds"][args.seeds]["root"], IMAGE_CELL, draw])
        np.savez(out / f"draw{draw:02d}.npz", **sim.draw(rng, vis, geo, cell))


def register(image, truth):
    """``image`` shifted by whole pixels onto ``truth``: triple products do not fix the position."""
    corr = np.fft.ifft2(np.fft.fft2(truth) * np.conj(np.fft.fft2(image))).real
    rows, cols = np.unravel_index(np.argmax(corr), corr.shape)
    n, m = corr.shape
    return image_metrics.shift(image, (rows + n // 2) % n - n // 2, (cols + m // 2) % m - m // 2)


def score_images(truth, virgil, bsmem, crit):
    """I1-I3 on stacks of images (draw, row, column) that share the truth's grid; ``virgil`` and ``bsmem`` are paired."""
    spec = crit["image"]
    n, h = spec["npix"], spec["pixel"]
    kernel = image_metrics.gaussian_kernel(n | 1, h, spec["beam_fwhm"], spec["beam_fwhm"], 0.0)

    def prepare(image):
        return image_metrics.convolve(image_metrics.unit(register(image, truth)), kernel)

    north, east = np.meshgrid(((n - 1) / 2 - np.arange(n)) * h, ((n - 1) / 2 - np.arange(n)) * h, indexing="ij")
    dx, dy = east - spec["companion"]["offset"][0], north - spec["companion"]["offset"][1]
    inside = np.hypot(dx, dy) <= spec["aperture"]

    def companion(image):
        f = image[inside]
        return np.array([f.sum(), f @ dx[inside] / f.sum(), f @ dy[inside] / f.sum()])

    def rms(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    true = image_metrics.convolve(image_metrics.unit(truth), kernel)
    v, b = ([prepare(x) for x in stack] for stack in (virgil, bsmem))
    difference = np.median([rms(x, y) for x, y in zip(v, b, strict=True)])
    error_v, error_b = (np.median([rms(x, true) for x in stack]) for stack in (v, b))
    fv, fb = (np.array([companion(x) for x in stack]) for stack in (v, b))
    spread = np.sqrt((fv.var(axis=0, ddof=1) + fb.var(axis=0, ddof=1)) / 2)  # of one image, from noise
    z = np.abs(fv.mean(axis=0) - fb.mean(axis=0)) / spread
    out = {
        "I1_difference_over_error": float(difference / min(error_v, error_b)),
        "I2_feature_z": dict(zip(("flux", "east", "north"), z.tolist())),
        "I3_error_ratio": float(error_v / error_b),
    }
    out["pass"] = bool(out["I1_difference_over_error"] <= spec["max_difference_over_error"]
                       and z.max() <= spec["max_feature_z"] and out["I3_error_ratio"] <= spec["max_error_ratio"])
    return out


def image_score(args):
    crit = criteria()
    commit = require_allowed(crit, "heldout")
    stacks = [np.load(p)["image"] for p in (args.truth, args.virgil, args.bsmem)]
    result = {"criteria_commit": commit, **score_images(*stacks, crit)}
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1) + "\n")


def list_cells(args):
    for number, c in enumerate(cells(criteria())):
        print(number, c["block"], c["scene"], f"{c['n_tel']}T", c["errors"], c["shape"], f"v2={c['v2']}", f"{c['n_channels']}ch", c["phase_error"])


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
    p.add_argument("--pilot-arms", action="store_true", help="the separate amplitude and phase arms instead of the study's")
    p.set_defaults(call=run)
    p = sub.add_parser("aggregate")
    p.add_argument("dirs", nargs="+")
    p.add_argument("--seeds", **seeds)
    p.add_argument("--out", required=True)
    p.set_defaults(call=aggregate)
    p = sub.add_parser("pilot-table")
    p.add_argument("dirs", nargs="+")
    p.set_defaults(call=pilot_table)
    p = sub.add_parser("image-data")
    p.add_argument("--seeds", **seeds)
    p.add_argument("--out", required=True)
    p.add_argument("--draws", type=int)
    p.set_defaults(call=image_data)
    p = sub.add_parser("image-score")
    for name in ("--truth", "--virgil", "--bsmem", "--out"):
        p.add_argument(name, required=True)
    p.set_defaults(call=image_score)
    args = parser.parse_args(argv)
    args.call(args)


if __name__ == "__main__":
    main()
