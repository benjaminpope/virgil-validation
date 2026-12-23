#!/usr/bin/env python
"""The N6 check of virgil 0.4.3's noise-scale model (pre-registration ``design/n6_noise_criteria.yml``).

    n6_noise.py run --check 1|3|4|5 --seeds pilot|real --virgil-commit SHA --out DIR
    n6_noise.py aggregate DIR [DIR ...] --seeds pilot|real --out FILE

``run`` writes one JSON per seed (``--check 1`` covers checks 1 and 2, per cell and seed) and keeps existing ones;
``aggregate`` runs the tests, Holm over the family and the deterministic items, and gives the verdict.
``--virgil-commit`` must be the commit of the installed virgil.
Check 3 (imaging) needs virgil N2 and is refused without it; until it has run, the verdict is ``incomplete``.
"""

import argparse
import json
import pathlib
import subprocess
import tempfile
import time
import traceback

import jax
import numpy as np
import yaml
from scipy import stats

from crosscheck import noise_family, noise_imaging, noise_oracle, noise_radio, noise_sim
from crosscheck.preregistration import criteria_commit, require_same_commit
from evidence.meta import virgil_source

ROOT = pathlib.Path(__file__).resolve().parents[1]
CRITERIA_FILE = ROOT / "design" / "n6_noise_criteria.yml"


def installed_virgil():
    """The commit of the installed virgil, refused unless it is known to be unmodified."""
    source = virgil_source()
    if not source["commit"] or source.get("dirty") is not False:
        raise SystemExit("install virgil from an unmodified git commit, so that the run can record it")
    return source["commit"]


def harness_commit():
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    if git("status", "--porcelain"):
        raise SystemExit("the worktree has uncommitted changes")
    return git("rev-parse", "HEAD")


def seed_key(crit, check, cell, seed):
    return [crit["seeds"]["root"], check, cell, seed]


def guarded(call, *args):
    """A call into virgil: an exception becomes the record's ``error`` (a failed seed), with its traceback."""
    try:
        return call(*args)
    except Exception:
        return {"error": traceback.format_exc()}


def run(args):
    criteria = criteria_commit(CRITERIA_FILE)
    crit = yaml.safe_load(CRITERIA_FILE.read_text())
    if crit.get("pending_ben"):
        raise SystemExit("waiting for Ben on: " + "; ".join(crit["pending_ben"]))
    virgil = installed_virgil()
    if args.virgil_commit != virgil:
        raise SystemExit(f"installed virgil is {virgil}, not {args.virgil_commit}")
    stamp = {"criteria_commit": criteria, "virgil_commit": virgil, "virgil_dirty": False, "harness_commit": harness_commit()}

    seeds = seed_range(crit, args.seeds, args.check)
    one_seed = {"1": run_detection, "3": run_imaging, "4": run_radio, "5": run_cv}[args.check]
    if args.check == "3":
        require_n2()  # before any draw
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for name, work in one_seed(crit, seed, seed - seeds[0]):
            target = out / f"{name}.json"
            if target.exists():
                continue
            start = time.time()
            record = work()
            record.update(stamp, seed=seed, set=args.seeds, seconds=time.time() - start)
            target.write_text(json.dumps(record, indent=1) + "\n")
            print(f"{name}: {record['seconds']:.1f} s", flush=True)
            jax.clear_caches()  # each draw compiles anew; kept, the programs fill memory within a few tens of seeds


def seed_range(crit, which, check):
    """The seeds of a set; the real sets of checks 3, 4 and 5 have their own count."""
    block = crit["seeds"][which]
    count = block["count"]
    own = {"3": "check3_imaging", "4": "check4_radio", "5": "check5_cv"}
    if which == "real" and check in own:
        count = crit[own[check]]["seeds"]["count"]
    return range(block["first"], block["first"] + count)


def run_detection(crit, seed, index):
    """(name, work) of each cell: checks 1 and 2."""
    import virgil_bridge.noise_scale as bridge  # here: a refused run touches nothing

    cfg = crit["generator"]
    truth = noise_sim.truth(cfg)
    n_exact = crit["check1_calibration"]["exact_ml"]["seeds"]["count"]
    arm = crit["check1_calibration"].get("report_only_gains_2pct")

    def work(cell, s0):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "data.fits"
            noise_sim.write(path, cfg, noise_sim.draw(cfg, key=seed_key(crit, 1, cell, seed)), s0)
            record = guarded(bridge.run_seed, path, cfg, truth, guarded)
            # the deterministic comparison: the first ``count`` seeds of the set
            if index < n_exact and "error" not in record and np.all(np.isfinite(record["fit"]["theta"])):
                x, groups, U, F = noise_oracle.build(path, record["fit"]["theta"], cfg)
                first_guess = [np.sqrt(np.mean(x[rows] ** 2)) for rows in groups.values()]
                record["reference_s"] = noise_oracle.solve(x, groups, U, F, start=first_guess)
            if arm and cell == arm["cell"]:
                widths = {name: arm[name] for name in ("gain_telescope", "gain_baseline")}
                wide = {**cfg, **widths, "sigma_true": {**cfg["sigma_true"], **arm["sigma_true"]}}
                noise_sim.write(path, wide, noise_sim.draw(wide, key=seed_key(crit, 1, cell, seed)), s0)
                record["report_only_gains_2pct"] = guarded(bridge.run_scales, path, wide, truth)
        return {**record, "check": "1-2", "cell": cell}

    return [(f"cell{c}_seed{seed}", lambda c=c, s0=s0: work(c, s0)) for c, s0 in enumerate(crit["cells"])]


def require_n2():
    import virgil_bridge.noise_imaging as bridge

    if not bridge.available():
        raise SystemExit("check 3 needs virgil N2 (imaging.error_scale with full=True)")


def run_imaging(crit, seed, index):
    import virgil_bridge.noise_imaging as bridge

    cfg, spec = crit["generator"], crit["check3_imaging"]
    image, s0 = spec["image"], spec["s0"]

    def work():
        data = noise_imaging.draw(cfg, image, key=seed_key(crit, 3, 0, seed))
        start = noise_imaging.start_latents(image, data["eta"])
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "data.fits"
            noise_imaging.write(path, cfg, data, s0)

            def loop():
                step = bridge.step_of(path, cfg, image, noise_imaging.template(image))
                return noise_imaging.refit_loop(step, start, spec["converged_rtol"], spec["max_refits"])

            return {**guarded(loop), "check": "3"}

    return [(f"imaging_seed{seed}", work)]


def run_radio(crit, seed, index):
    import virgil_bridge.noise_radio as bridge

    cfg = crit["check4_radio"]["data"]

    def work():
        data = noise_radio.radio_draw(cfg, crit["generator"], key=seed_key(crit, 4, 0, seed))
        result = guarded(bridge.run_radio, data)
        if isinstance(result, dict):
            return {**result, "check": "4"}
        record, weight = result
        record.update(noise_radio.radio_statistics(cfg, data, weight, record["pair_weighted"]))
        return {**record, "check": "4"}

    return [(f"radio_seed{seed}", work)]


def run_cv(crit, seed, index):
    import virgil_bridge.noise_radio as bridge

    cfg = crit["check5_cv"]["data"]

    def work():
        scene = noise_radio.linear_scene(crit["generator"])
        vis = noise_radio.linear_draw(cfg, scene, key=seed_key(crit, 5, 0, seed))
        record = guarded(bridge.run_cv, cfg, scene, vis)
        if "error" not in record:
            held = int(np.sum(scene["fold"] == 0))
            record["measured"] = record["score"] / (2 * held)
            record["prediction"] = noise_radio.linear_prediction(cfg, scene)
            record["reference_score"], record["reference_s"] = noise_radio.linear_reference(cfg, scene, vis)
        return {**record, "check": "5"}

    return [(f"cv_seed{seed}", work)]


def failures(record):
    """Why a seed fails its check (``rules.failed_seed`` of the criteria); empty if it does not."""
    if "error" in record:
        return ["virgil raised: " + record["error"].strip().splitlines()[-1]]
    if record["check"] == "1-2":
        arms = record["arms"]
        flags = {"fit": record["fit"], "scales": record["scales"], "null": record["null"], "A": arms["A"], "B": arms["B"]}
        groups = [record["scales"]["groups"][kind] for kind in noise_oracle.KINDS]
        numbers = [g["s"] for g in groups] + [arms[a][p] for a in "AB" for p in ("flux_ratio", "separation")]
        errors = [g["s_se"] for g in groups]
    elif record["check"] == "3":
        flags = {"a fit or scale of the loop": record}
        if not record["converged"]:  # the loop stopped there: its numbers are not used
            return ["a fit or scale of the loop did not converge"]
        numbers, errors = [record["s"]], [record["s_se"]]
    elif record["check"] == "4":
        flags, errors = {}, record["s_se"]
        numbers = [record["s"], record["chi2_bias"], record["pooled_bias"]]
    else:
        flags, errors = {"cv": record}, []
        numbers = [record["score"], record["measured"], record["sigma_train"]]
    reasons = [f"{name} did not converge" for name, block in flags.items() if not block["converged"]]
    values = np.hstack([np.ravel(np.asarray(v, float)) for v in [*numbers, errors]])
    if not np.all(np.isfinite(values)):
        reasons.append("non-finite number")
    elif np.any(np.asarray(errors, float) <= 0):
        reasons.append("s_se <= 0")
    return reasons


def run_name(record):
    names = {"3": "imaging", "4": "radio", "5": "cv"}
    cell = f"cell{record['cell']}" if record["check"] == "1-2" else names[record["check"]]
    return f"{cell}_seed{record['seed']}"


def unsound(block):
    """Whether a report-only block raised, did not converge, or holds a non-finite number or ``s_se <= 0``."""
    if "error" in block or not (block["converged"] and block.get("scale_converged", True)):
        return True
    groups = block.get("groups", {}).values()
    values = [g[key] for g in groups for key in ("s", "s_se")]
    values += [v for key in ("flux_ratio", "separation") for v in block.get(key, [])]
    return not np.all(np.isfinite(values)) or any(g["s_se"] <= 0 for g in groups)


def report_only_events(record):
    """The same events in report-only quantities of a check 1-2 record: listed, failing nothing."""
    arms = record["arms"]
    blocks = {
        "diagnostic": record["diagnostic_true_binary"],
        "quoted": arms["quoted"],
        "gains_dropped": arms["gains_dropped"],
    }
    if "report_only_gains_2pct" in record:
        blocks["gains_2pct"] = record["report_only_gains_2pct"]
    return [name for name, block in blocks.items() if unsound(block)]


def family_tests(crit, records, radio, cv, imaging):
    """(p-values, bias in s^2 of the tests with a materiality floor, detail) from the seeds that did not fail."""
    family, floor_bias, detail = {}, {}, {}
    for cell, s0 in enumerate(crit["cells"]):
        rows = [r for r in records if r["cell"] == cell]
        for kind in noise_oracle.KINDS if len(rows) > 1 else []:
            values = [r["scales"]["groups"][kind] for r in rows]
            result = noise_family.calibration([v["s"] for v in values], [v["s_se"] for v in values], s0[kind])
            detail[f"calibration/cell{cell}/{kind}"] = result
            family[f"t/cell{cell}/{kind}"] = result["t"]["p"]
            family[f"ks/cell{cell}/{kind}"] = result["ks"]["p"]
            floor_bias[f"t/cell{cell}/{kind}"] = result["t"]["bias"]

    truth = noise_sim.truth(crit["generator"])
    exact_truth = {"flux_ratio": truth[2], "separation": float(np.hypot(*truth[:2]))}
    check2 = crit["check2_coverage"]
    for arm in ("A", "B", "quoted", "gains_dropped") if records else ():
        for name in check2["parameters"]:
            for level in check2["levels"]:
                ran = [r["arms"][arm] for r in records if "error" not in r["arms"][arm]]  # report-only may raise
                if not ran:
                    continue
                pairs = np.array([a[name] for a in ran])
                result = noise_family.coverage(pairs[:, 0], pairs[:, 1], exact_truth[name], level, one_sided=arm == "B")
                detail[f"coverage/{arm}/{name}/{level}"] = result
                if arm in ("A", "B"):
                    family[f"coverage/{arm}/{name}/{level}"] = result["p"]

    if len(imaging) > 1:
        s0 = crit["check3_imaging"]["s0"]
        result = noise_family.calibration([r["s"] for r in imaging], [r["s_se"] for r in imaging], s0)
        detail["calibration/imaging"] = result
        family["t/imaging/vis"], family["ks/imaging/vis"] = result["t"]["p"], result["ks"]["p"]
        floor_bias["t/imaging/vis"] = result["t"]["bias"]

    values = {}
    if len(radio) > 1:
        s0 = noise_radio.radio_s0(crit["check4_radio"]["data"])
        z = np.ravel([(np.array(r["s"]) - s0) / np.array(r["s_se"]) for r in radio])
        detail["radio/ks"] = {"z_mean": float(z.mean()), "z_std": float(z.std(ddof=1))}
        family["ks/radio/z"] = float(stats.kstest(z, "norm").pvalue)
        values["t/radio/chi2"] = [r["chi2_bias"] for r in radio]
        values["t/radio/pooled"] = [r["pooled_bias"] for r in radio]
    if len(cv) > 1:
        values["t/cv/score"] = [r["measured"] - r["prediction"] for r in cv]
    for name, sample in values.items():
        family[name] = float(stats.ttest_1samp(sample, 0.0).pvalue)
        detail[name] = {"mean": float(np.mean(sample)), "std": float(np.std(sample, ddof=1))}
        if name != "t/cv/score":  # no materiality floor on the score
            floor_bias[name] = detail[name]["mean"]
    return family, floor_bias, detail


def refit_item(crit, imaging):
    """Every seed of check 3 has a settled ``s`` within ``max_refits``."""
    late = sum(not r["loop_converged"] for r in imaging)
    return {
        "n": len(imaging),
        "max_refits": max((r["refits"] for r in imaging), default=None),
        "unsettled": late,
        "passed": bool(imaging) and late == 0,
    }


def deterministic_items(crit, records, cv, n_seeds):
    """The exact-ML agreement of check 1 and the seed-by-seed agreement of check 5."""
    exact = [
        abs(r["scales"]["groups"][k]["s"] / r["reference_s"][k] - 1.0)
        for r in records
        if "reference_s" in r
        for k in noise_oracle.KINDS
    ]
    spec = crit["check5_cv"]["by_seed"]
    score = [abs(r["measured"] - r["reference_score"]) for r in cv]
    sigma = [abs(float(np.ravel(r["sigma_train"])[0]) / r["reference_s"] - 1.0) for r in cv]
    worst = lambda values: float(max(values, default=np.inf))  # noqa: E731  (no usable seed: not passed)
    wanted = min(crit["check1_calibration"]["exact_ml"]["seeds"]["count"], n_seeds)  # of every cell and kind
    wanted *= len(crit["cells"]) * len(noise_oracle.KINDS)
    return {
        "exact_ml": {
            "n": len(exact),
            "max_rel": worst(exact),
            "passed": len(exact) == wanted and worst(exact) <= crit["check1_calibration"]["exact_ml"]["rtol"],
        },
        "cv_by_seed": {
            "n": len(cv),
            "max_abs_score": worst(score),
            "max_rel_sigma": worst(sigma),
            "passed": worst(score) <= spec["score_atol"] and worst(sigma) <= spec["sigma_rtol"],
        },
    }


def gains_2pct_bias(crit, records):
    """Mean ``s^2 / s0^2 - 1`` and its standard error per kind in the report-only arm."""
    arm = crit["check1_calibration"].get("report_only_gains_2pct")
    if not arm:
        return None
    rows = [r.get("report_only_gains_2pct") for r in records if r["cell"] == arm["cell"]]
    rows = [r for r in rows if r and "error" not in r and r["converged"]]
    out = {}
    for kind in noise_oracle.KINDS if len(rows) > 1 else []:
        bias = np.array([(r["groups"][kind]["s"] / crit["cells"][arm["cell"]][kind]) ** 2 - 1.0 for r in rows])
        out[kind] = {"bias_s2": float(bias.mean()), "standard_error": float(bias.std(ddof=1) / np.sqrt(bias.size))}
    return {"n": len(rows), **out}


def aggregate(args):
    crit = yaml.safe_load(CRITERIA_FILE.read_text())
    records = [json.loads(p.read_text()) for d in args.dirs for p in sorted(pathlib.Path(d).glob("*_seed*.json"))]
    records = [r for r in records if r["set"] == args.seeds]
    criteria = require_same_commit(records)
    if criteria != criteria_commit(CRITERIA_FILE):
        raise SystemExit("the runs used other criteria than the file now holds")
    if len({(r["virgil_commit"], r["harness_commit"]) for r in records}) != 1:
        raise SystemExit("the runs come from different virgil or harness commits")
    if any(r.get("virgil_dirty") is not False for r in records):
        raise SystemExit("some runs do not record an unmodified virgil")
    if args.seeds == "real" and harness_commit() != records[0]["harness_commit"]:  # harness_commit() refuses edits
        raise SystemExit("a real verdict needs the harness that ran the seeds: check out its commit")
    by_check = {check: [r for r in records if r["check"] == check] for check in ("1-2", "3", "4", "5")}
    wanted = {
        "1-2": {(c, s) for c in range(len(crit["cells"])) for s in seed_range(crit, args.seeds, "1")},
        "3": {(None, s) for s in seed_range(crit, args.seeds, "3")},
        "4": {(None, s) for s in seed_range(crit, args.seeds, "4")},
        "5": {(None, s) for s in seed_range(crit, args.seeds, "5")},
    }
    if not by_check["3"]:
        del by_check["3"]  # virgil N2 not there yet: the verdict is at best ``incomplete``
    for check, rows in by_check.items():
        have = [(r.get("cell"), r["seed"]) for r in rows]
        if len(have) != len(set(have)) or set(have) != wanted[check]:
            raise SystemExit(f"check {check}: {len(wanted[check] - set(have))} runs missing, or some repeated")

    failed_seeds = {run_name(r): why for r in records if (why := failures(r))}
    good = {check: [r for r in rows if run_name(r) not in failed_seeds] for check, rows in by_check.items()}
    detection_runs, radio, cv, imaging = good["1-2"], good["4"], good["5"], good.get("3", [])
    family, floor_bias, detail = family_tests(crit, detection_runs, radio, cv, imaging)
    spec = crit["family"]
    rejected = noise_family.holm(family, spec["size"], spec["fwer"])
    failed = [n for n in rejected if n not in floor_bias or abs(floor_bias[n]) > spec["materiality_s2"]]
    items = deterministic_items(crit, detection_runs, cv, len(seed_range(crit, args.seeds, "1")))
    if "3" in by_check:
        items["refits"] = refit_item(crit, imaging)

    if failed or failed_seeds or not all(item["passed"] for item in items.values()):
        verdict = "failed"
    else:
        verdict = "passed" if len(family) == spec["size"] else "incomplete"

    design = crit["design_conditions"]
    gamma = [min(g["gamma"] / g["n"] for g in r["scales"]["groups"].values()) for r in detection_runs]
    detection = [r["arms"]["A"]["flux_ratio"][0] / r["arms"]["A"]["flux_ratio"][1] for r in detection_runs]
    summary = {
        "verdict": verdict,
        "criteria_commit": criteria,
        "virgil_commit": records[0]["virgil_commit"],
        "virgil_dirty": False,  # refused above otherwise
        "notes": ["check 2 arm B (errors rescaled at the single-star null) is one-sided, so intervals that are too wide "
                  "pass: a pass there is not evidence of calibration"],
        "harness_commit": records[0]["harness_commit"],
        "set": args.seeds,
        "tests_present": len(family),
        "family_size": spec["size"],
        "rejected": rejected,
        "failed": failed,
        "failed_seeds": failed_seeds,
        **items,
        "report_only_gains_2pct": gains_2pct_bias(crit, detection_runs),
        "report_only_events": {run_name(r): e for r in detection_runs if (e := report_only_events(r))},
        "design_conditions": {
            "min_gamma_over_n": min(gamma, default=None),
            "seeds_below_min_gamma": sum(g < design["min_gamma_over_n"] for g in gamma),
            "min_detection_sigma": min(detection, default=None),
            "seeds_below_min_detection": sum(d < design["min_detection_sigma"] for d in detection),
            "imaging_min_gamma_over_n": min((r["gamma_over_n"] for r in imaging), default=None),
            "imaging_seeds_below_min_gamma": sum(r["gamma_over_n"] < design["min_gamma_over_n"] for r in imaging),
        },
        "p_values": family,
        "detail": detail,
        "median_seconds": {c: float(np.median([r["seconds"] for r in rows])) for c, rows in by_check.items()},
    }
    pathlib.Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("detail", "p_values")}, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--check", choices=["1", "3", "4", "5"], required=True)
    p.add_argument("--seeds", choices=["pilot", "real"], required=True)
    p.add_argument("--virgil-commit", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run)
    p = sub.add_parser("aggregate")
    p.add_argument("dirs", nargs="+")
    p.add_argument("--seeds", choices=["pilot", "real"], required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=aggregate)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
