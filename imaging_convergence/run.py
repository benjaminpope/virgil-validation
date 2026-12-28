"""The runner of virgil's held-out imaging test. ``python -m imaging_convergence.run --help``.

Stages, in order: ``manifest`` (at submission), ``prepare`` (datasets and w_D), ``fit`` (run 1's
arms; the ``baseline`` arm in a virgil 0.4.2 environment), ``rereport`` (the new report and objective
of the 0.4.2 fits), ``h2``, ``check`` (H1a on each fit; long, and sharded) and ``score``. A pilot also has ``starts`` and ``starts-report``, which
compare start widths. Every stage skips what is already written, so that a lost task is rerun by
running it again.
"""

import argparse
import os
import platform
import re
import resource
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
from scipy.special import softmax

from . import cases, commits, h2, starts
from .cases import ROOT, planned, planned_optima
from .check.morozov import SolveFailed
from .records import Run, read_json, write_arrays, write_json


def bridge():
    """The virgil calls, imported only by the stages that need them."""
    from virgil_bridge import imaging_convergence

    return imaging_convergence


def shard(items, text):
    index, count = (int(x) for x in text.split("/"))
    if not 0 <= index < count:
        raise commits.Refused(f"shard {text}")
    return items[index::count]


def open_run(out):
    run = Run(out)
    commits.verify(run.manifest)
    commits.same_code(run.manifest, ROOT)
    return run, cases.load_table()


# ----------------------------------------------------------------- stages


def make_manifest(args):
    run = Run(args.out)
    if (run.root / "manifest.json").exists():
        raise commits.Refused(f"{run.root} already has a manifest")
    if args.held_out:
        shas = (args.virgil_commit, args.baseline_commit)
        if not all(re.fullmatch("[0-9a-f]{40}", sha) for sha in shas):
            raise commits.Refused(f"a held-out run names each virgil by its full sha, not {shas}")
        if args.only:
            raise commits.Refused("a held-out run has no selection of fits")
        manifest = commits.held_out(args.virgil_repo, ROOT, args.criteria_commit)
    else:
        manifest = commits.pilot(args.pilot, ROOT)
    manifest.update(
        virgil_commit=args.virgil_commit,
        baseline_commit=args.baseline_commit,
        case_table_sha256=commits.table_hash(),
        only=args.only.split(",") if args.only else None,
    )
    table = cases.load_table()
    for name in manifest["only"] or []:
        cases.fit_by_name(table, name)
    write_json(run.root / "manifest.json", manifest)
    commits.verify(manifest)
    print(manifest)


def prepare(args):
    run, table = open_run(args.out)
    manifest = run.manifest
    wanted = {(fit.dataset, fit.reg) for fit in planned(manifest, table, cases.ARMS)}  # polish too, when selected
    wanted |= {(spec, reg) for spec, reg, _ in planned_optima(manifest, table)}
    wanted = sorted(wanted, key=lambda x: (x[0].name, x[1]))
    failed = []
    for spec, reg in shard(wanted, args.shard):
        try:
            out = run.w_d(table, spec, reg)
        except SolveFailed as error:  # the other cells still get theirs
            failed.append(f"{spec.name} {reg}: {error}")
            continue
        print(spec.name, reg, f"w_D={out['w_D']:.6g} chi2/N={out['chi2_red']:.4f} flagged={out['flagged']}", flush=True)
    if failed:
        raise SystemExit("no w_D: " + "; ".join(failed))


def one(args):
    """One fit and its report, in this process."""
    run, table = open_run(args.out)
    manifest = run.manifest
    fit = cases.fit_by_name(table, args.name)
    polish = fit.arm == "polish"
    key, folder, width = fit.name, "fits", args.start_width
    if width is not None:
        starts.refuse_held_out(manifest)
        if fit.arm != "main":
            raise commits.Refused("start widths are compared on the main arm")
        table, key, folder = starts.at_width(table, width), starts.key(fit, width), starts.FOLDER
    virgil = bridge()
    env = virgil.environment()
    baseline = fit.arm == "baseline"
    if baseline and (env["virgil"] != virgil.BASELINE_VERSION or env["certifies"]):
        raise commits.Refused(f"the baselines run on virgil {virgil.BASELINE_VERSION}, not {env['virgil']}")
    if not baseline and not env["certifies"]:
        raise commits.Refused(f"virgil {env['virgil']} has no certificate")
    if polish and not virgil.can_polish():
        raise commits.Refused(f"virgil {env['virgil']} has no newton_polish")
    if fit.image == "normalized" and not virgil.has_unit_sum():  # else every such fit is an "error"
        raise commits.Refused(f"virgil {env['virgil']} has no LinearImage option {sorted(virgil.UNIT_SUM)}")
    commits.same_virgil(manifest, env, baseline)
    record = {"name": fit.name, **provenance(manifest, env, baseline)}
    # outside the try: a missing dataset or weight, a checker fault or a full disk is not virgil's failure
    run.w_d(table, fit.dataset, fit.reg)
    problem = h2.problem_of(run, table, fit.dataset, fit.reg, fit.factor, fit.image)
    try:
        call = fit_call(run, table, virgil, fit)
        result, seconds, first = virgil.timed_fit(call)
        if polish:
            before = result
            result, more = virgil.timed_polish(call, before, table["polish"]["max_steps"])
            seconds += more
        b, scale = call.image_and_flux(result.values)
        report = None if baseline else call.report(result)
        second = call.report(result, level=2) if polish else None
    except Exception as err:  # noqa: BLE001 - criteria: an exception counts as uncertified
        record.update(status="error", error=f"{type(err).__name__}: {err}"[:2000], traceback=traceback.format_exc()[-4000:])
    else:
        info = {k: v for k, v in result.info.items() if k not in ("loss_history",)}
        record.update(status="ok", seconds=seconds, info=info, chi2_red_raw=problem.chi2_red(b, scale), report=report)
        if width is not None:
            record.update(width=width, checker_J=problem.value(b, scale))
        if first is not None:  # the V^2 stage, whose time is part of ``seconds``
            record["stage1"] = {k: first.info.get(k) for k in ("steps", "stop", "converged", "loss")}
        write_arrays(run.root / folder / f"{key}.npz", **result.values)
        if polish:  # H1c reads the image before the polish
            record["report_level2"] = second
            record["before"] = {k: before.info.get(k) for k in ("method", "steps", "stop", "converged", "loss")}
            write_arrays(run.root / folder / f"{key}.before.npz", **before.values)
    record["peak_rss_gb"] = peak_rss_gb()
    write_json(run.record_path(key, folder), record)
    print(key, record["status"], record.get("seconds"), flush=True)


def fit_call(run, table, virgil, fit):
    """The virgil call of one fit, from its saved dataset and w_D."""
    spec = fit.dataset
    data, pixel_mas, unit = run.dataset(table, spec)
    weight = fit.factor * run.w_d(table, spec, fit.reg)["w_D"]
    flux = cases.start_image(table, spec, pixel_mas, unit, fit.start)
    reference = h2.reference_flux(table, spec) if spec.radio else 1.0
    if fit.image != "softmax":
        flux = flux * reference
    settings = cases.regularizer_settings(table, fit.reg, unit)
    # the criteria: the polish arm fits by L-BFGS-B, then newton_polish; every other arm names no method here
    named = {"method": "lbfgsb"} if fit.arm == "polish" else {}
    return virgil.Call(data, pixel_mas, fit.reg, weight, settings, fit.image, flux, reference, one_step=spec.bare, **named)


def provenance(manifest, env, baseline):
    return {
        "criteria_commit": manifest["criteria_commit"],
        "case_table_commit": manifest["case_table_commit"],
        "vv_commit": manifest["vv_commit"],
        "vv_head": commits.git(ROOT, "rev-parse", "HEAD"),
        "virgil_commit": manifest["baseline_commit" if baseline else "virgil_commit"],
        "environment": env,
        "node_type": os.environ.get("SLURM_JOB_PARTITION", platform.machine()),
        "node": platform.node(),
        "container": os.environ.get("APPTAINER_CONTAINER", os.environ.get("SINGULARITY_CONTAINER")),
    }


def peak_rss_gb():
    scale = 1.0 if sys.platform == "darwin" else 1024.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1e9


def fit_many(args):
    """Each fit of a shard in its own process, so that every ``fit`` call includes its compilation."""
    run, table = open_run(args.out)
    fits = planned(run.manifest, table, tuple(args.arms.split(",")))
    broken = []
    for fit in shard(fits, args.shard):
        fit_in_process(run, table, fit.name, broken)
    stop_if(broken)


def fit_starts(args):
    """A pilot's main-arm fits from each compared start width, and the check's best objective of each."""
    run, table = open_run(args.out)
    starts.refuse_held_out(run.manifest)
    broken = []
    for fit in shard(planned(run.manifest, table, ("main",)), args.shard):
        for width in starts.widths(table):
            fit_in_process(run, table, fit.name, broken, width)
        try:
            starts.best(run, table, fit)
        except SolveFailed as error:  # no w_D for this cell; its fits have no record either
            broken.append((fit.name, str(error)))
    stop_if(broken)


def starts_report(args):
    runs, table = [], cases.load_table()
    for out in args.out:
        runs.append(open_run(out)[0])
    print(starts.report(starts.planned_rows(runs, table, planned)))


def fit_in_process(run, table, name, broken, width=None):
    """One fit in its own process, unless recorded; a fit that leaves no record is added to ``broken``."""
    fit = cases.fit_by_name(table, name)
    key, folder, extra = name, "fits", []
    if width is not None:
        key, folder, extra = starts.key(fit, width), starts.FOLDER, ["--start-width", str(width)]
    if run.record_path(key, folder).exists():
        return
    attempts = run.root / folder / f"{key}.attempts"
    if count(attempts, "timeout") >= 2:
        uncertified(run, key, folder, "time-limit")
        return
    command = [sys.executable, "-m", "imaging_convergence.run", "one", "--out", str(run.root), "--name", name, *extra]
    try:
        done = subprocess.run(command, timeout=table["job"]["time_limit_s"], stderr=subprocess.PIPE,
                              encoding="utf-8", errors="replace")  # fmt: skip
    except subprocess.TimeoutExpired:
        note(attempts, "timeout")
        if count(attempts, "timeout") >= 2:
            uncertified(run, key, folder, "time-limit")
        else:
            broken.append((key, "timeout"))
        return
    code, said = done.returncode, getattr(done, "stderr", None) or ""
    sys.stderr.write(said)
    if code == -signal.SIGTERM:  # the cluster stopping its task, which the criteria rerun
        broken.append((key, code))
    elif code < 0:  # any other signal, which the criteria count as uncertified: never rerun
        status = "compiler-abort" if "LLVM ERROR" in said else "killed" if code == -signal.SIGKILL else "crash"
        uncertified(run, key, folder, status)
    elif code != 0:
        broken.append((key, code))


def stop_if(broken):
    if broken:
        raise SystemExit(f"{len(broken)} fits left no record; rerun them: {broken[:10]}")


def note(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(f"{text} {time.time():.0f}\n")


def count(path, kind):
    return sum(line.startswith(kind) for line in path.read_text().splitlines()) if path.exists() else 0


def uncertified(run, key, folder, status):
    write_json(run.record_path(key, folder), {"name": key, "status": status})


def rereport(args):
    """The new ``kkt_report`` of each 0.4.2 fit, and both objectives by the new virgil."""
    run, table = open_run(args.out)
    virgil = bridge()
    if not virgil.certifies():
        raise commits.Refused("rereport needs the new virgil")
    commits.same_virgil(run.manifest, virgil.environment(), False)
    fits = planned(run.manifest, table, ("baseline",))
    for fit in shard(fits, args.shard):
        path = run.record_path(fit.name, "rereport")
        if path.exists():
            continue
        new = "main" + fit.name.removeprefix("baseline")
        if not (run.record_path(fit.name).exists() and run.record_path(new).exists()):
            print("waiting on", fit.name, new)
            continue
        old_record, new_record = read_json(run.record_path(fit.name)), read_json(run.record_path(new))
        out = {"name": fit.name, "new": new, "environment": virgil.environment()}
        spec = cases.FitSpec("main", fit.dataset, fit.reg, fit.factor)
        call, own = fit_call(run, table, virgil, spec), fit_call(run, table, virgil, fit)
        problem = h2.problem_of(run, table, fit.dataset, fit.reg, fit.factor, spec.image)
        for label, name, record in (("old", fit.name, old_record), ("new", new, new_record)):
            if record["status"] != "ok":
                out[f"{label}_objective"] = None
                continue
            values = saved = run.values(name)
            if label == "old":  # both objectives are of the new fit's parametrization
                values = in_new_pixels(saved, fit.image, spec.image)
            out[f"checker_{label}_J"] = problem.value(*call.image_and_flux(values))
            try:
                out[f"{label}_objective"] = call.objective(values)
                if label == "old":  # certified as it was fitted
                    out["report"] = own.report(own.result_at(saved, record["info"].get("method")))
            except Exception as err:  # noqa: BLE001 - recorded; a missing objective counts as worse
                out[f"{label}_objective"] = None
                out[f"{label}_error"] = f"{type(err).__name__}: {err}"[:500]
        write_json(path, out)
        del call, own
        virgil.release()
        print(fit.name, out.get("old_objective"), out.get("new_objective"), flush=True)


def in_new_pixels(values, old, new):
    """A 0.4.2 fit's values as the new fit's: an optical softmax image as its unit-sum pixels."""
    if old == "softmax" and new == "normalized":
        x = np.asarray(values["log_brightness"], float)
        return {"pixels": softmax(x.ravel()).reshape(x.shape)}
    return values


def run_h2(args):
    """Solve the optima, draw the trials, and call ``kkt_report`` on each."""
    run, table = open_run(args.out)
    optima = planned_optima(run.manifest, table)
    virgil = bridge()
    env = virgil.environment()
    if not env["certifies"]:
        raise commits.Refused(f"virgil {env['virgil']} has no certificate")
    commits.same_virgil(run.manifest, env, False)
    summary = h2.prepare(run, table, optima)
    by_name = {h2.optimum_name(o): o for o in optima}
    for kind, entry in summary.items():
        for name in entry["trials"]:
            path = run.root / "h2" / kind / f"{name}.json"
            if path.exists() and not h2.lacks_level2(name, read_json(path)):
                continue
            spec, reg, factor = by_name[name]
            data, pixel_mas, unit = run.dataset(table, spec)
            with np.load(run.root / "h2" / f"{kind}.npz") as f:
                b = f[name].reshape(spec.npix, spec.npix)
            weight = factor * run.w_d(table, spec, reg)["w_D"]
            settings = cases.regularizer_settings(table, reg, unit)
            image = h2.image_of(reg)
            call = virgil.Call(data, pixel_mas, reg, weight, settings, image, b, h2.reference_flux(table, spec))
            try:
                report = call.report(call.result_at(call.init))
                if reg == "mem":  # run 2 judges Level 2 on the MEM trials
                    report["level2"] = call.report(call.result_at(call.init), level=2)
            except Exception as err:  # noqa: BLE001 - recorded, and failed by the scorer
                report = {"error": f"{type(err).__name__}: {err}"[:500]}
            write_json(path, report | {"environment": env})
            del call
            virgil.release()
        print("h2", kind, len(entry["trials"]), "trials", flush=True)


def check(args):
    """H1a on each recorded fit, saved for ``score``: the exact decrement is too slow to do in one process."""
    from . import score as scorer

    run, table = open_run(args.out)
    arms = cases.ARMS_RUN1 if args.run == 1 else ("polish",)
    for fit, rereport_of in shard(scorer.to_check(planned(run.manifest, table, arms)), args.shard):
        name = f"rereport/{fit.name}" if rereport_of else fit.name
        if not run.record_path(fit.name, "rereport" if rereport_of else "fits").exists():
            print("no record yet", name)
            continue
        out = scorer.checked(run, table, fit, rereport_of)
        print("checked", name, "" if out is None else len(out["failures"]), flush=True)


def score(args):
    from . import score as scorer

    run, table = open_run(args.out)
    result = scorer.score(run, table, args.run)
    result["vv_head"] = commits.git(ROOT, "rev-parse", "HEAD")
    write_json(run.root / "score.json", result)
    print(scorer.summary(result))


def parser():
    p = argparse.ArgumentParser(prog="imaging_convergence.run", description=__doc__.split("\n")[0])
    stages = p.add_subparsers(required=True)

    def stage(name, function, sharded=False):
        s = stages.add_parser(name)
        s.set_defaults(function=function)
        s.add_argument("--out", required=True, help="the run's directory")
        if sharded:
            s.add_argument("--shard", default="0/1", help="index/count")
        return s

    m = stage("manifest", make_manifest)
    kind = m.add_mutually_exclusive_group(required=True)
    kind.add_argument("--held-out", action="store_true")
    kind.add_argument("--pilot", type=int, help="101, 102 or 103")
    m.add_argument("--virgil-repo", help="a virgil checkout, to resolve the criteria commit")
    m.add_argument("--criteria-commit", help="refused unless it is the commit the rule gives")
    m.add_argument("--virgil-commit", required=True, help="the virgil under test")
    m.add_argument("--baseline-commit", required=True, help="virgil 0.4.2")
    m.add_argument("--only", help="pilot only: comma-separated fit names")
    stage("prepare", prepare, sharded=True)
    stage("fit", fit_many, sharded=True).add_argument("--arms", required=True, help="e.g. main,oversampling,flat")
    single = stage("one", one)
    single.add_argument("--name", required=True)
    single.add_argument("--start-width", type=float, help="pilot only: the moments start's width, lambda/B_max")
    stage("starts", fit_starts, sharded=True)
    compare = stages.add_parser("starts-report")
    compare.set_defaults(function=starts_report)
    compare.add_argument("--out", required=True, nargs="+", help="pilot runs' directories")
    stage("rereport", rereport, sharded=True)
    stage("h2", run_h2)
    stage("check", check, sharded=True).add_argument("--run", type=int, choices=(1, 2), default=1)
    stage("score", score).add_argument("--run", type=int, choices=(1, 2), required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if getattr(args, "held_out", False) and not args.virgil_repo:
        raise commits.Refused("a held-out manifest needs --virgil-repo")
    args.function(args)


if __name__ == "__main__":
    main()
