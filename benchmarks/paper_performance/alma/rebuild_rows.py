"""Rebuild the IM Lup rows from a finished run directory, with no GPU and no data.

``run.json``, ``scored.json`` and ``target.json`` are all written before the score phase's ``write_row``, so a run whose row writing failed
(job 22286010: unknown flag ``target_set_by_budget``) is recovered from its saved run directory:

    python alma/rebuild_rows.py RUN_DIR [--rows-dir DIR] [--run-id r3 --slurm-job-id N]

``RUN_DIR`` holds ``target.json`` and, per code, ``{code}/run.json`` + ``{code}/scored.json`` (a run directory) or ``imlup_{code}_run.json`` + ``imlup_{code}_scored.json``
(what ``r3_gpu.sbatch`` copies into a task archive). Old ``run.json`` files carry no run id or Slurm job id: give ``--run-id r3 --slurm-job-id 22286010`` (refused otherwise,
so a row is never stamped with the wrong run). Both codes named in ``target.json`` must be present. One row per code is written, as
``run_imlup.py --score`` does, after the same gates (same problem, a start iterate at t = 0, the same J_start, a ``target.json`` whose J_start is
theirs). It refuses what it cannot verify: a stale ``scored.json`` entry it cannot tell from the current one, or a snapshot with no score.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import imlup_lib as lib  # noqa: E402


def load_scored(run_dir, scored_path=None):
    """The scored records of one code from its ``scored.json`` cache, sorted by ``t``, one per snapshot file.

    ``score_code`` keeps only the entries whose key matches a snapshot file as it is now; a rewritten snapshot leaves its old entry in the cache.
    With the snapshots present, the entry whose key matches is taken (and every snapshot must have one). Without them (a tar of the run that left
    them out) the entries are matched by their ``file`` field, and two entries for one file cannot be told apart: that is an error.
    """
    from run_imlup import snapshot_files, snapshot_key

    run_dir = Path(run_dir)
    cache = lib.read_json(scored_path or run_dir / "scored.json")
    snaps = snapshot_files(run_dir)
    if snaps:
        recs = []
        for p in snaps:
            if snapshot_key(run_dir, p) not in cache:
                raise SystemExit(f"{run_dir}: snapshot {p.name} has no entry in scored.json (extracted with different mtimes? re-score with run_imlup.py --score)")
            recs.append(cache[snapshot_key(run_dir, p)])
        return sorted(recs, key=lambda r: r["t"])
    by_file = {}
    for r in cache.values():
        by_file.setdefault(r.get("file", r["t"]), []).append(r)
    dup = sorted(str(f) for f, rs in by_file.items() if len(rs) > 1)
    if dup:
        raise SystemExit(f"{run_dir}: scored.json has several entries for {dup[:5]} and no snapshots to tell the current one: cannot rebuild; re-score")
    return sorted((rs[0] for rs in by_file.values()), key=lambda r: r["t"])


def check_gates(problem, runs, scored, target):
    """The gates ``cmd_score`` applies before it writes ``target.json``, on the saved records (SystemExit on a failure)."""
    codes = list(runs)
    for c in codes[1:]:
        diff = problem.same_problem(runs[c]["problem"])
        if diff:
            raise SystemExit(f"the two runs are not the same problem: {diff} differ")
    for c in codes:
        if scored[c][0]["t"] != 0.0:
            raise SystemExit(f"{c}: no start iterate at t = 0")
    j0 = [scored[c][0]["J"] for c in codes]
    if max(j0) - min(j0) > 1e-6 * abs(max(j0)):
        raise SystemExit(f"the two codes did not start from the same image (J_start {j0})")
    for c in codes:
        want = target.get("converged", {}).get(c)
        if want is not None and abs(lib.converged_objective(scored[c]) - want) > 1e-9 * abs(want):
            raise SystemExit(f"{c}: converged objective of the scored records {lib.converged_objective(scored[c])} is not target.json's {want}: stale or foreign scores")
    if abs(target["j_start"] - j0[0]) > 1e-6 * abs(j0[0]):
        raise SystemExit(f"target.json J_start {target['j_start']} is not the scored J at t = 0 ({j0[0]}): a target.json from another run?")
    for c in codes:                                   # a partly written scored.json
        n = runs[c].get("n_snapshots")
        if n is not None and len(scored[c]) < n:
            raise SystemExit(f"{c}: {len(scored[c])} scored records for {n} snapshots: scored.json is incomplete")
    if target.get("rule") == "worse converged + tol":  # the target is the one these scores give
        if set(codes) != {"virgil", "mpol"} or set(target.get("converged", ())) != set(codes):
            raise SystemExit(f"a matched target needs both codes' scores (have {codes}, target.json has {sorted(target.get('converged', ()))})")
        worst = max(lib.converged_objective(scored[c]) for c in codes)
        tol = max(float(target["tol_abs"]), float(target["tol_frac"]) * (j0[0] - worst))
        if abs(target["target"] - (worst + tol)) > 1e-9 * abs(target["target"]) or target["worse_code"] != max(codes, key=lambda c: lib.converged_objective(scored[c])):
            raise SystemExit(f"target.json target {target['target']} is not worse converged + tol from these scores ({worst + tol}): a target.json from another run?")
        if (worst < j0[0]) != target.get("valid", True) and target.get("valid", True) is not False:
            raise SystemExit("target.json is marked valid but the worse code never went below J_start")
        want_budget = lib.set_by_budget(scored[target["worse_code"]], runs[target["worse_code"]].get("wall_s"))
        if bool(target.get("set_by_budget")) != want_budget:
            raise SystemExit(f"target.json set_by_budget {target.get('set_by_budget')} disagrees with the scores ({want_budget})")
    if "mpol" in codes:                                # the evaluator gate of cmd_score
        own = runs["mpol"].get("mpol_own_chi2")
        ec = target.get("evaluator_check")
        if own:
            last = max(scored["mpol"], key=lambda r: r["t"])
            rel = abs(last["chi2_raw"] / own["chi2_raw"] - 1)
            passed = bool(rel <= (ec or {}).get("tol", 1e-3))
        else:
            passed = False
        if ec is None or bool(ec.get("passed")) != passed:
            raise SystemExit(f"target.json evaluator_check {ec} disagrees with MPoL's own chi^2 vs the evaluator (passed {passed}): re-score")
        if not passed and target.get("valid", True):
            raise SystemExit("the evaluator check failed but target.json is marked valid")


def _paths(out, c):
    """(run.json, scored.json) of code ``c``: ``out/{c}/`` (a run directory) or ``out/imlup_{c}_*.json`` (a task archive), else None."""
    for run, sc in ((out / c / "run.json", out / c / "scored.json"), (out / f"imlup_{c}_run.json", out / f"imlup_{c}_scored.json")):
        if run.exists() and sc.exists():
            return run, sc
    return None


def rebuild(out, rows_dir=None, *, run_id=None, slurm_job_id=None):
    from run_imlup import row_for

    out = Path(out)
    if not (out / "target.json").exists():
        raise SystemExit(f"{out}: no target.json")
    target = lib.read_json(out / "target.json")
    want = list(target.get("converged") or ("virgil", "mpol"))
    paths = {c: _paths(out, c) for c in want}
    missing = [c for c, p in paths.items() if p is None]
    if missing:
        raise SystemExit(f"{out}: target.json names {want} but {missing} lack run.json + scored.json (run directory or imlup_CODE_*.json layout)")
    runs = {c: lib.read_json(paths[c][0]) for c in want}
    for c, r in runs.items():
        if not ((run_id or r.get("run_id")) and (slurm_job_id or r.get("slurm_job_id"))):
            raise SystemExit(f"{c}: run.json carries no run_id / slurm_job_id: pass --run-id (e.g. r3) and --slurm-job-id (e.g. 22286010) so the rows are not stamped with another run")
    problem = lib.Problem(**runs[want[0]]["problem"])
    scored = {c: load_scored(paths[c][0].parent, paths[c][1]) for c in want}
    check_gates(problem, runs, scored, target)
    return [common.write_row(row_for(c, runs[c], scored[c], target, problem, run_id=run_id, slurm_job_id=slurm_job_id), out_dir=rows_dir) for c in want]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--rows-dir")
    ap.add_argument("--run-id", help="the timed run's id, e.g. r3 (needed when run.json predates the field)")
    ap.add_argument("--slurm-job-id", help="the timed run's Slurm job id, e.g. 22286010")
    a = ap.parse_args()
    for p in rebuild(a.run_dir, a.rows_dir, run_id=a.run_id, slurm_job_id=a.slurm_job_id):
        print(p)
