"""Rebuild the IM Lup rows from a finished run directory, with no GPU and no data.

``run.json``, ``scored.json`` and ``target.json`` are all written before the score phase's ``write_row``, so a run whose row writing failed
(job 22286010: unknown flag ``target_set_by_budget``) is recovered from its saved run directory:

    python alma/rebuild_rows.py RUN_DIR [--rows-dir DIR]

``RUN_DIR`` holds ``virgil/`` and ``mpol/`` (each with ``run.json`` and ``scored.json``) and ``target.json``. One row per code is written, as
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


def load_scored(run_dir):
    """The scored records of one code from its ``scored.json`` cache, sorted by ``t``, one per snapshot file.

    ``score_code`` keeps only the entries whose key matches a snapshot file as it is now; a rewritten snapshot leaves its old entry in the cache.
    With the snapshots present, the entry whose key matches is taken (and every snapshot must have one). Without them (a tar of the run that left
    them out) the entries are matched by their ``file`` field, and two entries for one file cannot be told apart: that is an error.
    """
    from run_imlup import snapshot_files, snapshot_key

    run_dir = Path(run_dir)
    cache = lib.read_json(run_dir / "scored.json")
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
    if abs(target["j_start"] - j0[0]) > 1e-6 * abs(j0[0]):
        raise SystemExit(f"target.json J_start {target['j_start']} is not the scored J at t = 0 ({j0[0]}): a target.json from another run?")


def rebuild(out, rows_dir=None):
    from run_imlup import row_for

    out = Path(out)
    codes = [c for c in ("virgil", "mpol") if (out / c / "run.json").exists() and (out / c / "scored.json").exists()]
    if not codes or not (out / "target.json").exists():
        raise SystemExit(f"{out}: needs target.json and, per code, run.json and scored.json (found codes: {codes})")
    target = lib.read_json(out / "target.json")
    runs = {c: lib.read_json(out / c / "run.json") for c in codes}
    problem = lib.Problem(**runs[codes[0]]["problem"])
    scored = {c: load_scored(out / c) for c in codes}
    check_gates(problem, runs, scored, target)
    return [common.write_row(row_for(c, runs[c], scored[c], target, problem), out_dir=rows_dir) for c in codes]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--rows-dir")
    a = ap.parse_args()
    for p in rebuild(a.run_dir, a.rows_dir):
        print(p)
