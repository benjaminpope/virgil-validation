"""Rebuild the IM Lup rows from a finished run directory, with no GPU and no data.

``run.json``, ``scored.json`` and ``target.json`` are all written before the score phase's ``write_row``, so a run whose row writing failed
(job 22286010: unknown flag ``target_set_by_budget``) is recovered from its saved run directory:

    python alma/rebuild_rows.py RUN_DIR [--rows-dir DIR]

``RUN_DIR`` holds ``virgil/`` and ``mpol/`` (each with ``run.json`` and ``scored.json``) and ``target.json``. One row per code is written, as
``run_imlup.py --score`` does.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import imlup_lib as lib  # noqa: E402


def load_scored(run_dir):
    """The scored records of one code from its ``scored.json`` cache, sorted by ``t`` (as ``score_code`` returns them)."""
    return sorted(lib.read_json(Path(run_dir) / "scored.json").values(), key=lambda r: r["t"])


def rebuild(out, rows_dir=None):
    from run_imlup import row_for

    out = Path(out)
    codes = [c for c in ("virgil", "mpol") if (out / c / "run.json").exists() and (out / c / "scored.json").exists()]
    if not codes or not (out / "target.json").exists():
        raise SystemExit(f"{out}: needs target.json and, per code, run.json and scored.json (found codes: {codes})")
    target = lib.read_json(out / "target.json")
    paths = []
    for c in codes:
        run = lib.read_json(out / c / "run.json")
        problem = lib.Problem(**run["problem"])
        paths.append(common.write_row(row_for(c, run, load_scored(out / c), target, problem), out_dir=rows_dir))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--rows-dir")
    a = ap.parse_args()
    for p in rebuild(a.run_dir, a.rows_dir):
        print(p)
