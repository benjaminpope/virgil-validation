"""The machine-readable results file the paper's macro generator reads: ``results/<run>/paper_rows.json``.

Schema (``SCHEMA_VERSION`` 1; additive changes bump the minor part, removals or renames the major) is in README.md,
"Paper results file". One entry in ``rows`` per group (comparison, case, task, config, threads, code, hardware, variant)
of the newest run; one entry in ``comparisons`` per ratio the paper may quote, each with an explicit numerator and
denominator, so "virgil on GPU against the other package on CPU" is a stated definition, not a reading.

  $BENCH_PYTHON paper_rows.py --raw results/r3/raw --run r3 --out results/r3/paper_rows.json [--job-id N ...]

``--run`` is required. Rows are pooled only if they are provably one run's: every row must carry ``settings.run`` and
``settings.slurm_job_id``; a row of another run, two rows for one process of one cell, or rows of one cell from different
Slurm jobs (or vv commits) raise ``RowSelectionError`` (the script exits with its message) instead of entering a median.
``--job-id`` (repeatable) keeps only the rows of those Slurm jobs. A run's cells may legitimately come from several jobs (one
per array task); the rows of one cell may not.

Pure bookkeeping: reads the raw rows (CPU and GPU arm) through ``summarise.load`` / ``summarise.group``, times nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import summarise

HERE = Path(__file__).resolve().parent
SCHEMA_VERSION = "1.0"
OTHER = {"binary": "pmoired", "orbit": "octofitter", "imaging": "ehtim", "alma": "mpol"}
SCRIPT = {
    ("binary", "virgil"): "binary/run_virgil.py", ("binary", "pmoired"): "binary/run_pmoired.py",
    ("orbit", "virgil"): "orbit/run_virgil.py", ("orbit", "octofitter"): "orbit/run_octofitter.jl",
    ("imaging", "virgil"): "imaging/run_virgil.py", ("imaging", "ehtim"): "imaging/run_ehtim.py",
    ("alma", "virgil"): "alma/run_imlup.py", ("alma", "mpol"): "alma/run_imlup.py",
}


def task_name(comparison: str, case: str, task: str) -> str:
    """binary-T1..T3, orbit-A / orbit-B (from the case id), imaging-<task>, alma-<task>."""
    if comparison == "orbit":
        return "orbit-" + ("B" if case.startswith("O-B") else "A")
    return f"{comparison}-{task}"


def threads_held(g: dict, hardware: str) -> bool | None:
    """True only if every timed process of the group held its thread count; None on the GPU arm, or for rows written
    before the harness recorded it (those can only be refuted, by their ``threads_not_held`` flag)."""
    if hardware == "gpu":
        return None
    vals = [r.get("threads_held") for r in g["rows"]]
    if any(v is False for v in vals) or "threads_not_held" in g["flags"]:
        return False
    return True if vals and all(v is True for v in vals) else None


def matched_objective(g: dict) -> bool | None:
    """For time-to-target rows: True only if every timed fit reached the common target. None for fixed-work rows.
    ``g["rows"]`` keeps only the ok processes when any succeeded, so a group with a failed process is False here."""
    vals = [r["accuracy"].get("matched_objective") for r in g["rows"] if "matched_objective" in r["accuracy"]]
    if not vals:
        return None
    return g["n_ok"] == g["n_proc"] and all(v is True for v in vals)


def counted(g: dict) -> bool:
    """Equal work in both codes (``summarise.counted``) and scored: O-A-real is period-informed and not scored; imaging
    ladder, stop_* and off-grid native rows are not equal work and enter the paper only through their own analyses."""
    return summarise.counted(g["key"]) and g["key"][1] != "O-A-real"


# accuracy fields of the time-to-target rows (imaging maxent, ALMA) copied to the entry as they are: the time to each declared
# tolerance, the objective at the start and at convergence of each code, the targets
PASS_THROUGH = ("t_at_tol_frac", "j_start", "j_conv", "j_target", "tol_frac", "target_reached")


def row_entry(g: dict, hardware: str) -> dict:
    comp, case, task, config, threads = g["key"]
    first = g["rows"][0]
    acc = first.get("accuracy", {})
    prov = first.get("provenance") if isinstance(first.get("provenance"), dict) else {}
    ver = prov.get("versions") or first["settings"].get("versions") or {}     # Octofitter keeps its versions in settings
    return {
        "task": task_name(comp, case, task), "comparison": comp, "case": case, "config": config,
        "package": g["code"], "variant": g["variant"],
        "package_version": ver.get({"virgil": "virgil-astro", "ehtim": "ehtim", "pmoired": "pmoired"}.get(g["code"], g["code"])),
        "hardware": hardware,
        "device": first["settings"].get("gpu") if hardware == "gpu" else prov.get("chip"),
        "threads": threads, "threads_held": threads_held(g, hardware),
        "cpu_over_wall": summarise.med([r.get("cpu_ratio") for r in g["rows"]]),
        "affinity_cores": first.get("affinity_cores"),
        "t_warm_median": g["warm"]["median"], "t_warm_min": g["warm"]["min"], "t_warm_max": g["warm"]["max"],
        "t_cold_median": g["t_cold"], "t_fresh_median": g["t_fresh"],
        "n_processes": g["n_proc"], "n_ok": g["n_ok"],
        "matched_objective": matched_objective(g), "counted": counted(g),
        "objective_target": acc.get("objective_target"), "objective_reached": acc.get("objective_reached"),
        **{k: acc[k] for k in PASS_THROUGH if k in acc},
        "status": g["status"], "flags": g["flags"], "run": g["run"],
        "script": "benchmarks/paper_performance/" + SCRIPT.get((comp, g["code"]), "?"),
        "script_repo": "benjaminpope/virgil-validation", "script_commit": prov.get("vv_commit"),
    }


BASIS_FIELD = {"warm": "t_warm_median", "cold": "t_cold_median", "fresh": "t_fresh_median"}


def _valid(a: dict, b: dict, basis: str) -> tuple[bool, str | None]:
    for r in (a, b):
        if r["status"] != "ok":
            return False, f"{r['package']} {r['hardware']} status {r['status']}"
        if r["hardware"] == "cpu" and r["threads_held"] is not True:     # confirmed, not merely not refuted
            return False, f"{r['package']} cpu threads_held {r['threads_held']}"
        if r["matched_objective"] is False:
            return False, f"{r['package']} {r['hardware']} did not reach the matched objective"
        if not r["counted"]:
            return False, f"{r['task']} {r['case']} is not an equal-work comparison (summarise.counted)"
        t = r[BASIS_FIELD[basis]]
        if t is None or not t > 0:
            return False, f"{r['package']} {r['hardware']} has no positive {basis} time ({t})"
    return True, None


def _ratio(num: dict, den: dict, basis: str) -> dict:
    f = BASIS_FIELD[basis]
    n, d = num[f], den[f]
    out = {"ratio": n / d if n is not None and d else None, "lo": None, "hi": None}
    if basis == "warm" and None not in (num["t_warm_min"], num["t_warm_max"], den["t_warm_min"], den["t_warm_max"]) \
            and den["t_warm_min"] and den["t_warm_max"]:
        out.update(lo=num["t_warm_min"] / den["t_warm_max"], hi=num["t_warm_max"] / den["t_warm_min"])
    return out


def _side(r: dict) -> dict:
    return {"package": r["package"], "hardware": r["hardware"], "threads": r["threads"], "variant": r["variant"]}


def comparisons(rows: list[dict]) -> list[dict]:
    """CPU: other / virgil at equal threads (warm, cold, fresh). GPU: other package on CPU at 1 thread (on GPU for MPoL,
    which has a GPU arm) / virgil on GPU (warm). Also virgil CPU 1 thread / virgil GPU (warm)."""
    idx = {(r["comparison"], r["case"], r["task"], r["config"], r["threads"], r["package"], r["hardware"], r["variant"]): r
           for r in rows}
    out = []

    def add(cid, num, den, basis, kind):
        ok, why = _valid(num, den, basis)
        out.append({"id": cid, "kind": kind, "task": den["task"], "case": den["case"], "config": den["config"],
                    "basis": basis, "numerator": _side(num), "denominator": _side(den),
                    **_ratio(num, den, basis), "valid": ok, "why_invalid": why})

    for (comp, case, task, config, threads, pkg, hw, variant), v in idx.items():
        if pkg != "virgil":
            continue
        other = OTHER.get(comp)
        base = f"{v['task']}-{case}-{config}" + (f"-{variant}" if variant else "")
        if hw == "cpu":
            o = idx.get((comp, case, task, config, threads, other, "cpu", None))
            if o:
                for basis in ("warm", "cold", "fresh"):
                    add(f"{base}-cpu{threads}-{basis}", o, v, basis, "other_cpu_over_virgil_cpu")
        else:
            o = idx.get((comp, case, task, config, 1, other, "gpu", None)) if comp == "alma" else None
            o = o or idx.get((comp, case, task, config, 1, other, "cpu", None))
            if o:
                add(f"{base}-gpu", o, v, "warm", f"other_{o['hardware']}_over_virgil_gpu")
            vc = idx.get((comp, case, task, config, 1, "virgil", "cpu", variant))
            if vc:
                add(f"{base}-virgil-cpu-over-gpu", vc, v, "warm", "virgil_cpu_over_virgil_gpu")
    return sorted(out, key=lambda c: c["id"])


def git_head(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance only
        return None


class RowSelectionError(ValueError):
    """The raw rows are not one run's, one job's per cell, one row per process: nothing is pooled."""


PROCESS = re.compile(r"__p(\d+)(?:__r\d+(?:gpu)?)?\.json$")


def _vv_commit(r: dict):
    p = r.get("provenance")
    return p.get("vv_commit") if isinstance(p, dict) else None


def _names(files: list[str]) -> str:
    return ", ".join(files[:5]) + (" ..." if len(files) > 5 else "")


def select_rows(loaded: list[dict], run: str, jobs=(), *, allow_other_runs: bool = False) -> list[dict]:
    """The rows of run ``run`` (and, if given, of Slurm jobs ``jobs``), after the provenance checks (RowSelectionError).

    Checked on the rows of one device arm: each row names its run and its Slurm job (``settings.run``, ``settings.slurm_job_id``);
    no row of another run is present (unless ``allow_other_runs``, which drops them); a process of a cell appears once (the
    ``__p<n>`` of the file name, whatever its suffix); all rows of a cell (the ``summarise.group`` key, plus the populated-cache
    flag) come from one Slurm job and one vv commit, so a hand-rebuilt or older row never joins a newer run's processes.
    """
    # a not_run row (a documented skip the matrix writes with no process behind it) has no job to name; it measures nothing
    lacking = [r["_file"] for r in loaded
               if not r["settings"].get("run") or not (r["settings"].get("slurm_job_id") or r["status"] == "not_run")]
    if lacking:
        raise RowSelectionError(f"{len(lacking)} row(s) lack settings.run or settings.slurm_job_id, so their run cannot be "
                                f"verified: {_names(lacking)}. Move them out of the raw directory or regenerate them with "
                                f"--run-id / --slurm-job-id")
    other = sorted({str(r["settings"]["run"]) for r in loaded} - {run})
    if other and not allow_other_runs:
        files = [r["_file"] for r in loaded if str(r["settings"]["run"]) != run]
        raise RowSelectionError(f"rows of run(s) {other} in the raw directory selected for run {run!r}: {_names(files)}. "
                                f"Use the run's own directory (or --allow-other-runs)")
    rows = [r for r in loaded if str(r["settings"]["run"]) == run]
    if jobs:
        rows = [r for r in rows if str(r["settings"].get("slurm_job_id")) in {str(j) for j in jobs}]
    seen, cells = {}, {}
    for r in rows:
        key, variant = summarise.ident(r)
        cell = (key, r["code"], variant, r["settings"].get("jax_cache") == "populated")
        m = PROCESS.search(r["_file"])
        if m:
            if (cell, m.group(1)) in seen:
                raise RowSelectionError(f"duplicate rows for {cell[0]} {r['code']} process p{m.group(1)}: "
                                        f"{seen[(cell, m.group(1))]} and {r['_file']}")
            seen[(cell, m.group(1))] = r["_file"]
        cells.setdefault(cell, []).append(r)
    for cell, rs in cells.items():
        by = {}
        for r in rs:
            if r["settings"].get("slurm_job_id"):
                by.setdefault((str(r["settings"]["slurm_job_id"]), _vv_commit(r)), []).append(r["_file"])
        jobs_here = {j for j, _ in by}
        commits = {c for _, c in by if c}
        if len(jobs_here) > 1 or len(commits) > 1:
            raise RowSelectionError(f"cell {cell[0]} {cell[1]} mixes jobs {sorted(jobs_here)} / vv commits "
                                    f"{sorted(c[:7] for c in commits)}: "
                                    + "; ".join(f"job {j} commit {str(c)[:7]}: {_names(f)}" for (j, c), f in by.items())
                                    + ". Pool one run only: move the stale rows aside, or pass --job-id")
    return rows


def build(raw, run: str | None = None, select_jobs=(), *, allow_other_runs: bool = False) -> dict:
    rows, jobs, pins = [], set(), set()
    for hardware, gpu in (("cpu", False), ("gpu", True)):
        loaded = summarise.load(raw, gpu=gpu)
        if run:
            loaded = select_rows(loaded, run, select_jobs, allow_other_runs=allow_other_runs)
        jobs |= {str(r["settings"]["slurm_job_id"]) for r in loaded if r["settings"].get("slurm_job_id")}
        pins |= {r["provenance"].get("virgil_pin") for r in loaded if r["provenance"].get("virgil_pin")}
        rows += [row_entry(g, hardware) for g in summarise.group(loaded).values()]
    head = git_head(HERE) or os.environ.get("BENCH_VV_COMMIT")
    for r in rows:                    # runners that record no vv commit (Octofitter) ran from the same checkout
        r["script_commit"] = r["script_commit"] or head
    rows.sort(key=lambda r: (r["task"], r["case"], r["config"], r["package"], r["hardware"], r["threads"],
                             r["variant"] or ""))
    return {"schema_version": SCHEMA_VERSION,
            "run": {"run_id": run, "vv_commit": head, "virgil_pins": sorted(pins), "slurm_job_ids": sorted(jobs),
                    "ratio_convention": "ratio = numerator time / denominator time; above 1 the denominator (virgil) is "
                                        "faster. GPU comparisons: other package on CPU, 1 thread (MPoL: on GPU) over "
                                        "virgil on one GPU, warm (JAX compile excluded)."},
            "rows": rows, "comparisons": comparisons(rows)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default=str(HERE / "results" / "raw"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", required=True, help="the BENCH_RUN_ID to pool (e.g. r3); rows of any other run raise")
    ap.add_argument("--job-id", action="append", default=[], help="keep only rows of this Slurm job (repeatable)")
    ap.add_argument("--allow-other-runs", action="store_true", help="drop, rather than refuse, rows of other runs in --raw")
    a = ap.parse_args(argv)
    try:
        res = build(a.raw, a.run, a.job_id, allow_other_runs=a.allow_other_runs)
    except RowSelectionError as e:
        raise SystemExit(f"paper_rows: {e}") from None
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"{len(res['rows'])} rows, {len(res['comparisons'])} comparisons -> {a.out}")


if __name__ == "__main__":
    main()
