"""Pull campaign: are virgil's fits unbiased and its Laplace uncertainties
right? (Criteria and design committed in design/pull_campaign.yml and its
addendum design/pull_campaign_precision.yml, whose last git commits are
recorded in every task output and in the summary, with the SHA-256 of both
files' bytes and of the imported virgil tree: no environment variable is
trusted for a commit.)

For each cell (a scene and a fitter), N >= 1000 noisy realisations from our
simulator (crosscheck.simulate.observe) are fitted by virgil, and each
parameter's pull (fit - truth) / sigma is recorded. The mean and the sd of the
pulls are tested against 0 and 1, under one Holm family at 1% (v1, reported as
``pass``), and shown equivalent to N(0, 1) within the addendum's margins (pull
mean within +-0.2 sigma, pull sd within [0.8, 1.2]; two one-sided tests at 5 %
per side, 40 of them: ``precision.verdict`` is equivalent, different or
inconclusive, and every parameter's bias and width are written with their
intervals whatever the verdict). The pull tests
of a few hundred draws in tests/ are regression smoke tests; this is the
calibration claim.

    python scripts/pull_campaign.py run --cell C --task T --seed-base S [--draws N] --out DIR
    python scripts/pull_campaign.py aggregate DIR [DIR ...] --summary FILE

``run`` writes DIR/pull_<cell>_<T>.json after every draw (a task stopped by
its time limit resumes). ``aggregate`` applies the committed criteria.
"""

import argparse
import hashlib
import inspect
import json
import pathlib
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import crosscheck.preregistration as prereg  # noqa: E402
from crosscheck import precision as P  # noqa: E402

CRITERIA_FILE = ROOT / "design" / "pull_campaign.yml"
PRECISION_FILE = ROOT / "design" / "pull_campaign_precision.yml"  # the addendum: equivalence margins (V08b)
LOCK_FILES = ("uv.lock", "requirements-vr1.txt")  # the lock of the release workflow (V12); hashed if present
UTS4 = np.array([[-9.925, -20.335], [14.887, 30.502], [44.915, 66.183], [103.306, 43.999]])
UTS3 = np.array([[-9.925, -20.335], [14.887, 30.502], [103.306, 43.999]])
HA4, HA3 = np.linspace(-3, 3, 5), np.linspace(-3, 3, 7)
WL = np.linspace(1.5e-6, 2.4e-6, 6)
GRID_TRUTH = (6.0, -4.0, 0.03)  # dra, ddec, flux
DISK_DIAM = 1.8
SCENES = ("binary", "resolved_star_companion", "star_envelope", "star_rim")


def spec():
    import yaml

    return yaml.safe_load(CRITERIA_FILE.read_text())


def precision_spec():
    import yaml

    return yaml.safe_load(PRECISION_FILE.read_text())


def file_sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def virgil_tree_sha256():
    """N1: SHA-256 over the ``.py`` files (relative path, then bytes, in sorted order) of the virgil package this
    process actually imported. It is informational: recorded and compared between tasks, but tied to no expected value
    here (the readout compares it with ``git ls-tree`` of TAG, N1), so on its own it does not prove which virgil ran. It is required in every task and the summary; ``virgil_commit`` is
    recorded when known and is null otherwise (never a reason to crash). The readout (V11) compares every campaign's
    digest with ``git ls-tree`` of TAG, by design: nothing here does."""
    import virgil

    base = pathlib.Path(virgil.__file__).resolve().parent
    h = hashlib.sha256()
    for f in sorted(base.rglob("*.py"), key=lambda f: f.relative_to(base).as_posix()):  # git ls-tree order, as V08a
        h.update(f.relative_to(base).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def lock_hash():
    """(file name, SHA-256) of the first lock file present in the repository, or (None, None) before V12 adds one."""
    for name in LOCK_FILES:
        if (ROOT / name).exists():
            return name, file_sha256(ROOT / name)
    return None, None


def git_criteria_commit(path):
    """The last commit of ``path``, from git only: ``CRITERIA_COMMIT`` is never trusted (the criteria file bytes are
    recorded as a digest as well). Outside a git checkout (a ``git archive`` snapshot, V09) it is None: the byte digests
    are the record, and ``aggregate`` (in a checkout) verifies them against the committed files."""
    import subprocess

    top = subprocess.run(["git", "-C", str(pathlib.Path(path).resolve().parent), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode:
        return None
    return prereg.criteria_commit(path, root=pathlib.Path(top.stdout.strip()))  # the repository the file is in


def provenance():
    """What a task or a summary records about the code and criteria it ran: both criteria commits and file digests,
    the virgil tree digest, the lock hash. Refuses uncommitted criteria."""
    import subprocess

    lock_name, lock_sha = lock_hash()
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)
    head, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", "src", "scripts", "design", "tests")
    in_git = head.returncode == 0 and status.returncode == 0
    # fail closed: a checkout is clean only if git says so (untracked files under the code directories count);
    # a git-archive snapshot is unknown (None), and the readout checks it against the freeze manifest
    return {"vv_commit": head.stdout.strip() if head.returncode == 0 else None,
            "vv_dirty": (bool(status.stdout.strip()) if in_git else None),
            "criteria_commit": git_criteria_commit(CRITERIA_FILE),
            "precision_criteria_commit": git_criteria_commit(PRECISION_FILE),
            "criteria_sha256": file_sha256(CRITERIA_FILE), "precision_criteria_sha256": file_sha256(PRECISION_FILE),
            "virgil_tree_sha256": virgil_tree_sha256(), "lock_file": lock_name, "lock_sha256": lock_sha}


def sky_source_without_arcs():
    """sky.py minus the arc functions (no pull-campaign scene draws an arc) and
    minus blank lines, so that changing the arc weight, as virgil did, does
    not invalidate the committed campaign result."""
    import ast

    src = (ROOT / "src" / "crosscheck" / "sky.py").read_text()
    drop = set()
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in ("arc_curve", "arc_curve_gaussian"):
            drop.update(range(node.lineno - 1, node.end_lineno))
    return "".join(ln for i, ln in enumerate(src.splitlines(keepends=True)) if i not in drop and ln.strip())


def design_hash():
    """The experiment the registered file describes only in words: the
    arrays, grids, truths and the code that draws and fits, and our
    simulator's and scenes' sources."""
    config = {"UTS4": UTS4.tolist(), "UTS3": UTS3.tolist(), "HA4": HA4.tolist(), "HA3": HA3.tolist(),
              "WL": WL.tolist(), "GRID_TRUTH": GRID_TRUTH, "DISK_DIAM": DISK_DIAM, "SCENES": list(SCENES)}
    h = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for fn in (draw, param_names):
        h.update(inspect.getsource(fn).encode())
    for name in ("simulate.py", "array.py"):
        h.update((ROOT / "src" / "crosscheck" / name).read_bytes())
    h.update(sky_source_without_arcs().encode())
    h.update((ROOT / "src" / "virgil_bridge" / "__init__.py").read_bytes())
    return h.hexdigest()[:16]


def campaign_seed_base(freeze_sha, name="pull"):
    """N6: the seed base of a campaign, from the freeze sha (the rehearsal passes the literal string ``rehearsal``)."""
    return int(hashlib.sha256(f"{freeze_sha}:campaign:{name}".encode()).hexdigest()[:8], 16)


def virgil_dirty():
    """Whether the virgil tree the campaign runs was edited, as the installer's record says (``stamp_campaign`` refuses
    a dirty one). PIN_COMMIT is not trusted; the tree digest of ``provenance`` is the evidence."""
    from evidence.meta import virgil_source

    import virgil

    src = virgil_source()
    if not src.get("commit"):
        return True  # unknown provenance is not clean
    tree = pathlib.Path(virgil.__file__).resolve().parent
    url = src.get("url") or ""
    if url.startswith("file://"):
        root = pathlib.Path(url[len("file://"):]).resolve()
        if root not in (tree, *tree.parents):
            return True  # the imported tree is not the checkout the record describes (PYTHONPATH shadowing)
    else:
        from importlib import metadata

        site = pathlib.Path(str(metadata.distribution("virgil-astro").locate_file(""))).resolve()
        if site not in tree.parents:
            return True
    return not (src.get("dirty") is False and bool(src.get("commit")) and bool(url))  # None (git failed) is dirty


def virgil_commit():
    from evidence.meta import virgil_source

    return virgil_source()["commit"]


def scene_of(name):
    import virgil_bridge as vb

    return getattr(vb, "binary" if name == "uniform_disk" else name)()


def param_names(cell):
    """Parameter labels of a cell, in the order of its pulls."""
    c = spec()["cells"][cell]
    if c["fitter"] == "grid_laplace":
        return ["flux"]
    if c["scene"] == "uniform_disk":
        return ["diam"]
    scene = scene_of(c["scene"])
    names = []
    for p, v in scene.truth.items():
        n = np.size(v)
        names += [p] if n == 1 else [f"{p}[{i}]" for i in range(n)]
    return names


def draw(cell, seed, tmp):
    """One noisy realisation of a cell, fitted: its pulls (NaN where the fit
    or its uncertainty failed)."""
    import numpyro.distributions as dist
    import virgil.models as vm
    import virgil_bridge as vb
    from crosscheck import simulate, sky
    from virgil.fitting import fit
    from virgil.grid_fit import laplace_flux_uncertainty_grid, optimized_flux_grid
    from virgil.inference import laplace_cov
    from virgil.oidata import OIData

    c = spec()["cells"][cell]
    rng = np.random.default_rng(seed)
    path = pathlib.Path(tmp) / f"{seed}.fits"
    if c["fitter"] == "grid_laplace":
        dra, ddec, flux = GRID_TRUTH

        def vis(u, v, w):
            return (sky.vis_point(u, v, w) + flux * sky.vis_point(u, v, w, dra, ddec)) / (1 + flux)

        simulate.observe(path, vis, UTS3, hour_angles_h=HA3, wavelengths=WL, dec_deg=-50.0, sigma_v2=0.01,
                         sigma_cp_deg=0.5, rng=rng)
        data = OIData(str(path))
        samples = {"dra": [dra], "ddec": [ddec], "flux": [0.0, flux, 0.06]}
        best = np.asarray(optimized_flux_grid(data, vm.BinaryModelCartesian, samples))[0, 0]
        sig = np.asarray(laplace_flux_uncertainty_grid(data, vm.BinaryModelCartesian, samples, flux=[[best]]))[0, 0]
        return [float((best - flux) / sig)]
    if c["scene"] == "uniform_disk":
        simulate.observe(path, lambda u, v, w: sky.vis_uniform_disk(u, v, w, DISK_DIAM), UTS4, hour_angles_h=HA4,
                         wavelengths=WL, dec_deg=-50.0, sigma_v2=0.02, sigma_cp_deg=1.0, rng=rng,
                         closure_phases=False)
        data = OIData(str(path))
        result = fit(vm.UniformDisk(1.5), {"diam": dist.Uniform(0.1, 10.0)}, data)
        d = float(result.values["diam"])
        cov = np.asarray(laplace_cov(np.array([d]), ["diam"], data, result.model))
        return [float((d - DISK_DIAM) / np.sqrt(cov[0, 0]))]
    scene = scene_of(c["scene"])
    simulate.observe(path, scene.vis, UTS4, hour_angles_h=HA4, wavelengths=WL, dec_deg=-50.0, sigma_v2=0.02,
                     sigma_cp_deg=1.0, rng=rng, phase_noise="baseline")
    data = vb.load(path)
    result, cov = vb.fit_scene(scene, data, start=scene.truth)  # as the regression pull test: from the truth
    pulls = (vb.flat_values(scene, result.values) - vb.flat_truth(scene)) / np.sqrt(np.diag(cov))
    return [float(p) for p in pulls]


def run(args, draw_fn=None):
    import jax

    jax.config.update("jax_enable_x64", True)  # before anything imports virgil (provenance hashes its tree)
    prov = provenance()  # refuses uncommitted criteria before any draw is made
    s = spec()
    if args.cell not in s["cells"]:
        raise SystemExit(f"unknown cell {args.cell}: {sorted(s['cells'])}")
    draws = args.draws or s["counts"]["draws_per_task"]
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = virgil_commit()  # None when virgil has no VCS record: then virgil_dirty is true and the summary cannot pass
    cell_index = list(s["cells"]).index(args.cell)
    seed0 = args.seed_base + cell_index * 1_000_000 + args.task * draws
    head = {"cell": args.cell, "task": args.task, "draws": draws, "seed0": seed0, "virgil_commit": commit,
            "virgil_dirty": virgil_dirty(), "seed_base": args.seed_base,
            **prov, "design_hash": design_hash(), "params": param_names(args.cell)}
    path = out_dir / f"pull_{args.cell}_{args.task:04d}.json"
    rows, start = [], time.time()
    if path.exists():  # resume after a time limit
        old = json.loads(path.read_text())
        if {k: old.get(k) for k in head} != head:
            raise SystemExit(f"{path} was made differently: move it before rerunning")
        rows = old["rows"]
    done = {r["seed"] for r in rows}
    draw_fn = draw_fn or draw
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(draws):
            seed = seed0 + k
            if seed in done:
                continue
            t0 = time.time()
            try:
                pulls = draw_fn(args.cell, seed, tmp)
            except Exception as e:  # a failed fit is a counted failure, not a crash
                print(f"seed={seed} failed: {type(e).__name__}: {e}", flush=True)
                pulls = [float("nan")] * len(head["params"])
            rows.append({"seed": seed, "pulls": [p if np.isfinite(p) else None for p in pulls]})
            tmp_path = path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps({**head, "complete": len(rows) == draws, "rows": rows}))
            tmp_path.rename(path)
            print(f"{args.cell} seed={seed} elapsed={time.time() - t0:.2f}s", flush=True)
    print(f"wrote {path} elapsed={time.time() - start:.0f}s")


def holm(pvalues, alpha):
    names = sorted(pvalues, key=pvalues.get)
    m, rejected, stop = len(names), {}, False
    for i, name in enumerate(names):
        stop = stop or pvalues[name] > alpha / (m - i)
        rejected[name] = not stop
    return rejected


def interval_verdict(ci, lo, hi):
    """equivalent: the interval lies inside [lo, hi]; different: wholly outside it; otherwise inconclusive. A missing or
    non-finite bound (a broken estimator) is "different", never silently inconclusive."""
    if ci is None or any(v is None or not np.isfinite(v) for v in ci):
        return "different"
    if P.inside(ci, lo, hi):
        return "equivalent"
    return "different" if ci[0] > hi or ci[1] < lo else "inconclusive"


def equivalence(cells, s, p):
    """The addendum's analysis (two one-sided tests per statistic: the 1 - 2 alpha interval against the margin) of
    {cell: (param names, rows of pulls)}. Every parameter's bias and width are written with their intervals whatever
    the verdict. ``s`` supplies the v1 gates on draws and failed fits, which the addendum keeps."""
    from scipy import stats

    q, alpha = p["equivalence"], p["equivalence"]["alpha"]
    m, (slo, shi) = q["mean_margin"], q["sd_interval"]
    out = {"alpha": alpha, "mean_margin": m, "sd_interval": [slo, shi], "tests_registered": q["tests"], "cells": {}}
    verdicts, gates = [], True
    for cell, (names, rows) in cells.items():
        pulls = np.array([[np.nan if v is None else v for v in r["pulls"]] for r in rows], float).reshape(len(rows), len(names))
        good = pulls[np.all(np.isfinite(pulls), axis=1)]
        n = good.shape[0]
        nonfinite = 1 - n / max(len(rows), 1)
        ok = bool(n >= p["counts"]["min_draws_per_cell"] and nonfinite <= p["fit_failures"]["max_nonfinite_fraction"])
        gates = gates and ok
        entry = {"finite": int(n), "gates_ok": ok, "params": {}}
        for j, name in enumerate(names):
            if n < 3:
                continue
            x = good[:, j]
            mean, sd, kurt = float(x.mean()), float(x.std(ddof=1)), float(stats.kurtosis(x, fisher=False))
            mci, sci = P.mean_ci(mean, sd, n, alpha), P.sd_ci(sd, kurt, n, alpha)
            mv, sv = interval_verdict(mci, -m, m), interval_verdict(sci, slo, shi)
            mci, sci = [v if np.isfinite(v) else None for v in mci], [v if np.isfinite(v) else None for v in sci]
            verdicts += [mv, sv]
            entry["params"][name] = {"bias": mean, "bias_ci": mci, "bias_verdict": mv,
                                     "width": sd, "width_ci": sci, "width_verdict": sv, "kurtosis": kurt}
        out["cells"][cell] = entry
    out["tests"] = len(verdicts)
    out["counts"] = {v: verdicts.count(v) for v in ("equivalent", "different", "inconclusive")}
    complete = len(verdicts) == q["tests"] and set(cells) == set(s["cells"])
    out["verdict"] = ("different" if "different" in verdicts else
                      "equivalent" if complete and gates and all(v == "equivalent" for v in verdicts) else "inconclusive")
    return out


def analyse(cells, s, p=None):
    """The registered analysis of {cell: (param names, rows of pulls)}; with the addendum ``p``, also its
    equivalence tests under ``precision``."""
    from scipy import stats

    out = {"cells": {}, "pvalues": {}}
    pv = out["pvalues"]
    band = s["bands_sigma"]
    for cell, (names, rows) in cells.items():
        pulls = np.array([[np.nan if p is None else p for p in r["pulls"]] for r in rows], float).reshape(len(rows), len(names))
        finite = np.all(np.isfinite(pulls), axis=1)
        good = pulls[finite]
        n = good.shape[0]
        entry = {"draws": len(rows), "finite": int(n), "nonfinite_fraction": 1 - n / max(len(rows), 1),
                 "enough": bool(n >= s["counts"]["min_draws_per_cell"]), "params": {}}
        entry["failures_ok"] = entry["nonfinite_fraction"] <= s["fit_failures"]["max_nonfinite_fraction"]
        for j, name in enumerate(names):
            if n < 3:
                entry["params"][name] = {}
                continue
            x = good[:, j]
            mean, sd = float(x.mean()), float(x.std(ddof=1))
            zm, zs = mean * np.sqrt(n), (sd - 1) * np.sqrt(2 * n)
            pm, ps = float(2 * stats.norm.sf(abs(zm))), float(2 * stats.norm.sf(abs(zs)))
            pv[f"{cell}:{name}:mean"], pv[f"{cell}:{name}:sd"] = pm, ps
            entry["params"][name] = {
                "mean": mean, "sd": sd, "kurtosis": float(stats.kurtosis(x, fisher=False)),
                "mean_p": pm, "sd_p": ps, "mean_band": band / np.sqrt(n), "sd_band": band / np.sqrt(2 * n),
                "within_bands": bool(abs(mean) < band / np.sqrt(n) and abs(sd - 1) < band / np.sqrt(2 * n))}
        out["cells"][cell] = entry
    rejected = holm(pv, s["family_alpha"]) if pv else {}
    out["rejected"] = sorted(k for k, v in rejected.items() if v)
    out["tests"] = len(pv)
    if pv:  # reported: what the family can detect at its least stringent threshold
        z = stats.norm.isf(s["family_alpha"] / len(pv) / 2)
        n_min = min(e["finite"] for e in out["cells"].values())
        out["detectable_at_90pct_power"] = {
            "z_threshold": float(z), "n": int(n_min),
            "bias_in_mean_sigma": float((z + stats.norm.ppf(0.9)) / np.sqrt(max(n_min, 1))),
            "sd_miss_fraction": float((z + stats.norm.ppf(0.9)) / np.sqrt(2 * max(n_min, 1)))}
    out["pass"] = bool(pv and not out["rejected"] and set(out["cells"]) == set(s["cells"])
                       and all(e["enough"] and e["failures_ok"] for e in out["cells"].values()))
    if p is not None:
        out["precision"] = equivalence(cells, s, p)
    return out


def aggregate(args):
    import jax

    jax.config.update("jax_enable_x64", True)
    prov = provenance()
    s, p = spec(), precision_spec()
    files = [f for d in args.dirs for f in sorted(pathlib.Path(d).glob("pull_*_*.json"))]
    if len({f.resolve() for f in files}) != len(files):
        raise SystemExit("a results directory is given twice")
    if not files:
        raise SystemExit(f"no results found in {', '.join(map(str, args.dirs))}")
    cells, designs, commits, seeds, partial = {}, set(), set(), [], 0
    runs = []
    for f in files:
        r = json.loads(f.read_text())
        runs.append(r)
        designs.add(r.get("design_hash"))
        commits.add(r["virgil_commit"])
        partial += not r.get("complete", True)
        names, rows = cells.setdefault(r["cell"], (r["params"], []))
        if names != r["params"]:
            raise SystemExit(f"{r['cell']}: tasks disagree on the parameters")
        rows += r["rows"]
        seeds += [x["seed"] for x in r["rows"]]
    cell_names = list(s["cells"])
    for r in runs:  # N6: the seeds are the registered function of the seed base, task and cell; no task is relabelled
        sb, tree = r.get("seed_base"), r.get("virgil_tree_sha256")
        if not isinstance(sb, int) or isinstance(sb, bool):
            raise SystemExit(f"{r.get('cell')} task {r.get('task')}: no integer seed_base")
        if not (isinstance(tree, str) and len(tree) == 64 and set(tree) <= set("0123456789abcdef")):
            raise SystemExit(f"{r.get('cell')} task {r.get('task')}: no virgil tree digest")
        if r["cell"] not in cell_names or not 0 <= r["task"] < p["counts"]["tasks_per_cell"]:
            raise SystemExit(f"task {r['task']} of {r['cell']} is not one of the registered tasks")
        seed0 = sb + cell_names.index(r["cell"]) * 1_000_000 + r["task"] * r["draws"]
        if r.get("seed0") != seed0 or [x["seed"] for x in r["rows"]] != list(range(seed0, seed0 + len(r["rows"]))):
            raise SystemExit(f"{r['cell']} task {r['task']}: seeds are not those of seed_base {sb}")
    for key in ("criteria_commit", "precision_criteria_commit"):  # no override: changed criteria mean a rerun
        seen = {r.get(key) for r in runs}
        # a run from a git-archive snapshot has no commit: its byte digest (checked below) is the record
        if key == "criteria_commit" and seen != {None} and prereg.require_same_commit(runs) != prov[key]:
            raise SystemExit(f"the runs used {key} {sorted(map(str, seen))}, this checkout has {prov[key]}: rerun")
        if seen != {None} and seen != {prov[key]}:
            raise SystemExit(f"the runs used {key} {sorted(map(str, seen))}, this checkout has {prov[key]}: rerun")
    for key in ("criteria_sha256", "precision_criteria_sha256", "virgil_tree_sha256", "seed_base", "lock_file", "lock_sha256",
                "vv_commit", "vv_dirty"):
        seen = {r.get(key) for r in runs}
        if len(seen) != 1 or (key in prov and seen != {prov[key]} and key not in ("virgil_tree_sha256", "vv_commit", "vv_dirty")):
            raise SystemExit(f"{key} differs between the tasks or from this checkout: {sorted(map(str, seen))}; rerun")
    if designs != {design_hash()}:
        raise SystemExit(f"the experiment changed since the runs (design {designs} vs {design_hash()})")
    if len(commits) != 1:
        raise SystemExit(f"the tasks ran on different virgil commits: {commits}")
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"{len(seeds) - len(set(seeds))} draws repeat a seed: each must be counted once")
    print(f"{len(files)} task files ({partial} incomplete), {len(seeds)} draws", file=sys.stderr)
    summary = {"version": 2, "virgil_dirty": any(r.get("virgil_dirty") is not False for r in runs), "virgil_commit": commits.pop(),
               "criteria_file": CRITERIA_FILE.relative_to(ROOT).as_posix(),
               "precision_criteria_file": PRECISION_FILE.relative_to(ROOT).as_posix(),
               **prov, "virgil_tree_sha256": runs[0]["virgil_tree_sha256"], "seed_base": runs[0]["seed_base"],
               # what produced the draws (None for a git-archive snapshot: unknown, checked against the freeze manifest by
               # the readout); the aggregating checkout is recorded apart, and fails closed
               "vv_commit": runs[0]["vv_commit"], "vv_dirty": any(r["vv_dirty"] is True for r in runs),
               "aggregate_vv_commit": prov["vv_commit"], "aggregate_vv_dirty": prov["vv_dirty"] is not False,
               "design_hash": design_hash(), "tasks": len(files), "incomplete_tasks": partial, "criteria": s,
               "precision_criteria": p, **analyse(cells, s, p)}
    summary["task_ids"] = {c: sorted(r["task"] for r in runs if r["cell"] == c) for c in cells}
    text = json.dumps(_finite(summary), indent=1, allow_nan=False)
    if args.summary:
        pathlib.Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.summary).write_text(text + "\n")
    print(text)


def _finite(x):
    """JSON without NaN or Infinity tokens: a non-finite number is written as null."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x if not isinstance(x, float) or np.isfinite(x) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cell", required=True)
    r.add_argument("--task", type=int, required=True)
    r.add_argument("--draws", type=int, default=0, help="per task (default: the registered number)")
    r.add_argument("--seed-base", type=int, required=True,
                   help="from the freeze: int(sha256(freeze_sha + ':campaign:pull')[:8], 16); recorded")
    r.add_argument("--out", required=True)
    g = sub.add_parser("aggregate")
    g.add_argument("dirs", nargs="+")
    g.add_argument("--summary")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else aggregate(args)


if __name__ == "__main__":
    main()
