"""Tests of the IM Lup speed comparison: pure helpers (numpy only), row writing, and, where virgil / torch import, the evaluator and the two codes' tiny runs.

    cd benchmarks/paper_performance && ~/.claude/bin/pyquick <python> -m pytest alma -q
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import imlup_lib as lib  # noqa: E402
import run_imlup as run  # noqa: E402

HAS_VIRGIL = importlib.util.find_spec("virgil_bridge") is not None or (common.ROOT / "src" / "virgil_bridge").exists()
HAS_LINEARIMAGE = False
if importlib.util.find_spec("virgil") is not None:
    try:
        from virgil import LinearImage  # noqa: F401

        HAS_LINEARIMAGE = True
    except Exception:  # noqa: BLE001
        pass
HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("mpol") is not None


# ---- time to target ------------------------------------------------------------------------------------------------


def recs(ts, js):
    return [dict(t=t, J=j, chi2_per_n=1.0, steps=i) for i, (t, j) in enumerate(zip(ts, js))]


def test_time_to_target_first_crossing_and_interpolation():
    r = recs([0, 10, 20, 30], [100.0, 50.0, 20.0, 10.0])
    out = lib.time_to_target(r, 35.0)
    assert out["reached"] and out["t_hit"] == 20.0 and out["index"] == 2
    assert out["t_interp"] == pytest.approx(10 + (35 - 50) / (20 - 50) * 10)   # 15
    assert out["J_best"] == 10.0 and out["t_best"] == 30.0


def test_time_to_target_unordered_and_exact_hit():
    r = recs([20, 0, 10], [20.0, 100.0, 50.0])
    out = lib.time_to_target(r, 50.0)
    assert out["t_hit"] == 10.0 and out["J_hit"] == 50.0           # "at or below"


def test_time_to_target_not_reached_and_noisy_dip():
    r = recs([0, 10, 20], [100.0, 60.0, 70.0])
    out = lib.time_to_target(r, 40.0)
    assert not out["reached"] and out["t_hit"] is None and out["J_best"] == 60.0
    # a single dip below the target counts (the first iterate at or below it); documented in the README
    r = recs([0, 10, 20, 30], [100.0, 30.0, 45.0, 30.0])
    assert lib.time_to_target(r, 40.0)["t_hit"] == 10.0
    with pytest.raises(ValueError):
        lib.time_to_target([], 1.0)


def test_make_target_is_worse_converged_plus_tolerance():
    t = lib.make_target(dict(virgil=-108.5, mpol=-108.0), j_start=0.0, tol_frac=1e-3)
    assert t["worse_code"] == "mpol" and t["worse_converged"] == -108.0
    assert t["tol"] == pytest.approx(0.108) and t["target"] == pytest.approx(-108.0 + 0.108)
    t = lib.make_target(dict(virgil=-108.5, mpol=-108.0), j_start=0.0, tol_frac=1e-3, tol_abs=1.0)
    assert t["tol"] == 1.0
    t = lib.make_target(dict(virgil=-108.5, mpol=-108.0), j_start=0.0, fixed=-100.0)
    assert t["target"] == -100.0 and t["rule"] == "declared" and t["tol"] == 0.0


# ---- layout, entropy ----------------------------------------------------------------------------------------------


def test_pack_unpack_roundtrip():
    x = np.random.default_rng(1).random((8, 8))
    assert np.array_equal(lib.unpack(lib.pack(x)), x)
    assert np.array_equal(lib.pack(lib.unpack(x)), x)


def test_softplus_start_and_inverse():
    assert lib.softplus(-3.0) == pytest.approx(0.04858735157374206)
    y = np.array([0.01, 0.5, 3.0])
    assert np.allclose(lib.softplus(lib.softplus_inverse(y)), y)


def test_problem_constants_and_mapping():
    p = lib.Problem(n_vis=42_400_000)
    assert p.lam_r == pytest.approx(2 * 42_400_000 * 1e-9)
    assert p.start_flux == pytest.approx(0.04858735157374206 * 1028**2 * 0.005**2, rel=1e-12)     # 1.2837 Jy
    assert p.q_skilling == pytest.approx(p.q_prime / np.e)
    # flat start at 0.2375 Jy overrides MPoL's own and inverts through softplus
    p2 = lib.Problem(n_vis=10, start_flux_jy=0.2375)
    assert p2.start_flux == pytest.approx(0.2375) and lib.softplus(p2.start_base_cube) == pytest.approx(p2.start_jy_arcsec2)
    assert p.same_problem(lib.asdict(p)) == []
    assert "lam_m" in p.same_problem({**lib.asdict(p), "lam_m": 1e-8})


def test_entropy_term_matches_mpol_formula_and_skilling_form():
    p = lib.Problem(npix=16, pixel_mas=5.0, n_vis=1000)
    f = np.random.default_rng(2).random(256) * 1e-3 + 1e-6
    I = f / p.cell_arcsec**2
    mpol = p.lam_m * 2 * p.n_vis * np.sum(I * np.log(I / lib.PRIOR)) / lib.F_TOT         # lam_R S_M
    assert lib.mpol_entropy_term(f, p) == pytest.approx(mpol, rel=1e-12)
    # virgil's Skilling form c sum[f ln(f/q) - f + q] at q = q'/e equals it up to the constant c n q
    c = lib.entropy_coefficient(p)
    sk = c * np.sum(f * np.log(f / p.q_skilling) - f + p.q_skilling)
    assert sk - c * f.size * p.q_skilling == pytest.approx(mpol, rel=1e-10)
    f0 = f.copy()
    f0[0] = 0.0
    assert np.isfinite(lib.mpol_entropy_term(f0, p))


# ---- tiny data and the exact transform ----------------------------------------------------------------------------


def test_tiny_data_files_and_decimation(tmp_path):
    d = lib.make_tiny_data(tmp_path / "t", npix=16, pixel_mas=25.0, n_per_ddid=50)
    arr = run.read_arrays(d)
    assert len(arr["u"]) == 150 and set(arr["ddid"]) == {0, 1, 2}
    assert np.abs(arr["u"]).max() < 0.6 / (2 * 25.0 * lib.MAS) * 1.0001
    d2, n = lib.decimate_data(d, tmp_path / "dec", npix=16, pixel_mas=25.0, max_per_ddid=20)
    arr2 = run.read_arrays(d2)
    assert len(arr2["u"]) == n and 0 < n <= 60


def test_exact_vis_zero_baseline_is_total_flux():
    f = lib.tiny_truth(16, 25.0)
    v = lib.exact_vis(f, np.array([0.0]), np.array([0.0]), 16, 25.0)
    assert v[0].real == pytest.approx(f.sum()) and abs(v[0].imag) < 1e-12


def test_final_image_phase_centre_matches_exact_vis(tmp_path):
    """A point source at the recorded phase-centre pixel has zero visibility phase on every baseline (the convention ``exact_vis`` uses)."""
    prob = lib.Problem(npix=16, pixel_mas=25.0, n_vis=1, tiny=True)
    f = np.zeros((16, 16))
    lib.save_final_image(tmp_path / "final_image.npz", f, prob, code="virgil", wall_s=1.0, steps=3)
    z = np.load(tmp_path / "final_image.npz")
    c = float(z["phase_centre_pix"])
    assert z["image"].shape == (16, 16) and int(z["npix"]) == 16 and float(z["pixel_mas"]) == 25.0 and c == 7.0
    f[int(c), int(c)] = 0.3
    rng = np.random.default_rng(0)
    u, v = rng.normal(0, 1e6, 20), rng.normal(0, 1e6, 20)
    vis = lib.exact_vis(f, u, v, 16, 25.0)
    assert np.allclose(vis, 0.3, atol=1e-12)


# ---- rows -----------------------------------------------------------------------------------------------------------


def _run_json(code="virgil"):
    return dict(code=code, device="gpu", n_vis=1000, n_param=256, optimiser="newton_cg", optimiser_name="newton_cg", options={}, t_load=1.0, t_init=2.0,
                t_compile=3.0, peak_gpu_gb=8.4, gpu="A100", wall_s=50.0, reason="converged", max_time=900, snap_every=5.0, versions={})


def test_build_row_reached_and_written(tmp_path):
    scored = recs([0, 10, 20, 30], [100.0, 50.0, 20.0, 10.0])
    target = lib.make_target(dict(virgil=10.0, mpol=30.0), j_start=100.0, tol_frac=1e-3)
    row = lib.build_row(code="virgil", size="full", run=_run_json(), scored=scored, target=target, device="gpu")
    assert row["comparison"] == "alma" and row["case"] == "IM-Lup" and row["config"] == "maxent" and row["status"] == "ok"
    assert row["t_warm"] == [20.0]                                  # first iterate at or below 30.07
    assert row["t_cold"] == pytest.approx(3.0 + 20.0)                # compile + the timed run; t_init is its own field
    acc = row["accuracy"]
    assert acc["matched_objective"] is True and acc["objective_reached"] == 20.0 and acc["objective_target"] == pytest.approx(30.07)
    assert acc["chi2_per_n"] == 1.0 and acc["steps"] == 2 and acc["optimiser"] == "newton_cg"
    assert row["settings"]["device"] == "gpu" and row["settings"]["task"] == "maxent"
    assert common.validate_row(row) == []
    path = common.write_row(row, out_dir=tmp_path)
    assert path.exists() and json.loads(path.read_text())["t_warm"] == [20.0]
    assert path.name.startswith("alma__IM-Lup__virgil__maxent__t1")


def test_build_row_timeout_when_target_not_reached(tmp_path):
    scored = recs([0, 10, 20], [100.0, 60.0, 55.0])
    target = lib.make_target(dict(virgil=55.0, mpol=30.0), j_start=100.0)
    target["target"] = 40.0
    row = lib.build_row(code="mpol", size="full", run=_run_json("mpol"), scored=scored, target=target, device="gpu")
    assert row["status"] == "timeout" and row["t_warm"] == [] and row["t_cold"] is None
    assert row["accuracy"]["matched_objective"] is False and row["accuracy"]["objective_reached"] == 55.0
    assert row["settings"]["reached_after_s"] == 20.0
    assert common.validate_row(row) == []
    common.write_row(row, out_dir=tmp_path)


def test_paper_rows_understands_the_row(tmp_path):
    import paper_rows

    scored = recs([0, 10], [100.0, 10.0])
    target = lib.make_target(dict(virgil=10.0, mpol=10.0), j_start=100.0)
    row = lib.build_row(code="virgil", size="full", run=_run_json(), scored=scored, target=target, device="gpu")
    assert ("alma", "virgil") in paper_rows.SCRIPT
    assert row["accuracy"]["matched_objective"]


# ---- cli --------------------------------------------------------------------------------------------------------------


def test_cli_requires_code_or_score(tmp_path):
    with pytest.raises(SystemExit):
        run.main(["--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        run.main(["--code", "virgil", "--out", str(tmp_path)])           # no --data without --tiny


# ---- evaluator and the two codes (tiny) ---------------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_LINEARIMAGE, reason="needs a virgil with LinearImage (the bench venv)")
def test_scorer_matches_exact_dft_and_entropy(tmp_path):
    import jax

    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, str(common.ROOT / "src"))
    import virgil_bridge.alma as va

    d = lib.make_tiny_data(tmp_path / "t", npix=16, pixel_mas=25.0, n_per_ddid=60)
    data = va.load_dir(d)
    prob = lib.Problem(npix=16, pixel_mas=25.0, n_vis=len(data.u), tiny=True, start_flux_jy=0.2)
    sc = run.Scorer(data, prob)
    f = lib.tiny_truth(16, 25.0) * 0.9 + 1e-4
    arr = run.read_arrays(d)
    m = lib.exact_vis(f, arr["u"], arr["v"], 16, 25.0)
    chi2 = float(np.sum(arr["weight"] * np.abs(arr["vis"] - m) ** 2))
    rec = sc(f)
    assert rec["chi2_raw"] == pytest.approx(chi2, rel=1e-7)
    assert rec["J"] == pytest.approx(0.5 * chi2 + lib.mpol_entropy_term(f, prob))
    assert rec["chi2_per_n"] == pytest.approx(chi2 / (2 * len(data.u)), rel=1e-7)


@pytest.mark.skipif(not HAS_LINEARIMAGE, reason="needs a virgil with LinearImage (the bench venv)")
def test_virgil_tiny_run_and_score(tmp_path):
    out = tmp_path / "run"
    run.main(["--code", "virgil", "--device", "cpu", "--tiny", "--max-time", "6", "--snap-every", "0.5", "--out", str(out), "--start-flux", "0.2"])
    rj = lib.read_json(out / "virgil" / "run.json")
    assert rj["steps"] > 0 and rj["n_snapshots"] >= 2 and rj["t_compile"] >= 0
    assert np.load(out / "virgil" / "final_image.npz")["image"].shape == (32, 32)
    rows = tmp_path / "rows"
    run.main(["--score", "--device", "cpu", "--out", str(out), "--target", "1e30", "--rows-dir", str(rows)])
    row = json.loads(next(rows.glob("alma__IM-Lup__virgil__*.json")).read_text())
    assert row["status"] == "ok" and row["t_warm"] == [0.0] and row["accuracy"]["matched_objective"]


@pytest.mark.skipif(not HAS_TORCH, reason="needs torch and mpol (the .venv-mpol)")
def test_mpol_tiny_run(tmp_path):
    out = tmp_path / "run"
    run.main(["--code", "mpol", "--device", "cpu", "--tiny", "--max-time", "6", "--snap-every", "1", "--out", str(out), "--start-flux", "0.2", "--check-every", "5"])
    rj = lib.read_json(out / "mpol" / "run.json")
    assert rj["steps"] > 0 and rj["n_snapshots"] >= 2 and rj["mpol_own_chi2"]["chi2_raw"] > 0
    z = np.load(sorted((out / "mpol" / "snaps").glob("snap_*.npz"))[0])
    assert z["f"].shape == (32, 32) or z["f"].size == 32 * 32
    assert float(z["f"].sum()) == pytest.approx(0.2, rel=1e-4)
    assert np.load(out / "mpol" / "final_image.npz")["image"].shape == (32, 32)


def test_target_invalid_when_a_code_never_improved():
    t = lib.make_target(dict(virgil=10.0, mpol=100.0), j_start=100.0)
    assert t["valid"] is False and "mpol" in t["why_invalid"]
    row = lib.build_row(code="virgil", size="full", run=_run_json(), scored=recs([0, 10], [100.0, 10.0]), target=t, device="gpu")
    assert row["accuracy"]["matched_objective"] is False and "target_invalid" in row["flags"]


def test_budget_flag_tolerance_sweep_and_cold_time():
    scored = recs([0, 10, 20, 90, 100], [100.0, 50.0, 30.0, 12.0, 10.0])
    assert lib.set_by_budget(scored, wall_s=100.0) and not lib.set_by_budget(scored, wall_s=1000.0)
    t = lib.make_target(dict(virgil=10.0, mpol=10.0), j_start=100.0, tol_frac=1e-3)
    t["set_by_budget"] = True
    row = lib.build_row(code="mpol", size="full", run=_run_json("mpol"), scored=scored, target=t, device="gpu")
    acc = row["accuracy"]
    assert acc["t_at_tol_frac"] == {"0.01": 100.0, "0.001": 100.0, "0.0001": 100.0}
    assert "target_set_by_budget" in row["flags"] and acc["t_resolution_s"] == 10.0
    assert row["t_cold"] == pytest.approx(3.0 + 100.0) and row["t_calib"] is None and row["settings"]["t_compile"] == 3.0


def test_fresh_run_dir_clears_snapshots_and_cache(tmp_path):
    d = tmp_path / "mpol"
    (d / "snaps").mkdir(parents=True)
    (d / "snaps" / "snap_0009.npz").write_bytes(b"x")
    (d / "scored.json").write_text("{}")
    lib.fresh_run_dir(d)
    assert list((d / "snaps").iterdir()) == [] and not (d / "scored.json").exists()


def _written_budget_row(tmp_path, *, budget, valid=True):
    scored = recs([0, 10, 20, 90, 100], [100.0, 50.0, 30.0, 12.0, 10.0])
    t = lib.make_target(dict(virgil=10.0, mpol=10.0 if valid else 100.0), j_start=100.0, tol_frac=1e-3)
    t["set_by_budget"] = budget
    row = lib.build_row(code="mpol", size="full", run=_run_json("mpol"), scored=scored, target=t, device="gpu")
    return row, common.write_row(row, out_dir=tmp_path)


def test_im_lup_row_with_budget_flag_passes_validation_and_is_written(tmp_path):
    """Job 22286010 died after 8 GPU-hours in ``write_row``: ``target_set_by_budget`` was missing from ``common.FLAGS``."""
    row, path = _written_budget_row(tmp_path, budget=True)
    assert "target_set_by_budget" in row["flags"] and common.validate_row(row) == [] and path.exists()


def test_im_lup_row_with_invalid_target_flag_is_written(tmp_path):
    row, path = _written_budget_row(tmp_path, budget=False, valid=False)
    assert "target_invalid" in row["flags"] and common.validate_row(row) == [] and path.exists()


def test_every_flag_a_task_emits_is_allowed():
    """Scan the task sources (``common.py`` too) for literal flags: ``flags = [...]``, ``flags=...``, ``flags += ...``, ``flags.append(...)``, ``.extend``, ``"flags": [...]``."""
    import re

    found = set()
    base = common.ROOT.joinpath("benchmarks", "paper_performance")
    for p in [*base.rglob("*.py"), *base.rglob("*.jl")]:
        if "tests" in p.parts or p.name.startswith("test_"):
            continue
        for line in p.read_text().splitlines():
            if re.search(r'(?<![\w\]"])flags\s*(\+?=|\.append|\.extend)|"flags"\s*:|\["flags"\]\.append', line) and "XLA" not in line:
                found.update(a or b for a, b in re.findall(r'(?<![\w\])])\["(\w+)"\]|\.append\("(\w+)"\)', line))
    found -= {"flags"}
    assert {"single_run", "mem_children_not_summed", "likelihood_mismatch", "warm_recompiled", "threads_not_held", "target_set_by_budget", "target_invalid", "noisy"} <= found, found
    assert found <= set(common.FLAGS), found - set(common.FLAGS)


def test_imlup_emitted_flags_are_all_allowed():
    assert set(lib.EMITTED_FLAGS) <= set(common.FLAGS)


def _saved_run(tmp_path, *, files=True, j_start=100.0):
    out = tmp_path / "run"
    out.mkdir(parents=True)
    t = lib.make_target(dict(virgil=10.0, mpol=10.0), j_start=j_start, tol_frac=1e-3)
    t["set_by_budget"] = True
    lib.write_json(out / "target.json", t)
    for c in ("virgil", "mpol"):
        (out / c).mkdir()
        r = dict(_run_json(c), run_id="r3", slurm_job_id="22286010", problem=dataclasses.asdict(lib.Problem(npix=32, pixel_mas=5.0, lam_m=1e-9, n_vis=1000)), optimiser_name="newton_cg", options={}, versions={}, max_time=900, snap_every=5.0,
                 reason="budget", wall_s=100.0)
        lib.write_json(out / c / "run.json", r)
        cache = {f"snaps/snap_{i}.npz@1:1": dict(x, t=float(x["t"]), file=f"snaps/snap_{i}.npz")
                 for i, x in enumerate(recs([0, 10, 20, 90, 100], [100.0, 50.0, 30.0, 12.0, 10.0]))}
        lib.write_json(out / c / "scored.json", cache)
    return out


def test_rebuild_rows_from_a_saved_run_directory(tmp_path):
    """The salvage path: ``run.json`` + ``scored.json`` + ``target.json`` in, the same rows ``--score`` writes out, no GPU."""
    import rebuild_rows

    paths = rebuild_rows.rebuild(_saved_run(tmp_path), rows_dir=tmp_path / "rows")
    assert len(paths) == 2
    row = json.loads(paths[0].read_text())
    assert row["t_warm"] == [100.0] and "target_set_by_budget" in row["flags"] and common.validate_row(row) == []
    assert row["settings"]["run"] == "r3" and row["settings"]["slurm_job_id"] == "22286010"      # the timed run's, not this process's environment


def test_rebuild_refuses_a_target_from_another_run(tmp_path):
    import rebuild_rows

    out = _saved_run(tmp_path)
    t = lib.read_json(out / "target.json")
    lib.write_json(out / "target.json", dict(t, j_start=500.0))
    with pytest.raises(SystemExit, match="another run"):
        rebuild_rows.rebuild(out, rows_dir=tmp_path / "rows")


def test_rebuild_refuses_codes_with_different_start_or_problem(tmp_path):
    import rebuild_rows

    out = _saved_run(tmp_path)
    r = lib.read_json(out / "mpol" / "run.json")
    lib.write_json(out / "mpol" / "run.json", dict(r, problem=dict(r["problem"], npix=64)))
    with pytest.raises(SystemExit, match="not the same problem"):
        rebuild_rows.rebuild(out, rows_dir=tmp_path / "rows")
    out2 = _saved_run(tmp_path / "b")
    s = lib.read_json(out2 / "mpol" / "scored.json")
    k = next(iter(s))
    s[k]["J"] = 90.0
    lib.write_json(out2 / "mpol" / "scored.json", s)
    with pytest.raises(SystemExit, match="same image"):
        rebuild_rows.rebuild(out2, rows_dir=tmp_path / "rows")


def test_rebuild_refuses_stale_duplicate_scores_without_snapshots(tmp_path):
    """A rewritten snapshot leaves its old score in ``scored.json``; with no snapshot to tell them apart the rebuild must not guess."""
    import rebuild_rows

    out = _saved_run(tmp_path)
    s = lib.read_json(out / "virgil" / "scored.json")
    k = "snaps/snap_4.npz@1:1"
    s["snaps/snap_4.npz@2:1"] = dict(s[k], J=99.0)
    lib.write_json(out / "virgil" / "scored.json", s)
    with pytest.raises(SystemExit, match="several entries"):
        rebuild_rows.rebuild(out, rows_dir=tmp_path / "rows")


def test_rebuild_with_snapshots_takes_the_entry_matching_the_file(tmp_path):
    import rebuild_rows

    out = _saved_run(tmp_path)
    for c in ("virgil", "mpol"):
        s = lib.read_json(out / c / "scored.json")
        new = {}
        for k, r in s.items():
            p = out / c / r["file"]
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(b"x")
            new[run.snapshot_key(out / c, p)] = r
        new["snaps/snap_4.npz@2:1"] = dict(r, J=99.0, t=100.0)       # a stale entry of a rewritten snapshot: its key matches no file
        lib.write_json(out / c / "scored.json", new)
    assert [r["J"] for r in rebuild_rows.load_scored(out / "virgil")][-1] == 10.0
    (out / "virgil" / "snaps" / "snap_3.npz").write_bytes(b"xx")      # a snapshot rewritten after scoring: no entry any more
    with pytest.raises(SystemExit, match="no entry"):
        rebuild_rows.load_scored(out / "virgil")


def _flatten(out):
    """The task archive ``r3_gpu.sbatch`` saves: ``imlup_{code}_{run,scored}.json`` beside ``target.json`` (the run directories are wiped), and run.json without run ids."""
    for c in ("virgil", "mpol"):
        r = lib.read_json(out / c / "run.json")
        r.pop("run_id"), r.pop("slurm_job_id")
        lib.write_json(out / f"imlup_{c}_run.json", r)
        (out / c / "scored.json").rename(out / f"imlup_{c}_scored.json")
        (out / c / "run.json").unlink()
        (out / c).rmdir()


def test_rebuild_from_the_task_archive_layout_needs_and_stamps_the_run_ids(tmp_path):
    import rebuild_rows

    out = _saved_run(tmp_path)
    _flatten(out)
    with pytest.raises(SystemExit, match="--run-id"):
        rebuild_rows.rebuild(out, rows_dir=tmp_path / "rows")
    paths = rebuild_rows.rebuild(out, rows_dir=tmp_path / "rows", run_id="r3", slurm_job_id="22286010")
    rows = [json.loads(p.read_text()) for p in paths]
    assert {r["code"] for r in rows} == {"virgil", "mpol"} and all(r["settings"]["run"] == "r3" and r["settings"]["slurm_job_id"] == "22286010" for r in rows)


def test_rebuild_refuses_a_missing_code_and_foreign_scores(tmp_path):
    import rebuild_rows

    out = _saved_run(tmp_path)
    (out / "mpol" / "scored.json").rename(out / "mpol" / "scored.bak")
    with pytest.raises(SystemExit, match="lack run.json"):
        rebuild_rows.rebuild(out, rows_dir=tmp_path / "rows")
    out2 = _saved_run(tmp_path / "b")
    t = lib.read_json(out2 / "target.json")
    t["converged"]["virgil"] = 5.0
    lib.write_json(out2 / "target.json", t)
    with pytest.raises(SystemExit, match="converged objective"):
        rebuild_rows.rebuild(out2, rows_dir=tmp_path / "rows")
