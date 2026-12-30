"""Tests of the binary benchmark scaffolding (run from benchmarks/paper_performance: ``pytest tests binary``).

No test imports virgil, PMOIRED or fouriever in this process; the smoke tests launch the runners, which spawn their own
workers. The fouriever smoke test runs only where ``env/setup_fouriever.sh`` has been run.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _shared as sh  # noqa: E402
import compare  # noqa: E402

common, md = sh.common, sh.md


def test_cases_yml_covers_the_plan():
    c = sh.CASES
    assert c["comparison"] == "binary"
    for case in ("B-sim-6", "B-sim-60", "B-sim-600", "B-sim-ud", "B-pulls-tri", "B-pulls-base", "B-real-pionier"):
        assert case in c["data"]
    assert set(c["tasks"]) == {"T1", "T2", "T3", "T4", "pulls"}
    assert c["tasks"]["T2"]["configs"]["tight"]["pmoired"]["ftol"] == 1e-10
    assert c["tasks"]["T2"]["configs"]["tight"]["virgil"]["gtol"] == 1e-8
    assert sh.T2_TOL["tight"] == {"gtol": 1e-8, "ftol": 1e-10}
    assert sh.T2_TOL["matched"] == {"gtol": 1e-4, "ftol": 1e-5}


@pytest.mark.parametrize("n", [8, 20, 40])
def test_pmoired_step_gives_exactly_n_points(n):
    step = sh.pmoired_step(n)
    assert int((2 * sh.BOX) / step + 1) == n
    assert abs(step - 2 * sh.BOX / (n - 1)) < 1e-3 * step


def _write_tiny_oi(path, wl_m, v2_uv, t3_uv, v2_flag=None, t3_flag=None):
    """A minimal OIFITS file: OI_WAVELENGTH, OI_VIS2 with baselines ``v2_uv`` and OI_T3 with (u1, v1, u2, v2) rows."""
    from astropy.io import fits

    n = len(wl_m)
    wlt = fits.BinTableHDU.from_columns([fits.Column(name="EFF_WAVE", format="D", array=np.asarray(wl_m))], name="OI_WAVELENGTH")
    uv = np.asarray(v2_uv, float)
    m = len(uv)
    v2 = fits.BinTableHDU.from_columns([
        fits.Column(name="UCOORD", format="D", array=uv[:, 0]), fits.Column(name="VCOORD", format="D", array=uv[:, 1]),
        fits.Column(name="VIS2DATA", format=f"{n}D", array=np.full((m, n), 0.5)),
        fits.Column(name="VIS2ERR", format=f"{n}D", array=np.full((m, n), 0.01)),
        fits.Column(name="FLAG", format=f"{n}L", array=np.zeros((m, n), bool) if v2_flag is None else np.asarray(v2_flag, bool))],
        name="OI_VIS2")
    t = np.asarray(t3_uv, float)
    k = len(t)
    cols = [fits.Column(name=nm, format="D", array=t[:, i]) for i, nm in enumerate(("U1COORD", "V1COORD", "U2COORD", "V2COORD"))]
    cols += [fits.Column(name="T3PHI", format=f"{n}D", array=np.zeros((k, n))),
             fits.Column(name="T3PHIERR", format=f"{n}D", array=np.full((k, n), 1.0)),
             fits.Column(name="FLAG", format=f"{n}L", array=np.zeros((k, n), bool) if t3_flag is None else np.asarray(t3_flag, bool))]
    fits.HDUList([fits.PrimaryHDU(), wlt, v2, fits.BinTableHDU.from_columns(cols, name="OI_T3")]).writeto(path)


def test_resolution_is_candids_per_sample_rule(tmp_path):
    p = tmp_path / "t.fits"
    # longest V2 baseline 60 m; the closure triangle's third baseline |(-(u1+u2), -(v1+v2))| = |(30, 50)| = 58.3 m is shorter
    _write_tiny_oi(p, [1.5e-6, 1.7e-6], [(36.0, 48.0), (10.0, 0.0)], [(10.0, 20.0, 20.0, 30.0)])
    r = sh.resolution_mas(sh.read_neutral([p]))
    assert r == pytest.approx(206.265 * 1.5 / 60.0)
    # a closure triangle whose third baseline is the longest: (45, 0) + (45, 0) -> 90 m
    q = tmp_path / "u.fits"
    _write_tiny_oi(q, [1.5e-6, 1.7e-6], [(36.0, 48.0)], [(45.0, 0.0, 45.0, 0.0)])
    assert sh.resolution_mas(sh.read_neutral([q])) == pytest.approx(206.265 * 1.5 / 90.0)
    # per sample: the 60 m baseline is flagged at 1.5 um, so max(B / lambda) is 60 / 1.7 (not 60 / 1.5); the short triangle stays below it
    f = tmp_path / "f.fits"
    _write_tiny_oi(f, [1.5e-6, 1.7e-6], [(36.0, 48.0), (10.0, 0.0)], [(3.0, 4.0, 3.0, 4.0)], v2_flag=[[True, False], [False, False]])
    assert sh.resolution_mas(sh.read_neutral([f])) == pytest.approx(206.265 * 1.7 / 60.0)
    # every closure-phase sample flagged: R comes from the V2 samples alone (no crash on the empty T3 arrays)
    g = tmp_path / "g.fits"
    _write_tiny_oi(g, [1.5e-6, 1.7e-6], [(36.0, 48.0)], [(45.0, 0.0, 45.0, 0.0)], t3_flag=[[True, True]])
    assert sh.resolution_mas(sh.read_neutral([g])) == pytest.approx(206.265 * 1.5 / 60.0)


def test_native_grids_follow_one_rule():
    g = sh.native_grids(2.4)
    # PMOIRED's int((max - min) / step + 1) points are linspaced: 40 / 2.4 truncates to 17 points (2.5 mas), so the count is rounded up
    assert g["pmoired_n"] == 18 and g["pmoired_step_mas"] == pytest.approx(40 / 17)
    assert g["pmoired_step_mas"] <= 2.4
    assert int(2 * sh.BOX / g["pmoired_call_step_mas"] + 1) == g["pmoired_n"]
    assert g["virgil_n"] % 2 == 1 and g["virgil_n"] == 35       # odd, so 0 is on the grid
    assert g["virgil_step_mas"] <= 1.2 and g["virgil_step_mas"] == pytest.approx(2 * sh.BOX / 34)
    assert np.isclose(np.linspace(-sh.BOX, sh.BOX, g["virgil_n"]), 0).any()
    assert sh.native_grids(2.4, "tiny")["virgil_n"] == 9


def test_reference_and_start():
    assert sh.start_values("B-sim-6") == pytest.approx({"dra": 6.3, "ddec": -4.3, "flux": 0.13})
    assert "ud" in sh.start_values("B-sim-ud") and sh.start_values("B-sim-ud")["ud"] == pytest.approx(1.3)
    real = sh.reference("B-real-pionier")
    assert real["dra"] == 0.094 and real["ddec"] == 3.588 and real["flux"] == pytest.approx(0.599)


def test_manifest_lists_every_planned_file():
    man = json.loads(md.MANIFEST.read_text())
    assert set(man["files"]) == set(md.planned_files("full"))
    assert set(md.planned_files("tiny")) <= set(man["files"])
    assert len(man["real"]) == 2


def test_make_data_is_deterministic(tmp_path):
    a, b = tmp_path / "a.fits", tmp_path / "b.fits"
    md.write_sim(a, 6, 0.0, md.SEEDS["B-sim-6"])
    md.write_sim(b, 6, 0.0, md.SEEDS["B-sim-6"])
    assert md.sha256(a) == md.sha256(b)
    man = json.loads(md.MANIFEST.read_text())
    assert md.sha256(a) == man["files"]["sim6.fits"]


def test_neutral_model_reproduces_noise_free_file(tmp_path):
    """The neutral scorer's visibilities equal crosscheck's noise-free file at the truth (convention check)."""
    p = tmp_path / "c.fits"
    md.write_sim(p, 6, 0.0, 0, clean=True)
    nd = sh.read_neutral([p])
    c = sh.neutral_chi2(nd, sh.reference("B-sim-6"))
    assert c["chi2"] < 1e-6
    assert c["n_v2"] == 180 and c["n_cp"] == 120


def test_pull_summary_shapes():
    rng = np.random.default_rng(0)
    truth = {"dra": 0.0, "ddec": 0.0, "flux": 0.0}
    b = rng.normal(size=(300, 3))
    s = np.ones((300, 3))
    out = sh.pull_summary(b, s, truth, ["dra", "ddec", "flux"])
    assert out["n"] == 300 and np.allclose(out["pull_sd"], 1, atol=0.2)


@pytest.mark.skipif(not md.DATA.exists() or md.verify({"sim6.fits"}), reason="run make_data.py first")
@pytest.mark.parametrize("code", ["virgil", "pmoired"])
def test_smoke_t2_row_is_valid(tmp_path, code):
    out = subprocess.run(
        [sys.executable, str(HERE / f"run_{code}.py"), "--task", "T2", "--case", "B-sim-6", "--size", "tiny",
         "--out", str(tmp_path)], capture_output=True, text=True, timeout=110)
    assert out.returncode == 0, out.stderr[-1500:]
    rows = common.read_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["status"] == "ok" and common.validate_row(rows[0]) == []
    best = rows[0]["accuracy"]["best"]
    assert abs(best["dra"] - 6.0) < 0.3 and abs(best["flux"] - 0.1) < 0.02


def test_t4_settings_match_cases_yml():
    t4 = sh.CASES["tasks"]["T4"]
    assert t4["cases"] == list(sh.T4_CASES)
    v = sh.T4_VIRGIL["full"]
    assert f"num_warmup={v['num_warmup']}, num_samples={v['num_samples']}, num_chains={v['num_chains']}" in t4["virgil"]
    f = sh.T4_FOURIEVER["full"]
    assert f"nburn = {f['nburn']}, nstep = {f['nstep']}" in t4["fouriever"]
    assert f"<= {compare.T4_MEAN_MAX}" in t4["agreement"]
    assert f"[{compare.T4_SD_RATIO[0]}, {compare.T4_SD_RATIO[1]}]" in t4["agreement"]
    assert f"[{compare.T4_SD_RATIO_SIM[0]}, {compare.T4_SD_RATIO_SIM[1]}]" in t4["agreement"]
    assert "0aaffe09252be95a7664fae8feb9e87650ae5711" in t4["other_code"]
    fetch = (HERE.parent / "env" / "fetch_fouriever.sh").read_text()
    assert "COMMIT=0aaffe09252be95a7664fae8feb9e87650ae5711\n" in fetch


def test_fouriever_runner_never_imports_virgil():
    text = (HERE / "run_fouriever.py").read_text()
    assert not any(line.strip().startswith(("import virgil", "from virgil")) for line in text.splitlines())


def test_agreement_criterion():
    a = {k: {"mean": 1.0, "sd": 0.1} for k in sh.T4_NAMES}
    assert all(x["agrees"] for x in compare.agreement(a, a).values())
    shifted = {**a, "dra": {"mean": 1.06, "sd": 0.1}}
    wide = {**a, "flux": {"mean": 1.0, "sd": 0.14}}
    assert [k for k, x in compare.agreement(a, shifted).items() if not x["agrees"]] == ["dra"]
    assert [k for k, x in compare.agreement(a, wide).items() if not x["agrees"]] == ["flux"]


def test_simulated_width_band_is_one_sided():
    a = {k: {"mean": 0.0, "sd": 1.0} for k in sh.T4_NAMES}
    for sd, ok in ((0.95, False), (1.09, True), (1.22, False)):
        v = {k: {"mean": 0.0, "sd": sd} for k in sh.T4_NAMES}
        assert compare.agreement(v, a, compare.T4_SD_RATIO_SIM)["dra"]["agrees"] is ok


def test_ensemble_ess_sees_correlation_between_walkers():
    pytest.importorskip("arviz_stats")
    rng = np.random.default_rng(0)
    own, common_part = rng.standard_normal((8, 2000)), rng.standard_normal(2000)
    assert sh.ensemble_ess(own) == pytest.approx(16000, rel=0.15)
    # walkers sharing half their variance: var(ensemble mean) = 0.5 + 0.5/8, so ESS = 2000 / 0.5625
    assert sh.ensemble_ess(np.sqrt(0.5) * (own + common_part)) == pytest.approx(3556, rel=0.15)


def test_constant_or_nan_chains_fail_the_run():
    pytest.importorskip("arviz_stats")
    rng = np.random.default_rng(0)
    moving = {n: rng.standard_normal((4, 500)) for n in sh.T4_NAMES}
    sh.check_chains(moving, sh.posterior_summary(moving))
    for bad in (np.full((4, 500), 0.1), np.full((4, 500), np.nan)):
        chains = {**moving, "flux": bad}
        with pytest.raises(RuntimeError, match="flux"):
            sh.check_chains(chains, sh.posterior_summary(chains))


def test_mcmc_summary_leaves_out_populated_cache_rows():
    rows = [_mcmc_row("virgil", "cpu", 1e-3, 1.0), _mcmc_row("fouriever", "cpu", 1e-2, 1.0)]
    slow = _mcmc_row("virgil", "cpu", 1.0, 1.0)
    slow["settings"]["jax_cache"] = "populated"
    (out,) = compare.summarise_mcmc([slow, *rows])
    assert out["processes"] == [1, 1] and out["ratio_cpu_cold"] == pytest.approx(10.0)


def _mcmc_row(code, device, per_ess, mean):
    run = {"cpu_s_per_ess": per_ess, "wall_s_per_ess": per_ess, "ess_min": 1000.0,
           "cpu_s": 1000 * per_ess, "wall_s": 1000 * per_ess, "ess_min_ensemble": 500.0}
    return {"case": "B-sim-6-T4", "threads": 1, "code": code, "status": "ok", "settings": {"device": device},
            "iterations": {"runs": [{**run, "cpu_s_per_ess": 2 * per_ess, "cpu_s": 2000 * per_ess}, run, run]},
            "accuracy": {"posterior": {k: {"mean": mean, "sd": 0.1} for k in sh.T4_NAMES}}}


def test_mcmc_summary_pairs_each_virgil_device_with_fouriever():
    rows = [_mcmc_row("virgil", "cpu", 1e-3, 1.0), _mcmc_row("virgil", "gpu", 2e-3, 1.0),
            _mcmc_row("fouriever", "cpu", 1e-2, 1.0)]
    out = compare.summarise_mcmc(rows)
    assert [r["virgil_device"] for r in out] == ["cpu", "gpu"]
    assert out[0]["ratio_cpu_warm"] == pytest.approx(10.0) and out[1]["ratio_cpu_warm"] == pytest.approx(5.0)
    assert out[0]["ratio_cpu_cold"] == pytest.approx(10.0) and out[0]["posteriors_agree"]
    assert "B-sim-6-T4" in compare.mcmc_table(out)
    assert out[0]["ratio_cpu_warm_ensemble"] == pytest.approx(20.0)


FOURIEVER_PYTHON = os.environ.get("FOURIEVER_PYTHON") or str(
    Path(os.environ.get("VIRGIL_BENCH_HOME") or Path.home() / ".cache" / "virgil-bench") / "venv-fouriever/bin/python")


@pytest.mark.skipif(not md.DATA.exists() or md.verify({"sim6.fits"}), reason="run make_data.py first")
@pytest.mark.parametrize("code", ["virgil", "fouriever"])
def test_smoke_t4_row_is_valid(tmp_path, code):
    python = sys.executable if code == "virgil" else FOURIEVER_PYTHON
    if not Path(python).exists():
        pytest.skip("run env/setup_fouriever.sh first")
    out = subprocess.run(
        [python, str(HERE / f"run_{code}.py"), "--task", "T4", "--case", "B-sim-6", "--config", "native", "--size",
         "tiny", "--out", str(tmp_path)], capture_output=True, text=True, timeout=110)
    assert out.returncode == 0, out.stderr[-1500:]
    rows = common.read_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["status"] == "ok", rows[0]["settings"].get("reason")
    assert common.validate_row(rows[0]) == []
    runs = rows[0]["iterations"]["runs"]
    assert len(runs) == 3 and all(r["ess_min"] > 0 and r["cpu_s"] > 0 for r in runs)
    post = rows[0]["accuracy"]["posterior"]
    assert abs(post["dra"]["mean"] - 6.0) < 0.3 and abs(post["ddec"]["mean"] + 4.0) < 0.3
    assert abs(post["flux"]["mean"] - 0.1) < 0.02
    if code == "fouriever":
        assert all(r["ess_min_ensemble"] > 0 for r in runs)


def _flagged_copy(tmp_path):
    """sim6 with four rejected samples: two V2 (flagged with a zero error; a NaN value) and two closure phases."""
    from astropy.io import fits

    path = tmp_path / "flagged.fits"
    with fits.open(md.DATA / "sim6.fits") as h:
        v2, t3 = h["OI_VIS2"].data, h["OI_T3"].data
        v2["FLAG"][0, 0], v2["VIS2ERR"][0, 0] = True, 0.0
        v2["VIS2DATA"][1, -1] = np.nan
        t3["FLAG"][0, 0], t3["T3PHIERR"][0, 0] = True, 0.0
        t3["T3PHIERR"][-1, -1] = 0.0
        h.writeto(path)
    return path


@pytest.mark.skipif(not md.DATA.exists() or md.verify({"sim6.fits"}), reason="run make_data.py first")
def test_mask_flagged_gives_fouriever_the_neutral_samples(tmp_path):
    from astropy.io import fits
    import run_fouriever as rf

    path = _flagged_copy(tmp_path)
    with fits.open(path) as h:   # the arrays as fouriever reads them, split into two "observations" of the rows
        v, t = h["OI_VIS2"].data, h["OI_T3"].data
        whole = {"v2": v["VIS2DATA"], "dv2": v["VIS2ERR"], "cp": np.deg2rad(t["T3PHI"]), "dcp": np.deg2rad(t["T3PHIERR"])}
        whole = {k: np.array(x, float) for k, x in whole.items()}
    observations = [{k: x[:3].copy() for k, x in whole.items()}, {k: x[3:].copy() for k, x in whole.items()}]
    o = type("O", (), {"data_list": [observations]})()
    assert rf.mask_flagged(o, [path]) == {"v2": 2, "cp": 2}
    nd = sh.read_neutral([path])
    for value, error, kept, kept_error in (("v2", "dv2", "v2", "dv2"), ("cp", "dcp", "cp", "dcp")):
        x = np.concatenate([d[value] for d in observations])
        dx = np.concatenate([d[error] for d in observations])
        assert np.isfinite(x).all() and (dx > 0).all()
        used = np.isfinite(dx)
        np.testing.assert_allclose(x[used], nd[kept])
        np.testing.assert_allclose(dx[used], nd[kept_error])


@pytest.mark.skipif(not md.DATA.exists() or md.verify({"sim6.fits"}), reason="run make_data.py first")
def test_fouriever_chi2_on_flagged_samples(tmp_path):
    """In fouriever's environment: unmasked, the zero errors make its chi2 non-finite; masked, it is the neutral one."""
    if not Path(FOURIEVER_PYTHON).exists():
        pytest.skip("run env/setup_fouriever.sh first")
    path = _flagged_copy(tmp_path)
    code = f"""
import sys, numpy as np
sys.path.insert(0, {str(HERE)!r})
import run_fouriever as rf, _shared as sh
from pathlib import Path
f = rf._imports()
path = Path({str(path)!r})
o = rf.load(f, [path])
ref = sh.reference("B-sim-6")
p = np.array([ref[k] for k in rf.MCMC_ORDER])
before = f.util.chi2_bin(p, rf.flat_data(o), o.observables)
rf.mask_flagged(o, [path])
after = f.util.chi2_bin(p, rf.flat_data(o), o.observables)
neutral = sh.neutral_chi2(sh.read_neutral([path]), ref)["chi2"]
assert not np.isfinite(before), before
assert abs(after / neutral - 1) < 1e-6, (after, neutral)
"""
    out = subprocess.run([FOURIEVER_PYTHON, "-c", code], capture_output=True, text=True, timeout=110)
    assert out.returncode == 0, out.stderr[-1500:]


def test_dead_sampler_or_infinite_chi2_fails_the_run():
    import run_fouriever as rf

    rf.check_start(78.0)
    rf.check_sampled(0.4)
    for bad in (np.inf, np.nan):
        with pytest.raises(RuntimeError, match="chi2 at the start"):
            rf.check_start(bad)
    with pytest.raises(RuntimeError, match="accepted no proposal"):
        rf.check_sampled(0.0)


def test_a_worker_that_raises_gives_a_row_that_is_not_ok():
    res = common.timed_process([sys.executable, "-c", "raise RuntimeError('emcee accepted no proposal')"], timeout=60)
    row = common.row_from_process(res, case="B-real-pionier-T4", comparison="binary", code="fouriever",
                                  config="native", threads=1, size="tiny")
    assert row["status"] != "ok"
