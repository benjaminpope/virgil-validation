"""Tests of the binary benchmark scaffolding (run from benchmarks/paper_performance: ``pytest tests binary``).

No test imports virgil or PMOIRED in this process; the smoke tests launch the runners, which spawn their own workers.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _shared as sh  # noqa: E402

common, md = sh.common, sh.md


def test_cases_yml_covers_the_plan():
    c = sh.CASES
    assert c["comparison"] == "binary"
    for case in ("B-sim-6", "B-sim-60", "B-sim-600", "B-sim-ud", "B-pulls-tri", "B-pulls-base", "B-real-pionier"):
        assert case in c["data"]
    assert set(c["tasks"]) == {"T1", "T2", "T3", "pulls"}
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
