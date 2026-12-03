"""The DSHARP GP driver (``scripts/dsharp_gp.py``, WP4): plumbing of each mode on a toy disc, and the numpy pieces. The toy is 64^2 x 5 mas with m_max 1 and a
handful of radial nodes; fits get a few steps, so these tests check what is written and how, not the science (that is the pilot's, on the cluster)."""

import importlib.util
import json
import pathlib
import sys
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).parent))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dg = _script("dsharp_gp")

NPIX, PIX = 64, 5.0
STAGE = dict(inc_deg=47.5, pa_deg=144.5, flux_jy=0.15, envelope=dict(peak=40.0, r_c_mas=100.0, gamma=0.5))


# ------------------------------------------------------------------ numpy pieces


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_the_harmonic_amplitude_of_a_deprojected_m2_image_is_its_contrast():
    r, th = dg.disc_frame(129, 5.0, 40.0, 30.0)
    img = np.exp(-r / 200.0) * (1 + 0.2 * np.cos(2 * th))
    polar = dg.polar_sample(img, 5.0, 40.0, 30.0, np.array([100.0, 200.0, 300.0]))
    amp = dg.harmonic_amplitude(polar, 3)
    assert np.allclose(amp[:, 1], 0.2, atol=0.01) and np.all(amp[:, [0, 2]] < 0.01)
    assert np.allclose(polar.mean(axis=1), np.exp(-np.array([100.0, 200.0, 300.0]) / 200.0), rtol=0.01)


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_the_envelope_fit_recovers_a_tapered_power_law_and_keeps_two_beams():
    from virgil_bridge import alma_gp as vg

    beam = (44.0, 43.5)
    r, _ = dg.disc_frame(257, 5.0, 0.0, 0.0)
    img = np.asarray(vg.envelope(r, 10.0, 300.0, 0.8, 11.0))
    peak, r_c, gamma = dg.fit_envelope(img, 5.0, 0.0, 0.0, beam)
    assert r_c == pytest.approx(300.0, rel=0.1) and gamma == pytest.approx(0.8, abs=0.15) and peak == pytest.approx(10.0, rel=0.15)
    tiny = np.asarray(vg.envelope(r, 10.0, 30.0, 0.5, 5.0))  # a delta core: r_c is held at 2 beams
    assert dg.fit_envelope(tiny, 5.0, 0.0, 0.0, beam)[1] >= 2.0 * vg.beam_mean_mas(beam) * 0.999


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_edges_cells_gate_gd_and_exit_codes():
    grid = dg.grid_of(types.SimpleNamespace(sigma0_grid=[0.5, 1, 2], length_grid=[0.5, 1, 2]))
    assert len(grid) == 9 and dg.CENTRE in grid
    assert dg.edge_axes(([c[0] for c in grid], [c[1] for c in grid]), (1.0, 1.0)) == []
    assert dg.edge_axes(([c[0] for c in grid], [c[1] for c in grid]), (2.0, 0.5)) == ["sigma0", "length_r"]
    assert dg.edge_axes(([1.0], [0.5, 1.0]), (1.0, 0.5)) == ["length_r"]  # a one-value axis is not an edge
    cells9 = [None] * 9
    rec = lambda recipe, seed, arm="axisymmetric", cov=0.7, rank=1 / 9, **score: dict(recipe=recipe, seed=seed, arm=arm, cells=cells9, rank_fraction=rank,  # noqa: E731
                                                                                      score=dict(profile_residual_max_sigma=1.0, coverage={"68": cov}, **score))
    good = [rec(r, s_) for r in ("a", "b") for s_ in (0, 1, 2)] + [rec("n", s_, "null", false_amp_max=0.01) for s_ in (0, 1, 2)]
    assert dg.gate_gd(good) == dict(profile=True, null=True, coverage=True, selector=True, GD=True)
    # coverage is per recipe: 0.3 and 0.95 do not average to a pass
    skew = [dict(r, score=dict(r["score"], coverage={"68": 0.3 if r["recipe"] == "a" else 0.95})) for r in good if r["arm"] != "null"] + good[-3:]
    assert dg.gate_gd(skew)["coverage"] is False
    # the selector needs 2 of 3 seeds, each good for every recipe, and 3 seeds in all; the grid size is the records'
    one_bad_seed = [dict(r, rank_fraction=0.9) if r["seed"] == 0 and r["recipe"] == "a" else r for r in good]
    assert dg.gate_gd(one_bad_seed)["selector"] is True
    two_bad_seeds = [dict(r, rank_fraction=0.9) if r["seed"] in (0, 1) and r["recipe"] == "a" else r for r in good]
    assert dg.gate_gd(two_bad_seeds)["selector"] is False
    assert dg.gate_gd([r for r in good if r["seed"] == 0])["selector"] is None and dg.gate_gd([r for r in good if r["seed"] == 0])["GD"] is None
    small = [dict(r, cells=[None] * 3, rank_fraction=2 / 3) for r in good]  # best 3 of 3 cells is everything; rank 2/3 of a 3-cell grid is in
    assert dg.gate_gd(small)["selector"] is True
    assert dg.gate_gd([dict(r, score=dict(r["score"], false_amp_max=0.05)) if r["arm"] == "null" else r for r in good])["null"] is False
    assert dg.gate_gd([r for r in good if r["arm"] != "null"])["GD"] is None  # no null arm run: not a pass
    assert dg.exit_code(dict(mode="probe", gate=dict(GB=False))) == 4 and dg.exit_code(dict(mode="pilot", gate=dict(GC=False))) == 4
    assert dg.exit_code(dict(mode="production", gate=dict(GE=True))) == 0 and dg.exit_code(dict(mode="cells", gate={})) == 0


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_the_stage_needs_geometry_and_an_envelope(tmp_path):
    args = types.SimpleNamespace(stage=None, disc="as209", ref_image=None, pixel_mas=None)
    data = types.SimpleNamespace(u=np.ones(3), v=np.ones(3), vis=np.ones(3), weight=np.ones(3))
    with pytest.raises(SystemExit, match="no default geometry"):
        dg.resolve_stage(args, data, (38.2, 36.2))
    args.disc = "imlup"
    with pytest.raises(SystemExit, match="no envelope"):
        dg.resolve_stage(args, data, (44.0, 43.5))
    p = tmp_path / "s.json"
    p.write_text(json.dumps(STAGE))
    st = dg.resolve_stage(types.SimpleNamespace(stage=str(p), disc="as209", ref_image=None, pixel_mas=None), data, (38.2, 36.2))
    assert st["inc_deg"] == 47.5 and st["dra_mas"] == 0.0 and st["envelope"]["r_c_mas"] == 100.0
    p2 = types.SimpleNamespace(**vars(dg.parser().parse_args(["pilot", "--disc", "imlup", "--data", "d", "--probe", "p", "--out", "o"])))
    assert p2.mode == "pilot" and p2.sigma0_grid == [0.5, 1.0, 2.0] and p2.length_grid == [0.5, 1.0, 2.0] and p2.arm == "headline"


# ------------------------------------------------------------------ the modes, on a toy disc

try:  # the toy fits need virgil's Toeplitz chi^2 and MultipoleField (the CI pin has them; an old local install does not)
    import virgil.radio_toeplitz  # noqa: F401
    from virgil import fields as _fields

    HAVE_VIRGIL = hasattr(_fields, "MultipoleField")
except ImportError:
    HAVE_VIRGIL = False
needs_virgil = pytest.mark.skipif(not HAVE_VIRGIL, reason="virgil lacks radio_toeplitz / MultipoleField")


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    from test_alma_maxent import synthetic_dir

    root = tmp_path_factory.mktemp("gp_toy")
    data = synthetic_dir(root / "data", n=300, n_obs=2, per_obs=2)
    probe = dict(gate=dict(G1=True), offset_plan=dict(drop=[]), ref_obs=0, alpha=dict(alpha_fixed=0.0),
                 weights={str(d): dict(s2=1.0, per_bin=False) for d in range(4)}, shifts_mas={})
    (root / "probe.json").write_text(json.dumps(probe))
    (root / "stage.json").write_text(json.dumps(STAGE))
    return root


def _run(toy, mode, name, *extra):
    out = toy / name
    argv = [mode, "--disc", "imlup", "--data", str(toy / "data"), "--probe", str(toy / "probe.json"), "--stage", str(toy / "stage.json"), "--out", str(out), "--npix", str(NPIX),
            "--pixel-mas", str(PIX), "--m-max", "1", "--budget-s", "30", "--max-steps", "40", "--n-samples", "6", "--restarts", "1", *extra]
    return dg.main(argv), out


@needs_virgil
@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_probe_writes_memory_and_dense_build_timings_for_gate_gb(toy):
    res, out = _run(toy, "probe", "probe")
    p = json.loads((out / "probe.json").read_text())
    assert set(p["blocks"]) == {"1", "4", "8"} and p["dense_build_s"] > 0 and p["gn_product_s"] > 0 and isinstance(res["gate"]["GB"], bool)
    assert p["n_latent"] == res["n_latent"] == p["n_r"] * 3 and p["blocks"]["8"]["peak_bytes"] > 0
    assert (out / "timing.json").exists() and (out / "stage.json").exists() and dg.exit_code(res) == (0 if res["gate"]["GB"] else 4)


@needs_virgil
@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_cells_compiles_once_for_the_grid_and_records_the_pick_and_the_edge(toy):
    res, out = _run(toy, "cells", "cells", "--sigma0-grid", "0.5", "1", "--length-grid", "1", "2")
    c = json.loads((out / "cells.json").read_text())
    assert len(c["cells"]) == 4 and c["n_compiles"] == 1  # one compile serves every cell
    assert c["pick"] == int(np.argmax([r["log_z"] for r in c["cells"]])) and np.all(np.isfinite([r["log_z"] for r in c["cells"]]))
    assert set(c["at_grid_edge"]) <= {"sigma0", "length_r"} and np.load(out / "cells_z.npz")["z_0"].size == res["n_latent"]
    assert "heldout_chi2" not in c["cells"][0]


@needs_virgil
@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_cells_with_heldout_adds_fold_scores(toy):
    _, out = _run(toy, "cells", "cells_ho", "--sigma0-grid", "1", "--length-grid", "1", "2", "--heldout")
    c = json.loads((out / "cells.json").read_text())
    assert all(np.isfinite(r["heldout_chi2"]) for r in c["cells"]) and c["heldout_pick"] in (0, 1) and set(c["heldout_by_fold"]) == {"1", "2", "3"}


@needs_virgil
@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_pilot_and_production_write_the_documented_files(toy):
    res, out = _run(toy, "pilot", "pilot")
    cert = json.loads((out / "certificate.json").read_text())
    assert set(res["gate"]) == {"certificate", "restarts", "t_g", "GC"} and len(cert["restarts"]) == 1 and "latent_rms" in cert
    ld = cert["latent_diagnostics"]
    assert len(ld["harmonics"]) == np.load(out / "values.npz")["z"].shape[1] // 2 and ld["z2_over_n_eff"] > 0
    assert (out / "image.fits").exists() == bool(cert["certified"])  # a failed fit shows no image
    ev = json.loads((out / "evidence.json").read_text())
    assert ev["length_r_beams"] == pytest.approx(1.0) and np.isfinite(ev["log_z"])
    post = np.load(out / "posterior.npz")
    n_r = len(post["radii_mas"])
    assert post["profile_bands"].shape == (5, n_r) and post["harmonic_amp_bands"].shape == (5, n_r, 1) and list(post["levels"]) == [2.5, 16.0, 50.0, 84.0, 97.5]
    assert np.all(post["profile_bands"][1] <= post["profile_bands"][3] + 1e-12)
    v = np.load(out / "values.npz")
    assert v["z"].shape == (res["n_latent"] // 3, 3)
    # production: from --cell, and from a cells.json pick
    pres, pout = _run(toy, "production", "prod", "--cell", "1", "2")
    assert json.loads((pout / "evidence.json").read_text())["length_r_beams"] == pytest.approx(2.0) and "GE" in pres["gate"]
    cells = toy / "cells" / "cells.json"
    pres2, pout2 = _run(toy, "production", "prod2", "--cells-json", str(cells))
    assert pres2["cell"]["length_r_beams"] in (1.0, 2.0)
    with pytest.raises(SystemExit, match="cells.json"):
        _run(toy, "production", "prod3")


@needs_virgil
@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_inject_runs_each_recipe_seed_through_the_alma_synth_api_and_scores_it(toy, monkeypatch):
    """The WP5 API (PR #316) is stubbed with its signatures; ``make_data`` is the real one."""
    from virgil_bridge import alma_synth as real

    seen = []

    def injection_image(npix, pixel_mas, recipe):
        r, _ = dg.disc_frame(npix, pixel_mas, recipe["inc_deg"], recipe["pa_deg"])
        return np.exp(-r / 100.0)

    def score_injection(image, truth, pixel_mas, beam, geom, *, r_max_mas, m_max=4, bands=None, gap=None, n_theta=128):
        seen.append(dict(geom=geom, m_max=m_max, bands=sorted(bands)))
        return dict(rms_over_peak=float(np.sqrt(np.mean((image - truth) ** 2)) / truth.max()), false_amp_max=0.0, profile_residual_max_sigma=1.0, coverage={"68": 0.7})

    stub = types.SimpleNamespace(
        injection_suite=lambda beam, base=None: {"axi": dict(inc_deg=47.5, pa_deg=144.5, arm="axisymmetric"), "null": dict(inc_deg=47.5, pa_deg=144.5, arm="null")},
        injection_image=injection_image, make_data=real.make_data, perturbed_files=real.make_data, score_injection=score_injection,
        beam_polar=lambda img, px, beam, geom, r, n_theta=128: dg.polar_sample(img, px, *geom, r, n_theta),
        beam_radii=lambda r_max, beam, per_beam=2.0: np.arange(0.25 * beam, r_max, 0.5 * beam), rank_fraction=lambda errs, pick: 1.0 / len(errs))
    monkeypatch.setattr(dg, "synth_api", lambda: stub)
    held_seen = []
    real_objective = dg.Context.objective
    monkeypatch.setattr(dg.Context, "objective", lambda self, *a, **k: (held_seen.append(self.held), real_objective(self, *a, **k))[1])
    np.savez(toy / "held.npz", **{"cal.gain": np.array([1.1, 0.9]), "cal.offset": np.array([3.0])})
    res, out = _run(toy, "inject", "inject", "--seeds", "0", "--recipes", "axi", "null", "--n-samples", "4", "--held", str(toy / "held.npz"))
    assert held_seen == [None, None]  # the real disc's calibration is not held on synthetic data (gain 1, no offset)
    runs = json.loads((out / "inject.json").read_text())["runs"]
    assert [(r["recipe"], r["seed"]) for r in runs] == [("axi", 0), ("null", 0)] and (out / "inject" / "axi_s0.json").exists()
    assert seen[0]["geom"] == (47.5, 144.5) and seen[0]["bands"] == [2.5, 16.0, 50.0, 84.0, 97.5] and seen[1]["m_max"] == 1 and runs[0]["m_max"] == 1  # an explicit --m-max beats the null arm's default of m <= 4
    # stubbed scores: profile 1.0 sigma, coverage 0.7, null false amplitude 0; one seed and no selector, so the selector (and GD) is not decided
    assert res["gate"] == dict(profile=True, null=True, coverage=True, selector=None, GD=None)


@needs_virgil
@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_inject_stops_clearly_without_the_injection_api(toy, monkeypatch):
    from virgil_bridge import alma_synth as real

    if hasattr(real, "injection_suite"):
        monkeypatch.delattr(real, "injection_suite")
    with pytest.raises(SystemExit, match="PR #316"):
        dg.synth_api()
