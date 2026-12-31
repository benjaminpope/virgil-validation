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


dgs = _script("dsharp_gp_stage")

TOY_BEAM, TOY_INC, TOY_PA = (50.0, 50.0), 40.0, 60.0


def _toy_disc(n=801, pix=5.0, dra=0.0, ddec=0.0, edge=1000.0, floor=2e-4, noise=3e-3, seed=0):
    """A CLEAN-like image (row 0 North, phase centre at ``phase_centre_cell``): an exponential disc with a cliff at ``edge`` about the point (``dra`` East, ``ddec`` North) of
    the phase centre, a floor and pixel noise. Also returns the radial profile function."""
    r, _ = dg.disc_frame(n, pix, TOY_INC, TOY_PA, dra, ddec)

    def profile(rr):
        return np.exp(-rr / 400.0) * 0.5 * (1 + np.tanh((edge - rr) / 25.0)) + floor

    return profile(r) + np.random.default_rng(seed).normal(0.0, noise, r.shape), profile


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_the_default_evidence_grid_is_15_cells_and_always_holds_the_central_cell():
    args = dg.parser().parse_args(["cells", "--disc", "imlup", "--data", "d", "--probe", "p", "--out", "o"])
    grid = dg.grid_of(args)
    assert len(grid) == 15 and dg.CENTRE in grid and sorted({c[0] for c in grid}) == [0.25, 0.5, 1.0, 2.0, 4.0] and sorted({c[1] for c in grid}) == [0.5, 1.0, 2.0]
    custom = dg.grid_of(types.SimpleNamespace(sigma0_grid=[0.5, 2.0], length_grid=[0.5, 2.0]))
    assert custom[-1] == dg.CENTRE and len(custom) == 5  # the fallback is added, last
    rows = [dict(log_z=-5.0), dict(log_z=-3.0), dict(log_z=float("nan"))]
    assert dg.choose_pick(rows, [(1, 2), (2, 2), (4, 4)]) == (1, "evidence")
    assert dg.choose_pick([dict(log_z=float("nan"))] * 2, [(2, 2), dg.CENTRE]) == (1, "fallback_central")


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_an_offset_disc_is_profiled_about_its_own_centre_with_the_right_sign():
    dra, ddec = 90.0, -40.0  # East, South: the field's own convention
    img, profile = _toy_disc(dra=dra, ddec=ddec, noise=0.0)
    radii = np.array([200.0, 500.0, 800.0])
    right = dg.polar_sample(img, 5.0, TOY_INC, TOY_PA, radii, dra_mas=dra, ddec_mas=ddec)
    assert np.allclose(right.mean(axis=1), profile(radii), rtol=0.02) and np.all(dg.harmonic_amplitude(right, 2) < 0.02)
    for wrong in ((0.0, 0.0), (-dra, -ddec), (-dra, ddec), (dra, -ddec)):  # the sign matters: any other centre leaks power into m = 1
        bad = dg.polar_sample(img, 5.0, TOY_INC, TOY_PA, radii, dra_mas=wrong[0], ddec_mas=wrong[1])
        assert dg.harmonic_amplitude(bad, 1)[1, 0] > 5 * dg.harmonic_amplitude(right, 1)[1, 0] + 0.02
    r, _ = dg.disc_frame(801, 5.0, TOY_INC, TOY_PA, dra, ddec)
    rr, cc = np.unravel_index(np.argmin(r), r.shape)
    from crosscheck.alma_maxent import phase_centre_cell

    r0, c0 = phase_centre_cell(801)
    assert (c0 - cc) * 5.0 == pytest.approx(dra, abs=3.0) and (r0 - rr) * 5.0 == pytest.approx(ddec, abs=3.0)  # East is to lower column, North to lower row
    cen = dgs.disc_centre_offset(img, 5.0, (r0, c0), r_mas=300.0)  # the window cuts an exponential disc about the phase centre, so the centroid is pulled toward it: right signs, short
    assert 0.6 * dra < cen[0] < 1.2 * dra and 1.2 * ddec < cen[1] < 0.6 * ddec


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_the_stage_is_built_from_the_clean_profile_edge_envelope_and_offset():
    dra, ddec = -60.0, 120.0
    # 1025 px: disc_edge takes its noise from the outer quarter of the radii, which starts near 1400 mas, well beyond the
    # edge at 1000 mas (on 801 px it started near 1100 mas, within a few steps of where the profile reaches the threshold)
    img, _ = _toy_disc(n=1025, dra=dra, ddec=ddec)
    from crosscheck.alma_maxent import phase_centre_cell

    st = dgs.build_stage("imlup", img, 5.0, phase_centre_cell(1025), TOY_BEAM, geometry=(TOY_INC, TOY_PA), source="toy")
    assert st["edge_mas"] == pytest.approx(1000.0, abs=100.0) and st["r_max_mas"] == pytest.approx(1.2 * st["edge_mas"])
    assert st["dra_mas"] == pytest.approx(dra, abs=30.0) and st["ddec_mas"] == pytest.approx(ddec, abs=30.0)
    assert st["envelope"]["fit_r_max_mas"] == st["r_max_mas"] and "flux_jy" not in st and st["clean_flux_jy"] > 0
    json.dumps(st)  # serialisable as written


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_the_clean_profile_mean_removes_the_edge_pinning_of_the_old_envelope():
    """Plan section 9.3: the pilot's mean (fitted to the profile above 1e-3 of its peak, nodes to where it meets the floor) and even a fit inside the edge run on past the
    disc and pin the outer nodes; the fit to the profile out to the grid's end in the field's own floor model (nodes end at 1.2 x the edge) does not."""
    pytest.importorskip("virgil.fields")
    from virgil_bridge import alma_gp as vg

    img, profile = _toy_disc()
    edge, _ = dg.disc_edge(img, 5.0, TOY_INC, TOY_PA, TOY_BEAM)
    assert edge == pytest.approx(1000.0, abs=100.0)
    floor, out = 1e-4, {}
    for label, fit_r, fit_floor, r_stage in (("clean", 1.2 * edge, floor, 1.2 * edge), ("edge_only", edge, 0.0, 1.2 * edge), ("pilot", None, 0.0, None)):
        peak, r_c, gamma = dg.fit_envelope(img, 5.0, TOY_INC, TOY_PA, TOY_BEAM, r_max_mas=fit_r, floor=fit_floor)
        r_want = vg.envelope_r_max(peak, r_c, gamma, floor) if r_stage is None else r_stage
        n_r, r_max = vg.radial_nodes(min(r_want, 0.5 * 801 * 5.0), TOY_BEAM)
        nodes = np.linspace(0.0, r_max, n_r)
        mean = np.asarray(vg.envelope_log_mean(nodes, peak, r_c, gamma, floor, beam_mas=TOY_BEAM))
        out[label] = dg.mean_excess(profile(nodes), mean, nodes, vg.beam_mean_mas(TOY_BEAM), edge)
    z2 = {k: v["z2_outside"] for k, v in out.items()}
    assert z2["clean"] / out["clean"]["n_outside"] < 1.0, z2  # |z|^2 beyond the edge stays at most a unit per node: the nodes are no longer pinned
    assert z2["clean"] < 0.2 * z2["edge_only"] and z2["clean"] < 0.2 * z2["pilot"], z2
    assert out["clean"]["z2_inside"] < 2.0 * out["pilot"]["z2_inside"] + 5.0  # and the disc itself is no worse described

@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_the_stage_r_max_ends_the_radial_nodes_at_the_edge_and_the_offset_is_kept_on_the_grid():
    ctx = types.SimpleNamespace(stage=dict(inc_deg=47.5, pa_deg=144.5, dra_mas=0.0, ddec_mas=0.0, r_max_mas=120.0, envelope=dict(peak=40.0, r_c_mas=100.0, gamma=0.5)),
                                data=types.SimpleNamespace(weight=np.ones(10)), beam_mas=(44.0, 43.5), npix=64, pixel_mas=5.0, vg=None)
    from virgil_bridge import alma_gp as vg

    ctx.vg = vg
    dg.Context.set_grid(ctx, 47.5, 144.5)
    assert 120.0 <= ctx.r_max < 120.0 + vg.beam_mean_mas((44.0, 43.5)) / 2.0 and ctx.nodes[-1] == ctx.r_max and len(ctx.radial_mean) == ctx.n_r
    ctx.stage["r_max_mas"], ctx.stage["dra_mas"], ctx.stage["ddec_mas"] = 5000.0, 30.0, 40.0  # the box is 320 mas wide: the cap is the half-width less the offset
    dg.Context.set_grid(ctx, 47.5, 144.5)
    assert ctx.r_max <= 160.0 - 50.0 + vg.beam_mean_mas((44.0, 43.5)) / 2.0


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
@pytest.mark.parametrize("npix", [256, 257])
def test_the_field_at_z_zero_puts_the_disc_east_of_the_phase_centre_for_a_positive_dra(npix):
    """V1 in miniature: the stage's sign is the field's. The render's brightness centroid sits East (lower column) and North (lower row) of the phase centre as dra, ddec say, to half a mas on even and odd grids (the field measures its offsets from the array midpoint)."""
    pytest.importorskip("virgil.fields")
    from crosscheck.alma_maxent import phase_centre_cell

    st = dict(inc_deg=TOY_INC, pa_deg=TOY_PA, dra_mas=100.0, ddec_mas=-60.0, r_max_mas=400.0, beam_mas=list(TOY_BEAM), envelope=dict(peak=1.0, r_c_mas=200.0, gamma=0.5))
    img = dgs.render_field(st, 5.0, npix)
    rr, cc = np.indices(img.shape)
    r0, c0 = phase_centre_cell(npix)
    east, north = (c0 - (img * cc).sum() / img.sum()) * 5.0, (r0 - (img * rr).sum() / img.sum()) * 5.0
    assert east == pytest.approx(100.0, abs=0.5) and north == pytest.approx(-60.0, abs=0.5), (east, north)


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_edges_cells_gate_gd_and_exit_codes():
    grid = dg.grid_of(types.SimpleNamespace(sigma0_grid=[0.5, 1, 2], length_grid=[0.5, 1, 2]))
    assert len(grid) == 9 and dg.CENTRE in grid
    assert dg.edge_axes(([c[0] for c in grid], [c[1] for c in grid]), (1.0, 1.0)) == []
    assert dg.edge_axes(([c[0] for c in grid], [c[1] for c in grid]), (2.0, 0.5)) == ["sigma0", "length_r"]
    assert dg.edge_axes(([1.0], [0.5, 1.0]), (1.0, 0.5)) == ["length_r"]  # a one-value axis is not an edge
    cells9 = [None] * 9
    # a dict display, not ``dict(seed=seed)``: here the seed labels a record and is matched below, and the seed sweep rewrites every ``seed=`` keyword
    rec = lambda recipe, seed, arm="axisymmetric", cov=0.7, rank=1 / 9, **score: {"recipe": recipe, "seed": seed, "arm": arm, "cells": cells9, "rank_fraction": rank,  # noqa: E731
                                                                                  "score": dict(profile_residual_max_sigma=1.0, coverage={"68": cov}, **score)}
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
    assert p2.mode == "pilot" and p2.sigma0_grid == [0.25, 0.5, 1.0, 2.0, 4.0] and p2.length_grid == [0.5, 1.0, 2.0] and p2.arm == "headline"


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
    from astropy.io import fits

    assert fits.getheader(out / "image.fits")["CERTIFIED"] == bool(cert["certified"])  # the image is written either way; the header says whether the fit passed
    v0 = np.load(out / "values.npz")  # g and diag G, so the gate re-evaluates offline
    assert np.max(np.abs(v0["g"]) / np.sqrt(v0["diag_G"])) == pytest.approx(cert["grad_scaled"], rel=1e-6) and np.all(v0["diag_G"] >= 1.0)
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


@needs_virgil
@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_tiny_end_to_end_from_a_clean_stage_with_an_offset_writes_the_image_and_the_diagnostics(toy):
    """The new path end to end on CPU: a CLEAN-like toy image -> ``build_stage`` -> ``stage.json`` -> a pilot on the toy data, through ``image.fits``."""
    from crosscheck.alma_maxent import phase_centre_cell

    # 769 px, a sharp cliff and pixel noise growing as sqrt(r), so that an annulus mean has the same rms at every radius: disc_edge then measures its threshold
    # where it applies and no noisy inner annulus passes for disc (100 noise seeds give edge 120 mas every time, against about 1 in 4 other values before)
    r, _ = dg.disc_frame(769, 5.0, 47.5, 144.5, 20.0, -10.0)
    noise = 2e-3 * np.sqrt(np.clip(r, 100.0, 1000.0) / 1000.0) * np.random.default_rng(1).normal(0.0, 1.0, r.shape)
    img = np.exp(-r / 40.0) * 0.5 * (1 + np.tanh((110.0 - r) / 5.0)) + 2e-4 + noise
    st = dgs.build_stage("imlup", img, 5.0, phase_centre_cell(769), (44.0, 43.5))
    (toy / "stage_clean.json").write_text(json.dumps(st))
    assert st["dra_mas"] > 5.0 and st["ddec_mas"] < -2.0 and st["edge_mas"] < 190.0  # the toy's centre is East and South of the phase centre
    out = toy / "pilot_clean"
    argv = ["pilot", "--disc", "imlup", "--data", str(toy / "data"), "--probe", str(toy / "probe.json"), "--stage", str(toy / "stage_clean.json"), "--out", str(out), "--npix", str(NPIX),
            "--pixel-mas", str(PIX), "--m-max", "1", "--budget-s", "60", "--max-steps", "400", "--n-samples", "6", "--restarts", "1"]
    res = dg.main(argv)
    v = np.load(out / "values.npz")
    assert st["r_max_mas"] - 1.0 <= v["r_max_mas"] < st["r_max_mas"] + 22.0 and v["dra_mas"] == pytest.approx(st["dra_mas"]) and v["edge_mas"] == pytest.approx(st["edge_mas"])
    ld = json.loads((out / "certificate.json").read_text())["latent_diagnostics"]
    n_r = v["z"].shape[0]
    nodes = np.linspace(0.0, float(v["r_max_mas"]), n_r)
    outside = nodes > st["edge_mas"]
    assert len(ld["z2_by_block"]["harmonics"]) == len(ld["latent_rms_by_block"]["harmonics"]) == 1 and ld["z2_over_n_eff"] > 0
    assert ld["c0_n_outside_edge"] == int(outside.sum()) > 0
    assert ld["c0_z2_outside_edge"] == pytest.approx(float(np.sum(v["z"][outside, 0] ** 2)))
    assert ld["c0_z2_inside_edge"] == pytest.approx(float(np.sum(v["z"][~outside, 0] ** 2)))
    assert ld["z2_by_block"]["c0"] == pytest.approx(ld["c0_z2_inside_edge"] + ld["c0_z2_outside_edge"])
    cert = json.loads((out / "certificate.json").read_text())
    from astropy.io import fits

    assert (out / "image.fits").exists() and "GC" in res["gate"] and fits.getheader(out / "image.fits")["CERTIFIED"] == bool(cert["certified"])  # written whether or not the certificate passes
    assert json.loads((out / "stage.json").read_text())["r_max_mas"] == pytest.approx(v["r_max_mas"]) and len(np.load(out / "posterior.npz")["radii_mas"]) > 3
    assert fits.getdata(out / "image.fits").shape[-2:] == (NPIX, NPIX)  # certified or not


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_field_offsets_move_the_midpoint_origin_to_the_phase_centre_cell():
    assert dg.field_offsets(256, 5.0, 10.0, -4.0) == pytest.approx((12.5, -1.5))  # even grid: the midpoint is half a pixel West and South of the phase-centre cell
    assert dg.field_offsets(257, 5.0, 10.0, -4.0) == pytest.approx((15.0, 1.0))


@needs_virgil
@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_sign_check_follows_each_axis_beyond_a_beam_and_is_undecided_below_one():
    from crosscheck.alma_maxent import phase_centre_cell

    beam = (20.0, 20.0)
    for dra, ddec, want in ((60.0, -40.0, True), (60.0, 3.0, True), (4.0, -3.0, None)):
        img, _ = _toy_disc(n=129, dra=dra, ddec=ddec, edge=150.0, floor=2e-4, noise=2e-3)
        st = dgs.build_stage("imlup", img, 5.0, phase_centre_cell(129), beam)
        res = dgs.sign_check(st, img, 5.0, phase_centre_cell(129), npix=129)
        assert res["ok"] is want, (dra, ddec, res)
        if want:  # the stage's own signs beat every flip of a decisive axis
            assert res["correlation"]["+,+"] == max(res["correlation"].values()) or res["decisive_axes"]["dra"] != res["decisive_axes"]["ddec"]


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_disc_edge_refuses_a_noise_free_or_tiny_image():
    with pytest.raises(ValueError, match="no noise|rms 0"):
        dg.disc_edge(np.ones((257, 257)), 5.0, TOY_INC, TOY_PA, TOY_BEAM)
    with pytest.raises(ValueError, match="noise region"):
        dg.disc_edge(np.ones((33, 33)), 5.0, TOY_INC, TOY_PA, TOY_BEAM)


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_a_pick_outside_a_custom_grid_is_at_its_edge():
    assert dg.edge_axes(([2.0, 4.0], [0.5, 1.0, 2.0]), (1.0, 1.0)) == ["sigma0"]


@needs_virgil
@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_the_cells_scaled_gradient_is_the_certificates_and_pick_converged_follows_it(toy):
    """The grid's only cell is the pilot's (sigma0 1, l_r 1 beam, from z = 0), so its ``grad_scaled`` equals the pilot certificate's (``certify``'s own g_s), and also the value
    recomputed from the pilot's saved ``g`` and ``diag_G``; ``pick_converged`` is True at the real threshold and False when the threshold is forced to 0."""
    from virgil_bridge import alma_gp_fit as gf

    _, out = _run(toy, "cells", "cells_pc", "--sigma0-grid", "1", "--length-grid", "1")
    _, pout = _run(toy, "pilot", "pilot_pc")
    cert = json.loads((pout / "certificate.json").read_text())
    c = json.loads((out / "cells.json").read_text())
    row = c["cells"][c["pick"]]
    v = np.load(pout / "values.npz")
    assert row["grad_scaled"] == pytest.approx(cert["grad_scaled"], rel=1e-5) and row["grad_scaled"] == pytest.approx(np.max(np.abs(v["g"]) / np.sqrt(v["diag_G"])), rel=1e-5)
    assert row["grad_scaled"] != pytest.approx(row["grad_inf"], rel=1e-3) and c["pick_converged"] is (row["grad_scaled"] < gf.GP_CERT["grad_scaled"]) is True


@needs_virgil
@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_a_fit_that_fails_the_certificate_still_writes_its_image_marked_not_certified(toy, monkeypatch):
    """Force the gradient test to fail (``GP_CERT['grad_scaled'] = 0``): the pilot is uncertified, ``image.fits`` is written with ``CERTIFIED = False`` (and ``RESTARTS`` recorded),
    ``cells.json`` has ``pick_converged`` False, and a certified run's header says True."""
    from astropy.io import fits

    from virgil_bridge import alma_gp_fit as gf

    _, okout = _run(toy, "pilot", "pilot_ok")
    assert fits.getheader(okout / "image.fits")["CERTIFIED"] is True and fits.getheader(okout / "image.fits")["RESTARTS"] is True
    monkeypatch.setitem(gf.GP_CERT, "grad_scaled", 0.0)
    res, out = _run(toy, "pilot", "pilot_fail")
    cert = json.loads((out / "certificate.json").read_text())
    assert cert["certified"] is False and not cert["tests"]["gradient"] and res["gate"]["GC"] is False
    assert (out / "image.fits").exists() and fits.getheader(out / "image.fits")["CERTIFIED"] is False
    _, cout = _run(toy, "cells", "cells_fail", "--sigma0-grid", "1", "--length-grid", "1")
    assert json.loads((cout / "cells.json").read_text())["pick_converged"] is False


@pytest.mark.validates("crosscheck.dsharp", roots=["self-consistency"], kind="guard")
def test_the_stage_floor_defaults_to_the_image_noise_and_can_be_overridden():
    """``build_stage(floor=)`` replaces the envelope fit's 0.1 x pixel-rms floor and records it; ``parse_floors`` reads ``DISC=VALUE`` and refuses an unknown disc, a non-number and a non-positive floor."""
    img, _ = _toy_disc(n=1025, dra=-60.0, ddec=120.0)  # the noise region well beyond the edge (see the stage test above)
    from crosscheck.alma_maxent import phase_centre_cell

    args = ("imlup", img, 5.0, phase_centre_cell(1025), TOY_BEAM)
    base = dgs.build_stage(*args, geometry=(TOY_INC, TOY_PA), source="toy")
    assert base["envelope"]["fit_floor_source"] == "0.1 x pixel rms" and base["envelope"]["fit_floor"] > 0
    big = dgs.build_stage(*args, geometry=(TOY_INC, TOY_PA), source="toy", floor=20.0 * base["envelope"]["fit_floor"])
    assert big["envelope"]["fit_floor"] == pytest.approx(20.0 * base["envelope"]["fit_floor"]) and big["envelope"]["fit_floor_source"] == "given"
    assert big["envelope"]["peak"] != base["envelope"]["peak"] or big["envelope"]["r_c_mas"] != base["envelope"]["r_c_mas"]  # the fit used it
    assert dgs.parse_floors(["hd163296=0.000405", "as209=5e-4"], dgs.CLEAN_IMAGES) == {"hd163296": 0.000405, "as209": 5e-4} and dgs.parse_floors(None, dgs.CLEAN_IMAGES) == {}
    for bad in ("nodisc=1e-3", "hd163296", "hd163296=abc", "hd163296=0", "hd163296=-1e-3", "hd163296=inf", "hd163296=nan"):
        with pytest.raises(SystemExit):
            dgs.parse_floors([bad], dgs.CLEAN_IMAGES)
    with pytest.raises(SystemExit, match="twice"):
        dgs.parse_floors(["as209=1e-3", "as209=5e-4"], dgs.CLEAN_IMAGES)
    with pytest.raises(SystemExit, match="not in --disc"):  # a floor for a disc that is not being regenerated is an error, not silently dropped
        dgs.main(["--out", "/nonexistent", "--disc", "as209", "--floor", "rulup=1e-3"])
