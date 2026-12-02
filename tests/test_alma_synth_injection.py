"""Injection truths and scores for the DSHARP GP multipole fits (plan section 5): the truths carry the structure they claim, and each score reads a known
answer off an analytic profile or image. NumPy and SciPy only, on toy grids."""

import numpy as np
import pytest

import virgil_bridge.alma_synth as vy
from evidence.plugin import record

NPIX, PIX = 512, 5.0  # 2.56 arcsec: IM Lup's ring and gap with room to spare
BEAM = (44.0, 43.5, 0.0)  # IM Lup's released beam (mas, mas, deg), as GP_DISCS
BM = float(np.sqrt(BEAM[0] * BEAM[1]))


@pytest.fixture(scope="module")
def suite():
    return vy.injection_suite(BM)


def _analytic(recipe, r):
    """``injection_image``'s axisymmetric profile written out in one dimension."""
    g = lambda rc, fwhm: np.exp(-0.5 * ((r - rc) / (fwhm / (2 * np.sqrt(2 * np.log(2))))) ** 2)  # noqa: E731
    p = np.exp(-r / recipe["r_c_mas"])
    for rc, fwhm, d in recipe.get("gaps", ()):
        p = p * (1 - (1 - 1 / d) * g(rc, fwhm))
    for rc, fwhm, c in recipe.get("rings", ()):
        p = p * (1 + c * g(rc, fwhm))
    return p


@pytest.mark.validates("virgil_bridge.alma_synth", roots=["self-consistency"], kind="guard")
def test_the_suite_has_the_plans_arms_widths_depths_and_held_offsets(suite):
    assert {f"axi_w{w:g}_d{d:g}" for w in (0.5, 1, 2) for d in (10, 100)} | {"asym", "null", "edge", "geo"} == set(suite)
    for w in (0.5, 1, 2):
        for d in (10, 100):
            r, fwhm, depth = suite[f"axi_w{w:g}_d{d:g}"]["gap"]
            assert fwhm == pytest.approx(w * BM) and depth == d and r == 743.0
    assert [m["m"] for m in suite["asym"]["modes"]] == [1, 2] and all(m["amp"] == 0.1 for m in suite["asym"]["modes"])
    assert suite["geo"]["held_offsets"] == dict(inc_deg=2.0, pa_deg=2.0, gain_frac=0.05, offset_mas=2.0)
    r, _ = vy.disc_coords(NPIX, PIX, suite["edge"]["inc_deg"], suite["edge"]["pa_deg"])
    img = vy.injection_image(NPIX, PIX, suite["edge"])
    assert np.all(img[r >= suite["edge"]["edge_mas"]] == 0) and np.all(img[r < suite["edge"]["edge_mas"]] > 0)
    assert vy.injection_image(NPIX, PIX, suite["null"]).shape == (NPIX, NPIX)


@pytest.mark.validates("virgil_bridge.alma_synth", roots=["mathematics"])
def test_the_deprojected_polar_profile_of_a_smooth_disc_is_its_analytic_profile(suite):
    """No gap (the ring and exponential are smooth on a 5 mas grid), so bilinear sampling is the only error; a wrong deprojection would show at once."""
    rec = dict(suite["null"], gaps=[])
    r = np.linspace(60.0, 1200.0, 80)
    polar = vy.disc_polar(vy.injection_image(NPIX, PIX, rec), PIX, rec["inc_deg"], rec["pa_deg"], r)
    err = np.max(np.abs(polar - _analytic(rec, r)[:, None])) / _analytic(rec, r).max()
    wrong = np.max(np.abs(vy.disc_polar(vy.injection_image(NPIX, PIX, rec), PIX, rec["inc_deg"] + 5, rec["pa_deg"], r) - _analytic(rec, r)[:, None])) / _analytic(rec, r).max()
    record("synth_polar_profile_max_abs_over_peak", err)
    assert err < 2e-3 and wrong > 10 * err  # control: 5 deg of inclination is visible


@pytest.mark.validates("virgil_bridge.alma_synth", roots=["mathematics"])
def test_harmonics_read_the_injected_arc_and_spiral_and_nothing_from_an_axisymmetric_disc(suite):
    rec = suite["asym"]
    arc, spiral = rec["modes"]
    img = vy.injection_image(NPIX, PIX, rec)
    amp, phase = vy.harmonics(vy.disc_polar(img, PIX, rec["inc_deg"], rec["pa_deg"], [arc["r_mas"], spiral["r_mas"]]), 4)
    record("synth_arc_amp_error", abs(amp[0, 0] - 0.1))
    assert amp[0, 0] == pytest.approx(0.1, abs=3e-3) and np.rad2deg(phase[0, 0]) == pytest.approx(arc["phase_deg"], abs=1.0)
    assert amp[1, 1] == pytest.approx(0.1, abs=5e-3) and abs((np.rad2deg(phase[1, 1]) - spiral["phase_deg"] + 90) % 180 - 90) < 1.0  # phi_2 is defined mod 180 deg
    null = vy.injection_image(NPIX, PIX, suite["null"])
    r = np.linspace(100.0, 1200.0, 60)
    amp0, _ = vy.harmonics(vy.disc_polar(null, PIX, rec["inc_deg"], rec["pa_deg"], r), 4)
    off, _ = vy.harmonics(vy.disc_polar(null, PIX, rec["inc_deg"] + 5, rec["pa_deg"], r), 4)
    record("synth_null_harmonic_max", float(amp0.max()))
    assert np.median(amp0) < 1e-4 and amp0.max() < 2e-2  # bilinear sampling across the gap floor is the largest
    assert np.median(off[:, 1]) > 100 * np.median(amp0)  # control: a wrong inclination makes m = 2


@pytest.mark.validates("virgil_bridge.alma_synth", roots=["mathematics"])
def test_gap_measure_reads_depth_and_fwhm_off_a_flat_continuum():
    r = np.arange(0.0, 400.0, 0.25)
    for fwhm, depth in [(22.0, 10.0), (44.0, 100.0), (88.0, 10.0)]:
        p = 1 - (1 - 1 / depth) * np.exp(-0.5 * ((r - 200.0) / (fwhm / (2 * np.sqrt(2 * np.log(2))))) ** 2)
        d, w = vy.gap_measure(r, p, 200.0, 180.0)
        assert d == pytest.approx(depth, rel=1e-4) and w == pytest.approx(fwhm, rel=1e-3)
    flat = vy.gap_ratios(r, p, p, 200.0, 180.0)
    assert flat["depth_ratio"] == 1.0 and flat["width_ratio"] == 1.0
    shallow = 1 - 0.5 * np.exp(-0.5 * ((r - 200.0) / (88.0 / 2.3548)) ** 2)
    assert vy.gap_ratios(r, shallow, p, 200.0, 180.0)["depth_ratio"] < 0.25  # control: a 2x gap scored against a 10x one


@pytest.mark.validates("virgil_bridge.alma_synth", roots=["mathematics"])
def test_coverage_and_rank_fraction_count_correctly():
    t = np.array([0.0, 1.0, 2.0, 3.0])
    bands = {2.5: t - 1, 16: t - 0.5, 84: t + np.array([0.5, 0.5, -0.1, 0.5]), 97.5: t + 1}
    assert vy.coverage(t, bands) == {"68": 0.75, "95": 1.0}
    assert vy.rank_fraction([0.3, 0.1, 0.2], 1) == pytest.approx(1 / 3) and vy.rank_fraction([0.3, 0.1, 0.2], 0) == 1.0


@pytest.mark.validates("virgil_bridge.alma_synth", roots=["mathematics"])
def test_shift_image_moves_flux_east_and_north_in_the_repository_layout():
    rng = np.random.default_rng(0)
    img = rng.random((32, 32))
    assert np.allclose(vy.shift_image(img, 5.0, 15.0, 0.0), np.roll(img, -3, axis=1), atol=1e-12)  # column 0 East: East is toward column 0
    assert np.allclose(vy.shift_image(img, 5.0, 0.0, 10.0), np.roll(img, -2, axis=0), atol=1e-12)  # row 0 North


@pytest.mark.validates("virgil_bridge.alma_synth", roots=["self-consistency"], kind="guard")
def test_score_injection_is_perfect_on_the_truth_and_sees_a_filled_gap_and_a_false_arc(suite):
    rec = suite["axi_w1_d100"]
    truth = vy.injection_image(NPIX, PIX, rec)
    geom = (rec["inc_deg"], rec["pa_deg"])
    s = vy.score_injection(truth, truth, PIX, BEAM, geom, r_max_mas=1200.0, gap=rec["gap"])
    assert s["rms_over_peak"] == 0 and s["false_amp_max"] == 0 and s["gap"]["depth_ratio"] == 1.0 and s["gap"]["width_ratio"] == 1.0
    filled = vy.injection_image(NPIX, PIX, dict(rec, gaps=[(743.0, BM, 2.0)]))
    arc = vy.injection_image(NPIX, PIX, dict(rec, modes=[dict(m=1, amp=0.05, r_mas=845.0, fwhm_mas=200.0, phase_deg=0.0)]))
    bad = vy.score_injection(filled, truth, PIX, BEAM, geom, r_max_mas=1200.0, gap=rec["gap"])
    false = vy.score_injection(arc, truth, PIX, BEAM, geom, r_max_mas=1200.0)
    record("synth_false_arc_amp", false["false_amp_max"])
    assert bad["gap"]["depth_ratio"] < 0.8 and bad["rms_over_peak"] > 1e-3  # control
    assert false["false_amp_max"] == pytest.approx(0.05, abs=0.01)  # control: a 5 % arc reads as about 5 % at the beam
    prof_t = np.asarray(s["profile_truth"])
    bands = {2.5: prof_t * 0.9, 16: prof_t * 0.95, 84: prof_t * 1.05, 97.5: prof_t * 1.1}
    sb = vy.score_injection(truth, truth, PIX, BEAM, geom, r_max_mas=1200.0, bands=bands)
    assert sb["coverage"] == {"68": 1.0, "95": 1.0} and sb["profile_residual_max_sigma"] == 0


@pytest.mark.validates("virgil_bridge.alma_synth", roots=["self-consistency"], kind="control")
def test_false_amplitude_reads_the_same_whether_aligned_with_or_against_the_beams_own_m2():
    """At 47.5 deg the round sky beam puts a large m = 2 into the beam-smoothed truth. A narrow false 5 % m = 2 at that m = 2's peak radius must read the
    same whether it is aligned with it, in quadrature or anti-aligned: a difference of amplitudes would under-read the anti-aligned one about 3x."""
    rec = vy.injection_suite(BM)["axi_w1_d10"]
    truth = vy.injection_image(NPIX, PIX, rec)
    geom = (rec["inc_deg"], rec["pa_deg"])
    r = vy.beam_radii(1200.0, BM)
    amp_t, phase_t = vy.harmonics(vy.beam_polar(truth, PIX, BEAM, geom, r), 2)
    k = int(np.argmax(amp_t[:, 1]))
    reads = []
    for offset in (0.0, 45.0, 90.0):  # 90 deg in phi is anti-aligned for m = 2
        mode = dict(m=2, amp=0.05, r_mas=float(r[k]), fwhm_mas=30.0, phase_deg=float(np.rad2deg(phase_t[k, 1])) + offset)
        reads.append(vy.score_injection(vy.injection_image(NPIX, PIX, dict(rec, modes=[mode])), truth, PIX, BEAM, geom, r_max_mas=1200.0)["false_amp_max"])
    record("synth_false_m2_antialigned_over_aligned", reads[2] / reads[0])
    assert amp_t[k, 1] > 0.05  # the beam's own m = 2 is large here
    assert reads[0] > 0.005 and max(reads) / min(reads) < 1.1, reads
