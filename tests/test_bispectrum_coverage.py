"""The simulator and the scoring of the bispectrum coverage study (design/bispectrum_coverage.md). No virgil here."""

import importlib.util
import pathlib

import numpy as np
import pytest
from scipy import stats

from crosscheck import bispectrum_sim as sim
from crosscheck import sky

spec = importlib.util.spec_from_file_location(
    "bispectrum_coverage", pathlib.Path(__file__).parents[1] / "scripts" / "bispectrum_coverage.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)

CRIT = study.criteria()
simulator = pytest.mark.validates("crosscheck.bispectrum_sim", roots=["mathematics"], kind="reference")
guard = pytest.mark.validates("evidence", roots=["standards"], kind="guard")


def residuals(n_tel, station, phase, amplitude, n_average, draws):
    """Radial and tangential errors of the simulated triple products about the truth, in quoted standard deviations, and
    the radial residual virgil's documentation defines, whose axis is the observed phase."""
    cfg = CRIT["geometry"]
    geo = sim.geometry(n_tel, 1, 1, cfg)
    cloud, _ = sim.source(CRIT["scenes"]["binary"], geo)
    vis = sky.visibility(cloud, geo["u"], geo["v"], geo["wavel"])
    a, b, c = geo["legs"]
    true = vis[a] * vis[b] * np.conj(vis[c])
    cell = {"phase_error": phase, "amplitude_error": amplitude, "n_average": n_average, "noisy_station": station, "v2_error": None}
    rng = np.random.default_rng([926, n_tel, n_average])
    radial, tangential, observed_axis = [], [], []
    for _ in range(draws):
        d = sim.draw(rng, vis, geo, cell)
        product = d["t3amp"] * np.exp(1j * d["t3phi"])
        turned = product * np.conj(true) / np.abs(true)
        radial.append((turned.real - np.abs(true)) / d["d_t3amp"])
        tangential.append(np.angle(turned) / d["d_t3phi"])
        observed_axis.append((d["t3amp"] - (true * np.exp(-1j * d["t3phi"])).real) / d["d_t3amp"])
    rho = d["d_t3amp"] / np.abs(true)
    return np.array(radial), np.array(tangential), np.array(observed_axis), d["d_t3phi"], rho


@simulator
@pytest.mark.parametrize("n_tel, station, phase, amplitude, n_average",
                         [(4, 1.0, 0.05, 0.05, 1), (6, 4.0, 0.05, 0.05, 1), (4, 4.0, 0.1, 0.05, 1), (6, 4.0, 0.1, 0.1, 100)])
def test_quoted_errors_are_the_scatter(n_tel, station, phase, amplitude, n_average):
    radial, tangential, _, quoted, _ = residuals(n_tel, station, phase, amplitude, n_average, 4000)
    assert quoted.max() == pytest.approx(phase, rel=1e-6)
    # a standard deviation from 4000 draws is known to 1.1 %; second-order terms add at most about phase^2 = 1 %
    np.testing.assert_allclose(radial.std(axis=0), 1.0, atol=0.06)
    np.testing.assert_allclose(tangential.std(axis=0), 1.0, atol=0.06)
    assert np.abs(tangential.mean(axis=0)).max() < 0.08  # 5 standard errors


@simulator
@pytest.mark.parametrize("phase, amplitude", [(0.1, 0.1), (0.2, 0.05)])
def test_the_tangent_offset_is_the_mean_radial_residual(phase, amplitude):
    """The q that Q is built from, (phi^2 + rho^2) / (2 rho), against draws."""
    _, _, observed_axis, phi, rho = residuals(4, 1.0, phase, amplitude, 1, 10000)
    np.testing.assert_allclose(observed_axis.mean(axis=0), (phi**2 + rho**2) / (2 * rho), atol=0.05)  # standard error 0.01


@simulator
def test_debiasing_removes_the_mean_excess_of_the_amplitude():
    cfg = CRIT["geometry"]
    geo = sim.geometry(4, 1, 1, cfg)
    vis = sky.visibility(sim.source(CRIT["scenes"]["binary"], geo)[0], geo["u"], geo["v"], geo["wavel"])
    true = np.abs(np.prod(vis[geo["legs"]], axis=0))
    cell = {"phase_error": 0.1, "amplitude_error": 0.1, "n_average": 1, "noisy_station": 1.0, "v2_error": None}
    rng = np.random.default_rng(926)
    draws = [sim.draw(rng, vis, geo, cell) for _ in range(20000)]
    amp, error = (np.array([d[key] for d in draws]) for key in ("t3amp", "d_t3amp"))
    raw, fixed = (((x - true) / error).mean(axis=0) for x in (amp, sim.debiased(amp, error)))
    np.testing.assert_allclose(raw, (error / true).mean(axis=0) / 2, atol=0.03)  # standard error 0.007
    np.testing.assert_allclose(fixed, 0.0, atol=0.03)


@simulator
def test_forbidden_noise_is_refused():
    w, legs = np.ones(3), np.arange(3)[:, None]
    with pytest.raises(ValueError, match="amplitude"):
        sim.noise_levels(w, legs, 0.05, 0.1, 1)
    with pytest.raises(ValueError, match="single frame"):
        sim.noise_levels(w, legs, 0.1, 0.05, 100)


@guard
def test_only_practice_seeds_run_before_approval(monkeypatch):
    monkeypatch.setattr(study, "criteria_commit", lambda path: "commit")
    waiting = {**CRIT, "pending": ["approval"]}
    assert study.require_allowed(waiting, "practice") == "commit"
    for seeds in ("heldout", "confirmation"):
        with pytest.raises(SystemExit, match="approval"):
            study.require_allowed(waiting, seeds)
    assert len({s["root"] for s in CRIT["seeds"].values()}) == 3


def records(bar=1.0, failed=0, n=4000):
    """Fits whose error is exactly Gaussian with unit width, and quoted error bars of width ``bar``."""
    z = stats.norm.ppf((np.arange(n) + 0.5) / n)
    return [{"bispectrum": {"fit": {"diameter": [1.0 + x, bar]}, "converged": i >= failed}} for i, x in enumerate(np.random.default_rng(1).permutation(z))]


@guard
@pytest.mark.parametrize("bar, failed, passes", [(1.0, 0, True), (1.05, 0, True), (0.85, 0, False), (1.3, 0, False), (1.0, 60, False)])
def test_coverage_score(bar, failed, passes):
    score = study.score_arm(records(bar, failed), "bispectrum", {"diam": 1.0}, CRIT)
    assert score["pass"] is passes
    assert score["failed_fits"] == failed / 4000


@guard
def test_run_order_skips_only_what_cannot_change_the_decision():
    todo = [{"block": "core", "phase_error": level, "scored": True} for level in (0.05, 0.2, 0.25, 0.33)]
    crit = {**CRIT, "cut": [3]}

    def left(*done):
        return study.outstanding([{**row(v, todo[n]["phase_error"], float(n)), "number": n, "n": size} for n, v, size in done],
                                 todo, crit, float)

    assert left() == [(0, 0, 2000)]  # the cells that can lead to a drop come first
    assert left((0, "fail", 2000)) == [(0, 2000, 4000)]  # not final on the first look
    assert left((0, "fail", 4000)) == []
    assert left((0, "pass", 2000)) == [(1, 0, 2000), (2, 0, 2000)]  # smallest Q first, cut cell absent
    assert left((0, "pass", 2000), (1, "fail", 4000)) == []  # cell 2 lies above a failure
    assert left((0, "pass", 2000), (2, "fail", 4000)) == [(1, 0, 2000)]
    assert left((0, "pass", 2000), (1, "pass", 2000), (2, "untestable", 4000)) == []


def row(verdict, level, q, block="core", scored=True):
    return {"cell": {"block": block, "phase_error": level, "scored": scored}, "verdict": verdict, "Q": q}


@guard
def test_decision():
    good = [row("pass", 0.05, 0.3), row("pass", 0.1, 0.6), row("untestable", 0.33, 1.0)]
    assert study.decide(good, CRIT)["decision"].startswith("keep")
    assert study.decide([*good, row("fail", 0.1, 9.0, scored=False)], CRIT)["decision"].startswith("keep")
    narrowed = study.decide([*good, row("fail", 0.2, 2.0), row("pass", 0.25, 3.0)], CRIT)
    assert narrowed["decision"].startswith("narrow") and narrowed["max_Q"] == 0.6
    assert study.decide([*good, row("fail", 0.1, 2.0)], CRIT)["decision"].startswith("recommend")
    assert study.decide([*good, row("fail", 0.05, 2.0, "many_channels")], CRIT)["decision"].startswith("recommend")
    assert study.decide([*good, row("fail", 0.1, 2.0, "many_channels")], CRIT)["decision"].startswith("narrow")
    assert study.decide([*good, row("fail", 0.2, 0.1)], CRIT)["decision"].startswith("recommend")  # nothing passes below it


@guard
def test_a_failed_control_makes_a_cell_untestable():
    good, bad = {"pass": True}, {"pass": False}
    assert study.verdict({}, {"bispectrum": good, "closure": bad}) == "pass"
    assert study.verdict({}, {"bispectrum": bad, "closure": bad}) == "untestable"
    assert study.verdict({}, {"bispectrum": bad, "closure": good}) == "fail"
    assert study.verdict({}, {"bispectrum": bad}) == "fail"


@guard
def test_image_score_passes_alike_images_and_fails_the_wrong_closure_sign():
    _, truth, _ = study.image_truth(CRIT)
    rng = np.random.default_rng(2)
    scale = 0.3 * truth.max()
    shared = truth + scale * rng.standard_normal((6, *truth.shape))  # both codes see the same noisy data
    virgil, bsmem = (shared + 0.2 * scale * rng.standard_normal(shared.shape) for _ in range(2))
    assert study.score_images(truth, virgil, bsmem, CRIT)["pass"]
    assert study.score_images(truth, np.roll(virgil, (5, -3), axis=(1, 2)), bsmem, CRIT)["pass"]  # position is free
    assert not study.score_images(truth, virgil[:, ::-1, ::-1], bsmem, CRIT)["pass"]


@guard
def test_the_cells_are_the_documented_ones():
    todo = study.cells(CRIT)
    assert len(todo) == 136 and sum(not c["scored"] for c in todo) == 2
    assert {c["n_tel"] for c in todo} == {4, 6} and {c["v2"] for c in todo} == {"missing", "poor", "present"}
