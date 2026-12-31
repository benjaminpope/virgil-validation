"""The simulator and the scoring of the T3AMP coverage study (design/triple_amplitude_coverage.md). No virgil here."""

import importlib.util
import pathlib

import numpy as np
import pytest
from scipy import stats

from crosscheck import triple_product_sim as sim
from crosscheck import sky

spec = importlib.util.spec_from_file_location(
    "triple_amplitude_coverage", pathlib.Path(__file__).parents[1] / "scripts" / "triple_amplitude_coverage.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)

CRIT = study.criteria()
simulator = pytest.mark.validates("crosscheck.triple_product_sim", roots=["mathematics"], kind="reference")
guard = pytest.mark.validates("evidence", roots=["standards"], kind="guard")


def triangles(n_tel, station, phase, amplitude, n_average):
    """Everything ``sim.draw`` needs for one frame and channel of the binary, and its true triple products."""
    geo = sim.geometry(n_tel, 1, 1, CRIT["geometry"])
    vis = sky.visibility(sim.source(CRIT["scenes"]["binary"], geo)[0], geo["u"], geo["v"], geo["wavel"])
    a, b, c = geo["legs"]
    cell = {"phase_error": phase, "amplitude_error": amplitude, "n_average": n_average, "noisy_station": station}
    return vis, geo, cell, vis[a] * vis[b] * np.conj(vis[c])


def residuals(n_tel, station, phase, amplitude, n_average, draws):
    """Radial and tangential errors of the simulated triple products about the truth, in quoted standard deviations."""
    vis, geo, cell, true = triangles(n_tel, station, phase, amplitude, n_average)
    rng = np.random.default_rng([926, n_tel, n_average])
    radial, tangential = [], []
    for _ in range(draws):
        d = sim.draw(rng, vis, geo, cell)
        turned = d["t3amp"] * np.exp(1j * d["t3phi"]) * np.conj(true) / np.abs(true)
        radial.append((turned.real - np.abs(true)) / d["d_t3amp"])
        tangential.append(np.angle(turned) / d["d_t3phi"])
    return np.array(radial), np.array(tangential), d["d_t3phi"]


@simulator
@pytest.mark.parametrize("n_tel, station, phase, amplitude, n_average",
                         [(4, 1.0, 0.05, 0.05, 1), (6, 4.0, 0.05, 0.05, 1), (4, 4.0, 0.1, 0.05, 1), (6, 4.0, 0.1, 0.1, 100)])
def test_quoted_errors_are_the_scatter(n_tel, station, phase, amplitude, n_average):
    radial, tangential, quoted = residuals(n_tel, station, phase, amplitude, n_average, 4000)
    assert quoted.max() == pytest.approx(phase, rel=1e-6)
    # a standard deviation from 4000 draws is known to 1.1 %; second-order terms add at most about phase^2 = 1 %
    np.testing.assert_allclose(radial.std(axis=0), 1.0, atol=0.06)
    np.testing.assert_allclose(tangential.std(axis=0), 1.0, atol=0.06)
    assert np.abs(tangential.mean(axis=0)).max() < 0.08  # 5 standard errors


@simulator
def test_the_amplitude_carries_the_noise_bias_a_likelihood_must_correct():
    """T3AMP is too large by d^2 / (2 |B|) on average, and is not corrected by the simulator."""
    vis, geo, cell, true = triangles(4, 1.0, 0.1, 0.1, 1)
    rng = np.random.default_rng(926)
    draws = [sim.draw(rng, vis, geo, cell) for _ in range(20000)]
    excess = np.mean([(d["t3amp"] - np.abs(true)) / d["d_t3amp"] for d in draws], axis=0)
    np.testing.assert_allclose(excess, draws[0]["d_t3amp"] / np.abs(true) / 2, atol=0.03)  # standard error 0.007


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
    return [{"t3amp": {"fit": {"diameter": [1.0 + x, bar]}, "converged": i >= failed}} for i, x in enumerate(np.random.default_rng(1).permutation(z))]


@guard
@pytest.mark.parametrize("bar, failed, passes", [(1.0, 0, True), (1.05, 0, True), (0.85, 0, False), (1.3, 0, False), (1.0, 60, False)])
def test_coverage_score(bar, failed, passes):
    score = study.score_arm(records(bar, failed), "t3amp", {"diam": 1.0}, CRIT)
    assert score["pass"] is passes
    assert score["failed_fits"] == failed / 4000


@guard
def test_a_failed_first_look_gets_the_rest_of_its_replicates():
    def left(*done):
        return study.outstanding([{"number": n, "verdict": v, "n": size} for n, v, size in done], range(2), CRIT)

    assert left() == [(0, 0, 2000), (1, 0, 2000)]
    assert left((0, "fail", 2000), (1, "pass", 2000)) == [(0, 2000, 4000)]
    assert left((0, "fail", 4000), (1, "untestable", 2000)) == [(1, 2000, 4000)]
    assert left((0, "fail", 4000), (1, "pass", 4000)) == []


def row(verdict, level, errors="equal", number=0):
    cell = {"n_tel": 4, "errors": errors, "shape": "circular", "n_channels": 1, "phase_error": level}
    return {"number": number, "cell": cell, "verdict": verdict}


@guard
def test_decision():
    good = [row("pass", 0.05, number=1), row("pass", 0.1, number=2)]
    name = study.condition(good[0]["cell"])
    whole = study.decide(good, CRIT)
    assert whole["decision"].startswith("validated") and whole["validated_to_rad"] == {name: 0.1}
    for verdict in ("fail", "untestable"):
        narrowed = study.decide([*good, row(verdict, 0.2), row("pass", 0.33, number=3)], CRIT)
        assert narrowed["decision"].startswith("narrow") and narrowed["confirm"] == [1, 2]
        assert narrowed["validated_to_rad"] == {name: 0.1}  # a pass above a failure does not count
    one_source = study.decide([*good, row("fail", 0.05, "unequal"), row("pass", 0.05, "unequal")], CRIT)
    assert one_source["decision"].startswith("narrow") and None in one_source["validated_to_rad"].values()
    assert study.decide([*good, row("fail", 0.1)], CRIT)["decision"].startswith("recommend")


@guard
def test_a_failed_control_makes_a_cell_untestable():
    good, bad = {"pass": True}, {"pass": False}
    assert study.verdict({"t3amp": good, "closure": bad}) == "pass"
    assert study.verdict({"t3amp": bad, "closure": bad}) == "untestable"
    assert study.verdict({"t3amp": bad, "closure": good}) == "fail"
    assert study.verdict({"t3amp": bad}) == "fail"


@guard
def test_the_cells_are_the_documented_ones():
    todo = study.cells(CRIT)
    assert len(todo) == 92 and {c["n_tel"] for c in todo} == {4, 6} and {c["n_channels"] for c in todo} == {1, 40}
    assert not any(c["shape"] == "phase" and c["phase_error"] == 0.05 for c in todo)
