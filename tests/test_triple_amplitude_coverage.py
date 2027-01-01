"""The simulator and the scoring of the OI_T3 coverage study (design/triple_amplitude_coverage.md). No virgil here."""

import importlib.util
import pathlib
import sys
import types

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


def setup(scene="wide", n_tel=4, **changes):
    """The first cell of ``scene`` and ``n_tel``, with ``changes``, on one exposure and channel, and its true bispectra."""
    cell = next(c for c in study.cells(CRIT) if c["scene"] == scene and c["n_tel"] == n_tel)
    cell = {**cell, **changes, "noise": {"additive": 0.058, "jitter_rad": 0.0, "n_average": 1, **changes.get("noise", {})}}
    geo = sim.geometry(n_tel, 1, 1, CRIT["geometry"])
    vis = sky.visibility(sim.source(CRIT["scenes"][scene], geo)[0], geo["u"], geo["v"], geo["wavel"])
    return cell, geo, vis, sim.triple(vis, geo["legs"])


@simulator
@pytest.mark.parametrize("n_tel, station", [(4, 1.0), (6, 4.0)])
def test_additive_noise_is_the_first_order_one(n_tel, station):
    """Var of each part of B / |B| is r^2 V0^2 sum(w^2 / |V|^2) / n when that is small; none of it is in the simulator."""
    cell, geo, vis, true = setup(n_tel=n_tel, noisy_station=station, noise={"additive": 0.05, "n_average": 25})
    amplitude, phase = sim.reference_errors(np.random.default_rng(1), vis, geo, cell, 4000)
    w = np.where((geo["pairs"] == 0).any(axis=1), station, 1.0)
    each = 0.05**2 * np.mean(np.abs(vis) ** 2) * w**2 / np.abs(vis) ** 2
    expected = np.sqrt(sum(each[leg] for leg in geo["legs"]) / 25)
    # 4000 draws give 1.1 %; the second-order terms left out add up to about 25 expected^2 / 3 of the variance
    np.testing.assert_allclose(amplitude / np.abs(true), expected, rtol=0.05 + 25 * expected.max() ** 2 / 6)
    np.testing.assert_allclose(phase, expected, rtol=0.05 + 25 * expected.max() ** 2 / 6)


@simulator
def test_averaged_jitter_is_calibrated_and_rotation_adds_to_the_phase():
    noise = {"additive": 0.0, "jitter_rad": 0.3, "n_average": 50}
    cell, geo, vis, true = setup(noise=noise)
    rng = np.random.default_rng(2)
    ratio = np.array([sim.bispectra(rng, vis, geo, cell) for _ in range(8000)]) / true
    # each part has a scatter below 0.08, so the mean is known to 0.001
    np.testing.assert_allclose(ratio.mean(axis=0), 1.0, atol=0.005)
    np.testing.assert_allclose(np.angle(ratio).std(axis=0), 0.3 * np.sqrt(3 / 50), rtol=0.06)
    turned = np.array([sim.bispectra(rng, vis, geo, {**cell, "rotation_rad": 0.1}) for _ in range(8000)]) / true
    np.testing.assert_allclose(turned.mean(axis=0), np.exp(-(0.1**2) / 2), atol=0.006)
    phase = sim.reference_errors(rng, vis, geo, {**cell, "rotation_rad": 0.1}, 4000)[1]
    np.testing.assert_allclose(phase, np.sqrt(0.3**2 * 3 / 50 + 0.1**2), rtol=0.06)


@simulator
def test_the_amplitude_carries_the_noise_bias_a_likelihood_must_correct():
    """T3AMP is too large by d^2 / (2 |B|) on average, and is not corrected by the simulator."""
    cell, geo, vis, true = setup(scale_error=0.0)
    rng = np.random.default_rng(926)
    errors = sim.reference_errors(rng, vis, geo, cell, 4000)
    draws = [sim.draw(rng, vis, geo, cell, errors)["t3amp"] for _ in range(20000)]
    excess = (np.mean(draws, axis=0) - np.abs(true)) / errors[0]
    np.testing.assert_allclose(excess, errors[0] / np.abs(true) / 2, atol=0.03)  # standard error 0.007


@simulator
def test_errors_estimated_from_the_averaged_frames():
    """Right on average, and larger where the noise has made the amplitude larger: products of noises are skewed along B."""
    cell, geo, vis, true = setup(noise={"additive": 0.387, "n_average": 60}, t3amperr="along", errors_from="same_frames", scale_error=0.0)
    rng = np.random.default_rng(6)
    along, phase = sim.reference_errors(rng, vis, geo, cell, 4000)
    draws = [sim.draw(rng, vis, geo, cell, None) for _ in range(6000)]
    amplitude, d_amplitude, d_phase = (np.array([d[k] for d in draws]) for k in ("t3amp", "d_t3amp", "d_t3phi"))
    np.testing.assert_allclose(np.sqrt(np.mean(d_amplitude**2, axis=0)), along, rtol=0.05)
    np.testing.assert_allclose(np.median(d_phase, axis=0), phase, rtol=0.08)
    correlation = [np.corrcoef(a, d**2)[0, 1] for a, d in zip(amplitude.T, d_amplitude.T)]
    assert min(correlation) > 0.2
    known = [sim.draw(rng, vis, geo, {**cell, "errors_from": "separate_draws"}, (along, phase))["d_t3amp"] for _ in range(2)]
    np.testing.assert_array_equal(known[0], known[1])


@simulator
def test_the_scatter_of_the_modulus_is_too_small_at_a_zero():
    """At B = 0 the modulus is Rayleigh: its scatter is sqrt(2 - pi/2) = 0.655 of that along a fixed direction."""
    cell, geo, vis, _ = setup(scene="disk_null", noise={"n_average": 400, "additive": 0.2})
    vis = np.where(np.arange(vis.size) == geo["legs"][0][0], 1e-6, vis)  # one baseline of the first triangle at a null
    along, modulus = (sim.reference_errors(np.random.default_rng(3), vis, geo, {**cell, "t3amperr": kind}, 4000)[0][0]
                      for kind in ("along", "abs"))
    assert modulus / along == pytest.approx(np.sqrt(2 - np.pi / 2), rel=0.05)


@simulator
def test_calibration_factors_are_shared_by_an_exposure_and_errors_are_quoted_too_small():
    cell, _, _, _ = setup(noise={"additive": 0.0}, scale_error=0.05, error_factor=1.5)
    geo = sim.geometry(4, 3, 2, CRIT["geometry"])
    vis = sky.visibility(sky.point(), geo["u"], geo["v"], geo["wavel"])
    errors = np.full(geo["legs"].shape[1], 0.3), np.full(geo["legs"].shape[1], 0.6)
    data = sim.draw(np.random.default_rng(4), vis, geo, cell, errors)
    exposure = geo["frame"][geo["legs"][0]]
    factors = [np.unique(np.round(data["t3amp"][exposure == k], 9)) for k in range(3)]
    assert all(f.size == 1 for f in factors) and len({float(f[0]) for f in factors}) == 3
    np.testing.assert_allclose(data["d_t3amp"], data["t3amp"] * 0.2)
    np.testing.assert_allclose(data["d_t3phi"], 0.4)


@guard
def test_only_practice_seeds_run_before_approval(monkeypatch):
    monkeypatch.setattr(study, "criteria_commit", lambda path: "commit")
    waiting = {**CRIT, "pending": ["approval"]}
    assert study.require_allowed(waiting, "practice") == "commit"
    for seeds in ("heldout", "confirmation"):
        with pytest.raises(SystemExit, match="approval"):
            study.require_allowed(waiting, seeds)
    assert len({s["root"] for s in CRIT["seeds"].values()}) == 3


def records(bar=1.0, failed=0, n=4000, route="t3amp"):
    """Fits whose error is exactly Gaussian with unit width, and quoted error bars of width ``bar``."""
    z = stats.norm.ppf((np.arange(n) + 0.5) / n)
    return [{route: {"fit": {"diameter": [1.0 + x, bar]}, "converged": i >= failed}} for i, x in enumerate(np.random.default_rng(1).permutation(z))]


@guard
@pytest.mark.parametrize("bar, failed, passes", [(1.0, 0, True), (1.05, 0, True), (0.85, 0, False), (1.3, 0, False), (1.0, 60, False)])
def test_coverage_score(bar, failed, passes):
    score = study.score_arm(records(bar, failed), "t3amp", {"diam": 1.0}, CRIT)
    assert score["pass"] is passes
    assert score["failed_fits"] == failed / 4000


@guard
def test_a_failed_first_look_gets_the_rest_of_its_replicates():
    def left(*done):
        rows = [{"number": n, "verdicts": {"bispectrum": "pass", "t3amp": v}, "n": size} for n, v, size in done]
        return study.outstanding(rows, range(2), CRIT)

    assert left() == [(0, 0, 2000), (1, 0, 2000)]
    assert left((0, "fail", 2000), (1, "pass", 2000)) == [(0, 2000, 4000)]
    assert left((0, "fail", 4000), (1, "untestable", 2000)) == [(1, 2000, 4000)]
    assert left((0, "fail", 4000), (1, "pass", 4000)) == []


@guard
def test_the_repair_cells_come_first_and_a_failure_there_ends_the_run(monkeypatch):
    first = CRIT["heldout_run"]["first"]
    assert first == [n for n, c in enumerate(study.cells(CRIT)) if c["block"] in CRIT["decision"]["repair"]["bispectrum"]]

    def done(**other):
        return [{"number": n, "verdicts": {"bispectrum": other.get(f"c{n}", ("pass", 2000))[0]}, "n": other.get(f"c{n}", ("pass", 2000))[1]} for n in first]

    def left(rows):
        return study.still_to_run(rows, "heldout", range(60), CRIT)

    assert left([]) == [(n, 0, 2000) for n in first]
    assert left(done(c3=("fail", 2000))) == [(3, 2000, 4000)]  # settled in full before anything else
    assert left(done(c3=("fail", 4000))) == []
    assert [n for n, *_ in left(done())] == [n for n in range(60) if n not in first]

    args = types.SimpleNamespace(virgil_commit=CRIT["heldout_run"]["virgil_commit"], seeds="heldout", out="unused")
    monkeypatch.setattr(study, "read", lambda dirs: [])
    monkeypatch.setattr(study, "score_cells", lambda files, seeds, crit: done(c3=("fail", 4000)))
    study.require_order(args, CRIT, first)
    with pytest.raises(SystemExit, match=r"\[3\]"):
        study.require_order(args, CRIT, [6])
    monkeypatch.setattr(study, "score_cells", lambda files, seeds, crit: done())
    study.require_order(args, CRIT, [6])
    args.virgil_commit = "another"
    with pytest.raises(SystemExit, match="name virgil"):
        study.require_order(args, CRIT, first)


@guard
def test_verdicts():
    """A pass on the first look stands; closure phases that fail excuse T3AMP but not the bispectrum."""
    def verdicts(**bars):
        parts = [records(bar, route=route) for route, bar in bars.items()]
        return study.verdicts([{k: v for r in rs for k, v in r.items()} for rs in zip(*parts)], {"diam": 1.0}, CRIT)

    assert verdicts(bispectrum=1.0, t3amp=1.0, closure=0.8)[1] == {"bispectrum": "pass", "t3amp": "pass"}
    assert verdicts(bispectrum=0.8, t3amp=0.8, closure=0.8)[1] == {"bispectrum": "fail", "t3amp": "untestable"}
    both = [{**a, **b} for a, b in zip(records(0.8), records(0.8, route="closure"))]
    assert study.verdicts(both, {"diam": 1.0}, CRIT, excuse=False)[1] == {"t3amp": "fail"}
    assert verdicts(bispectrum=0.8, t3amp=0.8, closure=1.0)[1] == {"bispectrum": "fail", "t3amp": "fail"}
    assert verdicts(bispectrum=1.0)[1] == {"bispectrum": "pass"}
    scores, out = study.verdicts(records()[:2000] + records(0.5)[:2000], {"diam": 1.0}, CRIT)
    assert out == {"t3amp": "pass"} and scores["t3amp"]["n"] == 2000


def row(verdict, number, snr, block="nulls", **cell):
    cell = {**study.cells(CRIT)[6], "block": block, **cell}
    return {"number": number, "cell": cell, "lowest_snr": snr, "verdicts": {"bispectrum": verdict, "t3amp": "pass"}}


@guard
def test_the_control_is_shown_beside_the_bispectrum():
    def score(coverage):
        level = {"coverage": coverage}
        return {"n": 2000, "quantities": {"flux_ratio": {"bias": 0.0, "scatter": 1.0, "68": level, "95": level}}}

    cell = {"block": "base", "scene": "wide", "noise_name": "faint", "n_tel": 4}

    def note(bispectrum, control):
        row = {"number": 3, "cell": cell, "scores": {"bispectrum": score(bispectrum)}, "control_of_bispectrum": control and score(control)}
        return study.beside_control([row]).splitlines()[-1].split("|")[-2].strip()

    assert note(0.66, 0.35) == "worse"
    assert note(0.57, 0.68) == "better"
    assert note(0.57, 0.75) == "better, conservative"
    assert note(0.68, 0.80) == "conservative"
    assert note(0.68, 0.69) == "no clear difference"
    assert note(0.68, None) == ""


@guard
def test_decision():
    good = [row("pass", 0, 7.0, "base"), row("pass", 6, 1.0)]
    name = study.condition(good[0]["cell"])
    whole = study.decide(good, "bispectrum", CRIT)
    assert whole["decision"].startswith("validated") and whole["validated_down_to_snr"] == {name: 1.0}
    for verdict in ("fail", "untestable"):
        rows = [*good, row(verdict, 8, 0.2), row("pass", 10, 0.0)]
        narrowed = study.decide(rows, "bispectrum", CRIT)
        assert narrowed["decision"].startswith("narrow") and narrowed["confirm"] == [0, 6]
        assert narrowed["validated_down_to_snr"] == {name: 1.0}  # a pass below a failure does not count
        assert study.decide(rows, "t3amp", CRIT)["decision"].startswith("validated")  # each route on its own
    other = study.decide([*good, row("fail", 22, 7.0, "q", q=0.15)], "bispectrum", CRIT)
    assert other["decision"].startswith("narrow") and None in other["validated_down_to_snr"].values()
    assert study.decide([row("fail", 0, 7.0, "base"), good[1]], "bispectrum", CRIT)["decision"].startswith("recommend")
    estimated = [{**row("pass", 48, 7.0, "same_frames"), "verdicts": {"bispectrum": "fail", "t3amp": "fail"}}]
    assert study.decide(estimated, "bispectrum", CRIT)["decision"].startswith("recommend")
    assert study.decide(estimated, "t3amp", CRIT)["decision"].startswith("narrow")  # a limit accepted in advance


@guard
def test_a_bridge_that_is_not_connected_gives_no_result(monkeypatch):
    import virgil_bridge

    def analyse(geo, data, route, truth, cell):
        raise error

    fake = types.SimpleNamespace(analyse=analyse)
    monkeypatch.setitem(sys.modules, "virgil_bridge.triple_amplitude", fake)
    monkeypatch.setattr(virgil_bridge, "triple_amplitude", fake, raising=False)
    cell, geo, vis, _ = setup()
    errors = sim.reference_errors(np.random.default_rng(5), vis, geo, cell, 10)
    error = NotImplementedError("later")
    with pytest.raises(NotImplementedError):
        study.one_replicate(np.random.default_rng(5), cell, geo, vis, {}, errors)
    error = ValueError("refused")
    assert not study.one_replicate(np.random.default_rng(5), cell, geo, vis, {}, errors)["bispectrum"]["converged"]


@guard
def test_the_cells_are_the_documented_ones():
    todo = study.cells(CRIT)
    assert len(todo) == 60 and {(c["n_tel"], c["n_channels"]) for c in todo} == {(4, 40), (6, 20), (4, 1), (6, 1)}
    assert all(c["routes"] == ["bispectrum"] for c in todo if c["q"] != 0.3)  # T3AMP has no q
    assert not any("closure" in c["routes"] for c in todo if c["scene"] == "disk_null")
    estimated = [c for c in todo if c["errors_from"] == "same_frames"]  # T3AMP ships without smoothing: one block documents it
    assert {c["block"] for c in estimated if "t3amp" in c["routes"]} == {"same_frames"} and len(estimated) == 12
    assert all(c["scale_prior"] == {"bispectrum": 0.5, "t3amp": 0.05} and c["scale_error"] == 0.05 for c in todo)
