"""Tests of the imaging comparison's helpers (run: ``cd benchmarks/paper_performance && pyquick $BENCH_PYTHON -m pytest imaging/test_imaging.py``).

Data-dependent tests skip when ``make_data.py`` has not been run; the cross-code gate itself is ``compare.py gate-report``."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "src"))

import compare  # noqa: E402
import make_data  # noqa: E402
import neutral  # noqa: E402

needs_data = pytest.mark.skipif(not make_data.fits_path("sim-well").exists(), reason="run imaging/make_data.py first")


def test_cases_yml_matches_code():
    cfg = compare.cases_yml()
    assert set(cfg["cases"]) == set(make_data.CASES)
    for k, c in cfg["cases"].items():
        assert c["dataset"] == make_data.CASES[k][0] and c["npix"] == make_data.CASES[k][1]
        assert c["pixel_mas"] == pytest.approx(make_data.pixel_mas(c["npix"]))
    b = cfg["ladder"]["budgets"]
    assert b == sorted(b) and b[:2] == cfg["ladder"]["budgets_tiny"]


def test_start_and_truth_images():
    for n in (24, 48):
        s = make_data.start_image(n, make_data.pixel_mas(n))
        assert s.sum() == pytest.approx(1.0) and s.min() > 0
        east, north = make_data._pixel_centres(n, make_data.pixel_mas(n))
        assert east[0, 0] > 0 > east[0, -1] and north[0, 0] > 0 > north[-1, 0]  # column 0 East, row 0 North
        assert np.allclose(s, s[::-1, ::-1])
    t = make_data.truth_image("gauss", 48, 0.25)
    assert t.sum() == pytest.approx(1.0)
    i, j = np.unravel_index(np.argmax(t), t.shape)
    assert abs((23.5 - i) * 0.25) < 0.25 and abs((23.5 - j) * 0.25) < 0.25  # brightest pixel at the field centre
    # the companion sits at (3, -2) mas East/North: column 0 is East so a smaller j, row 0 is North so a larger i
    ci, cj = int(round(23.5 - (-2.0) / 0.25)), int(round(23.5 - 3.0 / 0.25))
    assert t[ci, cj] > 0.1 * t.max()


def _ladder_row(js, ts, **extra):
    return {"status": "ok", "t_import": 1.0, "t_load": 0.5, "t_cold": extra.get("cold", ts[0] + 2.0), "t_warm": [ts[0]],
            "accuracy": {"ladder": [{"budget": 10 * (i + 1), "t_warm": [t], "score": {"J": j, "rms_rel_beam": 0.1, "ncc_registered": 0.9}}
                                    for i, (j, t) in enumerate(zip(js, ts))]}}


def test_time_to_precision_rungs_interpolation_and_headline():
    routes = {"virgil": [_ladder_row([100.0, 10.0], [1.0, 3.0])],
              "ehtim": [_ladder_row([500.0, 10.4], [1.0, 2.0])]}      # eht-imaging never gets within 1 % of J_ref = 10
    out = compare.time_to_precision(routes)
    assert out["J_ref"] == 10.0
    v, e = out["routes"]["virgil"], out["routes"]["ehtim"]
    assert v["reached"]["0.001"]["time"] == pytest.approx(3.0, abs=1e-2)
    assert e["reached"]["0.01"] is None and e["reached"]["0.1"]["budget"] == 20     # 10.4 is within 10 % but not 1 %
    assert e["best_gap"] == pytest.approx(0.04)
    assert out["headline_gap"] == 0.1
    # target J = 11: eht-imaging interpolated between (J 500, t 1) and (J 10.4, t 2)
    assert e["reached"]["0.1"]["time"] == pytest.approx(1.0 + (500 - 11) / (500 - 10.4) * 1.0)
    # cold time = import + load + (cold - warm of the first budget) + warm time
    assert v["cold_overhead"] == pytest.approx(1.0 + 0.5 + 2.0)
    assert v["reached"]["0.1"]["cold_time"] == pytest.approx(v["cold_overhead"] + v["reached"]["0.1"]["time"])


def test_time_to_precision_no_common_rung_has_no_headline():
    routes = {"virgil": [_ladder_row([100.0, 10.0], [1.0, 3.0])], "ehtim": [_ladder_row([500.0, 400.0], [1.0, 2.0])]}
    assert compare.time_to_precision(routes)["headline_gap"] is None


def test_task_args_follow_cases_yml():
    cfg = compare.cases_yml()
    a = compare._task_args("virgil", "I-sim-24", "ladder", "tiny", cfg)
    assert a["budgets"] == [25, 50] and a["method"] == "lbfgsb" and a["memory"] == 50 and a["gtol"] == 0.0 and a["reps"] == 1
    a = compare._task_args("ehtim", "I-sim-24", "ladder", "full", cfg)
    assert a["budgets"][-1] == 3200 and a["stop"] == 1e-14 and a["reps"] == 5
    a = compare._task_args("ehtim", "I-sim-24", "stop_default", "full", cfg)
    assert (a["maxit"], a["stop"]) == (200, 1e-6)
    a = compare._task_args("virgil", "I-sim-24", "stop_tight", "full", cfg)
    assert a["gtol"] == 1e-8 and a["max_steps"] == 5000


@needs_data
def test_manifest_and_data_counts():
    assert make_data.check_manifest() == []
    d = make_data.load("sim-well")
    assert d["amp"].size == 13 * 3 * 6 and d["cphase_deg"].size == 13 * 6
    assert np.allclose(d["u3"], -(d["u1"] + d["u2"]))
    rows = make_data.ehtim_rows(d)
    assert len(rows) == 13 * 3 * 6 and all(len(r) == 8 for r in rows)
    # eht-imaging's Fourier sign is opposite: rows carry -u / lambda
    k = 7
    assert rows[k][3] == pytest.approx(-d["sim_u"].ravel()[k] / d["sim_wl"].ravel()[k])


@needs_data
def test_large_case_keeps_the_minimal_triangle_set():
    d = make_data.load("sim-large")
    assert d["amp"].size == 25 * 6 * 30 and d["cphase_deg"].size == 25 * 3 * 30  # 3 of the 4 triangles per snapshot


@needs_data
def test_score_image_matches_neutral_objective():
    d = make_data.load("sim-well")
    pixel = make_data.pixel_mas(24)
    img = make_data.truth_image("gauss", 24, pixel)
    s = compare.score_image("I-sim-24", 5.0 * img)  # any flux: normalised
    ref = neutral.image_objective(img, make_data.neutral_data(d, 24, pixel), compare.BETA, sign=-1)
    assert s["J"] == pytest.approx(ref, rel=1e-12) and s["flux"] == pytest.approx(5.0)
    assert s["ncc_registered"] == pytest.approx(1.0) and s["ncc_shift_rc"] == [0, 0]


@needs_data
def test_virgil_loss_equals_neutral_with_virgil_edges():
    pytest.importorskip("virgil")
    import run_virgil

    pb = run_virgil.Problem("I-sim-24")
    pixel = make_data.pixel_mas(24)
    for img in (pb.start, make_data.truth_image("gauss", 24, pixel)):
        d = make_data.load("sim-well")
        ref = neutral.image_objective(img, make_data.neutral_data(d, 24, pixel), run_virgil.BETA, sign=-1, edges="virgil")
        assert pb.loss_at(img)["loss"] == pytest.approx(ref, rel=1e-9)


# ----------------------------------------------------------------------------------------------------------------
# MaxEnt, matched goodness of fit (cases.yml: maxent)
# ----------------------------------------------------------------------------------------------------------------

import target  # noqa: E402


def test_neutral_mem_term_hand_value():
    b = np.array([[0.5, 0.25], [0.125, 0.125]])
    hand = 0.5 * np.log(2.0) + 0.25 * np.log(1.0) + 2 * 0.125 * np.log(0.5)    # sum b ln(b N), N = 4
    assert neutral.mem_cost(b) == pytest.approx(hand, abs=1e-15)
    assert neutral.mem_cost(11.0 * b) == pytest.approx(hand, abs=1e-15)         # any flux: unit-flux image
    assert neutral.mem_cost(np.ones((3, 3))) == pytest.approx(0.0, abs=1e-15)   # the flat image is the default
    assert neutral.mem_cost(np.array([[1.0, 0.0], [0.0, 0.0]])) == pytest.approx(np.log(4.0))   # 0 ln 0 = 0


def test_neutral_mem_gradient_by_finite_differences():
    rng = np.random.default_rng(3)
    b = rng.uniform(0.2, 1.0, (4, 5))
    b /= b.sum()
    # the gradient is that of the cost with the pixels free and the total flux 1 (the cost of a unit-sum image)
    g = neutral.mem_gradient(b)

    def cost(x):
        return float(np.sum(x * np.log(x * x.size)))

    for idx in [(0, 0), (2, 3), (3, 4)]:
        h = 1e-6
        up, dn = b.copy(), b.copy()
        up[idx] += h
        dn[idx] -= h
        assert (cost(up) - cost(dn)) / (2 * h) == pytest.approx(g[idx], rel=1e-7)
    # and the unit-flux cost is what neutral.mem_cost returns
    assert cost(b) == pytest.approx(neutral.mem_cost(b), abs=1e-14)


def test_image_scorer_equals_image_objective_for_mem():
    rng = np.random.default_rng(5)
    n, pix = 6, 0.7
    nb = 9
    u, v = rng.uniform(-40, 40, (2, nb))
    data = {"npix": n, "pixel_mas": pix, "u_amp": u, "v_amp": v, "wavel_amp": np.full(nb, 2e-6), "sigma_amp": np.full(nb, 0.02)}
    data["amp"] = rng.uniform(0.2, 1.0, nb)
    u1, v1, u2, v2 = rng.uniform(-30, 30, (4, 5))
    data.update(u1=u1, v1=v1, u2=u2, v2=v2, u3=-(u1 + u2), v3=-(v1 + v2), wavel_cp=np.full(5, 2e-6),
                cphase_deg=rng.uniform(-60, 60, 5), sigma_cp_deg=np.full(5, 2.0))
    imgs = rng.uniform(0.1, 1.0, (3, n, n))
    sc = neutral.ImageScorer(data, 1e3, sign=-1, regulariser="mem")
    want = [neutral.image_objective(im, data, 1e3, sign=-1, regulariser="mem") for im in imgs]
    assert sc.objective(imgs, chunk=2) == pytest.approx(want, rel=1e-12)


def test_time_to_target_on_a_synthetic_history():
    stamps = [0.1 * (i + 1) for i in range(8)]
    j = [100.0, 40.0, 12.0, 10.5, 10.9, 10.2, 10.1, 10.1]
    assert target.time_to_target(stamps, j, 10.6) == (4, pytest.approx(0.4))       # first iterate at or below, not the lowest
    assert target.time_to_target(stamps, j, 10.0) == (None, None)                   # never reached
    assert target.time_to_target(stamps, j, 100.0) == (1, pytest.approx(0.1))       # reached at once
    assert target.target_from_converged({"virgil": 10.0, "ehtim": 10.4}, 1e-3) == pytest.approx(10.4 * 1.001)


def test_first_iterate_reaching_scores_in_chunks_and_stops():
    calls = []

    def objective(images):                  # J of an "image" = its first pixel
        calls.append(len(images))
        return images[:, 0]

    xs = {n: np.array([v, 0.0]) for n, v in zip(range(1, 8), [9.0, 8.0, 7.0, 3.0, 2.0, 1.0, 5.0])}
    k, scored = target.first_iterate_reaching(objective, xs, 3.0, chunk=2)
    assert k == 4 and scored == [9.0, 8.0, 7.0, 3.0] and calls == [2, 2]            # stops after the chunk that reaches it
    assert target.first_iterate_reaching(objective, xs, 0.5, chunk=3)[0] is None


def test_iterate_recorder_stamps_and_keeps_only_the_requested_iterates():
    rec = target.IterateRecorder(target.time.perf_counter(), keep={2})
    x = np.zeros(3)
    for i in range(3):
        x[:] = i
        rec.add(x)
    assert len(rec) == 3 and rec.t == sorted(rec.t) and rec.t[0] >= 0.0
    assert list(rec.x) == [2] and np.all(rec.x[2] == 1.0)                           # a copy: later changes to x do not leak


def test_maxent_task_args_follow_cases_yml():
    cfg = compare.cases_yml()
    assert cfg["maxent"]["weight"] == 1e3 and "I-sim-large" not in cfg["maxent"]["cases"]
    a = compare._task_args("virgil", "I-sim-24", "maxent", "full", cfg, target=123.0)
    assert (a["target"], a["weight"], a["cap_steps"], a["reps"]) == (123.0, 1e3, 5000, 5)
    assert a["method"] == "lbfgsb" and a["memory"] == 50 and a["gtol"] == 0.0
    a = compare._task_args("ehtim", "I-sim-ring", "maxent", "tiny", cfg, target=1.0)
    assert (a["cap_steps"], a["reps"], a["stop"]) == (150, 1, 1e-14)
    assert compare.CONFIG_OF_TASK["maxent"] == "maxent"
    with pytest.raises(SystemExit):
        compare._task_args("virgil", "I-sim-large", "maxent", "full", cfg, target=1.0)


def test_maxent_row_fields_require_every_fit_to_reach_and_the_driver_to_agree():
    row = {"accuracy": {"matched_objective": True, "objective_reached": 99.0, "objective_final": 98.0}}
    compare._maxent_row_fields(row, {"J": 98.0}, 100.0)
    assert row["accuracy"]["matched_objective"] is True and row["accuracy"]["objective_target"] == 100.0
    assert row["accuracy"]["t_to_target_basis"] == "warm, JIT excluded"
    row = {"accuracy": {"matched_objective": True, "objective_reached": 99.0, "objective_final": 98.0}}
    compare._maxent_row_fields(row, {"J": 97.0}, 100.0)                              # the driver's score disagrees
    assert row["accuracy"]["matched_objective"] is False
    row = {"accuracy": {"matched_objective": True, "objective_reached": 101.0, "objective_final": 98.0}}
    compare._maxent_row_fields(row, {"J": 98.0}, 100.0)                              # the target iterate was above the target
    assert row["accuracy"]["matched_objective"] is False


@needs_data
def test_virgil_maxentropy_loss_equals_neutral_mem_objective():
    pytest.importorskip("virgil")
    import run_virgil

    w = compare.maxent_weight()
    pb = run_virgil.Problem("I-sim-24", w)
    pixel = make_data.pixel_mas(24)
    d = make_data.load("sim-well")
    for img in (pb.start, make_data.truth_image("gauss", 24, pixel)):
        ref = neutral.image_objective(img, make_data.neutral_data(d, 24, pixel), w, sign=-1, regulariser="mem")
        assert pb.loss_at(img)["loss"] == pytest.approx(ref, rel=1e-9)
