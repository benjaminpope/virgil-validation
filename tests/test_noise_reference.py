"""The independent reference of the N6 noise-scale check against closed forms, and the generator against the reference.
No virgil here. Random draws use streams [9, ...] only: numpy pads a key with zeros, so a short key such as [4] is a
pre-registered stream."""

import numpy as np
import pytest
import yaml

from crosscheck import noise_family, noise_oracle, noise_radio, noise_sim

pytestmark = pytest.mark.validates("evidence", roots=["mathematics"], kind="reference")

CRITERIA = yaml.safe_load((__import__("pathlib").Path(__file__).resolve().parents[1] / "design" / "n6_noise_criteria.yml").read_text())
CFG = CRITERIA["generator"]


def test_flat_parameters_give_chi2_over_n_minus_p():
    rng = np.random.default_rng([9, 9, 1])
    F = rng.standard_normal((60, 4))
    x = 1.7 * rng.standard_normal(60)
    groups = {"a": np.arange(60)}
    s = noise_oracle.solve(x, groups, np.zeros((60, 0)), F)["a"]
    res = x - F @ np.linalg.lstsq(F, x, rcond=None)[0]
    assert s**2 == pytest.approx(res @ res / 56, rel=1e-10)
    r = noise_oracle.report([s], x, groups, np.zeros((60, 0)), F)["a"]
    assert r["gamma"] == pytest.approx(4, rel=1e-10)
    assert r["s_se"] == pytest.approx(s / np.sqrt(2 * 56), rel=1e-10)


def test_frame_gains_give_the_one_way_anova_limits():
    rng = np.random.default_rng([9, 9, 2])
    k, n = 12, 8
    U = np.kron(np.eye(k), np.ones((n, 1)))
    x = rng.standard_normal(k * n) + 3.0 * U @ rng.standard_normal(k)
    groups = {"a": np.arange(k * n)}
    none = np.zeros((k * n, 0))
    within = x - U @ (U.T @ x) / n
    wide = noise_oracle.solve(x, groups, 1e4 * U, none, start=[1.0])["a"]  # dense C: wider gains lose digits
    assert wide**2 == pytest.approx(within @ within / (k * n - k), rel=1e-6)
    narrow = noise_oracle.solve(x, groups, 1e-6 * U, none)["a"]
    assert narrow**2 == pytest.approx(x @ x / (k * n), rel=1e-6)


def test_two_coupled_groups_are_the_maximum_of_the_null_space_likelihood():
    rng = np.random.default_rng([9, 9, 3])
    groups = {"a": np.arange(30), "b": np.arange(30, 50)}
    U, F = 0.8 * rng.standard_normal((50, 5)), rng.standard_normal((50, 3))
    x = U @ rng.standard_normal(5) + np.r_[0.5 * rng.standard_normal(30), 2.0 * rng.standard_normal(20)]
    s = np.array(list(noise_oracle.solve(x, groups, U, F).values()))
    best = noise_oracle.log_likelihood(s, x, groups, U, F)
    for step in ([1.001, 1.0], [0.999, 1.0], [1.0, 1.001], [1.0, 0.999]):
        assert noise_oracle.log_likelihood(s * step, x, groups, U, F) < best


def test_noise_free_files_have_no_residual(tmp_path):
    """Generator and reference compute the visibilities, closure projection and row order by separate code."""
    path = tmp_path / "clean.fits"
    cfg = dict(CFG, gain_telescope=0.0, gain_baseline=0.0, offset_baseline_rad=0.0, offset_triangle_rad=0.0)
    noise_sim.write(path, cfg, noise_sim.draw(cfg), CRITERIA["cells"][0])
    x, groups, U, F = noise_oracle.build(path, noise_sim.truth(cfg), CFG)
    assert [r.size for r in groups.values()] == [600, 300, 400]
    assert np.abs(x).max() < 1e-9
    assert U.shape == (1300, 200) and F.shape == (1300, 3)


def test_gains_and_offsets_lie_in_the_reference_columns(tmp_path):
    """Noise-free data with gains and offsets leave a residual that the nuisance columns span, to second order in them."""
    path = tmp_path / "gains.fits"
    quiet = dict(CFG, sigma_true={"vis": 0.0, "phi_rad": 0.0, "t3amp": 0.0})
    s0 = {"vis": 1.0, "phi": 1.0, "t3amp": 1.0}
    data = noise_sim.draw(quiet, key=[9, 2, 0])
    noise_sim.write(path, dict(CFG), data, s0)
    x, _, U, _ = noise_oracle.build(path, noise_sim.truth(CFG), CFG)
    left = x - U @ np.linalg.lstsq(U, x, rcond=None)[0]
    assert np.linalg.norm(left) < 0.02 * np.linalg.norm(x)


def test_closure_noise_has_the_shared_baseline_covariance():
    many = dict(CFG, n_frames=400, gain_telescope=0.0, gain_baseline=0.0, offset_baseline_rad=0.0, offset_triangle_rad=0.0)
    clean = noise_sim.draw(many)["cp_rad"]
    noise = np.angle(np.exp(1j * (noise_sim.draw(many, key=[9, 3, 0])["cp_rad"] - clean)))
    rows = noise.transpose(0, 2, 1).reshape(-1, 4) / many["sigma_true"]["phi_rad"]
    np.testing.assert_allclose(rows.T @ rows / len(rows), noise_sim.T @ noise_sim.T.T / 3, atol=0.05)


def test_holm_steps_down():
    p = {"a": 0.001, "b": 0.012, "c": 0.013, "d": 0.5}
    assert noise_family.holm(p, 4, 0.05) == ["a", "b", "c"]
    assert noise_family.holm({"a": 0.02, "b": 0.001}, 4, 0.05) == ["b"]


def test_linear_score_prediction_matches_monte_carlo():
    cfg = CRITERIA["check5_cv"]["data"]
    scene = noise_radio.linear_scene(CFG)
    scores = [
        noise_radio.linear_reference(cfg, scene, noise_radio.linear_draw(cfg, scene, key=[9, 0, k]))[0] for k in range(400)
    ]
    prediction = noise_radio.linear_prediction(cfg, scene)
    standard_error = np.std(scores, ddof=1) / np.sqrt(len(scores))
    assert abs(np.mean(scores) - prediction) < 4 * standard_error
    # the test can see the G/N_train term: without any parameter the score would be ln s0 + 1/2
    assert prediction - (np.log(cfg["s0"]) + 0.5) > 4 * standard_error


def test_radio_data_have_the_stated_scales_and_pairs():
    cfg = CRITERIA["check4_radio"]["data"]
    data = noise_radio.radio_draw(cfg, CFG, key=[9, 1, 0])
    n, pairs = noise_radio.radio_counts(cfg)
    assert n.tolist() == np.bincount(data["ddid"]).tolist()
    s0 = noise_radio.radio_s0(cfg)
    assert s0.max() / s0.min() == pytest.approx(3.0)
    for d in range(cfg["n_ddid"]):
        rows = data["ddid"] == d
        scale2 = np.mean(data["weight"][rows] * np.abs(data["vis"][rows] - 1.0) ** 2) / 2
        assert scale2 == pytest.approx(s0[d] ** 2, rel=0.08)
        series = {}
        for key in zip(data["ant1"][rows], data["ant2"][rows], data["chan"][rows], data["scan"][rows]):
            series[key] = series.get(key, 0) + 1
        assert sum(count // 2 for count in series.values()) == pairs[d]


def test_the_solver_converges_from_a_start_inflated_by_the_gains(tmp_path):
    """A full-size draw: the gains make sqrt(mean x^2) several times s, where an unbounded step leaves for s ~ 0."""
    path, s0 = tmp_path / "data.fits", CRITERIA["cells"][0]
    noise_sim.write(path, CFG, noise_sim.draw(CFG, key=[9, 8, 0]), s0)
    x, groups, U, F = noise_oracle.build(path, noise_sim.truth(CFG), CFG)
    start = [np.sqrt(np.mean(x[rows] ** 2)) for rows in groups.values()]
    s = noise_oracle.solve(x, groups, U, F, start=start)
    assert all(g["score"] == pytest.approx(0.0, abs=1e-8) for g in noise_oracle.report(list(s.values()), x, groups, U, F).values())
    assert all(start[i] > 2.0 * s[kind] for i, kind in [(0, "vis"), (2, "t3amp")])


def test_virgil_cross_validation_fit_agrees_with_least_squares_or_is_refused():
    """Check 5's deterministic item on a test draw: from a start taken from the data, far from the true total flux.

    A virgil older than the one the check names (CI's pin among them) refuses to score at a profiled sigma, and the
    refusal is what is asserted there.
    """
    from virgil_bridge import noise_radio as bridge

    cfg, spec = CRITERIA["check5_cv"]["data"], CRITERIA["check5_cv"]["by_seed"]
    scene = noise_radio.linear_scene(CFG)
    vis = noise_radio.linear_draw(cfg, scene, key=[9, 9, 0])
    assert bridge.flux_start(scene, vis) < 0.5 * scene["flux"].sum()
    try:
        record = bridge.run_cv(cfg, scene, vis)
    except ValueError as err:
        assert "does not support sigmas='profile'" in str(err)
        return
    score, s = noise_radio.linear_reference(cfg, scene, vis)
    assert record["converged"]
    assert record["score"] / (2 * record["n_test"]) == pytest.approx(score, abs=spec["score_atol"])
    assert np.ravel(record["sigma_train"])[0] == pytest.approx(s, rel=spec["sigma_rtol"])
