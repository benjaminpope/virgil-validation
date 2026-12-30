"""The independent check of ``imaging_convergence`` against closed forms, finite differences and brute force.

Nothing here runs virgil. The last group shows that the checker can fail: a displaced pixel,
zeroed pixels, a displacement along the softest mode, a wrong reported verdict and a NaN are
each caught.
"""

import importlib
import pathlib
import sys
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import minimize

from test_independence import offences

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from crosscheck import sky  # noqa: E402
from imaging_convergence.check import certificate as cert  # noqa: E402
from imaging_convergence.check import data as D  # noqa: E402
from imaging_convergence.check import morozov, reference, report, simulate, trials  # noqa: E402
from imaging_convergence.check.decrement import Solution, Unconverged, decrement, free_total  # noqa: E402
from imaging_convergence.check.penalties import Penalty  # noqa: E402


decrement_module = importlib.import_module("imaging_convergence.check.decrement")
NPIX = 8
SOFTEST_FIXTURE = ("mem", 200.0, (-2.0, 0.0, 2.0))  # a cell whose softest mode is eligible
STATIONS = np.array([[0.0, 0.0], [35.0, 4.0], [-11.0, 62.0], [58.0, -47.0], [-72.0, -23.0]])
HOLES = np.array([[0.0, -2.6], [-2.3, 0.0], [2.3, -1.3], [-2.3, 1.3], [-1.1, 2.0]])


def pixel_for(data, per_beam=4):
    return D.lambda_over_bmax_mas(data) / per_beam


def radio_data(seed=0, sigma=0.02, hours=(-2.0, 0.0, 2.0)):
    layout = simulate.radio_layout(STATIONS * 100.0, hours, -30.0, 34.0, 22e9)
    unit = D.lambda_over_bmax_mas(D.RadioData(layout[0], layout[1], None, None, None))
    sky_model = simulate.scene(
        [{"type": "point", "flux": 0.4}, {"type": "disc", "flux": 0.6, "diam": 0.8, "east": 0.2, "north": 0.1}], unit
    )
    return simulate.simulate_radio(layout, sky_model, 1.0, sigma, simulate.rng(101, 2, 0, 4, seed, NPIX))


def oi_data(seed=0):
    layout = simulate.mask_layout(HOLES, [0.0, 25.0], 4.8e-6)
    unit = D.lambda_over_bmax_mas(D.OIData(*layout[:4], None, None, None, None, *layout[4:]))
    sky_model = simulate.scene(
        [{"type": "point", "flux": 0.4}, {"type": "gaussian", "flux": 0.6, "fwhm": 0.6, "east": 0.5, "north": 0.2}],
        unit,
    )
    return simulate.simulate_oi(layout, sky_model, 5e-3, np.deg2rad(1.0), simulate.rng(101, 0, 2, 4, seed, NPIX))


def problem(data, kind="mem", weight=3.0, image="sqrt", npix=NPIX):
    p = pixel_for(data)
    beam = D.lambda_over_bmax_mas(data)
    return cert.Problem(D.Response(data, npix, p), Penalty(kind, weight, npix, p, beam), image)


def random_image(seed=1, n=NPIX * NPIX):
    b = np.random.default_rng(seed).gamma(1.0, size=n)
    return b / b.sum()


def central(f, x, h):
    return np.stack([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))], -1)


@pytest.mark.validates("evidence", roots=["standards"], kind="guard")
def test_the_held_out_test_code_does_not_import_virgil():
    """The guard of ``tests/test_independence.py``, over ``imaging_convergence/`` as well."""
    modules = sorted((ROOT / "imaging_convergence").rglob("*.py"))
    assert len(modules) > 8
    bad = {str(p.relative_to(ROOT)): lines for p in modules if (lines := offences(p.read_text()))}
    assert not bad, bad


# ---------------------------------------------------------------- forward models


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_a_pixel_and_a_sampled_gaussian_give_the_closed_form_visibilities():
    u, v = np.random.default_rng(0).normal(scale=4e7, size=(2, 30))
    npix, p = 64, 0.25
    east, north = D.pixel_offsets(npix, p)
    image = np.zeros((npix, npix))
    image[10, 17] = 1.0  # row 10 is North of centre, column 17 East of it
    V = D.transform(u, v, npix, p) @ image.ravel()
    assert east[17] > 0 and north[10] > 0
    np.testing.assert_allclose(V, sky.vis_point(u, v, 1.0, east[17] / D.MAS, north[10] / D.MAS), atol=1e-12)

    sigma = 0.9  # mas
    g = morozov.moments_image(npix, p, sigma * 2 * np.sqrt(2 * np.log(2)))
    np.testing.assert_allclose(D.transform(u, v, npix, p) @ g, sky.vis_gaussian(u, v, 1.0, sigma), atol=1e-9)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
@pytest.mark.parametrize("kind, model, scale", [("radio", "flux", 1.0), ("radio", "unit", 1.3), ("oi", "unit", 1.0)])
def test_jacobians_and_the_reverse_gradient_match_finite_differences(kind, model, scale):
    data = radio_data() if kind == "radio" else oi_data()
    response = D.Response(data, NPIX, pixel_for(data))
    b = random_image()
    r, J, ju = response.residuals(b, model, scale, jacobian=True)
    np.testing.assert_allclose(J, central(lambda x: response.residuals(x, model, scale), b, 1e-7), rtol=1e-5, atol=1e-4)
    step = 1e-6
    du = (
        response.residuals(b, model, scale * np.exp(step)) - response.residuals(b, model, scale * np.exp(-step))
    ) / (2 * step)
    np.testing.assert_allclose(ju, du, rtol=1e-5, atol=1e-5)
    r2, gradient, gu = response.gradient(b, model, scale)
    np.testing.assert_array_equal(r, r2)
    np.testing.assert_allclose(gradient, J.T @ r, rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(gu, ju @ r, rtol=1e-10, atol=1e-8)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics", "statistics"], kind="reference")
def test_closure_whitening_is_the_pseudo_inverse_of_the_shared_baseline_covariance():
    data = oi_data()
    n_tel, n_frame = len(HOLES), 2
    per_frame = len(list(combinations(range(n_tel), 3)))
    assert len(data.cp) == n_frame * per_frame
    assert data.n_independent == len(data.vis2) + n_frame * (n_tel - 1) * (n_tel - 2) // 2
    assert data.n_rows == data.n_independent + len(data.cp)
    T = np.zeros((len(data.cp), len(data.u)))
    for k, legs in enumerate(zip(data.i1, data.i2, data.i3)):
        T[k, list(legs)] = [1, 1, -1]
    R = (T @ T.T / 3.0) * np.outer(data.d_cp, data.d_cp)
    s = np.random.default_rng(3).normal(size=len(data.cp))
    got = sum(np.sum((W @ s[rows]) ** 2) for rows, W in data.groups())
    np.testing.assert_allclose(got, s @ np.linalg.pinv(R, rcond=1e-10) @ s, rtol=1e-9)


@pytest.mark.validates("imaging_convergence.check", roots=["statistics"], kind="reference")
def test_simulation_follows_the_seed_rule_and_its_noise_model():
    a, b, c = (radio_data(seed=s).vis for s in (0, 0, 1))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
    entropy = (lambda *, seed: seed)(seed=102)
    key = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(3, 4, 6, 2, 64)))
    np.testing.assert_array_equal(simulate.rng(entropy, 3, 4, 6, 2, 64).normal(size=4), key.normal(size=4))

    layout = simulate.mask_layout(HOLES[:4], [0.0], 4.8e-6)
    truth = simulate.scene([{"type": "point", "flux": 1.0, "east": 0.3}], 100.0)
    sigma = 0.02
    g = np.random.default_rng(7)
    draws = np.array([simulate.simulate_oi(layout, truth, 0.01, sigma, g).cp for _ in range(20000)])
    T = np.zeros((4, 6))
    for k, legs in enumerate(zip(*layout[4:])):
        T[k, list(legs)] = [1, 1, -1]
    np.testing.assert_allclose(np.cov(draws.T), sigma**2 * T @ T.T / 3.0, atol=0.05 * sigma**2)  # five standard errors


# ---------------------------------------------------------------- penalties


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_penalty_values_on_images_done_by_hand():
    npix, p, beam = 5, 0.5, 2.0
    n = npix * npix
    delta, flat = np.zeros(n), np.full(n, 1.0 / n)
    delta[12] = 1.0
    assert Penalty("mem", 2.0, npix).value(flat) == pytest.approx(0.0, abs=1e-12)
    assert Penalty("mem", 2.0, npix).value(delta) == pytest.approx(2.0 * np.log(n))
    # one bright pixel: two steps of one in x, two in y
    assert Penalty("tsv", 3.0, npix, p, beam).value(delta) == pytest.approx(3.0 * 4.0 / (p / beam) ** 4)
    # forward differences: one corner with both (sqrt 2), two steps with one
    tv = Penalty("tv", 3.0, npix, p, beam, epsilon=1e-9).value(delta)
    assert tv == pytest.approx(3.0 * (2.0 + np.sqrt(2.0)) / (p / beam), rel=1e-6)
    # an edge pixel's steps out of the image count as well
    corner = np.zeros(n)
    corner[0] = 1.0
    assert Penalty("tsv", 3.0, npix, p, beam).value(corner) == pytest.approx(3.0 * 4.0 / (p / beam) ** 4)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
@pytest.mark.parametrize("kind", ["mem", "tsv", "tv"])
def test_penalty_derivatives_match_finite_differences(kind):
    npix = 4
    pen = Penalty(kind, 1.7, npix, 0.5, 2.0)
    beta = random_image(2, npix * npix)
    np.testing.assert_allclose(pen.gradient(beta), central(pen.value, beta, 1e-7), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(pen.hessian(beta), central(pen.gradient, beta, 1e-7), rtol=1e-5, atol=1e-3)


# ---------------------------------------------------------------- certificate and decrement


def complete_coverage(npix=6, sigma=0.5):
    """Radio data on the full Fourier grid: the transform is unitary, so everything is in closed form."""
    p = 1.0  # mas
    k = np.arange(npix) - npix // 2
    u, v = (x.ravel() / (npix * p * D.MAS) for x in np.meshgrid(k, k))
    b0 = np.random.default_rng(5).normal(0.02, 0.05, npix * npix)
    vis = D.transform(u, v, npix, p) @ b0
    data = D.RadioData(u, v, vis, np.full(len(u), sigma**-2), np.full(len(u), 1.0))
    curvature = npix * npix / sigma**2
    prob = cert.Problem(D.Response(data, npix, p), Penalty("tsv", 0.0, npix, p, 1.0), "linear")
    return prob, b0, curvature


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_certificate_and_decrement_in_closed_form():
    prob, b0, h = complete_coverage()
    b = np.abs(np.random.default_rng(6).normal(0.02, 0.05, len(b0)))
    b[:5] = 0.0
    best = np.maximum(b0, 0.0)
    out = cert.certificate(prob, b)
    np.testing.assert_allclose(out["H_data"], h, rtol=1e-10)
    np.testing.assert_allclose(out["d"], h * (b - b0), rtol=1e-9, atol=1e-9 * h)
    np.testing.assert_allclose(out["z"], np.sqrt(h) * (b - best), atol=1e-8)
    assert out["z_max"] == pytest.approx(np.sqrt(h) * np.max(np.abs(b - best)))
    H, g = prob.model_system(b)
    d = decrement(H, g, b, False)
    exact = 0.5 * h * (np.sum((b - b0) ** 2) - np.sum((best - b0) ** 2))
    assert d.lower == pytest.approx(exact, rel=1e-9) and d.upper == pytest.approx(exact, rel=1e-7)
    np.testing.assert_allclose(b + d.y, best, atol=1e-9)


def by_enumeration(H, g, b, fixed_flux):
    """The box QP by trying every face."""
    n, best = len(b), 0.0
    for size in range(n + 1):
        for pinned in combinations(range(n), size):
            free = np.setdiff1d(np.arange(n), pinned)
            y = -b.copy()
            if len(free):
                A = H[np.ix_(free, free)]
                rhs = -(g[free] - H[np.ix_(free, list(pinned))] @ b[list(pinned)])
                if fixed_flux:
                    A = np.block([[A, np.ones((len(free), 1))], [np.ones((1, len(free))), np.zeros((1, 1))]])
                    rhs = np.append(rhs, b[list(pinned)].sum())
                y[free] = np.linalg.solve(A, rhs)[: len(free)]
            elif fixed_flux:
                continue
            if np.all(b + y >= -1e-12):
                best = max(best, -(g @ y + 0.5 * y @ H @ y))
    return best


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
@pytest.mark.parametrize("fixed_flux", [False, True])
def test_the_decrement_is_the_best_face(fixed_flux):
    rng = np.random.default_rng(8)
    bound = 0
    for trial in range(40):
        n = 6
        A = rng.normal(size=(n, n)) * 10.0 ** rng.uniform(-1, 1, n)
        H = A.T @ A + 0.05 * np.eye(n)
        b = rng.gamma(1.0, size=n) * 0.3
        b[rng.random(n) < 0.3] = 0.0
        g = rng.normal(size=n) * 10.0 ** rng.uniform(-2, 1)
        d = decrement(H, g, b, fixed_flux)
        exact = by_enumeration(H, g, b, fixed_flux)
        scale = max(exact, 1e-9)
        assert d.lower == pytest.approx(exact, abs=1e-7 * scale), trial
        # the solver's stop is absolute, x.z < 1e-11 (check/decrement.py), which bounds upper - exact however small exact is;
        # 1e-6 * scale is for round-off
        assert d.upper >= exact - 1e-9 * scale and d.upper == pytest.approx(exact, abs=1e-11 + 1e-6 * scale), trial
        assert np.all(b + d.y >= -1e-15)
        if fixed_flux:
            assert abs(d.y.sum()) <= 1e-12 * b.sum()
        bound += np.any(b + d.y < 1e-12)
    assert bound > 10  # the box mattered


def cycling_problem():
    """Trial 5 of ``test_the_decrement_is_the_best_face[False]`` at seed-sweep offset 0, on which Mehrotra's corrector cycles.

    ``PCG64`` is named so that the sweep does not replace the seed.
    """
    rng = np.random.Generator(np.random.PCG64(1521655755))
    for _ in range(6):
        A = rng.normal(size=(6, 6)) * 10.0 ** rng.uniform(-1, 1, 6)
        b = rng.gamma(1.0, size=6) * 0.3
        b[rng.random(6) < 0.3] = 0.0
        g = rng.normal(size=6) * 10.0 ** rng.uniform(-2, 1)
    return A.T @ A + 0.05 * np.eye(6), g, b


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_a_solve_on_which_the_corrector_cycles_still_closes_its_bracket():
    H, g, b = cycling_problem()
    exact = by_enumeration(H, g, b, False)
    d = decrement(H, g, b, False)
    assert exact == pytest.approx(0.0297352, rel=1e-5)
    assert d.lower == pytest.approx(exact, rel=1e-7)
    assert d.upper >= exact * (1 - 1e-9) and d.upper == pytest.approx(exact, abs=1e-11 + 1e-6 * exact)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_an_interior_point_that_does_not_converge_gives_no_decrement(monkeypatch):
    H, g, b = cycling_problem()
    solve = decrement_module._interior_point
    monkeypatch.setattr(decrement_module, "_interior_point", lambda *a, **k: solve(*a, **{**k, "max_iter": 2}))
    with pytest.raises(Unconverged, match="did not converge") as err:
        decrement(H, g, b, False)
    assert err.value.y is not None and 0.0 <= err.value.lower <= by_enumeration(H, g, b, False)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_softmax_scaled_step_uses_the_direction_that_keeps_the_flux():
    data = oi_data()
    prob = problem(data, "tsv", 1e-6, "softmax")
    b = random_image()
    out = cert.certificate(prob, b)

    def along(j, t):
        e = -b / b.sum()
        e = e.copy()
        e[j] += 1.0
        return prob.value(prob.floored(b) + t * e)

    for j in (0, 27, 63):
        assert out["d"][j] == pytest.approx((along(j, 1e-7) - along(j, -1e-7)) / 2e-7, rel=1e-4, abs=1e-3)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_the_flux_nuisance_of_a_softmax_radio_image_is_scored_in_its_logarithm():
    data = radio_data()
    prob = problem(data, "mem", 3.0, "softmax")
    b, s = random_image(), 1.2
    out = cert.certificate(prob, b, s)
    u, h = np.log(s), 1e-6
    slope = (prob.value(b, np.exp(u + h)) - prob.value(b, np.exp(u - h))) / (2 * h)
    model = prob.response.visibility(b, "unit", s)
    curvature = np.sum(data.weight * np.abs(model) ** 2)
    assert out["z_scale"] == pytest.approx(slope / np.sqrt(curvature), rel=1e-5)
    assert out["z_max"] >= abs(out["z_scale"])


# ---------------------------------------------------------------- b*, Morozov


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
@pytest.mark.parametrize("kind, weight", [("mem", 2.0), ("mem", 0.02), ("tsv", 1e-4), ("tv", 1.0)])
def test_the_reference_optimum_is_stationary_and_beats_another_optimizer(kind, weight):
    prob = problem(radio_data(), kind, weight, "sqrt" if kind == "mem" else "linear")
    ref = reference.reference_optimum(prob)
    assert np.all(ref.b >= 0) and ref.residual < 1e-9
    assert cert.certificate(prob, ref.b)["z_max"] < 1e-4

    def objective(x):
        r, g, _ = prob.response.gradient(x, "flux")
        return 0.5 * r @ r + prob.penalty.value(x), g + prob.penalty.gradient(np.maximum(x, 1e-12))

    other = minimize(
        objective, np.full(prob.n, 1.0 / prob.n), jac=True, method="L-BFGS-B", bounds=[(0, None)] * prob.n,
        options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-10},
    )  # fmt: skip
    assert prob.value(ref.b) <= other.fun + 1e-7
    face = ref.b > 0 if kind != "mem" else np.ones(prob.n, bool)
    H = prob.model_system(ref.b)[0][np.ix_(face, face)]
    np.testing.assert_allclose(ref.sigma[face], np.sqrt(np.diag(np.linalg.inv(H))), rtol=1e-6)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics", "statistics"], kind="reference")
@pytest.mark.parametrize("make, kind", [(radio_data, "mem"), (radio_data, "tsv"), (oi_data, "tv")])
def test_morozov_weight_gives_unit_reduced_chi2(make, kind):
    data = radio_data(sigma=0.05) if make is radio_data else make()
    p = pixel_for(data)
    response = D.Response(data, NPIX, p)
    start = morozov.moments_image(NPIX, p, 3 * p)
    out = morozov.morozov_weight(response, kind, start, beam_mas=D.lambda_over_bmax_mas(data))
    assert not out.flagged and abs(np.log(out.chi2_red)) <= 0.01
    flux = out.image.sum() if data.kind == "radio" else 1.0
    b = out.image / out.image.sum() * flux
    model = "flux" if data.kind == "radio" else "unit"
    assert response.chi2(b, model) / data.n_independent == pytest.approx(out.chi2_red, rel=1e-3)


@pytest.mark.validates("imaging_convergence.check", roots=["statistics"], kind="reference")
def test_morozov_without_a_root_returns_the_nearer_end_flagged():
    data = radio_data(sigma=0.05)
    p = pixel_for(data)
    response = D.Response(data, NPIX, p)
    start = morozov.moments_image(NPIX, p, 3 * p)
    out = morozov.morozov_weight(response, "mem", start, bracket=(1e4, 1e6))
    assert out.flagged and out.weight == pytest.approx(1e4) and out.chi2_red > 2.0


# ---------------------------------------------------------------- verdicts and H2 perturbations


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_verdict_rules():
    assert cert.verdict(0.1, 0.5)
    assert not cert.verdict(0.1000001, 0.0)
    assert not cert.verdict(0.05, 0.5000001)
    assert not cert.verdict(np.nan, 0.0) and not cert.verdict(0.0, np.inf) and not cert.verdict(0.0, np.nan)
    assert not cert.verdict(0.0, 0.0, non_finite=True)
    assert not cert.verdict(0.0, None) and cert.verdict(0.0, None, no_free_pixel=True)
    assert cert.verdict(0.0, 0.0, decrement_upper=0.005, level=2)
    assert not cert.verdict(0.0, 0.0, decrement_upper=0.0051, level=2)
    assert not cert.verdict(0.0, 0.0, level=2)
    assert cert.agrees(1e4, 1e4 + 9e-3) and not cert.agrees(1e4, 1e4 + 1.1e-2)
    assert cert.agrees(1e-3, 1e-3 + 9e-7) and not cert.agrees(1e-3, 1e-3 + 1.1e-6)
    assert cert.agrees(np.nan, np.nan) and cert.agrees(np.inf, np.inf)
    assert not cert.agrees(np.nan, 0.0) and not cert.agrees(0.0, np.inf) and not cert.agrees(np.inf, -np.inf)


@pytest.fixture(scope="module", params=["mem", "tsv", "tv"])
def optimum(request):
    weight = {"mem": 2.0, "tsv": 1e-4, "tv": 1.0}[request.param]
    prob = problem(radio_data(), request.param, weight, "sqrt" if request.param == "mem" else "linear")
    return prob, reference.reference_optimum(prob)


def honest(prob, b, **change):
    """The report a correct certificate would give at ``b``."""
    out = cert.certificate(prob, b)
    H, g = prob.model_system(b)
    low = decrement(H, g, b, False).lower
    ok = cert.verdict(out["z_max"], low)
    base = {"certified": ok, "converged": ok, "z_max": out["z_max"], "decrement_lower": low, "path": "linear"}
    base |= {"level": 1, "guard_skipped": False, "non_finite": False, "decrement_upper": None}
    base |= {"guard_convex": prob.image != "normalized"}
    return base | change


@pytest.mark.validates("imaging_convergence.check", roots=["standards"], kind="guard")
def test_numbers_may_differ_only_on_a_refused_null_or_floor(monkeypatch):
    prob, b = problem(radio_data(), "mem", 2.0, "sqrt"), random_image()

    def judge(**said):
        refused = honest(prob, b)
        assert not refused["certified"]  # a random image: z_max refuses it
        return report.check_fit(prob, b, 1.0, refused | {"z_max": 2.0 * refused["z_max"]} | said)

    out = judge()  # both refuse, but for neither of the two reasons
    assert not out["refused_by_both"] and any(f.startswith("z_max") for f in out["failures"])
    monkeypatch.setattr(cert, "FLOOR", 0.05)  # the floor now moves J
    out = judge()
    assert out["refused_by_both"] and not out["failures"] and "z_max" in out["listed"][0]
    out = judge(certified=True, converged=True)  # virgil certifies what the checker refuses
    assert not out["refused_by_both"] and any("certified reported True" in f for f in out["failures"])


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_the_trials_do_what_the_criteria_say(optimum):
    prob, ref = optimum
    rng = trials.generator(101, "one_pixel")
    moved = trials.one_pixel(prob, ref.b, rng)
    j = np.flatnonzero(moved != ref.b)
    assert len(j) == 1
    assert cert.certificate(prob, moved)["z"][j[0]] == pytest.approx(0.5, rel=1e-6)

    zeroed = trials.zeroed(prob, ref.b, trials.generator(101, "zeroed"))
    lit = trials.lit_pixels(prob, ref.b)
    gone = np.flatnonzero((zeroed == 0) & (ref.b > 0))
    assert len(gone) == -(-len(lit) // 100) and set(gone) <= set(lit)

    for v in (trials.softest_mode(prob, ref.b), trials.ln_b_mode(prob, ref.b)):
        out = trials.along_mode(prob, ref.b, v)
        if out is None:
            continue
        H, g = prob.model_system(out)
        assert np.all(out >= 0) and decrement(H, g, out, False).lower == pytest.approx(2.0, rel=1e-4)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_the_softest_mode_is_an_eigenvector_of_the_smallest_eigenvalue(optimum):
    prob, ref = optimum
    on = ref.b > 0
    _, J, _, _, _ = prob.linearize(ref.b)
    H = J[:, on].T @ J[:, on]
    if prob.penalty.kind == "mem":
        H = H + np.diag(prob.penalty.weight / ref.b[on])
    else:
        H = H + prob.penalty_hessian(ref.b)[np.ix_(on, on)]
    v = trials.softest_mode(prob, ref.b)[on]
    mu = v @ H @ v
    assert np.linalg.norm(v) == pytest.approx(1.0)
    np.testing.assert_allclose(H @ v, mu * v, atol=1e-6 * mu)
    # no eigenvalue lies below mu: H - 0.999 mu is positive definite (scaled, as the MEM diagonal spans
    # a hundred decades, where an eigensolver on H itself fails)
    d = 1.0 / np.sqrt(np.diag(H))
    np.linalg.cholesky((H - 0.999 * mu * np.eye(len(v))) * np.outer(d, d))
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.cholesky((H - 1.001 * mu * np.eye(len(v))) * np.outer(d, d))
    assert v[np.argmax(np.abs(v))] > 0


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_the_draw_takes_eligible_optima_in_the_order_of_one_permutation():
    entropy = (lambda *, seed: seed)(seed=103)
    order = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(2,))).permutation(360)
    got = trials.draw(trials.generator(entropy, "zeroed"), 360, lambda k: k % 3 == 0, trials=100)
    assert got == [k for k in order if k % 3 == 0][:100]
    assert len(trials.draw(trials.generator(entropy, "zeroed"), 360, lambda k: k < 7)) == 7


# ---------------------------------------------------------------- the checker can fail


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_a_correct_report_passes(optimum):
    prob, ref = optimum
    out = report.check_fit(prob, ref.b, 1.0, honest(prob, ref.b))
    assert out["failures"] == [] and out["verdict_from_report"] and not out["above_half_nat"]
    assert report.distance(ref.b, ref) == 0.0
    H, d = prob.model_system(ref.b)[0], np.sqrt(cert.certificate(prob, ref.b)["H_data"])
    free = ref.b > 0
    S = (H / np.outer(d, d))[np.ix_(free, free)]
    if prob.penalty.kind != "mem":
        assert report.kappa_s(prob, ref.b) == pytest.approx(np.linalg.cond(S), rel=1e-4)
    else:  # S itself is too ill conditioned for a dense eigensolver: check the bound its diagonal gives
        assert report.kappa_s(prob, ref.b) >= np.diag(S).max() / np.diag(S).min() * (1 - 1e-9)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
@pytest.mark.parametrize("damage", ["displaced", "zeroed", "ln_b"])
def test_a_perturbed_image_is_caught(optimum, damage):
    prob, ref = optimum
    rng = np.random.default_rng(11)
    if damage == "displaced":
        b = trials.one_pixel(prob, ref.b, rng)
    elif damage == "zeroed":
        b = trials.zeroed(prob, ref.b, rng)
    elif damage == "ln_b":
        b = trials.along_mode(prob, ref.b, trials.ln_b_mode(prob, ref.b))
    assert b is not None
    # the optimum's report, claimed for the damaged image
    stale = report.check_fit(prob, b, 1.0, honest(prob, ref.b))
    assert any("z_max" in f for f in stale["failures"])
    # the damaged image's own numbers, with a verdict that ignores them
    lied = report.check_fit(prob, b, 1.0, honest(prob, b, certified=True, converged=True))
    assert not lied["verdict_from_report"] and any("certified" in f for f in lied["failures"])
    if damage == "ln_b":
        assert stale["decrement_lower"] > cert.GUARD_NATS and stale["above_half_nat"]


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_a_displacement_along_the_softest_mode_is_caught():
    kind, weight, hours = SOFTEST_FIXTURE
    prob = problem(radio_data(hours=hours), kind, weight, "sqrt" if kind == "mem" else "linear")
    ref = reference.reference_optimum(prob)
    b = trials.along_mode(prob, ref.b, trials.softest_mode(prob, ref.b))
    assert b is not None
    H, g = prob.model_system(b)
    assert decrement(H, g, b, False).lower == pytest.approx(2.0, rel=1e-4)
    stale = report.check_fit(prob, b, 1.0, honest(prob, ref.b))
    assert any("z_max" in f for f in stale["failures"])
    assert stale["decrement_lower"] > cert.GUARD_NATS and stale["above_half_nat"]


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_false_bounds_missing_numbers_and_non_booleans_are_caught(optimum, monkeypatch):
    prob, ref = optimum
    b = trials.along_mode(prob, ref.b, trials.ln_b_mode(prob, ref.b), nats=0.01)
    assert b is not None
    false_bound = honest(prob, b, level=2, decrement_lower=0.0, decrement_upper=0.0)
    false_bound["certified"] = false_bound["converged"] = bool(false_bound["z_max"] <= cert.Z_TOL)
    assert any("decrement_upper" in f for f in report.check_fit(prob, b, 1.0, false_bound)["failures"])
    high = report.check_fit(prob, b, 1.0, honest(prob, b, decrement_lower=0.4))
    assert high["lower_bound_overstated"]
    for change in ({"converged": None}, {"certified": 1}, {"z_max": None}):
        assert report.check_fit(prob, ref.b, 1.0, honest(prob, ref.b, **change))["failures"], change
    claimed = honest(prob, ref.b, path="hutchinson", z_max=0.05)
    third = report.check_fit(prob, ref.b, 1.0, claimed)  # 64 pixels: only paths 1 and 2 are open
    assert any("path hutchinson" in f for f in third["failures"]) and third["z_checked"]
    monkeypatch.setattr(report, "EXACT_UP_TO", 10)
    third = report.check_fit(prob, ref.b, 1.0, claimed)
    assert third["failures"] == [] and not third["z_checked"]


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_flux_off_the_face_of_the_optimum_is_never_at_zero_distance():
    ref = reference.Reference(np.array([1.0, 0.0]), np.array([0.5, np.inf]), 0.0)
    assert report.distance(np.array([1.1, 0.0]), ref) == pytest.approx(0.2)
    assert report.distance(np.array([1.0, 1e-30]), ref) == np.inf


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_a_numerically_singular_model_has_no_decrement():
    H = np.array([[1.0, 1.0], [1.0, 1.0]])
    b, g = np.array([0.5, 0.5]), np.array([1.0, -1.0])
    with pytest.raises(Unconverged, match="singular") as err:
        decrement(H, g, b, False)
    assert err.value.lower is None
    # from the parts, a feasible point's decrease is still exact: at most the true largest, 1.5
    with pytest.raises(Unconverged) as err:
        decrement(H, g, b, False, (np.array([[1.0, 1.0]]), np.zeros((2, 2))))
    assert 0.5 < err.value.lower <= 1.5 + 1e-9
    assert np.all(b + err.value.y >= 0.0)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_the_decrement_scores_its_point_from_the_parts_of_H():
    rng = np.random.default_rng(9)
    J, P = rng.normal(size=(3, 6)), 0.1 * np.eye(6)
    g, b = rng.normal(size=6), rng.gamma(1.0, size=6)
    inaccurate = J.T @ J + P - 0.01 * np.eye(6)  # an assembled matrix that has lost accuracy
    out = decrement(inaccurate, g, b, False, (J, P))
    exact = -(g @ out.y + 0.5 * (np.sum((J @ out.y) ** 2) + out.y @ P @ out.y))
    assert out.lower == pytest.approx(exact, rel=1e-12) and np.all(b + out.y >= 0.0)


def null_image():
    """The imaging pilot's TSV fit of point_disc that virgil 45f86708 certified (seed 101), and its problem."""
    with np.load(ROOT / "tests" / "data" / "imaging_convergence_h1a.npz") as f:
        d = dict(f)
    names = ("u", "v", "wavel", "frame", "vis2", "d_vis2", "cp", "d_cp", "i1", "i2", "i3")
    pixel = float(d["pixel_mas"])
    penalty = Penalty("tsv", float(d["w"]), 64, pixel, beam_mas=float(d["setting_beam_mas"]))
    observed = D.OIData(*(d[k] for k in names))
    return cert.Problem(D.Response(observed, 64, pixel), penalty, "softmax"), d["b"]


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_fit_on_a_visibility_null_gets_no_decrement():
    # scored from the assembled H, this image was offered a "decrease" of 2.7e8 nats on a J of 1594
    prob, b = null_image()
    assert np.abs(prob.response.visibility(b, "unit")).min() < 1e-11
    said = {"certified": False, "converged": False, "level": 1, "path": "exact", "z_max": 0.0024282751196912948}
    said |= {"guard_skipped": False, "non_finite": False, "decrement_upper": None}
    said |= {"decrement_lower": 1.2092619655248166e-05}
    said |= {"guard_convex": prob.image != "normalized"}
    out = report.check_fit(prob, b, 1.0, said)
    assert out["decrement_lower"] is None and out["above_half_nat"] and "singular" in out["decrement_unsettled"]
    # scored from the parts, the feasible decrease of this nonnegative model cannot exceed J
    assert 0.0 <= out["decrement_feasible"] <= prob.value(prob.floored(b))
    assert not any(f.startswith(("guard", "certified", "converged")) for f in out["failures"])
    # the visibility null is in a triangle, so rule (c) refuses the certificate that virgil 45f86708 claimed
    claimed = report.check_fit(prob, b, 1.0, said | {"certified": True, "converged": True})
    assert claimed["closure_null"] and "certified reported True, the numbers give False" in claimed["failures"]


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_a_mode_that_pulls_an_empty_pixel_down_is_not_eligible():
    prob = problem(radio_data(), "tsv", 1e-4, "linear")
    b = random_image()
    b[3] = 0.0
    v = np.zeros_like(b)
    v[3] = -1.0
    assert trials.along_mode(prob, b, v) is None


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_a_wrong_reported_verdict_or_guard_firing_is_caught(optimum):
    prob, ref = optimum
    refused = report.check_fit(prob, ref.b, 1.0, honest(prob, ref.b, certified=False, converged=False))
    assert len(refused["failures"]) == 2
    unsplit = report.check_fit(prob, ref.b, 1.0, honest(prob, ref.b, converged=False))
    assert unsplit["failures"] and "converged" in unsplit["failures"][0]
    false_firing = honest(prob, ref.b, decrement_lower=3.0, certified=False, converged=False)
    out = report.check_fit(prob, ref.b, 1.0, false_firing)
    assert any(f.startswith("guard") for f in out["failures"])
    # a firing is judged against the feasible point: the exact value passes, a hair above it does not
    b = trials.along_mode(prob, ref.b, trials.ln_b_mode(prob, ref.b))
    exact = honest(prob, b)
    assert report.check_fit(prob, b, 1.0, exact)["failures"] == []
    above = exact | {"decrement_lower": exact["decrement_lower"] * (1.0 + 1e-5)}
    assert any(f.startswith("guard") for f in report.check_fit(prob, b, 1.0, above)["failures"])
    no_guard = honest(prob, ref.b, decrement_lower=None, guard_skipped=True)
    assert report.check_fit(prob, ref.b, 1.0, no_guard)["failures"]


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_a_nan_is_caught(optimum):
    prob, ref = optimum
    good = honest(prob, ref.b)
    b = ref.b.copy()
    b[3] = np.nan
    out = report.check_fit(prob, b, 1.0, good)
    assert np.isnan(out["z_max"]) and any("z_max" in f for f in out["failures"])
    assert not report.check_fit(prob, ref.b, 1.0, good | {"z_max": np.nan})["verdict_from_report"]
    nan_bound = report.check_fit(prob, ref.b, 1.0, good | {"decrement_lower": np.nan})
    assert not nan_bound["verdict_from_report"] and nan_bound["failures"]


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_no_free_pixel_is_confirmed_from_the_image():
    prob, b0, _ = complete_coverage()
    assert not cert.certificate(prob, np.zeros(len(b0)))["no_free_pixel"]
    dark = D.RadioData(prob.response.data.u, prob.response.data.v,
                       D.transform(prob.response.data.u, prob.response.data.v, 6, 1.0) @ -np.abs(b0),
                       prob.response.data.weight, prob.response.data.freq)  # fmt: skip
    empty = cert.Problem(D.Response(dark, 6, 1.0), prob.penalty, "linear")
    assert cert.certificate(empty, np.zeros(len(b0)))["no_free_pixel"]


@pytest.mark.validates("imaging_convergence.check", roots=["standards"], kind="reference")
def test_datasets_survive_a_round_trip_to_disk(tmp_path):
    for data in (radio_data(), oi_data()):
        D.save(tmp_path / "d.npz", data)
        back = D.load(tmp_path / "d.npz")
        b = random_image()
        p = pixel_for(data)
        assert back.n_rows == data.n_rows
        np.testing.assert_array_equal(D.Response(back, NPIX, p).residuals(b), D.Response(data, NPIX, p).residuals(b))


def jumping_response():
    """A radio response whose chi^2 / N jumps from 0.38 to 219 at w = 100, as between two minima."""
    data = SimpleNamespace(kind="radio", n_independent=100)
    return SimpleNamespace(data=data, npix=NPIX, pixel_mas=1.0, chi2=lambda image, *_: 38.0 if image[0] < 100 else 21900.0)


@pytest.mark.validates("imaging_convergence.check", roots=["statistics"], kind="guard")
def test_a_weight_that_misses_the_chi2_tolerance_is_flagged(monkeypatch):
    def solve(response, penalty, start, max_iter):
        return morozov.Solve(np.array([penalty.weight]), 0.0, True, "")

    monkeypatch.setattr(morozov, "solve", solve)
    out = morozov.morozov_weight(jumping_response(), "mem", np.ones(NPIX * NPIX))
    assert out.flagged and abs(np.log(out.chi2_red)) > 0.01


@pytest.mark.validates("imaging_convergence.check", roots=["statistics"], kind="guard")
@pytest.mark.parametrize("chi2, end, unsolvable", [(400.0, 1e-4, 1e9), (25.0, 1e10, 1e-3)])
def test_without_a_root_the_far_end_is_not_solved(monkeypatch, chi2, end, unsolvable):
    """chi^2 / N of 4 or 0.25 at every weight: the near end is returned though the far one cannot be solved."""

    def solve(response, penalty, start, max_iter):
        far = penalty.weight >= unsolvable if end < 1.0 else penalty.weight <= unsolvable
        return morozov.Solve(np.ones(1), 0.0, not far, "ABNORMAL" if far else "")

    monkeypatch.setattr(morozov, "solve", solve)
    data = SimpleNamespace(kind="radio", n_independent=100)
    response = SimpleNamespace(data=data, npix=NPIX, pixel_mas=1.0, chi2=lambda *_: chi2)
    out = morozov.morozov_weight(response, "mem", np.ones(NPIX * NPIX))
    assert out.flagged and out.weight == pytest.approx(end) and out.chi2_red == pytest.approx(chi2 / 100)


@pytest.mark.validates("imaging_convergence.check", roots=["statistics"], kind="guard")
@pytest.mark.parametrize("success", [False, True])
def test_a_failed_solve_is_never_read_as_a_chi2(monkeypatch, success):
    def stuck(fun, x, **_):
        return SimpleNamespace(x=x, fun=fun(x)[0], success=success, message="ABNORMAL")

    monkeypatch.setattr(morozov, "minimize", stuck)
    prob = problem(radio_data())
    with pytest.raises(morozov.SolveFailed, match="ABNORMAL"):
        morozov.morozov_weight(prob.response, "mem", np.full(prob.n, 1.0 / prob.n))


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
@pytest.mark.parametrize("under, read", [(0.009, True), (0.011, False)])
def test_a_failed_solve_may_undercut_a_converged_one_by_a_hundredth_of_a_nat(monkeypatch, under, read):
    prob = problem(radio_data())
    flat = np.full(prob.n, 1.0 / prob.n)

    def one(response, penalty, start, max_iter):
        converged = bool(start[0] > flat[0])
        return morozov.Solve(flat, 1.0 if converged else 1.0 - under, converged, "ABNORMAL")

    monkeypatch.setattr(morozov, "solve", one)
    starts = np.stack([2.0 * flat, flat])
    if read:
        assert morozov.morozov_weight(prob.response, "mem", starts).failures > 0
    else:
        with pytest.raises(morozov.SolveFailed, match="failed solve"):
            morozov.morozov_weight(prob.response, "mem", starts)


def rising_response():
    """A radio response whose chi^2 / N is the image's first value: the solves below put it there."""
    data = SimpleNamespace(kind="radio", n_independent=100)
    return SimpleNamespace(data=data, npix=NPIX, pixel_mas=1.0, chi2=lambda image, *_: 100.0 * image[0])


def two_starts(monkeypatch, second, first_at=lambda w: np.sqrt(w / 30.0)):
    """Two starts, chi^2 / N = sqrt(w / 30): the first converges; ``second(w, chi2)`` may replace the other's solve.

    ``first_at(w)`` is the converged start's chi^2 / N.
    """

    def solve(response, penalty, start, max_iter):
        chi2 = np.sqrt(penalty.weight / 30.0)
        first = morozov.Solve(np.array([first_at(penalty.weight)]), 1.0, True, "")
        return first if start[0] == 1.0 else (second(penalty.weight, chi2) or first)

    monkeypatch.setattr(morozov, "solve", solve)
    return np.stack([np.ones(NPIX * NPIX), np.zeros(NPIX * NPIX)])


def lower(chi2, limited=True):
    """An unconverged solve whose objective undercuts the converged one by 1 nat."""
    return morozov.Solve(np.array([chi2]), 0.0, False, "ITERATIONS REACHED LIMIT", limited)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_solve_at_the_iteration_limit_may_bracket_the_root(monkeypatch):
    """At w = 10 the lowest objective is a limit-stopped solve, below the target as the other start is."""
    starts = two_starts(monkeypatch, lambda w, chi2: lower(0.9 * chi2) if w < 20 else None)
    out = morozov.morozov_weight(rising_response(), "mem", starts)
    assert not out.flagged and out.weight == pytest.approx(30.0, rel=0.03) and out.failures == 1


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
@pytest.mark.parametrize(
    "converged_at_10, other_at_10, limited",
    [(0.58, 1.5, True), (0.995, 0.5, True), (0.58, 0.5, False)],
    ids=["starts disagree", "one within the tolerance", "not stopped by the limit alone"],
)
def test_a_bracketing_weight_is_refused(monkeypatch, converged_at_10, other_at_10, limited):
    """Refused at every weight below the first, so the halvings run out at 1/16 of a decade below it."""
    starts = two_starts(monkeypatch, lambda w, _: lower(other_at_10, limited) if w < 99 else None,
                        lambda w: converged_at_10 if w < 99 else np.sqrt(w / 30.0))  # fmt: skip
    with pytest.raises(morozov.SolveFailed, match=r"w = 86\.5964: .*failed solve"):
        morozov.morozov_weight(rising_response(), "mem", starts)


def tried_below(monkeypatch, fails_below):
    """Two starts whose solve fails below ``fails_below``, and the ``log10 w`` they are asked for, in order."""
    tried = []

    def second(w, chi2):
        tried.append(float(np.log10(w)))
        return lower(chi2, limited=False) if w < fails_below else None

    return two_starts(monkeypatch, second), tried


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_failed_bracketing_step_is_halved(monkeypatch):
    """From w = 100 the decade step to w = 10 fails; the root, w = 30, is above the lowest weight that solves."""
    starts, tried = tried_below(monkeypatch, 20.0)
    out = morozov.morozov_weight(rising_response(), "mem", starts)
    assert not out.flagged and out.weight == pytest.approx(30.0, rel=0.03) and out.failures == 0
    assert tried[:6] == pytest.approx([2.0, 1.0, 1.5, 1.0, 1.25, 1.375])  # the step stays halved


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_weight_is_refused_when_the_halvings_run_out(monkeypatch):
    starts, tried = tried_below(monkeypatch, 99.0)
    with pytest.raises(morozov.SolveFailed, match="failed solve"):
        morozov.morozov_weight(rising_response(), "mem", starts)
    assert tried == pytest.approx([2.0, 1.0, 1.5, 1.75, 1.875, 1.9375])


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_the_returned_weight_needs_a_converged_solve(monkeypatch):
    """No root above w = 50, so the walk ends there, on a limit-stopped solve that shows its side."""
    starts = two_starts(monkeypatch, lambda w, chi2: lower(chi2) if w < 60 else None)
    with pytest.raises(morozov.SolveFailed, match="w = 50: .*failed solve"):
        morozov.morozov_weight(rising_response(), "mem", starts, bracket=(50.0, 1e10))


LIMIT = (1, "limit", False)  # status, message, success: what minimize reports
STALL = (2, "ABNORMAL", False)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
@pytest.mark.parametrize(
    "ends, steps, flat_gradient, limited",
    [
        ([LIMIT] * 5, 7, True, True),
        ([LIMIT] * 5, 7, False, False),
        ([LIMIT] * 5, 6, True, False),
        ([STALL] * 5, 7, True, False),
        ([STALL] + [LIMIT] * 4, 7, True, False),
    ],
    ids=["limit every time", "gradient above the ceiling", "evaluation limit", "stalled", "stalled once"],
)
def test_only_the_iteration_limit_with_a_small_gradient_is_limited(monkeypatch, ends, steps, flat_gradient, limited):
    left = iter(ends)

    def stop(fun, x, **_):
        status, message, success = next(left)
        return SimpleNamespace(x=x, success=success, status=status, nit=steps, message=message)

    class Zero:
        """A penalty that costs nothing, so the gradient is the data's alone."""

        n = 4

        def value(self, b):
            return 0.0

        def gradient(self, b):
            return np.zeros(4)

    slope = 0.0 if flat_gradient else 1e3
    data = SimpleNamespace(kind="radio")
    response = SimpleNamespace(data=data, gradient=lambda p, *_: (np.zeros(1), slope * np.arange(4.0), None))
    monkeypatch.setattr(morozov, "minimize", stop)
    out = morozov.solve(response, Zero(), np.full(4, 0.25), max_iter=7)
    assert not out.converged and out.limited is limited


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_the_weight_comes_from_a_minimum_not_a_stalled_restart(monkeypatch):
    """A 4-telescope track, point and disc, 32x32, from a start of half a beam: L-BFGS-B stalls there."""
    npix, solves, minimize = 32, [], morozov.minimize

    def spy(fun, x, **options):
        out = minimize(fun, x, **options)
        solves.append((out.x * out.x / out.x.size, np.abs(fun(out.x)[1]).max()))
        return out

    monkeypatch.setattr(morozov, "minimize", spy)
    stations = np.array([[0.0, 0.0], [-16.0, -48.0], [40.0, -30.0], [88.0, 40.0]])
    layout = simulate.track_layout(stations, np.linspace(-3, 3, 6), -30.0, -24.6, [1.6e-6, 1.7e-6, 1.8e-6])
    unit = D.lambda_over_bmax_mas(D.OIData(*layout[:4], None, None, None, None, *layout[4:]))
    scene = [{"type": "point", "flux": 0.4}, {"type": "disc", "flux": 0.6, "diam": 3.0}]
    rng = simulate.rng(101, 1, 0, 4, 0, npix)
    data = simulate.simulate_oi(layout, simulate.scene(scene, unit), 5e-3, np.deg2rad(0.5), rng)
    response = D.Response(data, npix, unit / 4)
    start = morozov.moments_image(npix, unit / 4, 0.5 * unit)
    try:
        out = morozov.morozov_weight(response, "mem", start, beam_mas=unit)
    except morozov.SolveFailed:
        return
    assert min(gradient for image, gradient in solves if np.array_equal(image, out.image)) < 1.0


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
@pytest.mark.parametrize(
    "npix, kind, weight", [(8, "tsv", 1e-4), (16, "tsv", 1.0), (16, "tv", 0.1), (64, "tsv", 1e-2), (64, "tv", 1.0)]
)
def test_the_optimum_keeps_no_false_positive_pixel(npix, kind, weight):
    prob = problem(radio_data(), kind, weight, "linear", npix=npix)
    ref = reference.reference_optimum(prob)
    H, g = prob.model_system(ref.b)
    in_sigma = g / np.sqrt(np.diag(H))  # a pixel's own Newton step, in its own width
    # optimality of a convex problem: no gradient left on a lit pixel, none pointing into the box
    assert np.abs(in_sigma[ref.b > 0]).max() < 1e-6
    assert in_sigma[ref.b == 0].min(initial=0.0) > -1e-6
    # the face, and so the widths, are those of the multipliers
    assert np.all(np.isinf(ref.sigma[(ref.b == 0) & (in_sigma > 1e-4)]))


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_an_unconverged_optimum_is_an_error():
    prob = problem(radio_data(), "tv", 1.0, "linear")
    with pytest.raises(reference.Unconverged):
        reference.reference_optimum(prob, max_iter=1)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_decrement_bracket_that_straddles_the_target_is_an_error(monkeypatch):
    prob = problem(radio_data(), "tsv", 1e-4, "linear")

    def wide(H, g, b, fixed_flux, parts):
        return Solution(np.zeros_like(b), 1.0, 4.0)

    monkeypatch.setattr(trials, "decrement", wide)
    with pytest.raises(trials.Unconverged):
        trials.along_mode(prob, random_image(), np.ones(prob.n))


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_report_with_a_key_missing_fails(optimum):
    prob, ref = optimum
    empty = report.check_fit(prob, ref.b, 1.0, {})
    assert empty["failures"] and not empty["verdict_from_report"]
    good = honest(prob, ref.b)
    for key in good:
        out = report.check_fit(prob, ref.b, 1.0, {k: v for k, v in good.items() if k != key})
        assert any(key in f for f in out["failures"]), key
    assert report.check_fit(prob, ref.b, 1.0, good | {"level": 3})["failures"]
    old = {k: v for k, v in good.items() if k != "converged"}  # the 0.4.2 fit's new kkt_report
    assert report.check_fit(prob, ref.b, 1.0, old, has_converged=False)["failures"] == []


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_an_open_bracket_is_undecided_and_listed(optimum, monkeypatch):
    prob, ref = optimum
    claimed = honest(prob, ref.b, decrement_lower=0.6, certified=False, converged=False)

    def wide(H, g, b, fixed_flux, parts):
        return Solution(np.zeros_like(b), 0.4, 1.0)

    monkeypatch.setattr(report, "decrement", wide)
    out = report.check_fit(prob, ref.b, 1.0, claimed)
    assert any(f.startswith("guard undecided, re-solve") for f in out["failures"]) and out["above_half_nat"]


@pytest.mark.validates("imaging_convergence.check", roots=["statistics"], kind="reference")
def test_the_distance_at_the_fitted_image_takes_its_sigma_there(optimum):
    prob, ref = optimum
    assert report.fitted_distance(prob, ref.b, ref) == 0.0
    j = int(np.argmax(ref.b))
    b = ref.b.copy()
    b[j] *= 1.01
    assert report.fitted_distance(prob, b, ref) == pytest.approx(0.01 * ref.b[j] / reference.widths(prob, b)[j])


@pytest.mark.validates("imaging_convergence.check", roots=["statistics"], kind="guard")
def test_h1b_takes_each_pixels_larger_width(monkeypatch):
    prob = SimpleNamespace()
    ref = reference.Reference(np.array([1.0, 1.0, 1.0, 0.0]), np.array([0.1, 0.4, 0.2, np.inf]), 0.0)
    at_fit = np.array([0.4, 0.1, np.inf, 0.3])  # pixel 2 is off the fitted image's face, pixel 3 off b*'s
    monkeypatch.setattr(report, "widths", lambda problem, b: at_fit)
    for pixel, width in ((0, 0.4), (1, 0.4), (2, 0.2)):
        b = ref.b.copy()
        b[pixel] += 0.04
        assert report.widest_distance(prob, b, ref) == pytest.approx(0.04 / width)
    assert report.widest_distance(prob, ref.b + np.array([0.0, 0.0, 0.0, 1e-30]), ref) == np.inf


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_level_2_bound_under_the_newton_decrement_fails():
    """At a flat image with one bright pixel the Newton step leaves the box, so no feasible point reaches it."""
    prob = problem(radio_data(), "mem", 200.0, "sqrt")
    b = np.full(prob.n, 1.0 / prob.n)
    b[prob.n // 2] = 0.5
    H, g, parts = prob.model_parts(b)
    feasible, newton = decrement(H, g, b, False, parts).lower, report.newton_decrement(prob, b)
    assert cert.LEVEL2_NATS < feasible < newton * 0.999

    def failures(upper):
        said = honest(prob, b, level=2, decrement_upper=upper)
        return [f for f in report.check_fit(prob, b, 1.0, said)["failures"] if "decrement_upper" in f]

    assert not failures(newton) and not failures(newton * (1.0 - 0.5 * report.FIRING_RTOL))
    assert "Newton decrement" in failures(newton * (1.0 - 2.0 * report.FIRING_RTOL))[0]
    assert "Newton decrement" in failures(0.5 * (feasible + newton))[0]
    assert "feasible point" in failures(0.5 * feasible)[0]


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_the_bend_of_a_log_map_is_no_width_of_a_prior():
    # a parameter at the edge of an Exponential(20) prior, x = exp(v): J = chi^2 / 2 + 20 x
    x, rate, g_x, h_x = 1e-12, 20.0, 3.0, 4.0  # data gradient and curvature in x
    v, d_data, h_data, free = np.log(x), g_x * x, h_x * x**2, (-np.inf, np.inf)
    prior = cert.prior_terms(rate, 0.0, x, x)
    assert prior == (rate * x, 0.0)  # its gradient counts, its bend does not
    assert cert.nuisance_z(v, d_data, h_data, free, prior) == pytest.approx((g_x + rate) / np.sqrt(h_x))  # far above 1
    bent = (prior[0], rate * x)
    assert abs(cert.nuisance_z(v, d_data, h_data, free, bent)) < 1e-4  # the bend, counted, would certify


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_a_nuisance_prior_adds_its_gradient_and_only_its_own_width():
    assert cert.prior_terms(0.7, 4.0, 1.0, 0.0) == (0.7, 4.0)  # Normal, fitted as itself
    assert cert.prior_terms(3.0, 1.0, 5.0, 5.0) == pytest.approx((15.0, 25.0))  # Normal(2, 1) above its mean, log map
    assert cert.prior_terms(-3.0, 1.0, 2.0, 2.0) == (-6.0, 0.0)  # below it: 4 - 6 is negative
    assert cert.prior_terms(0.5, -0.25, 1.0, 0.0) == (0.5, 0.0)  # LogUniform fitted as itself: 1/x, no curvature
    assert cert.prior_terms(np.inf, 1.0, 1.0, 1.0)[1] == 0.0


def binary_on_two_pixels(ratio, on_null=False, samples=(0.2, 0.2, 0.4, 1.0, 0.3)):
    """A two-point image and V^2 data on baselines ``samples`` x the null one, |V| there ``ratio`` x the largest."""
    pixel, wavel = 0.5, 4.8e-6
    null = 0.5 * wavel / np.deg2rad(2 * pixel / 3.6e6)  # u.(separation) = half a turn
    u = null * np.asarray(samples)
    half_turn = np.pi * 0.5 * min(samples)  # the largest |V| is there: |V|^2 = cos^2 + (d sin)^2 for flux ratio d
    d = ratio * np.cos(half_turn) / np.sqrt(1.0 - (ratio * np.sin(half_turn)) ** 2)
    # two triangles that share a leg, as the closure whitener asks; the second takes the null sample if ``on_null``
    triangles = ((0, 1, 2), (0, 1, 3) if on_null else (0, 4, 2))
    i1, i2, i3 = np.array(triangles).T
    zero = np.zeros_like(u)
    data = D.OIData(u, zero, np.full(len(u), wavel), zero, zero, zero + 1.0, np.zeros(2), np.ones(2), i1, i2, i3)
    b = np.zeros(NPIX * NPIX)
    b[[4 * NPIX + 3, 4 * NPIX + 5]] = 0.5 * (1.0 + d), 0.5 * (1.0 - d)
    penalty = Penalty("mem", 1.0, NPIX, pixel, D.lambda_over_bmax_mas(data))
    return cert.Problem(D.Response(data, NPIX, pixel), penalty, "linear"), b


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_a_closure_phase_on_a_visibility_null_is_found_from_the_model():
    for ratio, on_null in ((0.0, True), (0.98e-3, True), (1.02e-3, False), (0.5, False)):
        prob, b = binary_on_two_pixels(ratio)
        amplitude = np.abs(prob.response.visibility(b))
        # 1.02e-3 of the largest |V| (0.95) is below 1e-3 itself: the rule is relative to the dataset's largest
        assert amplitude[3] / amplitude.max() == pytest.approx(ratio, rel=1e-3, abs=1e-12)
        assert cert.closure_null(prob, b) is False  # the null sample is in no closure phase
        prob, b = binary_on_two_pixels(ratio, on_null=True)
        assert cert.closure_null(prob, b) is on_null
        assert cert.certificate(prob, b)["closure_null"] is on_null
    assert cert.closure_null(prob, np.zeros_like(b)) is True  # no model amplitude to stand on


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_radio_data_have_no_closure_phase_null():
    prob = problem(radio_data(), "tsv", 1e-4, "linear")
    assert cert.closure_null(prob, random_image()) is False


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_fit_certified_on_a_closure_phase_null_fails_h1a():
    prob, b = binary_on_two_pixels(0.0, on_null=True)
    said = {"certified": True, "converged": True, "level": 1, "path": "exact", "z_max": 0.01}
    said |= {"guard_skipped": False, "non_finite": False, "decrement_lower": 1e-5, "decrement_upper": None}
    said |= {"guard_convex": prob.image != "normalized"}
    assert cert.verdict(0.01, 1e-5) and not cert.verdict(0.01, 1e-5, closure_null=True)
    out = report.check_fit(prob, b, 1.0, said)
    assert out["closure_null"] and not out["verdict_from_report"]
    assert "certified reported True, the numbers give False" in out["failures"]
    refused = report.check_fit(prob, b, 1.0, said | {"certified": False, "converged": False})
    assert not any(f.startswith(("certified", "converged")) for f in refused["failures"])


def moved_by_the_floor(limits):
    """A radio fit that is exact, so J = 0, with errors set so that the pixel floor moves J by ``limits`` x 1e-6.

    A square-root image: it is floored, and in radio data its model is linear in b."""
    data = radio_data()
    prob = problem(data, "tsv", 0.0, "sqrt")
    b = random_image()
    data.vis = prob.response.A @ b
    data.weight = np.ones_like(data.weight)
    data.weight *= limits * cert.FLOOR_MOVE / prob.value(b + cert.FLOOR * b.max())
    return prob, b


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_the_pixel_floor_may_move_j_by_its_limit_and_no_more():
    for limits, moves in ((0.5, False), (2.0, True)):
        prob, b = moved_by_the_floor(limits)
        assert prob.value(b) == 0.0
        assert prob.value(b + cert.FLOOR * b.max()) == pytest.approx(limits * 1e-6, rel=1e-2)
        assert cert.floor_moves_j(prob, b) is moves
        assert cert.certificate(prob, b)["floor_moves_J"] is moves
    assert cert.verdict(0.01, 1e-5) and not cert.verdict(0.01, 1e-5, floor_moves_J=True)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_linear_image_has_no_floor_to_move_j():
    prob, b = moved_by_the_floor(2.0)
    linear = problem(prob.response.data, "tsv", 0.0, "linear")
    normalized = normalized_problem("tsv", 30.0)
    assert not cert.floor_moves_j(normalized, sparse_image())
    assert cert.floor_moves_j(prob, b) and not cert.floor_moves_j(linear, b)
    assert not cert.certificate(linear, b)["floor_moves_J"]


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
@pytest.mark.parametrize("key, value", [("path", None), ("path", "weird"), ("guard_skipped", None),
                                        ("guard_skipped", "weird"), ("non_finite", None), ("level", True),
                                        ("decrement_lower", -5.0), ("decrement_upper", -1e-3)])  # fmt: skip
def test_a_malformed_report_fails(optimum, key, value):
    prob, ref = optimum
    good = honest(prob, ref.b)
    assert report.check_fit(prob, ref.b, 1.0, good)["failures"] == []
    out = report.check_fit(prob, ref.b, 1.0, good | {key: value})
    assert any(key in f for f in out["failures"]), out["failures"]


@pytest.mark.validates("imaging_convergence.check", roots=["standards"], kind="guard")
def test_guard_convex_is_false_on_a_unit_sum_image_alone(optimum):
    prob, ref = optimum
    summed = normalized_problem("tsv", 30.0), sparse_image()
    for (p, b), wanted in (((prob, ref.b), True), (summed, False)):
        good = honest(p, b, guard_convex=wanted)
        assert not any("guard_convex" in f for f in report.check_fit(p, b, 1.0, good)["failures"])
        for wrong in (not wanted, None):
            out = report.check_fit(p, b, 1.0, good | {"guard_convex": wrong})
            assert any("guard_convex" in f for f in out["failures"]), (wanted, wrong)
        skipped = good | {"guard_skipped": True, "decrement_lower": None}
        assert any("guard_convex" in f for f in report.check_fit(p, b, 1.0, skipped)["failures"])
        out = report.check_fit(p, b, 1.0, skipped | {"guard_convex": None})
        assert not any("guard_convex" in f for f in out["failures"])


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_fit_certified_where_the_pixel_floor_moves_j_fails_h1a():
    prob, b = moved_by_the_floor(2.0)
    said = {"certified": True, "converged": True, "level": 1, "path": "exact", "z_max": 0.01}
    said |= {"guard_skipped": False, "non_finite": False, "decrement_lower": 1e-5, "decrement_upper": None}
    said |= {"guard_convex": prob.image != "normalized"}
    out = report.check_fit(prob, b, 1.0, said)
    assert out["floor_moves_J"] and not out["verdict_from_report"]
    assert "certified reported True, the numbers give False" in out["failures"]


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_total_flux_at_a_bound_of_its_prior_is_flagged():
    low, high = cert.FLUX_BOX
    assert not cert.flux_at_bound(1.0)
    assert cert.flux_at_bound(low) and cert.flux_at_bound(high * (1.0 - 1e-4))


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_level_2_bound_is_checked_where_the_model_is_singular(optimum, monkeypatch):
    prob, ref = optimum
    said = honest(prob, ref.b, level=2, decrement_upper=0.001)

    def singular(H, g, b, fixed_flux, parts):
        raise Unconverged("singular", 5.0, np.zeros_like(b))

    monkeypatch.setattr(report, "decrement", singular)
    out = report.check_fit(prob, ref.b, 1.0, said)
    assert out["decrement_feasible"] == 5.0 and out["decrement_lower"] is None
    assert any("decrement_upper" in f for f in out["failures"])


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_feasible_point_past_the_target_settles_a_crossing_of_a_singular_model(monkeypatch):
    prob = problem(radio_data(), "tsv", 1e-4, "linear")
    ref = reference.reference_optimum(prob)
    v = trials.ln_b_mode(prob, ref.b)
    plain = trials.along_mode(prob, ref.b, v, nats=0.01)

    def singular_above(nats):
        def offered(H, g, b, fixed_flux, parts):
            out = decrement(H, g, b, fixed_flux, parts)
            if out.lower >= nats:
                raise Unconverged("singular", out.lower, out.y)
            return out

        return offered

    monkeypatch.setattr(trials, "decrement", singular_above(0.01))
    np.testing.assert_allclose(trials.along_mode(prob, ref.b, v, nats=0.01), plain)
    monkeypatch.setattr(trials, "decrement", singular_above(0.0))  # singular short of the target too
    with pytest.raises(Unconverged):
        trials.along_mode(prob, ref.b, v, nats=0.01)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_the_box_quadratic_takes_its_face_from_a_singular_models_best_step(monkeypatch):
    H, g, b = np.diag([1.0, 4.0]), np.array([-1.0, 4.0]), np.array([0.5, 0.5])
    pivot, calls = reference._pivot, []

    def stuck_once(*args):
        calls.append(args)
        return None if len(calls) == 1 else pivot(*args)

    def singular(H, g, b, fixed_flux, parts=None):
        raise Unconverged("singular", None, np.array([1.0, -0.5]))

    monkeypatch.setattr(reference, "_pivot", stuck_once)
    monkeypatch.setattr(reference, "decrement", singular)
    np.testing.assert_allclose(reference._box_quadratic(H, g, b), [1.5, 0.0])
    assert list(calls[1][2]) == [True, False]


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_ordinary_optima_sit_far_from_the_singularity_threshold(optimum):
    prob, ref = optimum
    H = prob.model_system(ref.b)[0]
    s = np.sqrt(np.diag(H))
    assert 1.0 / np.linalg.cond(H / np.outer(s, s)) > 1e4 * len(H) * np.finfo(float).eps


def normalized_problem(kind="tsv", weight=3.0):
    return problem(oi_data(), kind, weight, "normalized")


def sparse_image():
    b = random_image()
    b[::3] = 0.0
    return b / b.sum()


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
@pytest.mark.parametrize("kind", ["tsv", "tv"])
def test_a_normalized_images_gradient_and_penalty_curvature_match_finite_differences(kind):
    prob, b = normalized_problem(kind), 1.7 * sparse_image()  # any total, exact zeros
    _, _, _, g, _ = prob.linearize(b)
    np.testing.assert_allclose(g, central(prob.value, b, 1e-6), rtol=1e-5, atol=1e-5 * np.abs(g).max())
    assert prob.value(3.0 * b) == pytest.approx(prob.value(b), rel=1e-12)  # no term sets the total
    assert abs(g @ b) <= 1e-9 * np.abs(g * b).sum()  # so mu = 0
    # second differences of the penalty along a direction that keeps the total
    y = np.random.default_rng(3).normal(size=b.size)
    y -= y.mean()
    h = 2e-6
    penalty = lambda x: prob.penalty.value(x / x.sum())  # noqa: E731
    second = (penalty(b + h * y) - 2.0 * penalty(b) + penalty(b - h * y)) / h**2
    assert y @ prob.penalty_hessian(b) @ y == pytest.approx(second, rel=1e-3)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
def test_a_normalized_optimum_with_zero_pixels_certifies_whatever_its_total():
    prob = normalized_problem("tsv", 30.0)

    def objective(x):
        return prob.value(x), prob.linearize(x)[3]

    start = morozov.moments_image(NPIX, prob.response.pixel_mas, 3.0 * prob.response.pixel_mas)
    options = {"maxiter": 20000, "maxfun": 40000, "ftol": 1e-15, "gtol": 1e-10, "maxcor": 50}
    b = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * start.size, options=options).x
    assert np.any(b == 0.0)
    out = cert.certificate(prob, b)
    H, g, parts = prob.model_parts(b)
    exact = decrement(H, g, b, prob.fixed_flux, parts)
    assert out["z_max"] <= cert.Z_TOL and exact.upper <= 1e-4 and not out["no_free_pixel"]
    for total in (1e-3, 40.0):
        other = cert.certificate(prob, total * b)
        assert other["z_max"] == pytest.approx(out["z_max"], rel=1e-3, abs=1e-6)
    assert np.sum(exact.y) == pytest.approx(0.0, abs=1e-9)  # the step keeps the total
    # moved off the optimum, it is refused
    moved = b.copy()
    moved[np.argmax(b)] *= 1.5
    assert cert.certificate(prob, moved)["z_max"] > cert.Z_TOL


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="reference")
@pytest.mark.parametrize("kind", ["tsv", "tv"])
def test_the_free_total_step_of_a_unit_sum_image_decreases_the_full_model_by_what_it_says(kind):
    """``free_total`` against the full Hessian, assembled by differences of the penalty's gradient."""
    prob, b = normalized_problem(kind, 30.0), 1.7 * sparse_image()
    H, g, parts = prob.model_parts(b)
    g_penalty = prob.penalty_gradient(b)
    step = 1e-6 * b.sum() / b.size
    P = np.array([(prob.penalty_gradient(b + step * e) - prob.penalty_gradient(b - step * e)) / (2 * step)
                  for e in np.where(np.eye(b.size) > 0, 1.0, 0.0)])  # fmt: skip
    full = parts[0].T @ parts[0] + 0.5 * (P + P.T)
    interior = b > step  # the box's corner has no two-sided difference
    assert np.allclose((full @ b)[interior], -g_penalty[interior], rtol=1e-4, atol=1e-6 * np.abs(g_penalty).max())
    held = decrement(H, g, b, True, parts).lower
    target = 10.0 * held + 1.0
    value, y = free_total(H, g, g_penalty, b, parts, target)
    assert value >= target > held and np.all(b + y >= -1e-9 * b.max()) and abs(y.sum()) > 0.1 * b.sum()
    a = y.sum() / b.sum()
    z = y - a * b
    exact = -(g @ z - a * (g_penalty @ z) + 0.5 * z @ (parts[0].T @ (parts[0] @ z) + parts[1] @ z))
    assert value == pytest.approx(exact, rel=1e-8)
    assert value == pytest.approx(-(g @ y + 0.5 * y @ full @ y), rel=1e-3)


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_guard_firing_on_a_unit_sum_image_is_confirmed_with_the_total_free():
    prob, b = normalized_problem("tsv", 30.0), 1.7 * sparse_image()
    H, g, parts = prob.model_parts(b)
    held = decrement(H, g, b, True, parts).lower
    low = 10.0 * held + 1.0  # more than any step at fixed total reaches
    said = {"certified": False, "converged": False, "level": 1, "path": "exact", "z_max": cert.certificate(prob, b)["z_max"]}
    said |= {"guard_skipped": False, "non_finite": False, "decrement_lower": low, "decrement_upper": None}
    said |= {"guard_convex": prob.image != "normalized"}
    assert not any("guard" in f for f in report.check_fit(prob, b, 1.0, said)["failures"])
    # the same bound on a unit-sum softmax image, whose total is held, is one no feasible point reaches
    held_prob = problem(oi_data(), "tsv", 30.0, "softmax")
    said["z_max"] = cert.certificate(held_prob, b)["z_max"]
    said["decrement_lower"] = 10.0 * decrement(*held_prob.model_system(b), b, True).upper + 1.0
    assert any(f.startswith("guard") for f in report.check_fit(held_prob, b, 1.0, said)["failures"])


@pytest.mark.validates("imaging_convergence.check", roots=["mathematics"], kind="guard")
def test_a_normalized_image_is_refused_for_radio_data():
    with pytest.raises(ValueError, match="optical"):
        problem(radio_data(), "tsv", 1.0, "normalized")
