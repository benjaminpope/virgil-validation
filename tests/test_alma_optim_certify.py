"""The S2 optimiser candidates (``alma_optim``) and the convergence evaluator (``alma_certify``) on 64^2 toys, CPU, no real data.

Two chains. The numpy one: a circulant normal operator (a stand-in for the Toeplitz term) with a dense reference, every method run for a second or two, the evaluator's decrement against a dense
solve, the certification of a polished optimum and the failure of a perturbed one, the step cap, the 'every later snapshot' rule and the joint (gain) objective. The virgil one (skipped without
virgil's Toeplitz term): a toy radio data set at 64^2 through ``build_s2_problem`` and ``VirgilObjective``, a run and its certification, and the ``FitResult`` rebuilt for ``kkt_report`` as the
gate does (vv ``alma_lambda.py`` ``fit_point``): our ``kkt_w`` is virgil's."""

import time

import numpy as np
import pytest
from _newton_cg_guard import needs_newton_cg, needs_newton_cg_for

import virgil_bridge.alma_certify as ac
import virgil_bridge.alma_optim as ao

pytestmark = pytest.mark.validates("virgil_bridge.alma_optim", roots=["self-consistency"], kind="guard")

N = 64
FLUX, WEIGHT = 1.0, 50.0


def toy(seed=0, gain=None, gain_true=1.0):
    """A ring on a floor seen through a low-pass normal operator; ``r = g T f_true + T^(1/2) eps``."""
    rng = np.random.default_rng(seed)
    ky, kx = np.meshgrid(np.fft.fftfreq(N), np.fft.rfftfreq(N), indexing="ij")
    kr = np.hypot(kx, ky)
    spectrum = 1e6 * np.exp(-((kr / 0.10) ** 2)) * (kr < 0.2)
    c = (np.arange(N) - N / 2) / N
    rr = np.hypot(c[:, None], c[None, :])
    truth = np.exp(-(((rr - 0.25) / 0.06) ** 2)) + 2e-3
    truth *= FLUX / truth.sum()
    ft = np.fft.rfft2(truth)
    noise = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((N, N))) * np.sqrt(spectrum), s=(N, N))
    r = gain_true * np.fft.irfft2(ft * spectrum, s=(N, N)) + noise
    return ao.CirculantObjective((N, N), spectrum, r, FLUX, WEIGHT, gain=gain), truth.ravel()


@pytest.fixture(scope="module")
def problem():
    obj, truth = toy()
    f_ref, _ = ao.polish(obj, obj.flat(), rounds=100, cg_tol=1e-9)
    ev = ac.Evaluator(obj, reference=f_ref)
    return obj, truth, f_ref, ev


def test_entropy_prox_is_stationary():
    rng = np.random.default_rng(1)
    z, a, q = rng.normal(0, 3, 500), 10.0 ** rng.uniform(-3, 2, 500), 1e-3
    f = ao.entropy_prox(z, a, q)
    assert np.all(f > 0)
    ok = z / a > -600  # below that f underflows and is floored at 1e-300
    assert np.max((np.abs(a * np.log(f / q) + f - z) / (1 + np.abs(z)))[ok]) < 1e-9
    big = ao.entropy_prox(np.array([5000.0, -5000.0]), np.array([1.0, 1.0]), 1e-3)  # no overflow either way
    assert np.all(np.isfinite(big)) and big[0] > 1.0


def test_the_polished_reference_is_stationary_against_a_dense_solve(problem):
    obj, _, f_ref, _ = problem
    T = obj.dense()
    f = f_ref.copy()
    for _ in range(3):  # dense Newton steps from the polished point must not move it
        g = T @ f - obj.r + obj.entropy_grad(f)
        H = T + np.diag(obj.weight / (obj.flux * f))
        df = -np.linalg.solve(H, g)
        f = f + _boundary(f, df) * df
    assert np.max(np.abs(f - f_ref) / f_ref) < 1e-7
    g = T @ f_ref - obj.r + obj.entropy_grad(f_ref)
    assert np.sqrt(np.mean(g[f_ref > 1e-3 * f_ref.max()] ** 2)) / (WEIGHT / FLUX) < 1e-8


def _boundary(f, df):
    return ao._boundary_step(f, df)


def test_the_decrement_is_the_dense_one(problem):
    obj, truth, _, _ = problem
    f = truth * np.exp(0.3 * np.random.default_rng(2).standard_normal(truth.size))
    f *= FLUX / f.sum()
    ev = ac.Evaluator(obj, cg_rtol=1e-10)
    rec = ev.evaluate(f)
    T = obj.dense()
    g = T @ f - obj.r + obj.entropy_grad(f)
    D = 0.5 * g @ np.linalg.solve(T + np.diag(WEIGHT / (FLUX * f)), g)
    assert rec["cg"]["converged"]
    assert rec["decrement"] == pytest.approx(D, rel=1e-6)
    assert rec["decrement_threshold"] == pytest.approx(0.5 * 1e-8 * WEIGHT)
    assert not rec["certified"]


def test_the_optimum_certifies_and_a_perturbed_start_does_not(problem):
    obj, truth, f_ref, ev = problem
    rec = ev.evaluate(f_ref)
    assert rec["certified"], rec["tests"]
    assert rec["kkt_w"] < 1e-6 and rec["J_minus_Jstar"] == 0
    bad = ac.perturb_lognormal(f_ref, 0.5, np.random.default_rng(3))
    assert not ev.evaluate(bad)["certified"]
    near = f_ref * (1 + 1e-3 * np.random.default_rng(4).standard_normal(f_ref.size))  # close, not stationary
    assert not ev.evaluate(near)["certified"]


FAST = (pytest.param("newton_cg", marks=needs_newton_cg), pytest.param("lbfgsb_newton", marks=needs_newton_cg), "skilling_bryan")  # the first two run on virgil.newton_cg


@pytest.mark.parametrize("name", FAST)
def test_the_second_order_methods_certify_on_the_toy(problem, name, tmp_path):
    obj, _, f_ref, ev = problem
    res = ao.run(name, obj, obj.flat(), budget_s=8.0, out=tmp_path, snap_every=0.4)
    assert res.reason in ("budget", "stalled") and res.geq > 0 and res.snapshots
    records = ac.score_snapshots(ev, str(tmp_path))
    series = ac.certify_series(records)
    assert series["certified"], (name, res.reason, records[-1]["kkt_w"], records[-1]["decrement"], records[-1]["tests"])
    assert records[-1]["image_distance"] < 1e-5 and abs(records[-1]["J_minus_Jstar"]) < 1e-6


@pytest.mark.parametrize("name", ["lbfgsb", "lbfgs", "mirror", "mirror_accel", "fista", "adam", "softmax_lbfgs"])
def test_every_other_method_descends_and_snapshots(problem, name, tmp_path):
    obj, _, f_ref, ev = problem
    start = obj.flat()
    J0 = obj.value_grad(start)[0]
    res = ao.run(name, obj, start, budget_s=2.0, out=tmp_path, snap_every=0.5)
    assert np.all(np.isfinite(res.f)) and np.all(res.f > 0)
    assert obj.value_grad(res.f)[0] < J0
    assert res.snapshots and res.geq == res.grads + 2 * res.hvps
    rec = ev.evaluate(res.f)  # the evaluator accepts any iterate
    assert rec["J_minus_Jstar"] >= -1e-9


@needs_newton_cg
def test_a_step_cap_is_a_failed_run(problem):
    obj, _, _, _ = problem
    res = ao.run("newton_cg", obj, obj.flat(), budget_s=30.0, max_steps=2)
    assert res.capped and res.reason == "capped" and res.steps == 2
    assert ac.run_failed(res)


def test_certification_needs_every_later_snapshot():
    rec = lambda c, t: dict(certified=c, t=t, geq=10 * t)  # noqa: E731
    seq = [rec(False, 1), rec(True, 2), rec(False, 3), rec(True, 4), rec(True, 5)]
    out = ac.certify_series(seq)
    assert out["certified"] and out["index"] == 3 and out["t"] == 4
    assert not ac.certify_series(seq[:3])["certified"]
    assert not ac.certify_series([rec(True, 1), rec(False, 2)])["certified"]
    assert not ac.certify_series([])["certified"]


def test_a_cg_that_misses_its_tolerance_is_not_accepted(problem):
    obj, _, f_ref, _ = problem
    ev = ac.Evaluator(obj, cg_maxit=1)
    rec = ev.evaluate(f_ref * np.exp(0.01 * np.random.default_rng(5).standard_normal(f_ref.size)))
    assert not rec["cg"]["converged"] and not rec["tests"]["decrement"] and not rec["certified"]


def test_reference_restarts_and_perturbation_use_the_c3_tolerances(problem):
    obj, _, f_ref, ev = problem
    agree, dJ, dist = ac.reference_agreement(ev, f_ref, f_ref * (1 + 1e-9))
    assert agree and dJ < 1e-6 and dist < 1e-5
    assert ac.compare_fits(ev, f_ref, f_ref)["passes"]
    far = ac.perturb_lognormal(f_ref, 0.5, np.random.default_rng(6))
    assert not ac.compare_fits(ev, f_ref, far)["passes"]
    start = ac.gaussian_floor_start(16, 5.0, 0.25)
    assert start.sum() == pytest.approx(0.25) and start.min() > 0 and start.argmax() in (7 * 16 + 7, 7 * 16 + 8, 8 * 16 + 7, 8 * 16 + 8)


@needs_newton_cg
def test_a_two_phase_method_alternates_with_the_nuisance_step_in_a_joint_run(monkeypatch):
    calls = []
    real = ao.newton_nuisance
    monkeypatch.setattr(ao, "newton_nuisance", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    obj, _ = toy(seed=7, gain=1.0, gain_true=1.15)
    ao.run("lbfgsb_newton", obj, obj.flat(), budget_s=4.0, joint_rounds=10)
    assert len(calls) >= 5, len(calls)  # once per slice, not once at the end


def test_the_c3_flux_check_is_two_sided_and_restores_the_nuisances(problem):
    obj, _, f_ref, ev = problem
    below = ac.compare_fits(ev, 1.0005 * f_ref, f_ref)  # the 'restart' sits at a different J, by more than the threshold, whichever side
    assert abs(below["dJ"]) > ac.decrement_threshold(obj.weight) and not below["passes"]
    lower = ac.compare_fits(ev, f_ref, 1.0005 * f_ref)
    assert not lower["passes"]
    jobj, _ = toy(seed=7, gain=1.0, gain_true=1.15)
    jev = ac.Evaluator(jobj)
    jobj.set_theta(np.array([1.3]))
    ac.compare_fits(jev, jobj.flat(), jobj.flat(), theta_ref=np.array([1.0]), theta_other=np.array([1.1]))
    assert jobj.theta[0] == pytest.approx(1.3)


def test_g2_needs_a_reference_and_ignores_uncertified_duplicates():
    import importlib.util, pathlib

    spec = importlib.util.spec_from_file_location("alma_optim_s2", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "alma_optim_s2.py")
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)
    assert not drv.matches_reference(None, {"J_minus_Jstar": 0.0, "decrement_threshold": 1.0})  # no reference: no match
    assert not drv.matches_reference(1e-5, {"J_minus_Jstar": -1.0, "decrement_threshold": 1e-3})  # a much lower J is as wrong as a much higher one
    assert drv.matches_reference(1e-5, {"J_minus_Jstar": -1e-6, "decrement_threshold": 1e-3})
    row = lambda m, w, c, t, ok=True: dict(method=m, weight_mult=w, certified=c, t=t, matches_reference=ok)  # noqa: E731
    rows = [row("a", 1, True, 100.0), row("a", 30, True, 200.0), row("a", 30, False, None), row("a", 30, True, 900.0),  # an uncertified and a slower duplicate
            row("b", 1, True, 50.0), row("b", 30, True, 60.0, ok=False)]  # b does not match at 30
    out = drv.g2_select(rows)
    assert out["winner"] == "a" and out["median_t"] == {"a": 150.0}
    assert drv.g2_select([row("b", 1, True, 5.0, ok=False), row("b", 30, True, 5.0, ok=False)]) is None


@needs_newton_cg
def test_the_joint_objective_fits_its_gain_and_certifies_the_nuisance_block():
    obj, _ = toy(seed=7, gain=1.0, gain_true=1.15)
    res = ao.run("newton_cg", obj, obj.flat(), budget_s=10.0, joint_rounds=40)
    ev = ac.Evaluator(obj)
    rec = ev.evaluate(res.f, res.theta)
    # One gain against a free image flux is degenerate (the entropy pulls the flux down and the gain runs away, theta ~ 3 here): this test is about the nuisance block's
    # decrement at the joint optimum and the shape of the C3 starts, not about recovering the true gain, which IM Lup fixes with ``ref_obs``.
    assert res.theta[0] != 1.0
    assert rec["n_nuisance"] == 1 and rec["nuisance_decrement"] < rec["decrement_threshold"], rec
    starts = ac.nuisance_starts(obj, res.theta, gain_frac=0.05)
    assert starts[0][0] == pytest.approx(res.theta[0] * 1.05) and starts[1][0] == pytest.approx(res.theta[0] * 0.95)


# ---------------------------------------------------------------- the chain through virgil

NPIX, PIX, FLUX_JY = 64, 12.0, 0.15


def toy_columns(seed=3, nant=7, ntime=12, nscan=2, w0=3000.0, flux=FLUX_JY, rotate=7.3e-5):
    """Four ddids (two observations) of baselines x times x scans seeing a Gaussian through earth rotation: noise sd 1/sqrt(w) (as ``test_alma_lambda_rule``)."""
    rng = np.random.default_rng(seed)
    pairs = [(i, j) for i in range(nant) for j in range(i + 1, nant)]
    q, ph = 10 ** rng.uniform(4.3, 6.0, len(pairs)), rng.uniform(0, np.pi, len(pairs))
    cols = {k: [] for k in "u v vis weight freq ddid obsid time ant1 ant2 scan".split()}
    for d in range(4):
        for sc in range(nscan):
            for t in range(ntime):
                T = sc * 1000 + t * 6.0
                for k, (a, b) in enumerate(pairs):
                    u, v = q[k] * np.cos(ph[k] + rotate * T), q[k] * np.sin(ph[k] + rotate * T)
                    w = w0 * np.exp(rng.normal(0, 0.2))
                    m = flux * np.exp(-((np.hypot(u, v) / 1.2e6) ** 2))
                    z = (rng.normal() + 1j * rng.normal()) / np.sqrt(w)
                    for key, val in zip(cols, (u, v, m + z, w, 2.3e11 + 1e9 * d, d, d // 2, T, a, b, sc)):
                        cols[key].append(val)
    return {k: np.array(v) for k, v in cols.items()}


@pytest.fixture(scope="module")
def virgil_chain(tmp_path_factory):
    pytest.importorskip("virgil.radio_toeplitz")
    pytest.importorskip("virgil.fitting")
    import jax

    jax.config.update("jax_enable_x64", True)
    import virgil_bridge.alma as va
    import virgil_bridge.alma_lambda as vl

    cols, path = toy_columns(), tmp_path_factory.mktemp("toy")
    for d in np.unique(cols["ddid"]):
        s = cols["ddid"] == d
        np.savez(path / f"ddid_{d:02d}.npz", **{k: (v[s] if k not in ("ddid", "obsid") else int(v[s][0])) for k, v in cols.items()})
    data = va.load_dir(path)
    ref, _ = vl.reference_obs(data)
    prob = ac.build_s2_problem(data, npix=NPIX, pixel_mas=PIX, flux=FLUX_JY, ref_obs=ref)
    assert type(prob.term).__name__ == "_ToeplitzTerm"  # the resolved Toeplitz engine runs, not the unresolved direct term
    w = 20.0
    return prob, ac.VirgilObjective(prob, w)


@pytest.mark.validates("virgil.imaging.MaxEntropy", roots=["self-consistency"], kind="guard")
def test_the_virgil_objective_is_chi2_plus_maxentropy_up_to_a_constant(virgil_chain):
    import jax.numpy as jnp
    from virgil.imaging import MaxEntropy

    prob, obj = virgil_chain
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(2):
        f = obj.flat() * np.exp(0.5 * rng.standard_normal(obj.n))
        f *= FLUX_JY / f.sum()
        x = jnp.sqrt(jnp.asarray(f)).reshape(NPIX, NPIX)
        theirs = 0.5 * prob.chi2({"pixels": x}) + float(MaxEntropy(obj.weight).value(prob.model(pixels=x)))
        diffs.append(obj.value_grad(f)[0] - theirs)
    assert diffs[0] == pytest.approx(diffs[1], abs=1e-6 * max(1.0, abs(diffs[0])))


def test_the_virgil_data_term_is_exactly_quadratic(virgil_chain):
    _, obj = virgil_chain
    rng = np.random.default_rng(1)
    f, v = obj.flat() * (1 + 0.1 * rng.random(obj.n)), 0.3 * obj.q * (2 * rng.random(obj.n) - 1)  # f + v stays positive: the model is linear in the flux there
    d0, g0 = obj.data_vg(f)
    d1, g1 = obj.data_vg(f + v)
    assert g1 - g0 == pytest.approx(obj.hvp(v), rel=1e-8, abs=1e-8 * np.abs(g1).max())
    assert d1 - d0 == pytest.approx(g0 @ v + 0.5 * v @ obj.hvp(v), rel=1e-7, abs=1e-8)


@needs_newton_cg
@pytest.mark.validates("virgil.fitting.kkt_report", roots=["self-consistency"], kind="guard")
def test_a_run_certifies_and_the_rebuilt_fit_result_gives_the_same_kkt_w(virgil_chain, tmp_path):
    prob, obj = virgil_chain
    res = ao.run("newton_cg", obj, obj.flat(), budget_s=60.0, out=tmp_path, snap_every=2.0, cg_tol=1e-4)
    f, _ = ao.polish(obj, res.f, rounds=60, cg_tol=1e-8)
    ev = ac.Evaluator(obj, reference=f)
    rec = ev.evaluate(f)
    assert rec["certified"], (rec["tests"], rec["kkt_w"], rec["decrement"])
    ours = ev.evaluate(res.f)
    rep = ac.virgil_kkt(obj, res.f)
    assert rep["kkt_w"] == pytest.approx(ours["kkt_w"], rel=1e-3, abs=1e-9)  # the same statistic, through virgil's kkt_report
    assert rep["want_grow"] == pytest.approx(ours["want_grow"], abs=1e-3)
    assert np.isfinite(rep["band_limit"])  # reported by virgil, not gating here
    assert ac.virgil_kkt(obj, f)["kkt_w"] < 1e-4


@needs_newton_cg
@pytest.mark.validates("virgil.fitting.kkt_report", roots=["self-consistency"], kind="guard")
def test_the_production_hook_runs_c1_to_c6_with_the_signature_dsharp_fit_calls(virgil_chain, tmp_path, monkeypatch):
    """``certify(prob=, values=, data=, result=, out=)`` as ``dsharp_fit.py --certify alma_certify:certify`` calls it, on a namespace shaped like ``build_production_problem``'s."""
    import inspect
    import types

    prob, obj = virgil_chain
    assert list(inspect.signature(ac.certify).parameters) == ["prob", "values", "data", "result", "out"]
    ns = types.SimpleNamespace(npix=prob.npix, pixel_mas=prob.pixel_mas, scene=prob.scene, nuis=prob.nuisance, priors=prob.priors, init={"pixels": obj.flat().reshape(prob.npix, prob.npix) ** 0.5},
                               terms=[prob.term], regs=[], model=prob.model, lam=obj.weight, flux=prob.flux, offset_bound_mas=20.0, offset_bound_obs=None, offset_bound_requested=20.0)
    res = ao.run("newton_cg", obj, obj.flat(), budget_s=30.0, cg_tol=1e-4)
    f, _ = ao.polish(obj, res.f, rounds=60, cg_tol=1e-8)
    values = {"pixels": np.sqrt(f).reshape(prob.npix, prob.npix)}
    monkeypatch.setenv(ac.ENV_RUNNER_UP, "newton_cg")
    monkeypatch.setenv(ac.ENV_BUDGET, "15")
    rep = ac.certify(prob=ns, values=values, data=prob.data, result={"args": {"optimiser": "lbfgsb"}}, out=tmp_path)
    assert set(("C1", "C2", "C3", "C4", "C5", "C6", "certified", "runner_up")) <= set(rep)
    assert rep["C1"]["passed"] and rep["C2"]["passed"], (rep["C1"], rep["C2"])
    assert set(rep["C3"]["restarts"]) == {"image_gaussian", "nuisance_plus", "nuisance_minus"}
    assert rep["C4"]["optimiser"] == "newton_cg" and "image" in rep["C4"]
    assert "rel_diff" in rep["C5"], rep["C5"]  # the direct NUFFT re-score ran
    assert "at_bound" in rep["C6"], rep["C6"]
    assert rep["certified"] == all(rep[c]["passed"] for c in ("C1", "C2", "C3", "C4", "C5", "C6"))
    import json

    json.dumps(rep, default=float)  # JSON-able as dsharp_fit's result.json needs


@pytest.mark.validates("virgil.fitting.kkt_report", roots=["self-consistency"], kind="guard")
def test_kkt_w_matches_virgils_when_the_iterate_flux_differs_from_the_reference_flux(virgil_chain):
    _, obj = virgil_chain
    f = obj.flat() * (1.0 + 0.5 * np.random.default_rng(2).random(obj.n)) * 1.15  # total flux about 1.4 x the reference flux
    assert f.sum() / obj.flux > 1.3
    ours = ac.Evaluator(obj).evaluate(f)["kkt_w"]
    theirs = ac.virgil_kkt(obj, f)["kkt_w"]
    assert ours == pytest.approx(theirs, rel=1e-3)


# ---------------------------------------------------------------- second review: step rules, joint slices, nuisance safety


class CosNuisance(ao.Objective):
    """One nuisance with ``v(theta) = -cos(theta)``: indefinite (v'' < 0) for theta in (pi/2, 3pi/2), minimum at 0. The image does not enter."""

    def __init__(self, theta, lo=-np.inf, hi=np.inf):
        super().__init__(4, 1.0, 1.0)
        self.theta, self._b = np.array([float(theta)]), (np.array([lo]), np.array([hi]))

    def data_vg(self, f):
        return -float(np.cos(self.theta[0])), np.zeros(self.n)

    def hvp(self, v):
        return np.zeros_like(v)

    def set_theta(self, theta):
        self.theta = np.asarray(theta, float).copy()

    def theta_bounds(self):
        return self._b

    def nuisance_gh(self, f):
        return np.array([np.sin(self.theta[0])]), np.array([[np.cos(self.theta[0])]])


def test_the_nuisance_step_damps_to_positive_definite_and_does_not_climb():
    obj = CosNuisance(2.0)  # H = cos 2 < 0
    v0 = obj.data_vg(None)[0]
    ao.newton_nuisance(obj, np.ones(4))
    assert obj.data_vg(None)[0] < v0 and obj.theta[0] < 2.0


def test_the_nuisance_step_never_evaluates_outside_the_bounds():
    obj = CosNuisance(2.0, lo=1.99, hi=3.0)
    ao.newton_nuisance(obj, np.ones(4))
    assert 1.99 <= obj.theta[0] <= 3.0


def test_an_indefinite_nuisance_hessian_fails_the_nuisance_decrement():
    D, n = ac.nuisance_decrement(CosNuisance(2.0), np.ones(4))
    assert n == 1 and D == np.inf
    D, n = ac.nuisance_decrement(CosNuisance(0.3), np.ones(4))
    assert np.isfinite(D) and D > 0


def test_snapshots_after_the_budget_do_not_count_toward_certification():
    rows = [dict(certified=False, t=1.0, geq=1), dict(certified=True, t=2.0, geq=2), dict(certified=False, t=9.0, geq=3)]
    assert not ac.certify_series(rows)["certified"]
    assert ac.certify_series(rows, budget_s=5.0)["certified"]


def test_the_accelerated_mirror_makes_progress_when_the_entropy_dominates():
    obj, _ = toy(seed=2)
    obj.weight = 30 * WEIGHT  # the entropy gradient outweighs the data gradient: a restart test on the data gradient alone looped at k == 1 with no step
    res = ao.run("mirror_accel", obj, obj.flat() * (1 + 0.3 * np.cos(np.arange(obj.n))), budget_s=1.0)
    assert res.steps > 20


def test_the_mirror_step_comes_from_the_diagonal_of_the_curvature():
    obj, _ = toy(seed=2)
    assert float(obj.diag()[0]) < obj.lipschitz() / 10  # the l1-infinity constant is far smaller than lambda_max
    res_d = ao.run("mirror", obj, obj.flat(), budget_s=1.0)
    res_l = ao.run("mirror", obj, obj.flat(), budget_s=1.0, base="lambda")
    assert obj.value_grad(res_d.f)[0] < obj.value_grad(res_l.f)[0]


def test_the_softmax_control_has_a_free_flux(problem):
    obj, _, f_ref, ev = problem
    res = ao.run("softmax_lbfgs", obj, 0.5 * obj.flat(), budget_s=3.0)  # a start at the wrong flux
    assert res.f.sum() > 0.6 * FLUX and abs(res.f.sum() - f_ref.sum()) < 0.2 * FLUX
    assert ev.evaluate(res.f)["J_minus_Jstar"] < 1.0


@needs_newton_cg_for(name="lbfgsb_newton")
@pytest.mark.parametrize("name", ["lbfgsb_newton", "adam", "fista"])
def test_the_joint_slices_return_to_the_nuisance_step_and_end_inside_the_budget(name, monkeypatch, tmp_path):
    now = [0.0]
    tick, budget = 1e-3, 10.0

    def clock():
        # A fake clock, as in the slow-step test: on the wall clock the 0.1% slack (3 ms of 3 s) is within one slow iteration on a loaded runner (3.0039 s on CI).
        # The meter stops at the first check past the budget and a method reads the clock a few times per iteration, so a run ends 4 to 6 ticks late
        # (measured at a 3 s budget: lbfgsb_newton 4, adam 6, fista 5); with the budget at 10 s that is 6 ms, inside the unchanged 0.1% (10 ms) that certify_series allows.
        now[0] += tick
        return now[0]

    monkeypatch.setattr(time, "perf_counter", clock)  # the Newton-CG phase and virgil's solver read time.perf_counter themselves: one fake clock for all of them
    calls = []
    real = ao.newton_nuisance
    monkeypatch.setattr(ao, "newton_nuisance", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    obj, _ = toy(seed=7, gain=1.0, gain_true=1.15)
    res = ao.run(name, obj, obj.flat(), budget_s=budget, joint_rounds=6, out=tmp_path, snap_every=1.0, clock=clock)
    assert len(calls) >= 3, (name, len(calls))
    assert res.theta[0] != 1.0
    ticks = [s["t"] / tick for s in res.snapshots]
    assert all(abs(k - round(k)) < 1e-6 for k in ticks), (name, ticks)  # whole ticks only: no real seconds leaked in
    assert max(s["t"] for s in res.snapshots) <= budget * (1 + 1e-3)


@needs_newton_cg
@pytest.mark.parametrize("accel", [True, False])
def test_a_slow_nuisance_step_still_ends_the_joint_run_inside_the_budget(accel, monkeypatch, tmp_path):
    """The final plain Newton step after the loop is unmetered, so the loop must reserve for it: with a nuisance step costing 0.2 s of a 3 s budget (fake clock, so no timing noise), the last snapshot stays inside the budget."""
    now = [0.0]

    def clock():
        now[0] += 1e-3  # every meter call costs a little, so the image slices advance time too
        return now[0]

    real = ao.newton_nuisance

    def slow(*a, **k):
        now[0] += 0.2
        return real(*a, **k)

    monkeypatch.setattr(ao, "newton_nuisance", slow)
    obj, _ = toy(seed=7, gain=1.0, gain_true=1.15)
    res = ao.run("lbfgsb_newton", obj, obj.flat(), budget_s=3.0, joint_rounds=6, out=tmp_path, snap_every=0.3, clock=clock, accel=accel)
    assert max(s["t"] for s in res.snapshots) <= 3.0 * (1 + 1e-3)
    assert res.wall <= 3.0 * (1 + 1e-3)


def test_kkt_w_agrees_with_virgils_with_frozen_pixels_present(virgil_chain):
    _, obj = virgil_chain
    rng = np.random.default_rng(5)
    f = obj.flat() * (1.0 + 0.5 * rng.random(obj.n)) * 1.15
    f[::7] = f.max() * 1e-8  # pixels below FROZEN of the peak: n_low > 0, so the class residuals and want_grow are exercised
    rec = ac.Evaluator(obj).evaluate(f)
    theirs = ac.virgil_kkt(obj, f)
    assert rec["n_low"] > 0 and f.sum() != pytest.approx(obj.flux, rel=0.1)
    assert rec["kkt_w"] == pytest.approx(theirs["kkt_w"], rel=1e-3)
    # want_grow is not compared: virgil scales its tolerance by sqrt(peak/b) per pixel, ours is the flat plan §5.3 one, so the two flag different pixels by design


def test_prepared_data_follow_the_probe_exactly(virgil_chain, tmp_path):
    """``--probe``: weights rescaled by the probe's s^2, observations pre-aligned by its shifts, the probe's reference observation and fixed alpha (needs dsharp_fit.py, PR-A)."""
    import importlib.util
    import pathlib
    import types

    script = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "alma_optim_s2.py"
    if "def prepared_arrays" not in (script.parent / "dsharp_fit.py").read_text():
        pytest.skip("dsharp_fit.prepared_arrays (vv#293) is not in this tree")
    spec = importlib.util.spec_from_file_location("alma_optim_s2", script)
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)
    cols = toy_columns()
    for d in np.unique(cols["ddid"]):
        s = cols["ddid"] == d
        np.savez(tmp_path / f"ddid_{d:02d}.npz", **{k: (v[s] if k not in ("ddid", "obsid") else int(v[s][0])) for k, v in cols.items()})
    probe = dict(gate=dict(G1=True), offset_plan=dict(drop=[]), ref_obs=1, alpha=dict(alpha_fixed=2.0),
                 weights={str(d): dict(s2=2.0, per_bin=False, edges=[], s2_bins=[]) for d in range(4)}, shifts_mas={"0": [3.0, -2.0]})
    pj = tmp_path / "probe.json"
    import json

    pj.write_text(json.dumps(probe))
    args = types.SimpleNamespace(probe=str(pj), data=str(tmp_path), shat=None)
    data, ref, flux, alpha = drv.prepared_data(args)
    assert ref == 1 and alpha == 2.0 and flux > 0
    assert np.allclose(np.sort(np.asarray(data.weight)), np.sort(cols["weight"] / 2.0))
    assert np.asarray(data.vis).size == cols["vis"].size


@needs_newton_cg
@pytest.mark.validates("virgil.fitting.kkt_report", roots=["self-consistency"], kind="guard")
@pytest.mark.parametrize("method", ["newton_cg", "lbfgsb_newton"])
def test_the_production_optimiser_runs_to_the_stop_test_and_returns_values_for_the_driver(virgil_chain, method, monkeypatch):
    """``dsharp_fit``'s optimiser contract on a namespace shaped like ``build_production_problem``'s: warm start from ``init``, joint nuisances, ``why`` is ``converged`` only if certified."""
    import types

    prob, obj = virgil_chain
    ns = types.SimpleNamespace(npix=prob.npix, pixel_mas=prob.pixel_mas, scene=prob.scene, nuis=prob.nuisance, priors=prob.priors, init={"pixels": obj.flat().reshape(prob.npix, prob.npix) ** 0.5},
                               terms=[prob.term], regs=[], model=prob.model, lam=obj.weight, flux=prob.flux, offset_bound_mas=20.0, offset_bound_obs=None, offset_bound_requested=20.0)
    logs, rounds = [], []
    vals, info, traj, why = ac.production_optimiser(method, check_s=3.0)(ns, dict(ns.init), max_steps=20000, time_limit=40.0, log=logs.append, on_round=lambda *a: rounds.append(a))
    assert why == info["stop"] == "converged" and info["certified"], (info, logs[-2:])
    assert vals["pixels"].shape == (prob.npix, prob.npix) and np.all(vals["pixels"] > 0) and info["steps"] > 0 and rounds and logs
    f = np.asarray(vals["pixels"], float).ravel() ** 2
    assert ac.Evaluator(ac.production_objective(ns, vals)).evaluate(f)["certified"]  # the returned point passes the stop test on its own
    # a budget too short to certify is a failed rung, not a result: one slice runs and is evaluated (the polish, which could certify a cold start by itself, is stubbed out)
    monkeypatch.setattr(ao, "polish", lambda obj, f, **k: (f, 0))
    _, info2, _, why2 = ac.production_optimiser(method, check_s=1e-6)(ns, dict(ns.init), max_steps=20000, time_limit=1e-6, log=lambda *a: None, on_round=None)
    assert why2 == "budget" and not info2["certified"] and info2["record"] is not None


def _s2_driver():
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location("alma_optim_s2", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "alma_optim_s2.py")
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)
    return drv


def _scored(out, method, mult, t, certified=True, tier="B"):
    import json

    d = out / f"{tier}_{method}_w{mult}_flat"
    d.mkdir(parents=True)
    fin = dict(J_minus_Jstar=0.0, decrement_threshold=1.0)
    (d / "scores.json").write_text(json.dumps(dict(certified=certified, series=dict(t=t, geq=1), final=fin, image_vs_reference=0.0)))
    (d / "result.json").write_text(json.dumps(dict(tier=tier, method=method, weight_mult=mult, steps=1, reason="budget", peak_gpu_gb=1.0)))


def test_the_s3_gate_passes_only_when_the_production_method_wins_tier_b(tmp_path, capsys):
    """``gate`` is G2's tier-B verdict as an exit code: S3's first stage runs it, so a tier B that fails to certify the provisional pick (or is beaten by more than the 20% tie rule) stops S3."""
    drv = _s2_driver()
    gate = lambda out, m: drv.cmd_gate(type("A", (), dict(out=str(out), method=m)))  # noqa: E731
    ok = tmp_path / "ok"
    for m, t1, t30 in (("newton_cg", 100.0, 90.0), ("lbfgsb_newton", 270.0, 70.0), ("mirror_accel", 260.0, 90.0)):
        _scored(ok, m, 1, t1)
        _scored(ok, m, 30, t30)
    _scored(ok, "newton_cg", 1, 5.0, tier="A")  # tier A rows never enter
    gate(ok, "newton_cg")  # no exit: it holds
    with pytest.raises(SystemExit) as e:
        gate(ok, "lbfgsb_newton")
    assert e.value.code == 5
    bad = tmp_path / "bad"  # newton_cg fails to certify at w0 in tier B
    for m, t1, c1 in (("newton_cg", 100.0, False), ("lbfgsb_newton", 270.0, True)):
        _scored(bad, m, 1, t1, certified=c1)
        _scored(bad, m, 30, 80.0)
    with pytest.raises(SystemExit) as e:
        gate(bad, "newton_cg")
    cap = capsys.readouterr()
    assert e.value.code == 5 and "does NOT hold" in cap.err + cap.out
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit):
        gate(empty, "newton_cg")  # no tier B yet: S3 does not start


def _free_nuisance_problem():
    """The toy at 64^2 with gains and offsets both free (tier B): three nuisance values, the offsets' site shaped (n_free_obs, 2) as on the real data."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import virgil_bridge.alma as va
    import virgil_bridge.alma_lambda as vl

    import pathlib
    import tempfile

    cols, path = toy_columns(), pathlib.Path(tempfile.mkdtemp())
    for d in np.unique(cols["ddid"]):
        s = cols["ddid"] == d
        np.savez(path / f"ddid_{d:02d}.npz", **{k: (v[s] if k not in ("ddid", "obsid") else int(v[s][0])) for k, v in cols.items()})
    data = va.load_dir(path)
    ref, _ = vl.reference_obs(data)
    prob = ac.build_s2_problem(data, npix=NPIX, pixel_mas=PIX, flux=FLUX_JY, ref_obs=ref, gains=True, offsets=True, max_offset_mas=20.0)
    return path, prob, ac.VirgilObjective(prob, 20.0, free=tuple(prob.nuisance.defaults()))


@needs_newton_cg
@pytest.mark.validates("virgil.fitting.kkt_report", roots=["self-consistency"], kind="guard")
def test_the_free_nuisance_bounds_are_flat_per_value_and_every_joint_method_runs(virgil_chain):
    """Tier B crashed on OzSTAR in ``theta_bounds`` (the offsets' prior bound has shape (n_obs, 2), the slice is flat). The bounds must match ``theta``, and the three tier-B methods run joint."""
    _, prob, obj = _free_nuisance_problem()
    lo, hi = obj.theta_bounds()
    assert lo.shape == hi.shape == obj.theta.shape and obj.theta.size == 3 and obj._shapes["cal.offset"] == (1, 2)
    assert lo[0] == 1e-3 and np.isinf(hi[0]) and np.all(lo[1:] == -20.0) and np.all(hi[1:] == 20.0)
    for m in ("newton_cg", "lbfgsb_newton", "mirror_accel"):
        res = ao.run(m, obj, obj.flat(), budget_s=4.0, joint_rounds=2)
        assert res.reason == "budget" and res.theta.shape == (3,) and np.all(res.theta[1:] >= -20.0) and np.all(res.theta[1:] <= 20.0), (m, res.reason, res.theta)


@needs_newton_cg
@pytest.mark.validates("virgil.fitting.kkt_report", roots=["self-consistency"], kind="guard")
def test_tier_b_reference_run_score_and_summary_run_end_to_end_with_gains_and_offsets_free(virgil_chain, tmp_path, monkeypatch):
    """The driver's tier-B chain on the toy, as the cluster runs it: ``reference --tier B`` (two families polished jointly), a short ``run`` and its ``score`` for each of the three tier-B methods,
    then ``summary``. Budgets are seconds, so nothing certifies; the point is that no stage of the free-nuisance path raises and every stage writes what the next one reads."""
    path, _, _ = _free_nuisance_problem()
    drv = _s2_driver()
    monkeypatch.setattr(drv, "NPIX", NPIX)
    monkeypatch.setattr(drv, "PIXEL_MAS", PIX)
    common = ["--data", str(path), "--out", str(tmp_path), "--w0", "20", "--budget", "4", "--snap-every", "1"]
    drv.main(["reference", "--tier", "B", "--weight-mult", "30", *common])
    assert (tmp_path / "reference_B_w30.npz").exists()
    for m in ("newton_cg", "lbfgsb_newton", "mirror_accel"):
        name = f"B_{m}_w30_flat"
        drv.main(["run", "--tier", "B", "--method", m, "--weight-mult", "30", "--name", name, *common])
        drv.main(["score", "--tier", "B", "--run", name, "--weight-mult", "30", *common])
        assert (tmp_path / name / "scores.json").exists() and (tmp_path / name / "final.npz").exists()
    drv.main(["summary", "--out", str(tmp_path)])
    assert "B_newton_cg_w30_flat" in (tmp_path / "summary.md").read_text()


@needs_newton_cg
@pytest.mark.validates("virgil.fitting.kkt_report", roots=["self-consistency"], kind="guard")
def test_tier_b_reference_splits_per_family_resumes_and_combines(virgil_chain, tmp_path, monkeypatch):
    """The cluster's refb chain: one ``reference --methods m`` job per (weight, family) writes ``_fit.npz`` and ``_polished.npz`` (and nothing else of the reference); a family killed after its run
    warm-starts from ``_fit.npz``; a certified polished file is final; an uncertified one, or one with no ``certified`` key, is polished further (the polisher runs, ``rounds`` only grows, ``certified``
    is rewritten) and never refitted; a file at another weight is refused; ``--combine`` writes the reference record, with each family's pre-polish statistics, and refuses while a family is missing."""
    import virgil_bridge.alma_optim as aomod

    path, _, _ = _free_nuisance_problem()
    drv = _s2_driver()
    monkeypatch.setattr(drv, "NPIX", NPIX)
    monkeypatch.setattr(drv, "PIXEL_MAS", PIX)
    common = ["--data", str(path), "--out", str(tmp_path), "--w0", "20", "--budget", "4", "--snap-every", "1", "--tier", "B", "--weight-mult", "30"]
    nc, lb = tmp_path / "reference_B_w30_newton_cg_polished.npz", tmp_path / "reference_B_w30_lbfgsb_newton_polished.npz"
    drv.main(["reference", "--methods", "newton_cg", *common])
    assert nc.exists() and not (tmp_path / "reference_B_w30.json").exists()
    with pytest.raises(SystemExit, match="missing"):
        drv.main(["reference", "--combine", "--methods", "lbfgsb_newton,newton_cg", *common])

    def no_run(*a, **k):
        raise AssertionError("ao.run called: the family was refitted")

    nc.unlink()  # killed in the polish: only the run's end is left
    with monkeypatch.context() as mp:
        mp.setattr(aomod, "run", no_run)
        drv.main(["reference", "--methods", "newton_cg", *common])  # warm start from _fit.npz: no new run
    assert nc.exists()
    drv.main(["reference", "--methods", "lbfgsb_newton", *common])
    z = dict(np.load(lb))
    assert {"certified", "w", "rounds", "pre_J", "pre_D", "pre_nuisance_D"} <= set(z)
    polisher, stages = drv._polish_to_certificate, []

    def spy(*a, **k):
        stages.append(1)
        return polisher(*a, **k)

    def again(**changes):
        stages.clear()
        np.savez(lb, **{key: v for key, v in {**z, **changes}.items() if v is not None})
        with monkeypatch.context() as mp:
            mp.setattr(aomod, "run", no_run)
            mp.setattr(drv, "_polish_to_certificate", spy)
            drv.main(["reference", "--methods", "lbfgsb_newton", *common])
        return dict(np.load(lb))

    assert again(certified=True)["rounds"] == z["rounds"] and not stages  # certified: final, nothing run
    for changes in (dict(certified=False), dict(certified=None)):  # uncertified, and a file from before the flag
        new = again(**changes)
        assert len(stages) == 1 and "certified" in new and int(new["rounds"]) >= int(z["rounds"]) and new["pre_J"] == z["pre_J"], changes
    other = [a if a != "20" else "21" for a in common]  # another w0: the stored files are another objective's
    with pytest.raises(SystemExit, match="refusing"):
        drv.main(["reference", "--methods", "lbfgsb_newton", *other])
    with pytest.raises(SystemExit, match="refusing"):
        drv.main(["reference", "--combine", "--methods", "lbfgsb_newton,newton_cg", *other])
    try:
        drv.main(["reference", "--combine", "--methods", "lbfgsb_newton,newton_cg", *common])
    except SystemExit as e:  # the 4 s toy may not agree: the record is written either way
        assert "disagree" in str(e)
    import json

    rec = json.loads((tmp_path / "reference_B_w30.json").read_text())
    assert rec["methods"] == ["lbfgsb_newton", "newton_cg"] and "both_certified" in rec
    assert all("pre_D" in t["before_shared_polish"] for t in rec["family_tests"])


@needs_newton_cg
def test_tier_a_reference_stores_the_evaluators_verdict_and_a_certified_family_is_not_polished_again(virgil_chain, tmp_path, monkeypatch):
    """Tier A has no nuisances: its polished file carries the evaluator's verdict (not a constant False), and a rerun of a certified family neither refits nor polishes again."""
    import virgil_bridge.alma_optim as aomod

    path, _, _ = _free_nuisance_problem()
    drv = _s2_driver()
    monkeypatch.setattr(drv, "NPIX", NPIX)
    monkeypatch.setattr(drv, "PIXEL_MAS", PIX)
    common = ["--data", str(path), "--out", str(tmp_path), "--w0", "20", "--budget", "4", "--snap-every", "1", "--tier", "A", "--weight-mult", "30", "--methods", "newton_cg"]
    pf = tmp_path / "reference_A_w30_newton_cg_polished.npz"
    for verdict in (True, False):
        pf.unlink(missing_ok=True)
        with monkeypatch.context() as mp:
            real = ac.Evaluator.evaluate
            mp.setattr(ac.Evaluator, "evaluate", lambda self, f, theta=None, **k: dict(real(self, f, theta, **k), certified=verdict))
            drv.main(["reference", *common])
        assert bool(np.load(pf)["certified"]) is verdict
    pf.unlink()
    with monkeypatch.context() as mp:
        real = ac.Evaluator.evaluate
        mp.setattr(ac.Evaluator, "evaluate", lambda self, f, theta=None, **k: dict(real(self, f, theta, **k), certified=True))
        drv.main(["reference", *common])
    with monkeypatch.context() as mp:
        mp.setattr(aomod, "run", lambda *a, **k: pytest.fail("refitted"))
        mp.setattr(aomod, "polish", lambda *a, **k: pytest.fail("polished again"))
        drv.main(["reference", *common])



@needs_newton_cg
@pytest.mark.validates("virgil.fitting.kkt_report", roots=["self-consistency"], kind="guard")
def test_a_killed_tier_b_polish_keeps_its_finished_stages(virgil_chain, tmp_path, monkeypatch):
    """The driver saves ``_polished.npz`` after every stage: a job killed (here: an exception raised right after the first stage's ``on_stage`` call) leaves a loadable file with ``certified`` and
    ``rounds``, written atomically (no temp file left), and a rerun resumes from it without refitting. A wall-clock deadline stops a stage between its iterations."""
    import virgil_bridge.alma_optim as aomod

    path, _, _ = _free_nuisance_problem()
    drv = _s2_driver()
    monkeypatch.setattr(drv, "NPIX", NPIX)
    monkeypatch.setattr(drv, "PIXEL_MAS", PIX)
    common = ["--data", str(path), "--out", str(tmp_path), "--w0", "20", "--budget", "4", "--snap-every", "1", "--tier", "B", "--weight-mult", "30", "--methods", "newton_cg"]
    polisher = drv._polish_to_certificate

    def killed_after_first_stage(ao_, ac_, obj, f, budget_s, on_stage=None):
        def stop(f_, k_, rec):
            on_stage(f_, k_, rec)
            raise KeyboardInterrupt("killed after the first stage")

        return polisher(ao_, ac_, obj, f, budget_s, on_stage=stop)

    with monkeypatch.context() as mp:
        mp.setattr(drv, "_polish_to_certificate", killed_after_first_stage)
        with pytest.raises(KeyboardInterrupt):
            drv.main(["reference", *common])
    kept = tmp_path / "reference_B_w30_newton_cg_polished.npz"
    z = np.load(kept)
    assert {"certified", "rounds", "f", "theta", "w"} <= set(z.files) and int(z["rounds"]) >= 0  # the toy is already stationary after the run, so no Newton round is needed: the stage file is what counts
    assert not list(tmp_path.glob("*.tmp"))
    rounds = int(z["rounds"])
    if not bool(z["certified"]):  # the rerun resumes from the stage file and does not refit
        with monkeypatch.context() as mp:
            mp.setattr(aomod, "run", lambda *a, **k: pytest.fail("refitted"))
            drv.main(["reference", *common])
        assert int(np.load(kept)["rounds"]) >= rounds
    obj2, _ = toy(seed=3, gain=1.0, gain_true=1.15)
    f0, _ = ao.polish(obj2, obj2.flat(), rounds=2)
    f2, k2 = drv._alternate(ao, ac, obj2, f0, 1e-12, deadline=0.0)  # already past: polish and the iterations return at once
    assert k2 == 0 and np.array_equal(f2, f0)


def test_an_unconverged_alternation_never_returns_a_worse_nuisance_point_than_it_started_from(monkeypatch):
    drv = _s2_driver()
    obj, _ = toy(seed=3, gain=1.0, gain_true=1.15)
    f0, _ = ao.polish(obj, obj.flat(), rounds=100, cg_tol=1e-9)
    start = ac.nuisance_decrement(obj, f0)[0]
    monkeypatch.setattr(drv, "ALT_ITERS", 3)
    monkeypatch.setattr(ao.NuisanceAccel, "step", lambda self, o, f, max_steps=3: o.set_theta(o.theta * 3.0))  # a wild step every time
    f, _ = drv._alternate(ao, ac, obj, f0, 1e-14)
    assert ac.nuisance_decrement(obj, f)[0] <= start * (1 + 1e-9)


def test_polish_stops_on_the_decrement_tolerance(problem):
    """``decrement_tol`` ends the polish before the round cap, at an image whose Newton decrement is below it."""
    obj = problem[0]
    D0 = ac.newton_decrement(obj, obj.flat(), obj.value_grad(obj.flat())[1])[0]
    f, k = ao.polish(obj, obj.flat(), rounds=60, decrement_tol=1e-3 * D0)
    assert 0 < k < 60
    assert ac.newton_decrement(obj, f, obj.value_grad(f)[1])[0] < 1e-2 * D0


@pytest.mark.parametrize("gain_true", [1.0, 1.15])  # 1.15: the gain-flux degeneracy that plain alternation crawls along (nuisance decrement 0.5x per stage)
def test_the_tier_b_polish_runs_until_the_evaluator_certifies_it(monkeypatch, gain_true):
    """``_polish_to_certificate`` tightens its decrement target stage by stage and stops at the first certified point (the evaluator's own test), or at its budget with the record uncertified."""
    drv = _s2_driver()
    obj, _ = toy(seed=3, gain=1.0, gain_true=gain_true)
    f0, _ = ao.polish(obj, obj.flat(), rounds=2)  # nowhere near converged
    stages = []
    real = drv._alternate
    monkeypatch.setattr(drv, "_alternate", lambda ao_, ac_, o, f, tol, **kw: (stages.append(tol), real(ao_, ac_, o, f, tol, **kw))[1])
    f, k, rec = drv._polish_to_certificate(ao, ac, obj, f0, budget_s=1e9)
    assert rec["certified"] and stages[0] <= drv.AGREE_D
    assert all(b <= a for a, b in zip(stages, stages[1:]))
    stages.clear()
    f1, k1, rec1 = drv._polish_to_certificate(ao, ac, obj, f0, budget_s=0.0)  # no time: one stage, whatever it reached
    assert len(stages) == 1


@needs_newton_cg
def test_the_accelerated_joint_run_contracts_along_the_gain_flux_degeneracy_far_faster_than_the_plain_step(monkeypatch):
    """Tier B's runs crawled identically for every image method (job 22109278: J - J* 12576 -> 4660 over 10 slices, no run certified): the alternation of an image slice and a Newton nuisance step has a
    ratio near 1 along the gain-flux degeneracy. On the toy with a gain mismatch, the same 8 s run is at least 20x closer to the certified joint optimum in J with ``NuisanceAccel``, and the plain
    step's distance does not depend on the method (the crawl is the alternation's)."""
    drv = _s2_driver()
    obj, _ = toy(seed=3, gain=1.0, gain_true=1.15)
    f0, _ = ao.polish(obj, obj.flat(), rounds=100, cg_tol=1e-9)
    fs, _, rec = drv._polish_to_certificate(ao, ac, obj, f0, 1e9)
    assert rec["certified"]
    Js = obj.value_grad(fs)[0]

    ths = np.array(obj.theta, float)

    # a fake clock that ticks 1 ms a reading (as in the slice test above), so the budget is a fixed amount of work on any machine
    now = [0.0]

    def clock():
        now[0] += 1e-3
        return now[0]

    monkeypatch.setattr(time, "perf_counter", clock)  # virgil's Newton-CG reads time.perf_counter itself

    def gap(method, accel):
        o, _ = toy(seed=3, gain=1.0, gain_true=1.15)
        res = ao.run(method, o, o.flat(), budget_s=8.0, joint_rounds=20, accel=accel, clock=clock)
        o.set_theta(res.theta)
        return abs(o.value_grad(res.f)[0] - Js), float(np.max(np.abs(res.theta - ths)))

    (plain_J, plain_th), (fast_J, fast_th) = gap("lbfgsb_newton", False), gap("lbfgsb_newton", True)
    assert plain_J > 1.0 and fast_J < plain_J / 20, (plain_J, fast_J)  # |J - J*|: a point below the reference would not pass either
    assert fast_th < plain_th / 4, (plain_th, fast_th)  # and along the degeneracy itself: the nuisances, not only the (flat) value
    assert abs(gap("newton_cg", False)[0] / plain_J - 1) < 0.05  # method-independent: the alternation is the bottleneck


def test_nuisance_accel_restarts_on_a_longer_step_and_respects_the_bounds():
    class Obj:
        def __init__(self):
            self.theta = np.array([0.0, 0.0])

        def set_theta(self, t):
            self.theta = np.array(t, float)

        def theta_bounds(self):
            return np.array([-1.0, -1.0]), np.array([1.0, 1.0])

    o, acc = Obj(), ao.NuisanceAccel(m=3)
    steps = iter([np.array([0.5, 0.2])] * 6)
    real = ao.newton_nuisance
    try:
        ao.newton_nuisance = lambda obj, f, max_steps=3: obj.set_theta(obj.theta + next(steps) * 0.9 ** len(acc.hist))
        for _ in range(5):
            acc.step(o, None)
            assert np.all(np.abs(o.theta) <= 1.0)
        assert len(acc.hist) <= 4
        acc.hist = [(np.zeros(2), np.array([1e-6, 1e-6]))]
        ao.newton_nuisance = lambda obj, f, max_steps=3: obj.set_theta(obj.theta + 1.0)
        acc.step(o, None)
        assert len(acc.hist) == 1  # a step 10x longer than the shortest recent one: the history restarted
    finally:
        ao.newton_nuisance = real


@pytest.mark.validates("virgil.fitting.kkt_report", roots=["self-consistency"], kind="guard")
@pytest.mark.parametrize("chunk", [1, 2, 3, 100])
def test_the_chunked_nuisance_hessian_equals_the_dense_one(virgil_chain, chunk):
    """HD 163296 (npix 1028, many nuisances) asked for 73.6 GiB because ``jax.hessian`` vmaps every nuisance at once. The Hessian is now built a block of directions at a time; at any block size
    (1, 2, a non-divisor of the three nuisances, more than there are) it equals the dense ``jax.hessian`` and the gradient is unchanged."""
    import jax
    import jax.numpy as jnp

    _, prob, obj = _free_nuisance_problem()
    f = ao.polish(obj, obj.flat(), rounds=3)[0]
    obj.set_theta(obj.theta + 0.01 * np.arange(1, obj.theta.size + 1))  # off the default, so the Hessian is not trivial
    obj.nuisance_chunk = chunk
    g, h = obj.nuisance_gh(f)
    dense = np.asarray(jax.hessian(lambda th: 0.5 * obj.term.chi2_and_log_norm(_values(obj, jnp.asarray(f), th))[0])(jnp.asarray(obj.theta)), float)
    assert h.shape == dense.shape == (obj.theta.size,) * 2 and np.allclose(h, dense, rtol=1e-9, atol=1e-9 * np.abs(dense).max()), (h, dense)
    dense_g = np.asarray(jax.grad(lambda th: 0.5 * obj.term.chi2_and_log_norm(_values(obj, jnp.asarray(f), th))[0])(jnp.asarray(obj.theta)), float)
    assert g.shape == dense_g.shape and np.allclose(g, dense_g, rtol=1e-9, atol=1e-9 * np.abs(dense_g).max()), (g, dense_g)


def _values(obj, f, theta):
    import jax.numpy as jnp

    v = dict(obj._fixed)
    for k, a0, b0 in obj.layout:
        v[k] = theta[a0:b0].reshape(obj._shapes[k])
    v["pixels"] = jnp.sqrt(jnp.maximum(f, 1e-300)).reshape((obj.prob.npix, obj.prob.npix))
    return v


class _Box:
    """A joint objective stub: a convex quadratic data term in (gain, offset_x, offset_y) with a box on the offsets, the data minimum outside it in x (the tiny DSHARP disc: obs 1 sits 40 mas
    from the phase centre, the box is 20). ``theta`` is the nuisance block, as ``VirgilObjective``'s."""

    LO, HI = np.array([1e-3, -20.0, -20.0]), np.array([np.inf, 20.0, 20.0])
    H = np.array([[1e4, 0.0, 0.0], [0.0, 0.06, 0.01], [0.0, 0.01, 0.045]])
    STAR = np.array([1.1, 40.0, 14.0])

    def __init__(self, theta):
        self.theta = np.array(theta, float)

    def set_theta(self, t):
        self.theta = np.array(t, float)

    def theta_bounds(self):
        return self.LO, self.HI

    def nuisance_gh(self, f):
        return self.H @ (self.theta - self.STAR), self.H

    def data_vg(self, f):
        d = self.theta - self.STAR
        return 0.5 * d @ self.H @ d, None


def test_an_offset_pinned_at_the_box_wall_does_not_block_the_nuisance_test_or_the_other_nuisances():
    """The tiny DSHARP preflight (22372762-3, reproduced locally on main) never left w = 1e6: one offset sat on the 20 mas wall with its gradient pushing out (g = -1.9), so ``newton_nuisance``
    rejected every trial (each left the box), the other offset never moved (g = -0.4 there) and the nuisance decrement stayed at 32 against 5e-3. The wall coordinate is now held (the KKT
    active set) and the rest are solved."""
    obj = _Box([1.1, 20.0, 4.0])
    g, _ = obj.nuisance_gh(None)
    assert g[1] < 0 and g[2] < 0 and list(ao.active_set(obj.theta, g, *obj.theta_bounds())) == [False, True, False]
    D0, n = ac.nuisance_decrement(obj, None)
    assert n == 3 and D0 > 1.0  # the free offset is not stationary
    ao.newton_nuisance(obj, None)
    assert obj.theta[1] == 20.0  # held on the wall
    assert obj.theta[2] == pytest.approx(14.0 + (0.01 / 0.045) * 20.0, rel=1e-6)  # the free offset's conditional minimum given the wall value
    D, _ = ac.nuisance_decrement(obj, None)
    assert D < 1e-6 < D0


def test_the_active_set_needs_the_gradient_to_push_out_of_the_box():
    lo, hi = np.array([-20.0, -20.0, 1e-3]), np.array([20.0, 20.0, np.inf])
    theta = np.array([20.0, -20.0, 0.5])
    assert list(ao.active_set(theta, np.array([-1.0, 1.0, 1.0]), lo, hi)) == [True, True, False]  # at the walls, pushed out
    assert list(ao.active_set(theta, np.array([1.0, -1.0, 1.0]), lo, hi)) == [False, False, False]  # pushed back in: free
    assert not ao.active_set(theta, np.array([-1.0, 1.0, 1.0]), None, None).any()  # no bounds, nothing binds
