"""``alma_optim``'s Newton-CG on ``virgil.newton_cg``, on the 64^2 circulant toy (CPU): virgil's device CG and its trajectory against vv's host-numpy CG and polish, the Eisenstat-Walker forcing
term against the fixed tolerance (same MAP, certified, fewer CG iterations), the optional line search and float32 CG, and the certificate's decrement."""

import jax
import numpy as np
import pytest
from _newton_cg_guard import needs_newton_cg

import virgil_bridge.alma_certify as ac
import virgil_bridge.alma_optim as ao
from test_alma_optim_certify import toy

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.validates("virgil_bridge.alma_optim", roots=["self-consistency"], kind="guard")


@pytest.fixture(scope="module")
def problem():
    obj, _ = toy()
    f_ref, _ = ao.polish(obj, obj.flat(), rounds=100, cg_tol=1e-9, cg_device=False)
    return obj, f_ref, ac.Evaluator(obj, reference=f_ref)


@needs_newton_cg
@pytest.mark.validates("virgil.newton_cg", roots=["mathematics"], kind="check")
@pytest.mark.parametrize("gain", [None, 1.3])
def test_the_device_cg_matches_the_numpy_cg(gain):
    obj, _ = toy(gain=gain)
    f = obj.flat() * np.exp(0.3 * np.random.default_rng(5).standard_normal(obj.n))
    g = obj.value_grad(f)[1]
    d_host, k_host, ok_host, _ = ao.newton_cg_solve(obj, f, g, 1e-12, 500, device=False)
    d_dev, k_dev, ok_dev, rel = ao.newton_cg_solve(obj, f, g, 1e-12, 500, device=True)
    assert ok_host and ok_dev and rel < 1e-12
    assert abs(k_host - k_dev) <= 1
    assert np.max(np.abs(d_host - d_dev)) / np.max(np.abs(d_host)) < 1e-10


@needs_newton_cg
def test_the_device_cg_reports_a_missed_tolerance():
    obj, _ = toy()
    f = obj.flat()
    _, k, ok, rel = ao.newton_cg_solve(obj, f, obj.value_grad(f)[1], 1e-14, 2, device=True)
    assert k == 2 and not ok and rel > 1e-14


@needs_newton_cg
@pytest.mark.validates("virgil.newton_cg", roots=["mathematics"], kind="check")
def test_the_forcing_term_is_loose_early_and_floored_late():
    ft = ao.ForcingTerm("ew", floor=1e-3)
    etas = [ft.next(b) for b in (1.0, 0.9, 0.5, 1e-2, 1e-4, 1e-8, 1e-12)]
    assert etas[0] == 0.5 and max(etas) <= 0.5 and min(etas) >= 1e-3
    assert etas[-1] == 1e-3
    ft = ao.ForcingTerm("ew", floor=1e-3)  # a sharp drop: raw 0.9 * 0.01 = 0.009 is held at the safeguard 0.9 * 0.5^2 = 0.225; at step 3 the safeguard (0.0456) is below 0.1, so off
    assert [ft.next(b) for b in (1.0, 0.1, 0.01)] == pytest.approx([0.5, 0.225, 0.009])
    ft = ao.ForcingTerm("ew", floor=1e-3)  # pins gamma, alpha, the safeguard on (0.225 > 0.1) and off (0.0456 <= 0.1), and the floor
    assert [ft.next(b) for b in (1.0, 0.1, 1e-3)] == pytest.approx([0.5, 0.225, 1e-3])
    fixed = ao.ForcingTerm("fixed", floor=1e-3)
    assert {fixed.next(b) for b in (1.0, 1e-4)} == {1e-3}
    with pytest.raises(ValueError):
        ao.ForcingTerm("nope")


def _run(obj, steps, **opts):
    return ao.run("newton_cg", obj, obj.flat(), budget_s=60.0, max_steps=steps, **opts)


@needs_newton_cg
@pytest.mark.validates("virgil.newton_cg", roots=["mathematics"], kind="check")
def test_the_adaptive_run_reaches_the_same_map_and_certifies_with_fewer_cg_iterations(problem):
    obj, f_ref, ev = problem
    steps = 25
    old = _run(obj, steps, cg_forcing="fixed")
    new = _run(obj, steps, cg_forcing="ew")
    for res in (old, new):
        assert res.capped and res.steps == steps
        assert np.sqrt(np.mean((res.f - f_ref) ** 2)) / f_ref.max() < 1e-6
        assert ev.evaluate(res.f)["certified"]
    assert new.hvps < old.hvps, (new.hvps, old.hvps)
    print(f"CG iterations over {steps} Newton steps: fixed {old.hvps}, adaptive {new.hvps}")


@needs_newton_cg
def test_the_old_cg_device_option_is_still_accepted(problem):
    obj, _, _ = problem
    assert _run(obj, 1, cg_device=False).steps == 1  # accepted and ignored (the CG is virgil's, on the device); no agreement is claimed


@needs_newton_cg
@pytest.mark.validates("virgil.newton_cg", roots=["mathematics"], kind="check")
def test_a_fixed_tolerance_run_follows_the_host_polish_step_for_step(problem):
    obj, _, _ = problem
    run = _run(obj, 6, cg_forcing="fixed", cg_tol=1e-3)
    f_host, _ = ao.polish(obj, obj.flat(), rounds=6, cg_tol=1e-3, cg_device=False)  # vv's own numpy CG and line search
    assert np.max(np.abs(run.f - f_host) / f_host) < 1e-4


@needs_newton_cg
@pytest.mark.validates("virgil.newton_cg", roots=["mathematics"], kind="check")
def test_virgils_certificate_agrees_with_the_host_newton_decrement(problem):
    import jax.numpy as jnp
    from virgil.newton_cg import newton_certificate

    obj, _, _ = problem
    f = obj.flat() * np.exp(0.2 * np.random.default_rng(3).standard_normal(obj.n))
    theta = jnp.asarray(np.asarray(obj.theta, float))
    cert = newton_certificate(lambda x: obj.vg_jax(x, theta), lambda v: obj.hvp_jax(v, theta), f, weight=obj.weight, flux=obj.flux, prior_level=obj.q, rtol=1e-10, maxit=2000, hessian_diag=obj.diag(), dtol=1e-8)
    g = obj.value_grad(f)[1]
    D, info = ac.newton_decrement(obj, f, g, rtol=1e-10, maxit=2000)
    # cert["converged"] is a verdict against dtol since virgil e5753f2; here only the CG solve has to have converged, as before
    assert cert["rel_residual"] <= 1e-10 and info["converged"]
    assert cert["decrement"] > 100.0 and cert["converged"] is False  # far from the minimum: hundreds of nats against dtol
    assert cert["decrement"] == pytest.approx(D, rel=1e-6) and cert["grad_inf"] == pytest.approx(np.max(np.abs(g)), rel=1e-10)


@needs_newton_cg
@pytest.mark.validates("virgil.newton_cg", roots=["mathematics"], kind="check")
@pytest.mark.parametrize("opts", [dict(line_search="quadratic"), dict(cg_precision="float32"), dict(line_search="quadratic", cg_precision="float32")])
def test_the_virgil_speed_ups_reach_the_same_map_and_certify(problem, opts):
    obj, f_ref, ev = problem
    res = _run(obj, 40, **opts)
    assert np.sqrt(np.mean((res.f - f_ref) ** 2)) / f_ref.max() < 1e-6
    assert ev.evaluate(res.f)["certified"]


@needs_newton_cg
@pytest.mark.parametrize("refresh", [5, 3])
def test_the_quadratic_line_search_spends_a_value_and_gradient_call_only_per_refresh(problem, refresh):
    obj, _, _ = problem
    exact, quad = _run(obj, 10), _run(obj, 10, line_search="quadratic", refresh=refresh)
    assert quad.grads == 2 + 10 // refresh  # the start, one exact refresh per `refresh` accepted steps, and the closing evaluation
    assert exact.grads > quad.grads


@needs_newton_cg
def test_the_meter_counts_the_solvers_products_and_snapshots(problem, tmp_path):
    obj, _, _ = problem
    res = ao.run("newton_cg", obj, obj.flat(), budget_s=60.0, max_steps=6, out=tmp_path, snap_every=0.0)
    assert res.steps == 6 and res.hvps > 0 and res.grads > 0 and res.geq == res.grads + 2 * res.hvps
    assert len(res.trace) == 6 and res.snapshots
    for snap in res.snapshots:
        z = np.load(snap["path"])
        assert z["geq"] == z["grads"] + 2 * z["hvps"] and z["geq"] <= res.geq


@needs_newton_cg
def test_float32_cg_needs_a_low_precision_product():
    obj, _ = toy()

    class Plain:
        def __getattr__(self, name):
            if name == "hvp_lowprec_jax":
                raise AttributeError(name)
            return getattr(obj, name)

    with pytest.raises(TypeError, match="hvp_lowprec_jax"):
        ao.run("newton_cg", Plain(), obj.flat(), budget_s=5.0, max_steps=1, cg_precision="float32")


class _Negative(ao.CirculantObjective):
    def hvp(self, v):
        return -super().hvp(v)

    def hvp_jax(self, v, theta):
        return -super().hvp_jax(v, theta)


@needs_newton_cg
def test_non_positive_curvature_fails_the_solve_on_both_paths():
    base, _ = toy()
    obj = _Negative(base.shape, base.spectrum, base.r, base.flux, base.weight)
    f = obj.flat()
    g = obj.value_grad(f)[1]
    for device in (False, True):
        _, k, ok, _ = ao.newton_cg_solve(obj, f, g, 1e-8, 50, device=device)
        assert not ok and k == 1


def test_an_objective_without_hvp_jax_uses_the_host_path():
    obj, _ = toy()

    class Plain:
        def __getattr__(self, name):
            if name == "hvp_jax":
                raise AttributeError(name)
            return getattr(obj, name)

    plain = Plain()
    f = obj.flat()
    g = obj.value_grad(f)[1]
    assert not ao._device_cg_ok(plain)
    assert ao.newton_cg_solve(plain, f, g, 1e-8, 200, device=True)[2]


@needs_newton_cg
@pytest.mark.validates("virgil.newton_cg", roots=["mathematics"], kind="check")
def test_the_device_cg_follows_a_changed_weight(problem):
    obj, _, _ = problem
    f = obj.flat()
    g = obj.value_grad(f)[1]
    ao.newton_cg_solve(obj, f, g, 1e-10, 200, device=True)  # compile at the old weight
    w = obj.weight
    try:
        obj.weight = 0.5 * w
        d_host = ao.newton_cg_solve(obj, f, g, 1e-12, 500, device=False)[0]
        d_dev = ao.newton_cg_solve(obj, f, g, 1e-12, 500, device=True)[0]
    finally:
        obj.weight = w
    assert np.max(np.abs(d_host - d_dev)) / np.max(np.abs(d_host)) < 1e-9


def test_optimiser_options_are_laid_over_the_tuned_settings():
    assert ac.tuned_options("lbfgsb_newton", '{"line_search": "quadratic"}') == dict(phase1=0.1, cg_tol=1e-2, line_search="quadratic")
    assert ac.tuned_options("newton_cg", "{}") == ac.TUNED["newton_cg"] and ac.tuned_options("newton_cg") == ac.TUNED["newton_cg"]
    with pytest.raises(ValueError, match="JSON object"):
        ac.tuned_options("newton_cg", "[1]")


@needs_newton_cg
def test_joint_slices_share_one_compile_and_one_forcing_history():
    traces = []

    def traced(rounds):
        obj, _ = toy(gain=1.3)
        real = obj.vg_jax
        obj.vg_jax = lambda f, theta: (traces.append(rounds), real(f, theta))[1]  # python runs only when jax traces
        res = ao.run("newton_cg", obj, obj.flat(), budget_s=6.0, joint_rounds=rounds)
        return res, traces.count(rounds)

    r4, n4 = traced(4)
    r12, n12 = traced(12)
    assert n4 == n12 and n12 <= 3  # the nuisances are traced context: more slices, no more traces (a closure per slice traced once per slice)
    assert r12.steps > 0
