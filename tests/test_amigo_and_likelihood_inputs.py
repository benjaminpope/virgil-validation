"""AMIGO mixed-DISCO records and the basic likelihood calls (design/trust_specs/tc16a_amigo_likelihood.md).

Five virgil functions that many others depend on, on the things ``test_amigo_records.py`` leaves out:

* **A**, records with non-zero coefficients and unequal sigmas: what ``OIData`` stores, the log likelihood of a binary and of a
  resolved disk with everything on defaults, and each inconsistent record that must be refused;
* **B**, ``inflated_errors``: each term, ``where``, extra observables, projected data;
* **C**, ``build_model``: dotted paths into a nested scene, class and template, unequal numbers of names and values;
* **D**, ``loglike``: the absolute value on squared visibilities, error terms as options, ``reject_unphysical``.

Visibilities, projections, inflated errors and Gaussian log densities are a blind reference
(``_amigo_likelihood_reference.py``, written from the TC16a reference specification alone). Every expected number here comes
from it or from the inputs; the tolerances are rounding bounds on the reference's numbers (see ``loglike_bound``).

The controls put each wrong version the spec lists into virgil, as a wrapper round the real function, and require the check
named for it to fail.

Not covered: phases in ``loglike``; a ``wavelength_m`` that cannot be used (NaN, zero, negative, wrong shape), which passes validation.
"""

import ast
import functools
import pathlib
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import _amigo_likelihood_reference as reference
import virgil.amigo
import virgil.likelihood
import virgil.models as vm
import virgil.oidata
from evidence.plugin import record
from virgil.oidata import OIData

pytestmark = pytest.mark.x64


MAS = np.pi / 180 / 3600 / 1000
WAVEL = 4.3e-6
N_UV, N_MODES = 20, 30
EPS = 2.2e-16
SAFETY = 4
N_V = 100  # operations in one complex visibility: phase 10, exponential and flux sum 10, a disk's Bessel routine at most 80
ERROR_RTOL = 40 * EPS  # an inflated error is at most 10 operations


# --------------------------------------------------------------- rounding bounds


def visibility_bound(u, v, components):
    """``4 N_V eps (1 + Phi)``, Phi the largest phase (radians) of any component."""
    phi = max(np.max(np.abs(2 * np.pi * (u * c["east"] + v * c["north"]) * MAS / WAVEL)) for c in components)
    return SAFETY * N_V * EPS * (1 + phi)


def projected_model(rec, components):
    """The reference's model of a record's coefficients and the rounding bound of each."""
    u, v = rec["u"], rec["v"]
    vis = reference.visibility(components, -u, -v, rec["wavelength_m"])
    a, p = rec["disco_logamp_model_operator"], rec["disco_phase_model_operator"]
    model = reference.projected_prediction(a, p, vis)
    bound = (np.abs(a) + np.abs(p)) @ (visibility_bound(u, v, components) / np.abs(vis))
    terms = np.abs(a * np.log(np.abs(vis))).sum(1) + np.abs(p * np.angle(vis)).sum(1)
    return model, bound + 2 * SAFETY * u.size * EPS * terms


def loglike_bound(y, model, model_bound, sigma):
    """Rounding of a Gaussian log density: of the residuals, then of the three sums, on the sum of their absolute terms (so that
    cancellation between them is allowed for). 20 covers the operations of an inflated error."""
    r = (model - y) / sigma
    n = y.size
    residuals = np.sum(np.abs(r) * (model_bound + SAFETY * EPS * (np.abs(model) + np.abs(y))) / sigma)
    sums = np.sum(r**2) / 2 + np.sum(np.abs(np.log(sigma))) + n * np.log(2 * np.pi) / 2
    return residuals + SAFETY * (n + 20) * EPS * sums


def assert_close_loglike(got, expected, bound):
    ratio = abs(float(got) - expected) / bound
    assert ratio <= 1, f"log likelihood {float(got)!r}, expected {expected!r}: {ratio:.3g} times the rounding bound {bound:.3g}"
    return ratio


# --------------------------------------------------------------- scenes and records


def binary_components(dra, ddec, flux):
    return [{"flux": 1.0, "east": 0.0, "north": 0.0}, {"flux": flux, "east": dra, "north": ddec}]


def draw_scene(kind, rng):
    """``(template, names, values, components)``. The bounds keep |V| well above zero and arg V away from the cut."""
    if kind == "binary":
        dra, ddec = rng.uniform(-200, 200, 2)
        flux = rng.uniform(0.1, 0.6)
        return vm.BinaryModelCartesian(1.0, 1.0, 0.5), ["dra", "ddec", "flux"], [dra, ddec, flux], binary_components(dra, ddec, flux)
    diam = rng.uniform(20, 60)
    dra, ddec = rng.uniform(-30, 30, 2)
    disk = [{"flux": 1.0, "east": dra, "north": ddec, "diameter": diam}]
    return vm.UniformDisk(diam=1.0), ["diam", "dra", "ddec"], [diam, dra, ddec], disk


def make_record(seed):
    rng = np.random.default_rng(seed)
    return {
        "u": rng.uniform(-6, 6, N_UV),
        "v": rng.uniform(-6, 6, N_UV),
        "wavelength_m": WAVEL,
        "disco_coefficients": rng.uniform(0.1, 1.0, N_MODES) * rng.choice([-1.0, 1.0], N_MODES),
        "disco_sigma": 0.05 + np.cumsum(rng.uniform(0.005, 0.02, N_MODES)),
        "disco_logamp_model_operator": rng.normal(size=(N_MODES, N_UV)) / np.sqrt(N_UV),
        "disco_phase_model_operator": rng.normal(size=(N_MODES, N_UV)) / np.sqrt(N_UV),
    }


# =============================================================== A. AMIGO records


def check_a1():
    rec = make_record(11)
    values, errors = (np.asarray(x) for x in OIData(rec).flatten_data())
    fields = virgil.amigo.mixed_disco_fields(rec)
    for got_values, got_errors in [(values, errors), (np.asarray(fields["vis"]), np.asarray(fields["d_vis"]))]:
        np.testing.assert_array_equal(got_values, rec["disco_coefficients"])
        np.testing.assert_array_equal(got_errors, rec["disco_sigma"])


def check_a2(kind):
    """The likelihood and the visibility channel over three scenes; the likelihood's worst difference in units of its bound."""
    rec = make_record(12)
    data = OIData(rec)
    rng = np.random.default_rng(13)
    worst = 0.0
    for _ in range(3):
        template, names, values, components = draw_scene(kind, rng)
        got = virgil.likelihood.loglike(np.array(values), names, template, data)
        model, model_bound = projected_model(rec, components)
        bound = loglike_bound(rec["disco_coefficients"], model, model_bound, rec["disco_sigma"])
        worst = max(worst, assert_close_loglike(got, reference.mixed_record_loglike(rec, components), bound))
        # A record's visibility channel is log-amplitude: ``to_vis`` is A_logamp ln|V|, without the phase half of the model.
        vis = reference.visibility(components, -rec["u"], -rec["v"], WAVEL)
        operator = rec["disco_logamp_model_operator"]
        expected = reference.projected_prediction(operator, np.zeros_like(operator), vis)
        assert np.all(np.abs(np.asarray(data.to_vis(jnp.asarray(vis))) - expected) <= model_bound)
    return worst


@pytest.mark.validates("virgil.amigo.mixed_disco_fields", roots=["mathematics"])
def test_the_stored_vector_and_errors_are_the_record_s_in_order():
    check_a1()


@pytest.mark.parametrize("kind", ["binary", "disk"])
@pytest.mark.validates("virgil.amigo.mixed_disco_fields", "virgil.likelihood.loglike", roots=["mathematics"], headline="difference_over_bound")
def test_the_log_likelihood_of_a_record_is_the_full_gaussian_density(kind):
    record("difference_over_bound", check_a2(kind))


def _without(name):
    return lambda rec: {k: v for k, v in rec.items() if k != name}


def _with(name, change):
    return lambda rec: dict(rec, **{name: change(rec[name])})


def _poke(index, value):
    def change(array):
        out = np.array(array, dtype=float)
        out[index] = value
        return out

    return change


def _covariance(change):
    return lambda rec: dict(rec, disco_covariance=change(np.diag(rec["disco_sigma"] ** 2)))


def _swapped(sigma):
    out = sigma.copy()
    out[[3, 4]] = out[[4, 3]]
    return out


def _off_diagonal(correlation):
    """A correlation between the first two modes."""

    def change(covariance):
        out = covariance.copy()
        out[0, 1] = out[1, 0] = correlation * np.sqrt(out[0, 0] * out[1, 1])
        return out

    return change


def _uv_as_matrices(rec):
    return dict(rec, u=rec["u"].reshape(4, -1), v=rec["v"].reshape(4, -1))


def _unlike_sigma(covariance):
    out = covariance.copy()
    out[2, 2] *= 1.5
    return out


REQUIRED = ("u", "v", "wavelength_m", "disco_coefficients", "disco_sigma", "disco_logamp_model_operator", "disco_phase_model_operator")
OPERATOR_SHAPE = "operators have inconsistent shapes"
NOT_FINITE = "must be finite"
UNORDERED = "ordered by increasing"
UNLIKE_SIGMA = "diagonal does not match"

# name: (alteration of a valid record, exception, fragment of the message that shows which check fired)
REFUSALS = {
    **{f"missing-{name}": (_without(name), KeyError, re.escape(f"missing fields: ['{name}']")) for name in REQUIRED},
    "u-v-lengths": (_with("v", lambda v: v[:-1]), ValueError, "u and v must be matching"),
    "u-v-not-vectors": (_uv_as_matrices, ValueError, "u and v must be matching"),
    "coefficients-empty": (_with("disco_coefficients", lambda c: c[:0]), ValueError, "non-empty vector"),
    "coefficients-not-a-vector": (_with("disco_coefficients", lambda c: c[:, None]), ValueError, "non-empty vector"),
    "sigma-shape": (_with("disco_sigma", lambda s: s[:-1]), ValueError, "matching shapes"),
    "logamp-operator-shape": (_with("disco_logamp_model_operator", lambda a: a[:, :-1]), ValueError, OPERATOR_SHAPE),
    "phase-operator-shape": (_with("disco_phase_model_operator", lambda p: p[:-1]), ValueError, OPERATOR_SHAPE),
    "nan-u": (_with("u", _poke(1, np.nan)), ValueError, NOT_FINITE),
    "nan-v": (_with("v", _poke(1, np.nan)), ValueError, NOT_FINITE),
    "nan-coefficients": (_with("disco_coefficients", _poke(1, np.nan)), ValueError, NOT_FINITE),
    "nan-sigma": (_with("disco_sigma", _poke(1, np.nan)), ValueError, NOT_FINITE),
    "nan-logamp-operator": (_with("disco_logamp_model_operator", _poke((1, 2), np.nan)), ValueError, NOT_FINITE),
    "nan-phase-operator": (_with("disco_phase_model_operator", _poke((1, 2), np.nan)), ValueError, NOT_FINITE),
    "infinite-u": (_with("u", _poke(1, np.inf)), ValueError, NOT_FINITE),
    "infinite-v": (_with("v", _poke(1, -np.inf)), ValueError, NOT_FINITE),
    "infinite-coefficients": (_with("disco_coefficients", _poke(1, -np.inf)), ValueError, NOT_FINITE),
    "infinite-sigma": (_with("disco_sigma", _poke(-1, np.inf)), ValueError, NOT_FINITE),  # the last: positive and in order
    "infinite-logamp-operator": (_with("disco_logamp_model_operator", _poke((1, 2), np.inf)), ValueError, NOT_FINITE),
    "infinite-phase-operator": (_with("disco_phase_model_operator", _poke((1, 2), -np.inf)), ValueError, NOT_FINITE),
    "infinite-covariance": (_covariance(_poke((0, 1), np.inf)), ValueError, NOT_FINITE),
    "zero-sigma": (_with("disco_sigma", _poke(0, 0.0)), ValueError, "must be positive"),
    "negative-sigma": (_with("disco_sigma", _poke(0, -0.05)), ValueError, "must be positive"),
    "sigma-out-of-order": (_with("disco_sigma", _swapped), ValueError, UNORDERED),
    "covariance-shape": (_covariance(lambda c: c[:-1, :-1]), ValueError, "covariance has inconsistent shape"),
    "covariance-not-finite": (_covariance(_poke((0, 1), np.nan)), ValueError, NOT_FINITE),
    "covariance-not-diagonal": (_covariance(_off_diagonal(0.1)), ValueError, "not diagonal"),
    "covariance-negative-off-diagonal": (_covariance(_off_diagonal(-0.1)), ValueError, "not diagonal"),
    "covariance-unlike-sigma": (_covariance(_unlike_sigma), ValueError, UNLIKE_SIGMA),
}


def check_a3(case):
    alter, exception, message = REFUSALS[case]
    bad = alter(make_record(14))
    with pytest.raises(exception, match=message):
        virgil.amigo.validate_mixed_disco_record(bad)
    with pytest.raises(exception, match=message):
        virgil.amigo.mixed_disco_fields(bad)


@pytest.mark.parametrize("case", list(REFUSALS))
@pytest.mark.validates("virgil.amigo.validate_mixed_disco_record", roots=["self-consistency"])
def test_an_inconsistent_record_is_refused(case):
    check_a3(case)


@pytest.mark.validates("virgil.amigo.validate_mixed_disco_record", roots=["self-consistency"])
def test_a_consistent_record_is_accepted_with_or_without_its_covariance():
    rec = make_record(14)
    for good in (rec, dict(rec, disco_covariance=np.diag(rec["disco_sigma"] ** 2))):
        virgil.amigo.validate_mixed_disco_record(good)
        OIData(good)


# =============================================================== B. inflated_errors

TERMS = {"vis_error_rel": 0.3, "phi_error": 0.05, "vis_scale": 1.7, "phi_scale": 2.3, "vis_error": 0.04}
CASES = {**{name: {name: value} for name, value in TERMS.items()}, "all": TERMS}


def split_data():
    """V² and absolute phases, and a model vector far from them: |prediction| - |data| >= 0.2 on every visibility, both with
    negative values."""
    rng = np.random.default_rng(21)
    n = 12
    sign = np.where(np.arange(n) % 2, 1.0, -1.0)
    arrays = {
        "u": rng.uniform(-6, 6, n),
        "v": rng.uniform(-6, 6, n),
        "wavel": WAVEL,
        "vis": rng.uniform(0.1, 0.4, n) * np.where(np.arange(n) < 3, -1.0, 1.0),
        "d_vis": rng.uniform(0.01, 0.05, n),
        "phi": rng.uniform(-1, 1, n),
        "d_phi": rng.uniform(0.01, 0.1, n),
        "cp_flag": False,
    }
    prediction = np.concatenate([rng.uniform(0.6, 1.0, n) * sign, rng.uniform(-1, 1, n)])
    return arrays, prediction


def expected_errors(arrays, relative_to, terms, combine="quadrature"):
    """The reference's inflated errors, ``relative_to`` being what ``vis_error_rel`` is a fraction of."""
    n = arrays["d_vis"].size
    vis = reference.inflate(
        arrays["d_vis"], relative_to[:n], terms.get("vis_scale"), terms.get("vis_error"), terms.get("vis_error_rel"), combine
    )
    phi = reference.inflate(arrays["d_phi"], None, terms.get("phi_scale"), terms.get("phi_error"), None, combine)
    return np.concatenate([vis, phi])


def check_b1(case):
    arrays, prediction = split_data()
    got = virgil.likelihood.inflated_errors(OIData(arrays), prediction, **CASES[case])
    np.testing.assert_allclose(np.asarray(got), expected_errors(arrays, prediction, CASES[case]), rtol=ERROR_RTOL, atol=0)


def check_b2():
    arrays, prediction = split_data()
    data = OIData(arrays)
    terms = {"vis_error_rel": TERMS["vis_error_rel"]}
    observed = np.concatenate([arrays["vis"], arrays["phi"]])
    of_model = expected_errors(arrays, prediction, terms)
    of_data = expected_errors(arrays, observed, terms)
    n = arrays["vis"].size
    assert np.min(np.abs(of_model[:n] / of_data[:n] - 1)) > 0.01  # the premise: the two choices are far apart
    assert np.any(prediction[:n] < 0) and np.any(arrays["vis"] < 0)
    for where, expected in [({}, of_model), ({"where": "model"}, of_model), ({"where": "data"}, of_data)]:
        got = virgil.likelihood.inflated_errors(data, prediction, **terms, **where)
        np.testing.assert_allclose(np.asarray(got), expected, rtol=ERROR_RTOL, atol=0)
    # In quadrature the sign of the prediction cannot show; under "max", a term taken without |.| would lose to sigma.
    largest = reference.inflate(arrays["d_vis"], prediction[:n], None, None, terms["vis_error_rel"], "max")
    negative = prediction[:n] < 0
    assert np.all(largest[negative] > arrays["d_vis"][negative])  # the premise: the relative term wins there
    got = virgil.likelihood.inflated_errors(data, prediction, combine="max", **terms)
    np.testing.assert_allclose(np.asarray(got), np.concatenate([largest, arrays["d_phi"]]), rtol=ERROR_RTOL, atol=0)


def check_b5():
    """``combine="max"`` with all five terms, sized so that each of them is the largest somewhere."""
    arrays, _ = split_data()
    n = arrays["d_vis"].size
    arrays.update(d_vis=np.linspace(0.01, 0.05, n), d_phi=np.linspace(0.01, 0.1, n))
    prediction = np.concatenate([np.tile([0.6, -1.0, -0.6, 1.0], n // 4), np.zeros(n)])
    terms = dict(TERMS, vis_error_rel=0.05)
    vis_terms = [terms["vis_scale"] * arrays["d_vis"], np.full(n, terms["vis_error"]), terms["vis_error_rel"] * np.abs(prediction[:n])]
    phi_terms = [terms["phi_scale"] * arrays["d_phi"], np.full(n, terms["phi_error"])]
    assert set(np.argmax(vis_terms, axis=0)) == {0, 1, 2} and set(np.argmax(phi_terms, axis=0)) == {0, 1}  # the premise
    got = virgil.likelihood.inflated_errors(OIData(arrays), prediction, combine="max", **terms)
    np.testing.assert_allclose(np.asarray(got), expected_errors(arrays, prediction, terms, "max"), rtol=ERROR_RTOL, atol=0)


def check_b3():
    """Visibilities and closure phases with OI_FLUX and T3AMP blocks, three stations over four frames."""
    rng = np.random.default_rng(22)
    n, n_cp, n_flux = 12, 4, 3
    arrays = {
        "u": rng.uniform(-6, 6, n),
        "v": rng.uniform(-6, 6, n),
        "wavel": WAVEL,
        "vis": rng.uniform(0.1, 0.9, n),
        "d_vis": rng.uniform(0.01, 0.05, n),
        "phi": rng.uniform(-1, 1, n_cp),
        "d_phi": rng.uniform(0.01, 0.1, n_cp),
        "i_cps1": np.arange(n_cp) * 3,
        "i_cps2": np.arange(n_cp) * 3 + 1,
        "i_cps3": np.arange(n_cp) * 3 + 2,
    }
    flux_error, t3_error = rng.uniform(0.01, 0.1, n_flux), rng.uniform(0.01, 0.1, n_cp)
    data = OIData(
        dict(
            arrays,
            flux={"wavel": np.array([4.2e-6, 4.3e-6, 4.4e-6]), "value": rng.uniform(0.8, 1.2, n_flux), "error": flux_error},
            t3amp={"value": rng.uniform(0.1, 0.9, n_cp), "error": t3_error},
        )
    )
    prediction = rng.uniform(0.2, 1.0, n + n_cp + n_flux + n_cp)
    got = np.asarray(virgil.likelihood.inflated_errors(data, prediction, **TERMS))
    assert got.size == prediction.size
    np.testing.assert_allclose(got[: n + n_cp], expected_errors(arrays, prediction, TERMS), rtol=ERROR_RTOL, atol=0)
    np.testing.assert_array_equal(got[n + n_cp :], np.concatenate([flux_error, t3_error]))


def check_b4():
    rec = make_record(23)
    data = OIData(rec)
    prediction = np.random.default_rng(24).uniform(-1, 1, N_MODES)
    sigma = rec["disco_sigma"]
    for name in ("vis_error_rel", "phi_error", "vis_error"):
        with pytest.raises(ValueError, match="projected"):
            virgil.likelihood.inflated_errors(data, prediction, **{name: TERMS[name]})
    scaled = virgil.likelihood.inflated_errors(data, prediction, vis_scale=TERMS["vis_scale"])
    np.testing.assert_allclose(np.asarray(scaled), TERMS["vis_scale"] * sigma, rtol=ERROR_RTOL, atol=0)
    # A record has no phase block: its coefficients are all on the visibility side, and phi_scale has nothing to scale.
    unscaled = virgil.likelihood.inflated_errors(data, prediction, phi_scale=TERMS["phi_scale"])
    np.testing.assert_array_equal(np.asarray(unscaled), sigma)
    arrays, split_prediction = split_data()
    for target, vector in [(data, prediction), (OIData(arrays), split_prediction)]:
        with pytest.raises(ValueError, match="where must be"):
            virgil.likelihood.inflated_errors(target, vector, vis_scale=1.5, where="both")
        with pytest.raises(ValueError, match="combine must be"):
            virgil.likelihood.inflated_errors(target, vector, vis_scale=1.5, combine="median")


def check_b6(block):
    """Either operator alone makes data projected: five combinations of the twelve visibilities, or of the twelve phases."""
    arrays, _ = split_data()
    n = arrays["d_vis"].size
    arrays.update({f"{block}_mat": np.random.default_rng(25).normal(size=(5, n))})
    arrays.update({name: arrays[name][:5] for name in (block, f"d_{block}")})
    data = OIData(arrays)
    assert (data.vis_mat is not None, data.phi_mat is not None) == (block == "vis", block == "phi")  # the premise
    for name in ("vis_error_rel", "phi_error", "vis_error"):
        with pytest.raises(ValueError, match="projected"):
            virgil.likelihood.inflated_errors(data, np.zeros(n + 5), **{name: TERMS[name]})
    scales = {name: TERMS[name] for name in ("vis_scale", "phi_scale")}
    got = virgil.likelihood.inflated_errors(data, np.zeros(n + 5), **scales)
    expected = np.concatenate([scales["vis_scale"] * arrays["d_vis"], scales["phi_scale"] * arrays["d_phi"]])
    np.testing.assert_allclose(np.asarray(got), expected, rtol=ERROR_RTOL, atol=0)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"])
def test_each_error_term_at_the_default_where_and_combine(case):
    check_b1(case)


@pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"])
def test_the_relative_term_is_of_the_model_by_default_and_of_the_data_on_request():
    check_b2()


@pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"])
def test_extra_observables_keep_their_errors():
    check_b3()


@pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"])
def test_projected_data_take_scales_only_and_an_unknown_where_or_combine_is_refused():
    check_b4()


@pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"])
def test_the_largest_of_the_scaled_error_and_the_added_terms():
    check_b5()


@pytest.mark.parametrize("block", ["vis", "phi"])
@pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"])
def test_one_projected_block_is_enough_to_refuse_added_terms(block):
    check_b6(block)


# =============================================================== C. build_model

# Unsorted, and in an order unlike the tree's (star, env: disk, knot; comp).
PATHS = ["env.knot.ddec", "comp.flux", "env.disk.diam", "comp.dra", "env.flux"]


def scene():
    return vm.System(
        star=vm.PointSource(),
        env=vm.System(
            disk=vm.UniformDisk(diam=2.0, flux=0.3, dra=1.0, ddec=-2.0), knot=vm.PointSource(flux=0.1, dra=5.0, ddec=6.0), flux=0.7
        ),
        comp=vm.PointSource(flux=0.05, dra=-10.0, ddec=12.0),
    )


def leaves(model):
    return {jax.tree_util.keystr(path): np.array(leaf) for path, leaf in jax.tree_util.tree_leaves_with_path(model)}


def assert_same_leaves(first, second):
    assert first.keys() == second.keys()
    assert [k for k in first if not np.array_equal(first[k], second[k])] == []


def check_c1():
    # Disjoint ranges from 20 up, so the values differ from each other and from every leaf of the template.
    values = [20 + 10 * i + x for i, x in enumerate(np.random.default_rng(31).uniform(0, 1, len(PATHS)))]
    template = scene()
    new = virgil.likelihood.build_model(template, PATHS, values)
    for path, value in zip(PATHS, values):
        assert float(functools.reduce(getattr, path.split("."), new)) == value, path
    before, after = leaves(scene()), leaves(new)
    assert before.keys() == after.keys()
    assert len([k for k in before if not np.array_equal(before[k], after[k])]) == len(PATHS)
    assert_same_leaves(leaves(template), before)


def check_c2():
    rng = np.random.default_rng(32)
    u, v = rng.uniform(-6, 6, (2, 7))
    for _ in range(3):
        dra, ddec = rng.uniform(-200, 200, 2)
        flux = rng.uniform(0.1, 0.6)
        components = binary_components(dra, ddec, flux)
        expected = reference.visibility(components, u, v, WAVEL)
        for model, names, values in [
            (vm.BinaryModelCartesian, ["flux", "dra", "ddec"], [flux, dra, ddec]),
            (vm.BinaryModelCartesian(1.0, 1.0, 0.5), ["ddec", "flux", "dra"], [ddec, flux, dra]),
        ]:
            built = virgil.likelihood.build_model(model, names, values)
            got = np.asarray(built.model(jnp.asarray(u), jnp.asarray(v), WAVEL))
            assert np.max(np.abs(got - expected)) <= visibility_bound(u, v, components)


def check_c3():
    names, values = ["dra", "ddec", "flux"], [10.0, -20.0, 0.3]
    template = vm.BinaryModelCartesian(1.0, 1.0, 0.5)
    for model in (template, vm.BinaryModelCartesian):
        for given in (values[:2], values + [1.0]):
            with pytest.raises(ValueError):
                virgil.likelihood.build_model(model, names, given)


@pytest.mark.validates("virgil.likelihood.build_model", roots=["self-consistency"])
def test_each_value_lands_on_its_own_leaf_and_the_rest_are_unchanged():
    check_c1()


@pytest.mark.validates("virgil.likelihood.build_model", roots=["mathematics"])
def test_a_class_and_a_template_give_the_same_binary():
    check_c2()


@pytest.mark.validates("virgil.likelihood.build_model", roots=["self-consistency"])
def test_unequal_numbers_of_names_and_values_are_refused():
    check_c3()


# =============================================================== D. loglike

NAMES = ["dra", "ddec", "flux"]
OPTIONS = {"none": {}, "relative": {"vis_error_rel": 0.2}, "scale-and-absolute": {"vis_scale": 1.6, "vis_error": 0.03}}


def v2_data():
    rng = np.random.default_rng(41)
    n = 15
    return {
        "u": rng.uniform(-6, 6, n),
        "v": rng.uniform(-6, 6, n),
        "wavel": WAVEL,
        "vis": rng.uniform(0.0, 1.1, n),
        "d_vis": rng.uniform(0.02, 0.1, n),
    }


def v2_expected(arrays, values, options):
    """The reference's log likelihood of a binary and its rounding bound."""
    u, v = arrays["u"], arrays["v"]
    components = binary_components(*values)
    vis = reference.visibility(components, u, v, WAVEL)
    model = np.abs(vis) ** 2
    model_bound = 2 * np.abs(vis) * visibility_bound(u, v, components) + 2 * SAFETY * EPS * model
    sigma = reference.inflate(
        arrays["d_vis"], model, options.get("vis_scale"), options.get("vis_error"), options.get("vis_error_rel"), "quadrature"
    )
    return reference.gaussian_loglike(arrays["vis"], model, sigma), loglike_bound(arrays["vis"], model, model_bound, sigma)


def draw_binaries():
    rng = np.random.default_rng(42)
    return [[*rng.uniform(-200, 200, 2), rng.uniform(0.1, 0.6)] for _ in range(2)]


def check_d1(options):
    arrays = v2_data()
    data = OIData(arrays)
    worst = 0.0
    for values in draw_binaries():
        got = virgil.likelihood.loglike(np.array(values), NAMES, vm.BinaryModelCartesian, data, **OPTIONS[options])
        worst = max(worst, assert_close_loglike(got, *v2_expected(arrays, values, OPTIONS[options])))
    return worst


def check_d2():
    arrays = v2_data()
    data = OIData(arrays)
    dra, ddec, flux = draw_binaries()[0]

    def loglike(f, **options):
        return float(virgil.likelihood.loglike(np.array([dra, ddec, f]), NAMES, vm.BinaryModelCartesian, data, **options))

    assert np.isfinite(loglike(-flux))  # so that -inf below comes from the option
    assert loglike(-flux, reject_unphysical=True) == -np.inf
    assert_close_loglike(loglike(flux, reject_unphysical=True), *v2_expected(arrays, [dra, ddec, flux], {}))
    assert loglike(flux, reject_unphysical=True) == loglike(flux)


@pytest.mark.parametrize("options", list(OPTIONS))
@pytest.mark.validates("virgil.likelihood.loglike", roots=["mathematics"], headline="difference_over_bound")
def test_the_log_likelihood_of_squared_visibilities(options):
    record("difference_over_bound", check_d1(options))


@pytest.mark.validates("virgil.likelihood.loglike", roots=["mathematics"])
def test_reject_unphysical_gives_minus_infinity_for_a_negative_flux_only():
    check_d2()


# =============================================================== the reference


@pytest.mark.validates(
    "virgil.amigo.mixed_disco_fields",
    "virgil.likelihood.inflated_errors",
    "virgil.likelihood.build_model",
    "virgil.likelihood.loglike",
    roots=["mathematics"],
    kind="reference",
)
def test_the_reference_passes_its_own_checks_and_uses_numpy_and_scipy_only():
    reference._self_check()
    tree = ast.parse(pathlib.Path(reference.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module.split(".")[0])
    assert imported <= {"math", "numpy", "scipy"}


# =============================================================== controls


def rejects(check, *args):
    """The check fails: an assertion, or an expected refusal that did not happen."""
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        check(*args)


def wrong_fields(monkeypatch, name, change):
    real = virgil.amigo.mixed_disco_fields

    def wrong(rec):
        fields = real(rec)
        fields[name] = change(fields[name])
        return fields

    monkeypatch.setattr(virgil.amigo, "mixed_disco_fields", wrong)
    monkeypatch.setattr(virgil.oidata, "mixed_disco_fields", wrong)


_A2 = [(check_a2, "binary"), (check_a2, "disk")]
# wrong version: (field, what it becomes, the checks that must then fail)
WRONG_FIELDS = {
    "1-vis-zeros": ("vis", jnp.zeros_like, [(check_a1,)]),
    "2-d_vis-squared": ("d_vis", lambda s: s**2, [(check_a1,), *_A2]),
    "3-coefficients-reversed": ("vis", lambda c: c[::-1], [(check_a1,)]),
    "4-vis_mode-v2": ("vis_mode", lambda _: "v2", _A2),
    "4-vis_mode-amp": ("vis_mode", lambda _: "amp", _A2),
}


@pytest.mark.parametrize("wrong", list(WRONG_FIELDS))
@pytest.mark.validates("virgil.amigo.mixed_disco_fields", roots=["mathematics"], kind="control")
def test_control_wrong_fields_are_rejected(monkeypatch, wrong):
    name, change, checks = WRONG_FIELDS[wrong]
    for check, *args in checks:
        check(*args)
    wrong_fields(monkeypatch, name, change)
    for check, *args in checks:
        rejects(check, *args)


# wrong version: (fragment of the refusal it loses, the cases that must then fail)
LOST_CHECKS = {
    "5-finite": (NOT_FINITE, [c for c in REFUSALS if c.startswith(("nan-", "infinite-"))] + ["covariance-not-finite"]),
    "6-ordering": (UNORDERED, ["sigma-out-of-order"]),
    "7-diagonal-against-sigma": (UNLIKE_SIGMA, ["covariance-unlike-sigma"]),
    "8-phase-operator-shape": (OPERATOR_SHAPE, ["phase-operator-shape"]),
}


@pytest.mark.parametrize("wrong", list(LOST_CHECKS))
@pytest.mark.validates("virgil.amigo.validate_mixed_disco_record", roots=["self-consistency"], kind="control")
def test_control_a_lost_check_is_noticed(monkeypatch, wrong):
    fragment, cases = LOST_CHECKS[wrong]
    real = virgil.amigo.validate_mixed_disco_record

    def lenient(rec):
        try:
            real(rec)
        except ValueError as error:
            # For the operators, only the phase operator's shape goes unchecked.
            logamp_is_right = np.shape(rec["disco_logamp_model_operator"]) == (len(rec["disco_sigma"]), len(rec["u"]))
            if fragment not in str(error) or (fragment == OPERATOR_SHAPE and not logamp_is_right):
                raise

    for case in cases:
        check_a3(case)
    monkeypatch.setattr(virgil.amigo, "validate_mixed_disco_record", lenient)
    for case in cases:
        rejects(check_a3, case)


def _has_no_nan(rec):
    return not any(np.isnan(np.asarray(x, float)).any() for x in rec.values() if np.ndim(x))


def _no_positive_off_diagonal(rec):
    covariance = rec["disco_covariance"]
    return np.max(covariance - np.diag(np.diag(covariance))) <= 0


def _same_shape(rec):
    return np.shape(rec["u"]) == np.shape(rec["v"])


# wrong version: (fragment of the refusal, the records it then lets through, a case still refused, the cases that must fail)
NARROWED_CHECKS = {
    "nan-for-finite": (NOT_FINITE, _has_no_nan, "nan-u", [c for c in REFUSALS if c.startswith("infinite-")]),
    "signed-off-diagonal": ("not diagonal", _no_positive_off_diagonal, "covariance-not-diagonal", ["covariance-negative-off-diagonal"]),
    "matrices-for-vectors": ("u and v must be matching", _same_shape, "u-v-lengths", ["u-v-not-vectors"]),
}


@pytest.mark.parametrize("wrong", list(NARROWED_CHECKS))
@pytest.mark.validates("virgil.amigo.validate_mixed_disco_record", roots=["self-consistency"], kind="control")
def test_control_a_narrowed_check_is_noticed(monkeypatch, wrong):
    fragment, let_through, kept, cases = NARROWED_CHECKS[wrong]
    real = virgil.amigo.validate_mixed_disco_record

    def narrowed(rec):
        try:
            real(rec)
        except ValueError as error:
            if fragment not in str(error) or not let_through(rec):
                raise

    for case in cases:
        check_a3(case)
    monkeypatch.setattr(virgil.amigo, "validate_mixed_disco_record", narrowed)
    check_a3(kept)
    for case in cases:
        rejects(check_a3, case)


def _extras_scaled(real):
    def wrong(data, prediction, *args, **terms):
        out = real(data, prediction, *args, **terms)
        if terms.get("phi_scale") is None:
            return out
        return out.at[data.vis.size + data.phi.size :].multiply(terms["phi_scale"])

    return wrong


def _refusal_only_if(projected):
    """The refusal of added terms for the data that ``projected`` picks only."""

    def replace(real):
        def wrong(data, prediction, *args, **terms):
            try:
                return real(data, prediction, *args, **terms)
            except ValueError as error:
                if "projected" not in str(error) or projected(data):
                    raise
                return data.flatten_data()[1]

        return wrong

    return replace


def _relative_term_signed(real):
    """``relative * reference`` without the absolute value: under "max", a negative term is as good as none."""

    def wrong(sigma, reference=None, *args, combine="quadrature", **terms):
        if reference is not None and combine == "max":
            reference = jnp.maximum(reference, 0)
        return real(sigma, reference, *args, combine=combine, **terms)

    return wrong


def _scaled_last(real):
    def wrong(sigma, *args, scale=None, **terms):
        out = real(sigma, *args, **terms)
        return out if scale is None else scale * out

    return wrong


def _values_by_sorted_name(real):
    return lambda model, names, values: real(model, sorted(names), values)


def _not_strict(real):
    def wrong(model, names, values):
        n = min(len(names), len(values))
        return real(model, names[:n], values[:n])

    return wrong


def _options_dropped(real):
    return lambda values, names, model, data, **options: real(values, names, model, data)


def _no_log_sigma(real):
    return lambda whitened, errors: real(whitened, jnp.ones_like(errors))


# wrong version: (function of virgil.likelihood, its replacement, the checks that must then fail)
WRONG_LIKELIHOOD = {
    "9-where-data": ("inflated_errors", lambda f: functools.partial(f, where="data"), [(check_b1, "vis_error_rel"), (check_b2,)]),
    "10-combine-max": ("inflated_errors", lambda f: functools.partial(f, combine="max"), [(check_b1, "vis_error"), (check_b1, "all")]),
    "11-extras-scaled": ("inflated_errors", _extras_scaled, [(check_b3,)]),
    "12-no-projected-refusal": ("inflated_errors", _refusal_only_if(lambda d: False), [(check_b4,), (check_b6, "vis"), (check_b6, "phi")]),
    "12-refusal-with-both-operators": (
        "inflated_errors",
        _refusal_only_if(lambda d: d.vis_mat is not None and d.phi_mat is not None),
        [(check_b6, "vis"), (check_b6, "phi")],
    ),
    "12-refusal-with-phi_mat": ("inflated_errors", _refusal_only_if(lambda d: d.phi_mat is not None), [(check_b6, "vis")]),
    "12-refusal-with-vis_mat": ("inflated_errors", _refusal_only_if(lambda d: d.vis_mat is not None), [(check_b6, "phi")]),
    "17-relative-term-signed": ("inflate_errors", _relative_term_signed, [(check_b2,), (check_b5,)]),
    "18-scaled-last": ("inflate_errors", _scaled_last, [(check_b1, "all"), (check_b5,)]),
    "13-sorted-names": ("build_model", _values_by_sorted_name, [(check_c1,)]),
    "14-not-strict": ("build_model", _not_strict, [(check_c3,)]),
    "15-options-dropped": ("loglike", _options_dropped, [(check_d1, "relative"), (check_d1, "scale-and-absolute"), (check_d2,)]),
    "16-no-log-sigma": (
        "_gaussian_loglike",
        _no_log_sigma,
        [(check_d1, "none"), (check_a2, "binary"), (check_a2, "disk")],
    ),
}


@pytest.mark.parametrize(
    "wrong",
    [
        pytest.param(
            "9-where-data", marks=pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"], kind="control")
        ),
        pytest.param(
            "10-combine-max", marks=pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"], kind="control")
        ),
        pytest.param(
            "11-extras-scaled", marks=pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"], kind="control")
        ),
        pytest.param(
            "12-no-projected-refusal", marks=pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"], kind="control")
        ),
        pytest.param(
            "12-refusal-with-both-operators", marks=pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"], kind="control")
        ),
        pytest.param(
            "12-refusal-with-phi_mat", marks=pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"], kind="control")
        ),
        pytest.param(
            "12-refusal-with-vis_mat", marks=pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"], kind="control")
        ),
        pytest.param(
            "17-relative-term-signed", marks=pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"], kind="control")
        ),
        pytest.param(
            "18-scaled-last", marks=pytest.mark.validates("virgil.likelihood.inflated_errors", roots=["mathematics"], kind="control")
        ),
        pytest.param(
            "13-sorted-names", marks=pytest.mark.validates("virgil.likelihood.build_model", roots=["self-consistency"], kind="control")
        ),
        pytest.param(
            "14-not-strict", marks=pytest.mark.validates("virgil.likelihood.build_model", roots=["self-consistency"], kind="control")
        ),
        pytest.param(
            "15-options-dropped", marks=pytest.mark.validates("virgil.likelihood.loglike", roots=["mathematics"], kind="control")
        ),
        pytest.param(
            "16-no-log-sigma", marks=pytest.mark.validates("virgil.likelihood.loglike", roots=["mathematics"], kind="control")
        ),
    ],
)
def test_control_a_wrong_likelihood_function_is_rejected(monkeypatch, wrong):
    # The markers are written out above, one per wrong version, for the scripts that read them without importing this file.
    name, replace, checks = WRONG_LIKELIHOOD[wrong]
    for check, *args in checks:
        check(*args)
    monkeypatch.setattr(virgil.likelihood, name, replace(getattr(virgil.likelihood, name)))
    for check, *args in checks:
        rejects(check, *args)
