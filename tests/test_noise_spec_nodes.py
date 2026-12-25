"""The four ``virgil.noise_spec`` functions (design/trust_specs/tc11_noise_spec_registries.md).

The schema, its ranges and the instrument rule are written here from the section "Instrument noise specs" of virgil's
``docs/conventions.md`` and the docstrings. The applied noise is checked against dense Gaussian algebra: gains on ln|V| as
documented for V², and closure-phase offsets from the blind three-telescope reference of TC3. Visibilities come from
``crosscheck.sky``. Each control runs a check on a wrong version and requires it to fail. Nothing is random.
"""

import copy
import json
import math
import warnings

import numpy as np
import pytest

import _offsets_noise_reference as closure_reference
import virgil.models as vm
from crosscheck import sky
from evidence.plugin import record
from virgil.likelihood import model_loglike
from virgil.noise_spec import apply_noise_spec, instrument_match, load_noise_spec, validate_noise_spec
from virgil.oidata import OIData

pytestmark = pytest.mark.x64

VALIDATE = "virgil.noise_spec.validate_noise_spec"
LOAD = "virgil.noise_spec.load_noise_spec"
MATCH = "virgil.noise_spec.instrument_match"
APPLY = "virgil.noise_spec.apply_noise_spec"
MATHS = ["mathematics"]
DOCS = ["self-consistency"]  # virgil against its own documentation: nothing outside it enters

# --------------------------------------------------------------------- schema, from the documentation

SCHEMA = "virgil.noise_spec/1"
KEYS = {"schema", "instrument", "white", "gains", "closure_offsets", "common_mode", "provenance"}
WHITE = ("vis", "phi", "flux", "nflux", "corrflux", "visamp", "t3amp", "visphi")
GROUPS = {"gains": ("telescope", "baseline", "chromatic"), "closure_offsets": ("triangle", "baseline"), "common_mode": ("visphi",)}
UPPER = {"gains": 1.0, "closure_offsets": 0.3, "common_mode": 0.5}
WARN_ABOVE = {"gains": 0.1, "closure_offsets": 0.02, "common_mode": 0.05}


def full_record():
    return {
        "schema": SCHEMA,
        "instrument": "PIONIER",
        "white": {"vis": 0.32, "phi": 0.65, "visamp": 1.5},
        "gains": {"telescope": 0.0055, "baseline": 0.0045, "chromatic": None},
        "closure_offsets": {"triangle": 0.0036, "baseline": None},
        "common_mode": {"visphi": None},
        "provenance": {"run": "pair_test:11_pairs", "date": "2026-10-04", "bound": "lower", "note": {"anything": 1}},
    }


def changed(path, value):
    """The full record with ``value`` at ``path`` (a tuple of keys)."""
    spec = full_record()
    target = spec
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return spec


def dropped(path):
    spec = full_record()
    target = spec
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    return spec


BAD = [
    changed(("schema",), "virgil.noise_spec/2"),
    dropped(("schema",)),
    changed(("bogus",), 1),
    changed(("white", "bogus"), 1.0),
    changed(("gains", "bogus"), 0.01),
    changed(("closure_offsets", "bogus"), 0.01),
    changed(("common_mode", "bogus"), 0.01),
    changed(("instrument",), ""),
    *[changed(("white", "vis"), v) for v in (0.0, -1.0, math.inf, math.nan)],
    *[changed((g, k), v) for g, keys in GROUPS.items() for k in keys for v in (-1e-3, UPPER[g] + 1e-3)],
    dropped(("provenance", "run")),
    changed(("provenance", "date"), ""),
    changed(("provenance", "bound"), "upper"),
    dropped(("provenance",)),
]


# --------------------------------------------------------------------- validate, load


@pytest.mark.validates(VALIDATE, roots=DOCS)
def test_a_full_record_comes_back_and_the_input_is_left_alone():
    spec, before = full_record(), full_record()
    out = validate_noise_spec(spec)
    assert set(out) == KEYS
    assert out == before
    assert spec == before and out["provenance"] is not spec["provenance"]
    out["provenance"]["note"]["anything"] = 2
    assert spec == before


@pytest.mark.validates(VALIDATE, roots=DOCS)
@pytest.mark.parametrize("bad", BAD)
def test_each_documented_fault_is_refused(bad):
    with pytest.raises(ValueError):
        validate_noise_spec(bad)


@pytest.mark.validates(VALIDATE, roots=DOCS)
def test_end_values_are_accepted_and_large_widths_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for group, keys in GROUPS.items():
            for key in keys:
                for value in (0.0, UPPER[group]):
                    assert validate_noise_spec(changed((group, key), value))[group][key] == value
    for group, keys in GROUPS.items():
        with pytest.warns(UserWarning):
            validate_noise_spec(changed((group, keys[0]), WARN_ABOVE[group] * 1.01))
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            validate_noise_spec(changed((group, keys[0]), WARN_ABOVE[group] * 0.99))


@pytest.mark.validates(VALIDATE, roots=DOCS)
@pytest.mark.parametrize("bound", ["lower", "estimate", None])
def test_each_documented_bound_is_accepted(bound):
    assert validate_noise_spec(changed(("provenance", "bound"), bound))["provenance"]["bound"] == bound


@pytest.mark.validates(VALIDATE, roots=DOCS)
def test_several_problems_are_all_listed():
    spec = full_record()
    spec["white"]["vis"] = -1.0
    spec["gains"]["telescope"] = 2.0
    spec["closure_offsets"]["triangle"] = 1.0
    spec["surprise_key"] = 0
    del spec["provenance"]["date"]
    with pytest.raises(ValueError) as err:
        validate_noise_spec(spec)
    for name in ("vis", "telescope", "triangle", "surprise_key", "date"):
        assert name in str(err.value), name


class Emitter:
    def to_noise_spec(self):
        return full_record()


@pytest.mark.validates(LOAD, roots=DOCS)
def test_three_forms_load_to_the_same_record(tmp_path):
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(full_record()), encoding="utf-8")
    for form in (full_record(), path, str(path), Emitter()):
        assert load_noise_spec(form) == full_record()
    for other in (3, [full_record()], None):
        with pytest.raises(TypeError):
            load_noise_spec(other)
    bad = changed(("bogus",), 1)
    path.write_text(json.dumps(bad), encoding="utf-8")

    class BadEmitter:
        def to_noise_spec(self):
            return copy.deepcopy(bad)

    for form in (bad, path, BadEmitter()):
        with pytest.raises(ValueError):
            load_noise_spec(form)


# --------------------------------------------------------------------- instrument

MATCH_CASES = [  # (spec instrument, recorded name(s), expected)
    ("GRAVITY", "GRAVITY_SC", True),
    ("MATISSE", "MATISSE_LM", True),
    ("gravity", "Gravity_FT", True),
    ("GRAVITY", "gravity", True),
    ("GRAVITY", "GRAVITYX", False),
    ("GRAVITY", "GRAVITY2", False),
    ("GRAVITY_SC", "GRAVITY", False),
    ("GRAVITY", "PIONIER", False),
    ("GRAVITY", ["GRAVITY_SC", "GRAVITY_FT"], True),
    ("GRAVITY", ["PIONIER", "MATISSE_LM"], False),
    ("GRAVITY", None, True),
    ("GRAVITY", "", True),
    (None, "PIONIER", True),
]


class Recorded:
    def __init__(self, insname):
        self.insname = insname


def check_match(match):
    for spec_name, recorded, expected in MATCH_CASES:
        spec = {"instrument": spec_name}
        for data, kwargs in (({"insname": recorded}, {}), (Recorded(recorded), {}), ({"insname": "OTHER"}, {"insname": recorded})):
            if kwargs and not recorded:
                continue  # an empty override is "not given": the data's own name is then what counts
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                got = match(data, spec, **kwargs)
            assert got is expected, (spec_name, recorded, got)
            assert any(issubclass(w.category, UserWarning) for w in caught) is (not expected), (spec_name, recorded)


@pytest.mark.validates(MATCH, roots=DOCS)
def test_instrument_rule():
    check_match(instrument_match)


def _prefix_without_delimiter(data, spec, *, insname=None):
    name = insname if insname is not None else (data.get("insname") if isinstance(data, dict) else data.insname)
    names = [name] if isinstance(name, str) else list(name or [])
    target = spec["instrument"]
    matched = not target or all(n.lower().startswith(target.lower()) for n in names if n)
    if not matched:
        warnings.warn("mismatch", UserWarning)
    return matched


@pytest.mark.validates(MATCH, roots=DOCS, kind="control")
def test_prefix_match_without_a_delimiter_is_caught():
    with pytest.raises(AssertionError, match="GRAVITYX"):
        check_match(_prefix_without_delimiter)


# --------------------------------------------------------------------- apply: white scales

SCALES = dict(zip(WHITE, (0.32, 0.65, 2.0, 1.7, 3.0, 1.5, 0.8, 2.5)))


def every_observable():
    """One frame of three telescopes and five channels carrying every observable, ``vis`` and ``phi`` included."""
    waves = np.linspace(2.0e-6, 2.4e-6, 5)
    base = np.array([[30.0, 5.0], [10.0, 40.0], [40.0, 45.0]])
    u, v = (np.repeat(base[:, i], 5) for i in (0, 1))
    wl = np.tile(waves, 3)
    n = u.size
    index = np.arange(n).reshape(3, 5)
    ramp = lambda lo, hi, size: np.linspace(lo, hi, size)  # noqa: E731
    stations = np.repeat(np.array([[1, 2], [2, 3], [1, 3]]), 5, axis=0)
    sample = np.arange(n)
    flux = {"wavel": waves, "value": ramp(1.0, 2.0, 5), "error": ramp(0.01, 0.05, 5), "flag": np.zeros(5, bool)}
    data = {
        "u": u, "v": v, "wavel": wl, "vis": ramp(0.9, 0.3, n), "d_vis": ramp(0.01, 0.03, n),
        "phi": ramp(-0.2, 0.2, 5), "d_phi": ramp(0.01, 0.04, 5),
        "i_cps1": index[0], "i_cps2": index[1], "i_cps3": index[2], "stations": stations,
        "frame": np.zeros(n, int), "mjd": np.full(n, 60000.0),
        "flux": flux, "nflux": flux,
        "visamp": {"sample": sample, "value": ramp(0.9, 0.5, n), "error": ramp(0.02, 0.06, n), "flag": np.zeros(n, bool),
                   "amptyp": "absolute"},
        "t3amp": {"value": ramp(0.5, 0.2, 5), "error": ramp(0.015, 0.025, 5), "flag": np.zeros(5, bool)},
        "visphi": {"sample": sample, "value": ramp(-0.1, 0.1, n), "error": ramp(0.005, 0.02, n), "flag": np.zeros(n, bool)},
    }
    return data


def corrflux_data():
    """The same frame with correlated fluxes (``VISAMP`` of ``AMPTYP`` correlated flux) in place of the amplitudes."""
    data = every_observable()
    data["visamp"] = {**data["visamp"], "amptyp": "correlated flux"}
    return data


def errors_of(data):
    out = {"vis": np.asarray(data.d_vis), "phi": np.asarray(data.d_phi)}
    for block in data.extras:
        out[block.kind] = np.asarray(block.errors)
    return out


def white_spec(white):
    return {"schema": SCHEMA, "white": white, "provenance": {"run": "r", "date": "d"}}


def check_white(apply):
    seen = set()
    for record_in in (every_observable(), corrflux_data()):
        data = OIData(record_in)
        before = errors_of(data)
        seen |= set(before)
        for white in (SCALES, {"phi": SCALES["phi"], "flux": SCALES["flux"]}):
            out = apply(data, white_spec(white))
            after = errors_of(out)
            assert set(after) == set(before)
            for kind, error in before.items():
                np.testing.assert_allclose(after[kind], error * white.get(kind, 1.0), rtol=1e-6, err_msg=kind)
            np.testing.assert_array_equal(np.asarray(out.vis), np.asarray(data.vis))
            np.testing.assert_array_equal(np.asarray(out.phi), np.asarray(data.phi))
            for was, now in zip(data.extras, out.extras):
                np.testing.assert_array_equal(np.asarray(now.values), np.asarray(was.values), err_msg=was.kind)
    assert seen == set(WHITE)
    vis_only = {k: v for k, v in every_observable().items() if k in ("u", "v", "wavel", "vis", "d_vis")}
    out = apply(OIData(vis_only), white_spec({"vis": 2.0, "flux": 5.0, "visphi": 7.0}))
    np.testing.assert_allclose(np.asarray(out.d_vis), 2.0 * vis_only["d_vis"], rtol=1e-6)
    assert out.extras == ()


@pytest.mark.validates(APPLY, roots=MATHS)
def test_white_scales_multiply_every_error():
    check_white(apply_noise_spec)


@pytest.mark.validates(APPLY, roots=MATHS, kind="control")
def test_scales_applied_to_the_variance_are_caught():
    def variance(data, spec):
        return apply_noise_spec(data, {**spec, "white": {k: math.sqrt(v) for k, v in spec["white"].items()}})

    with pytest.raises(AssertionError):
        check_white(variance)


# --------------------------------------------------------------------- apply: gains, V² alone

PAIRS = ((1, 2), (2, 3), (1, 3))
BASE = np.array([[31.0, 4.0], [12.0, 41.0], [43.0, 45.0]])  # (1,2), (2,3), (1,3) = their sum
WAVES = np.array([1.55e-6, 1.65e-6, 1.75e-6, 1.9e-6])
FRAMES = 3
N_SAMPLE = FRAMES * len(PAIRS) * WAVES.size
MODELS = [(2.0, 0.08, 6.0, -4.0), (2.0, 0.0805, 6.0, -4.0), (2.0, 0.08, 6.004, -3.997)]  # diam, flux, dra, ddec
SIGMA_V2 = np.linspace(0.008, 0.02, N_SAMPLE)
GAINS = {"telescope": 0.03, "baseline": 0.02, "chromatic": 0.015}
WIDTHS = {"vis_gain": GAINS, "vis_scale": 1.3, "phi_scale": 0.7, "triangle": 0.015, "baseline": 0.006}


def geometry():
    """Flat (frame, baseline, channel) samples: u, v, wavel, frame, baseline index."""
    rows = []
    for f in range(FRAMES):
        c, s = math.cos(0.35 * f), math.sin(0.35 * f)
        uv = BASE @ np.array([[c, s], [-s, c]])
        rows += [(uv[b, 0], uv[b, 1], wl, f, b) for b in range(3) for wl in WAVES]
    u, v, wl, f, b = (np.array(x) for x in zip(*rows))
    return u, v, wl, f.astype(int), b.astype(int)


def visibility(params, u, v, wl):
    diam, flux, dra, ddec = params
    return (sky.vis_uniform_disk(u, v, wl, diam) + flux * sky.vis_point(u, v, wl, dra, ddec)) / (1.0 + flux)


def virgil_model(params):
    diam, flux, dra, ddec = params
    return vm.System(star=vm.UniformDisk(diam), comp=vm.PointSource(flux, dra, ddec))


def make(phases=True):
    """(record, v2 data, closure phases, triangle frame). Residuals are fixed patterns, a few per mille in phase."""
    u, v, wl, frame, base = geometry()
    v2 = np.abs(visibility(MODELS[0], u, v, wl)) ** 2 + 1.5 * SIGMA_V2 * np.cos(1.7 * np.arange(N_SAMPLE))
    stations = np.array(PAIRS)[base]
    data = {"u": u, "v": v, "wavel": wl, "vis": v2, "d_vis": SIGMA_V2, "stations": stations, "frame": frame,
            "mjd": 60000.0 + 0.01 * frame}
    legs = np.arange(N_SAMPLE).reshape(FRAMES, 3, WAVES.size)
    i1, i2, i3 = (legs[:, b, :].ravel() for b in range(3))
    cp_frame = np.repeat(np.arange(FRAMES), WAVES.size)
    cp = closure_of(MODELS[0], u, v, wl, (i1, i2, i3)) + 1.2e-3 * np.sin(2.3 * np.arange(cp_frame.size))
    d_cp = np.linspace(0.006, 0.012, cp.size)
    if phases:
        data.update(phi=cp, d_phi=d_cp, i_cps1=i1, i_cps2=i2, i_cps3=i3)
    return data, (cp, d_cp, cp_frame, (i1, i2, i3))


def closure_of(params, u, v, wl, legs):
    phase = np.angle(visibility(params, u, v, wl))
    return np.angle(np.exp(1j * (phase[legs[0]] + phase[legs[1]] - phase[legs[2]])))


def modes_of(model_v2, widths):
    """U of C = D + U Uᵀ: V² moves by 2 V² per unit gain on ln|V|."""
    _, _, wl, frame, base = geometry()
    reference = np.median(WAVES)
    columns = []
    for f in range(FRAMES):
        for telescope in (1, 2, 3):
            on = np.array([telescope in PAIRS[b] for b in base]) & (frame == f)
            columns.append(widths["telescope"] * on)
        for b in range(3):
            on = ((frame == f) & (base == b)).astype(float)
            columns.append(widths["baseline"] * on)
            columns.append(widths["chromatic"] * on * (reference / wl) ** 2)
    return 2.0 * model_v2[:, None] * np.array(columns).T


def v2_loglike(data_v2, params, sigma, widths):
    u, v, wl, _, _ = geometry()
    model = np.abs(visibility(params, u, v, wl)) ** 2
    U = modes_of(model, widths)
    cov = np.diag(sigma**2) + U @ U.T
    r = data_v2 - model
    sign, logdet = np.linalg.slogdet(cov)
    assert sign > 0
    return -0.5 * (r @ np.linalg.solve(cov, r) + logdet + r.size * math.log(2.0 * math.pi))


def gains_spec(gains, **extra):
    return {"schema": SCHEMA, "gains": gains, "provenance": {"run": "r", "date": "d"}, **extra}


def check_gains(apply):
    record_in, _ = make(phases=False)
    spec = gains_spec(GAINS, white={"vis": WIDTHS["vis_scale"]})
    out = apply(OIData(record_in), spec)
    errors = []
    for params in MODELS:
        expected = v2_loglike(record_in["vis"], params, SIGMA_V2 * WIDTHS["vis_scale"], GAINS)
        errors.append(abs(float(model_loglike(virgil_model(params), out)) - expected))
    worst = record("max_abs_dloglike", max(errors))
    assert worst < 1e-8, errors


@pytest.mark.validates(APPLY, roots=MATHS)
def test_gains_match_the_dense_gaussian():
    check_gains(apply_noise_spec)
    # the gains matter at this size, so the comparison is not between two plain likelihoods
    record_in, _ = make(phases=False)
    none = {k: 0.0 for k in GAINS}
    difference = v2_loglike(record_in["vis"], MODELS[0], SIGMA_V2 * 1.3, GAINS) - v2_loglike(record_in["vis"], MODELS[0], SIGMA_V2 * 1.3, none)
    assert abs(difference) > 1.0


@pytest.mark.validates(APPLY, roots=MATHS, kind="control")
def test_gain_widths_read_as_v2_widths_are_caught():
    def as_v2(data, spec):
        return apply_noise_spec(data, {**spec, "gains": {k: 0.5 * v for k, v in spec["gains"].items()}})

    with pytest.raises(AssertionError):
        check_gains(as_v2)


def amplitude_loglike(amp, params, sigma, samples_key):
    u, v, wl, _, _ = geometry()
    model = np.abs(visibility(params, u, v, wl))
    U = modes_of(model / 2.0, GAINS)  # modes_of carries the 2 of V squared: here a unit gain moves A by A
    cov = np.diag(sigma**2) + U @ U.T
    r = amp - model
    sign, logdet = np.linalg.slogdet(cov)
    assert sign > 0, samples_key
    return -0.5 * (r @ np.linalg.solve(cov, r) + logdet + r.size * math.log(2.0 * math.pi))


@pytest.mark.validates(APPLY, roots=MATHS)
@pytest.mark.parametrize("form", ["vis", "visamp"])
def test_gains_reach_amplitude_data(form):
    u, v, wl, frame, base = geometry()
    sigma = SIGMA_V2.copy()
    amp = np.abs(visibility(MODELS[0], u, v, wl)) + 1.5 * sigma * np.cos(1.7 * np.arange(N_SAMPLE))
    data = {"u": u, "v": v, "wavel": wl, "stations": np.array(PAIRS)[base], "frame": frame, "mjd": 60000.0 + 0.01 * frame}
    if form == "vis":
        data.update(vis=amp, d_vis=sigma, v2_flag=False)
    else:
        data.update(vis=amp, d_vis=sigma, vis_flag=np.ones(N_SAMPLE, bool))  # no visibilities but the extras
        data["visamp"] = {"sample": np.arange(N_SAMPLE), "value": amp, "error": sigma,
                          "flag": np.zeros(N_SAMPLE, bool), "amptyp": "absolute"}
    out = apply_noise_spec(OIData(data), gains_spec(GAINS))
    assert out.gains is not None
    errors = [
        abs(float(model_loglike(virgil_model(p), out)) - amplitude_loglike(amp, p, sigma, form)) for p in MODELS
    ]
    assert record("max_abs_dloglike", max(errors)) < 1e-8, errors


# --------------------------------------------------------------------- apply: white, gains and closure offsets together


def all_spec():
    return gains_spec(
        GAINS, white={"vis": WIDTHS["vis_scale"], "phi": WIDTHS["phi_scale"]},
        closure_offsets={"triangle": WIDTHS["triangle"], "baseline": WIDTHS["baseline"]},
    )


def check_all(apply):
    record_in, (cp, d_cp, cp_frame, legs) = make()
    spec = all_spec()
    out = apply(OIData(record_in), spec)
    u, v, wl, _, _ = geometry()
    tau = math.hypot(WIDTHS["triangle"], math.sqrt(3.0) * WIDTHS["baseline"])
    sigma_cp = d_cp * WIDTHS["phi_scale"]
    theirs, expected, largest = [], [], 0.0
    for params in MODELS:
        residual = np.angle(np.exp(1j * (cp - closure_of(params, u, v, wl, legs))))
        largest = max(largest, np.max(np.abs(residual)))
        expected.append(
            v2_loglike(record_in["vis"], params, SIGMA_V2 * WIDTHS["vis_scale"], GAINS)
            + closure_reference.log_density_closure_offset(residual, cp_frame, sigma_cp, tau)
        )
        theirs.append(float(model_loglike(virgil_model(params), out)))
    bound = 2.0 * (7.0 / 24.0) * cp.size * largest**4 / sigma_cp.min() ** 2 + 1e-8
    difference = np.diff(theirs) - np.diff(expected)
    record("max_abs_ddloglike", float(np.max(np.abs(difference))))
    record("tolerance", float(bound))
    assert bound < 1e-4 and np.min(np.abs(np.diff(expected))) > 100 * bound  # the premises
    assert np.max(np.abs(difference)) < bound, difference


@pytest.mark.validates(APPLY, roots=MATHS)
def test_white_gains_and_offsets_together():
    check_all(apply_noise_spec)


@pytest.mark.validates(APPLY, roots=MATHS, kind="control")
def test_exchanged_triangle_and_baseline_widths_are_caught():
    def exchanged(data, spec):
        offsets = spec["closure_offsets"]
        return apply_noise_spec(
            data, {**spec, "closure_offsets": {"triangle": offsets["baseline"], "baseline": offsets["triangle"]}}
        )

    with pytest.raises(AssertionError):
        check_all(exchanged)


# --------------------------------------------------------------------- apply: what is skipped and refused


@pytest.mark.validates(APPLY, roots=DOCS)
def test_empty_widths_attach_nothing_and_absolute_phases_take_no_offsets():
    record_in, _ = make()
    empty = gains_spec({"telescope": 0.0, "baseline": None}, closure_offsets={"triangle": 0.0})
    out = apply_noise_spec(OIData(record_in), empty)
    assert out.gains is None and out.phase_offsets is None
    full = apply_noise_spec(OIData(record_in), all_spec())
    assert full.gains is not None and full.phase_offsets is not None
    u, v, wl, _, _ = geometry()
    absolute = {k: record_in[k] for k in ("u", "v", "wavel", "vis", "d_vis", "stations", "frame", "mjd")}
    absolute.update(phi=np.angle(visibility(MODELS[0], u, v, wl)), d_phi=np.full(N_SAMPLE, 0.01), cp_flag=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = apply_noise_spec(OIData(absolute), all_spec())
    assert out.phase_offsets is None and out.gains is not None


@pytest.mark.validates(APPLY, roots=DOCS)
def test_documented_refusals():
    record_in, _ = make()
    data = OIData(record_in)
    spec = gains_spec(GAINS)
    for loaded in (data.with_gains(telescope=0.01), data.with_closure_offsets(triangle=0.01)):
        with pytest.raises(ValueError):
            apply_noise_spec(loaded, white_spec({"vis": 2.0}))
    everything = OIData(every_observable())
    for loaded in (everything.with_continuum(prior_width=(0.1, 0.1)), everything.with_flux_scale(modes=np.full((1, 5), 0.01), kinds="flux")):
        with pytest.raises(ValueError):
            apply_noise_spec(loaded, white_spec({"vis": 2.0}))
    with pytest.raises(ValueError):
        apply_noise_spec(data, {**spec, "instrument": "PIONIER"})
    with pytest.raises(ValueError):
        apply_noise_spec(data, {**spec, "bogus": 1})
    with pytest.raises(NotImplementedError):
        apply_noise_spec(everything, {**white_spec({}), "common_mode": {"visphi": 0.01}})
    with pytest.warns(UserWarning):
        out = apply_noise_spec(data, {**white_spec({"vis": 2.0}), "instrument": "PIONIER"}, insname="GRAVITY_SC")
    np.testing.assert_allclose(np.asarray(out.d_vis), 2.0 * SIGMA_V2, rtol=1e-6)
    assert apply_noise_spec(data, {**spec, "instrument": "PIONIER"}, insname="PIONIER").gains is not None
    assert copy.deepcopy(spec) == gains_spec(GAINS)
