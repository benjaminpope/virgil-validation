"""``virgil.orbit_cells.truth_chart`` and ``block_variance`` against a blind reference (design/trust_specs/tc10_orbit_cells_truth.md).

The expected values come from ``_orbit_chart_reference.py``, written from a mathematical specification alone. Each node has one
check, which takes the function under test as an argument, so that the controls can put a version with one fault in its place and
require the same check to fail.
"""

import dataclasses
import functools
import math
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

import _orbit_chart_reference as reference
from evidence.plugin import record
from virgil import orbit_cells
from virgil.mode_search import Mode
from virgil.night_summaries import NightSummary
from virgil.orbits import KeplerOrbit

pytestmark = pytest.mark.x64

ROOT = ["mathematics"]

# ------------------------------------------------------------------ truth_chart

S_MAX = 10.0  # ln s uniform on +-ln 10 (design/orbit_alias_cycles.md section 1.1)
RADIUS = math.sqrt(3.0)  # |y_z|: the mode of its chi-4 prior
CHART_TOL = 1e-9  # rounding only: at most about 2e-11 inside the ranges below (see the spec)
FIT_TIMES = np.array([0.0, 2.3, 7.1])  # any nights: without peaks they carry no likelihood


@dataclasses.dataclass(frozen=True)
class Ranges:
    p: tuple
    a: tuple
    e_max: float
    flux_floor: float
    jitter: tuple
    jitter_ref: float
    blocks: tuple


RANGES = {
    "narrow": Ranges((40 / 7, 8.0), (4.0, 9.0), 0.6, 1e-3, (1e-3, 3.0), 0.2, ("vis",)),
    "wide": Ranges((40.0, 400.0), (0.5, 60.0), 0.95, 1e-5, (0.01, 30.0), 1.7, ("vis", "phi")),
}


@functools.lru_cache(maxsize=None)
def chart_space(name, marginal):
    """The chart space of one cell, from a public fit of nights without peaks (no search)."""
    r = RANGES[name]
    nights = tuple(NightSummary(float(t), 0.0, 1, r.blocks, (), -200.0) for t in FIT_TIMES)
    fit = orbit_cells.position_leg(
        nights, -20.0, orbit_cells.Cell(1, r.p[0], r.p[1], 0.0), jax.random.PRNGKey(0),
        t_anchor=0.0, t_nights=FIT_TIMES, a_range=r.a, e_max=r.e_max, flux_floor=r.flux_floor,
        jitter=None if marginal else 0.0, jitter_ref=r.jitter_ref if marginal else None, jitter_range=r.jitter,
        n_is=64, posterior_draws=False,
    )  # fmt: skip
    return fit.space


@dataclasses.dataclass(frozen=True)
class Case:
    """One orbit: ``e`` as given, angles in degrees, and each range position as a fraction of its (logarithmic) range."""

    e: float
    inc: float = 55.0
    omega: float = 40.0
    Omega: float = 70.0
    f_p: float = 0.37
    f_a: float = 0.61
    f_f: float = 0.23
    f_s: float = 0.71
    f_j: float = 0.44
    phase: float = 0.29  # dt_peri / P
    t_ref: float = 0.0
    anchor: float = 3.7  # days since t_ref


def named_cases(e_max):
    return [
        Case(0.0),
        Case(0.3),
        Case(0.999 * e_max, omega=250.0, Omega=200.0),
        Case(0.3, inc=90.0, omega=130.0, Omega=320.0),
        Case(0.3, inc=0.0),
        Case(0.3, inc=179.999999, omega=310.0),
        Case(0.45, inc=150.0, omega=200.0, Omega=290.0, phase=-1.4),
        Case(0.3, t_ref=60000.5, anchor=1234.5),
        Case(0.2, f_p=1e-3, f_a=1e-3, f_f=1e-3, f_s=1e-3, f_j=1e-3),
        Case(0.2, f_p=0.5, f_a=0.5, f_f=0.5, f_s=0.5, f_j=0.5),
        Case(0.2, f_p=0.999, f_a=0.999, f_f=0.999, f_s=0.999, f_j=0.999),
    ]


def random_cases(rng, e_max, n=12):
    def fraction():
        return float(rng.uniform(1e-3, 0.999))

    return [
        Case(
            e=float(rng.uniform(0.0, 0.999 * e_max)), inc=float(rng.uniform(0.0, 179.999)),
            omega=float(rng.uniform(0.0, 360.0)), Omega=float(rng.uniform(0.0, 360.0)),
            f_p=fraction(), f_a=fraction(), f_f=fraction(), f_s=fraction(), f_j=fraction(),
            phase=float(rng.uniform(-2.0, 2.0)), t_ref=float(rng.choice([0.0, 60123.25])),
            anchor=float(rng.uniform(-200.0, 200.0)),
        )  # fmt: skip
        for _ in range(n)
    ]


def truth_of(case, ranges):
    """The numbers the chart should carry."""

    def between(limits, fraction):
        return limits[0] * (limits[1] / limits[0]) ** fraction

    period = between(ranges.p, case.f_p)
    return types.SimpleNamespace(
        P=period, a=between(ranges.a, case.f_a), e=case.e, inc=math.radians(case.inc), omega=math.radians(case.omega),
        Omega=math.radians(case.Omega), dt_peri=case.phase * period, ln_f=case.f_f * math.log(ranges.flux_floor),
        ln_s=(2 * case.f_s - 1) * math.log(S_MAX), J=between(ranges.jitter, case.f_j),
    )  # fmt: skip


def kepler_orbit(case, truth):
    return KeplerOrbit(truth.P, truth.dt_peri, truth.e, case.inc, case.omega, case.Omega, truth.a, t_ref=case.t_ref)


def sky(truth, since_t_ref):
    """``(dRA, ddec)`` of the orbit's elements, by the Thiele-Innes constants and Kepler's equation."""
    anomaly = reference.kepler_bisect(2 * np.pi * (since_t_ref - truth.dt_peri) / truth.P, truth.e)
    x, y = np.cos(anomaly) - truth.e, math.sqrt(1 - truth.e**2) * np.sin(anomaly)
    A, B, F, G = reference.thiele_innes(truth.a, truth.inc, truth.omega, truth.Omega)
    return np.stack([B * x + G * y, A * x + F * y])


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def near(got, want, what, scale=1.0):
    """``|got - want| <= CHART_TOL * scale``; return the error over ``scale``."""
    error = float(np.max(np.abs(np.asarray(got) - np.asarray(want)))) / scale
    assert error <= CHART_TOL, f"{what}: error {error:.3g}"
    return error


def check_truth_chart(chart, name, marginal, cases):
    """Decode ``chart(space, orbit, t_anchor, ln_f, ln_s, jitter=...)`` with the reference; return the largest error."""
    r = RANGES[name]
    space = chart_space(name, marginal)
    worst, compared_nodes = 0.0, 0
    for case in cases:
        truth = truth_of(case, r)
        keywords = dict(jitter=truth.J) if marginal else {}
        x = np.asarray(chart(space, kepler_orbit(case, truth), case.anchor, truth.ln_f, truth.ln_s, **keywords), float)
        assert x.shape == (9 + len(r.blocks) + int(marginal),), f"length: {x.shape}"
        J = dict(J_lo=r.jitter[0], J_hi=r.jitter[1]) if marginal else {}
        got = reference.decode(x, t_a=case.anchor, P_lo=r.p[0], P_hi=r.p[1], a_lo=r.a[0], a_hi=r.a[1], e_max=r.e_max,
                               f_min=r.flux_floor, S=S_MAX, **J)  # fmt: skip
        errors = [
            near(got.P, truth.P, "period", truth.P),
            near(got.a, truth.a, "semimajor axis", truth.a),
            near(got.e, truth.e, "eccentricity"),
            near(got.cos_i, math.cos(truth.inc), "cos i"),
            near(got.ln_f, truth.ln_f, "ln f"),
            near(got.ln_s, np.full(len(r.blocks), truth.ln_s), "ln s"),
            near(np.linalg.norm(x[1:5]), RADIUS, "radius of y_z"),
        ]
        if marginal:
            errors.append(near(got.J, truth.J, "jitter", truth.J))
        times = np.linspace(-5 * truth.P, 5 * truth.P, 25)  # days since t_ref, as the anchor is
        errors.append(near(np.stack(got.position(times)[:2]), sky(truth, times), "position", truth.a))
        if truth.e >= 0.05 and 2.0 <= case.inc <= 178.0:
            node = wrap(got.Omega - truth.Omega)
            half_turn = 0.0 if abs(node) < math.pi / 2 else math.pi
            errors.append(near(wrap(node - half_turn), 0.0, "node"))
            errors.append(near(wrap(got.omega - truth.omega - half_turn), 0.0, "periastron argument"))
            compared_nodes += 1
        worst = max(worst, *errors)
    assert compared_nodes > 0, "no case compared omega and Omega"
    return worst


@pytest.mark.validates("virgil.orbit_cells.truth_chart", roots=ROOT)
@pytest.mark.parametrize("marginal", [False, True], ids=["fixed jitter", "marginal jitter"])
@pytest.mark.parametrize("name", list(RANGES))
def test_truth_chart(name, marginal):
    e_max = RANGES[name].e_max
    cases = named_cases(e_max) + random_cases(np.random.default_rng(10), e_max)
    record("truth_chart_error", check_truth_chart(orbit_cells.truth_chart, name, marginal, cases))


@pytest.mark.validates("virgil.orbit_cells.truth_chart", roots=ROOT)
@pytest.mark.parametrize("name", list(RANGES))
def test_truth_chart_defaults_to_the_reference_jitter(name):
    r = RANGES[name]
    case = Case(0.3)
    truth = truth_of(case, r)
    x = np.asarray(orbit_cells.truth_chart(chart_space(name, True), kepler_orbit(case, truth), case.anchor, truth.ln_f))
    got = reference.decode(x, t_a=case.anchor, P_lo=r.p[0], P_hi=r.p[1], a_lo=r.a[0], a_hi=r.a[1], e_max=r.e_max,
                           f_min=r.flux_floor, S=S_MAX, J_lo=r.jitter[0], J_hi=r.jitter[1])  # fmt: skip
    near(got.J, r.jitter_ref, "jitter", r.jitter_ref)
    near(got.ln_s, np.zeros(len(r.blocks)), "ln s")


def logit(p):
    return math.log(p) - math.log1p(-p)


def encode_chart(name, space, orbit, t_anchor, ln_f, ln_s=0.0, jitter=None, *, fault=None):
    """The chart vector, written here by inverting the decoding, with at most one deliberate fault."""
    r = RANGES[name]
    P, a, e = float(orbit.period), float(orbit.a_mas), float(orbit.ecc)
    since = t_anchor - (orbit.t_ref if fault == "anchor as absolute time" else 0.0)
    M = 2 * math.pi * (since - float(orbit.dt_peri)) / P
    if fault == "mean anomaly negated":
        M = -M
    angles = (math.radians(float(v)) for v in (orbit.inc, orbit.omega, orbit.Omega))
    u, V = reference.uv_from_abfg(*reference.thiele_innes(a, *angles))
    u, V = u * np.exp(1j * M), V * np.exp(1j * M)
    if fault == "u and V swapped":
        u, V = V, u
    z = np.array([np.sqrt(u).real, np.sqrt(u).imag, np.sqrt(V).real, np.sqrt(V).imag])
    k = e * np.exp(1j * M)
    zeta = k if fault == "no square root" else np.sqrt(k)
    disc = zeta / (r.e_max if fault == "disc scaled by e_max" else math.sqrt(r.e_max))
    disc = np.array([disc.real, disc.imag])
    fraction_f = ln_f / math.log(r.flux_floor)
    w_f = logit(fraction_f if fault == "ln f from the wrong end" else 1.0 - fraction_f)
    x = [
        logit(math.log(P / r.p[0]) / math.log(r.p[1] / r.p[0])),
        *(RADIUS * z / np.linalg.norm(z)),
        logit(math.log(a / r.a[0]) / math.log(r.a[1] / r.a[0])),
        *(disc / math.sqrt(1.0 - disc @ disc)),
        w_f,
        *([logit((ln_s / math.log(S_MAX) + 1) / 2)] * len(r.blocks)),
    ]
    if jitter is not None:
        x.append(logit(math.log(jitter / r.jitter[0]) / math.log(r.jitter[1] / r.jitter[0])))
    return np.array(x)


# the quantity each fault must be caught by
CHART_FAULTS = {
    "mean anomaly negated": "position",
    "no square root": "eccentricity",
    "u and V swapped": "cos i",
    "disc scaled by e_max": "eccentricity",
    "ln f from the wrong end": "ln f",
    "anchor as absolute time": "position",
}


@pytest.mark.validates("virgil.orbit_cells.truth_chart", roots=ROOT, kind="control")
@pytest.mark.parametrize("fault", CHART_FAULTS)
def test_truth_chart_check_rejects_a_faulty_chart(fault):
    name = "narrow"
    # e = e_max / 2 keeps the wrongly scaled disc coordinate inside the unit disc
    cases = [Case(0.3, t_ref=60000.5, anchor=1234.5), Case(0.25, omega=250.0, Omega=200.0)]
    encoder = functools.partial(encode_chart, name)
    check_truth_chart(encoder, name, True, cases)  # without the fault the encoder passes
    with pytest.raises(AssertionError, match=f"^{CHART_FAULTS[fault]}: "):
        check_truth_chart(functools.partial(encoder, fault=fault), name, True, cases)


# ------------------------------------------------------------------ block_variance

DIM = 11  # (w_P, y_z[4], w_a, y_zeta[2], w_f, w_s[2])
Z_BLOCK = np.arange(1, 6)  # (y_z, w_a)
THETA_BLOCK = np.setdiff1d(np.arange(DIM), Z_BLOCK)
NU = 5.0
REDRAWS = 20000
VALUE_TOL = 0.10  # 8 standard errors of a variance from 20000 draws with kurtosis <= 4
ZERO = 1e-20  # rounding of ln q (about 1e-13), squared, with margin
TARGET_VARIANCE = 4.0  # far from 1, so that a standard deviation cannot pass


def covariance(signs, scale):
    """Equicorrelated at 0.7 in modulus: strong correlations between the blocks."""
    v = np.asarray(signs, float)
    return scale**2 * (0.3 * np.eye(DIM) + 0.7 * np.outer(v, v))


# two broad modes, so that their symmetry images overlap and the other components matter
MEANS = np.array(
    [
        [0.3, 1.0, -1.2, 0.5, 0.6, 0.2, 0.4, -0.3, 0.5, 0.1, -0.2],
        [0.9, 0.8, -0.7, 1.1, -0.4, -0.3, -0.5, 0.6, -0.2, -0.4, 0.3],
    ]
)
COVS = np.array(
    [covariance([1, -1, 1, 1, -1, 1, -1, 1, 1, -1, 1], 0.5), covariance([1, 1, -1, 1, 1, -1, 1, 1, -1, 1, -1], 0.65)]
)
HEIGHTS = np.array([0.0, -1.0])
CONSTANTS = reference.mixture_constants(MEANS, COVS, HEIGHTS)


def components():
    """``(ln weight, mean, scale)`` of the 32 t components: each mode at each of its 16 images."""
    out = []
    for m, mean in enumerate(MEANS):
        for g in reference.symmetry_group(DIM):
            out.append((CONSTANTS["ln_w"][m] - math.log(16), g @ mean, g @ COVS[m] @ g.T))
    return out


def responsibilities(x):
    return np.array([w + stats.multivariate_t(loc=m, shape=c, df=NU).logpdf(x) for w, m, c in components()])


def draw_points():
    """Two "importance draws": a decoy, and x*, off-centre in the second mode's fourth image."""
    g = reference.symmetry_group(DIM)[3]
    offset = np.array([1.9, -1.4, 1.1, 1.6, -0.9, 1.3, -1.7, 1.2, 0.8, -1.5, 1.0])
    x_star = g @ (MEANS[1] + np.linalg.cholesky(COVS[1]) @ offset)
    decoy = MEANS[0] + 0.1
    return decoy, x_star


def dominant(x_star):
    lr = responsibilities(x_star)
    order = np.argsort(lr)
    # premise: x* belongs clearly to one component, so that m* is not a matter of rounding
    assert lr[order[-1]] - lr[order[-2]] > 0.1
    return components()[order[-1]]


def conditional_variance(x_star, free, b):
    _, mean, scale = dominant(x_star)
    fixed = np.setdiff1d(np.arange(DIM), free)
    return reference.t_conditional_variance(NU, mean, scale, fixed, x_star[fixed], b[free])


def block_cases():
    """``(label, b, expected var z, expected var theta)``; each non-zero expected variance is ``TARGET_VARIANCE``."""
    _, x_star = draw_points()
    direction = np.array([0.8, 1.0, -0.6, 0.7, 0.5, 1.2, -0.9, 0.6, 1.1, -0.7, 0.4])
    parts = []
    for free in (Z_BLOCK, THETA_BLOCK):
        b = np.zeros(DIM)
        b[free] = direction[free]
        parts.append(b * math.sqrt(TARGET_VARIANCE / conditional_variance(x_star, free, b)))
    b_z, b_t = parts
    both = b_z + b_t
    return [
        ("b on z", b_z, conditional_variance(x_star, Z_BLOCK, b_z), 0.0),
        ("b on theta", b_t, 0.0, conditional_variance(x_star, THETA_BLOCK, b_t)),
        ("b on both", both, conditional_variance(x_star, Z_BLOCK, both), conditional_variance(x_star, THETA_BLOCK, both)),
    ]


def stand_in(b):
    """A fit whose log target is ``ln q + b.x``, so that ``ln w = b.x``."""
    slope = jnp.asarray(b)
    space = types.SimpleNamespace(
        d=DIM, dtype=np.dtype("float64"),
        loglike=lambda v: reference.log_mixture(v, CONSTANTS, xp=jnp) + jnp.dot(slope, v),
        logprior=lambda v: 0.0,
    )  # fmt: skip
    decoy, x_star = draw_points()
    modes = [Mode(mean, float(h), cov, 3.0) for mean, cov, h in zip(MEANS, COVS, HEIGHTS)]
    evidence = types.SimpleNamespace(x=np.stack([decoy, x_star]), log_w=np.array([-1.0, 3.0]))
    return types.SimpleNamespace(space=space, modes=modes, shared=[], evidence=evidence)


def check_block_variance(diagnostic):
    """``diagnostic(fit, key, n=...)`` against the three cases; return the failures and the largest relative error."""
    failures, worst = [], 0.0
    for k, (label, b, want_z, want_theta) in enumerate(block_cases()):
        out = diagnostic(stand_in(b), jax.random.PRNGKey(20 + k), n=REDRAWS)
        for key, want in (("var_lnw_z", want_z), ("var_lnw_theta", want_theta)):
            got = float(out[key])
            if want == 0.0:
                if not 0.0 <= got < ZERO:
                    failures.append(f"not zero: {label}, {key} = {got:.3g}")
                continue
            error = abs(got / want - 1.0)
            worst = max(worst, error)
            if not error <= VALUE_TOL:
                failures.append(f"value: {label}, {key} = {got:.4g}, not {want:.4g}")
    return failures, worst


@pytest.mark.validates("virgil.orbit_cells.block_variance", roots=ROOT)
def test_block_variance():
    failures, worst = check_block_variance(orbit_cells.block_variance)
    assert not failures, "; ".join(failures)
    record("block_variance_relative_error", worst)


@pytest.mark.validates("virgil.orbit_cells.block_variance", roots=ROOT)
def test_block_variance_is_nan_without_modes_or_draws():
    fit = stand_in(block_cases()[2][1])
    for broken in (dict(modes=[]), dict(evidence=None)):
        other = types.SimpleNamespace(**{**vars(fit), **broken})
        out = orbit_cells.block_variance(other, jax.random.PRNGKey(0))
        assert math.isnan(out["var_lnw_z"]) and math.isnan(out["var_lnw_theta"]), (list(broken), out)


def own_block_variance(fit, key, n, fault=None):
    """The diagnostic written here with NumPy draws, with at most one deliberate fault."""
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
    x_star = fit.evidence.x[int(np.argmax(fit.evidence.log_w))]
    ln_w, mean, scale = dominant(x_star)
    z_block = Z_BLOCK[:-1] if fault == "w_a in the theta block" else Z_BLOCK
    blocks = {"var_lnw_z": z_block, "var_lnw_theta": np.setdiff1d(np.arange(DIM), z_block)}
    if fault == "blocks swapped":
        blocks = {"var_lnw_z": blocks["var_lnw_theta"], "var_lnw_theta": blocks["var_lnw_z"]}
    component = stats.multivariate_t(loc=mean, shape=scale, df=NU)
    out = {}
    for name, free in blocks.items():
        fixed = np.setdiff1d(np.arange(DIM), free)
        _, dof, mu, cov = reference.t_conditional(NU, mean, scale, fixed, x_star[fixed])
        if fault == "nu for nu + d_c":
            cov, dof = cov * dof / NU, NU
        elif fault == "no scale factor":
            r = x_star[fixed] - mean[fixed]
            delta = r @ np.linalg.solve(scale[np.ix_(fixed, fixed)], r)
            cov = cov * dof / (NU + delta)
        elif fault == "marginal redraws":
            dof, mu, cov = NU, mean[free], scale[np.ix_(free, free)]
        x = np.tile(x_star, (n, 1))
        noise = rng.standard_normal((n, len(free))) @ np.linalg.cholesky(cov).T
        x[:, free] = mu + noise / np.sqrt(rng.chisquare(dof, n) / dof)[:, None]
        target = np.asarray(jax.vmap(fit.space.loglike)(jnp.asarray(x)))
        if fault == "only the nearest component":
            ln_q = math.log(0.9) + ln_w + component.logpdf(x)
        else:
            ln_q = reference.log_mixture(x, CONSTANTS)
        out[name] = float(np.var(target - ln_q))
        if fault == "standard deviation":
            out[name] = math.sqrt(out[name])
    return out


# the kind of failure each fault must be caught by
BLOCK_FAULTS = {
    "nu for nu + d_c": "value",
    "no scale factor": "value",
    "marginal redraws": "value",
    "blocks swapped": "value",
    "w_a in the theta block": "value",
    "standard deviation": "value",
    "only the nearest component": "not zero",
}


@pytest.mark.validates("virgil.orbit_cells.block_variance", roots=ROOT, kind="control")
def test_block_variance_check_passes_the_version_without_a_fault():
    failures, _ = check_block_variance(own_block_variance)
    assert not failures, "; ".join(failures)


@pytest.mark.validates("virgil.orbit_cells.block_variance", roots=ROOT, kind="control")
@pytest.mark.parametrize("fault", BLOCK_FAULTS)
def test_block_variance_check_rejects_a_faulty_diagnostic(fault):
    failures, _ = check_block_variance(functools.partial(own_block_variance, fault=fault))
    assert any(f.startswith(BLOCK_FAULTS[fault] + ":") for f in failures), (fault, failures)
