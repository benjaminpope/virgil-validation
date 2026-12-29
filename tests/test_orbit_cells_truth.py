"""Four functions of ``virgil.orbit_cells`` against a blind reference (design/trust_specs/tc10_orbit_cells_truth.md).

The functions are ``truth_chart``, ``block_variance``, ``oracle_evidence`` and ``persist_arrays``. The expected values come from
``_orbit_chart_reference.py``, written from a mathematical specification alone. Each node's
checks are given the function under test or what it returned, so that a control can give the same check a version with one
fault and require it to fail.
"""

import ast
import dataclasses
import functools
import math
import pathlib
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats
from scipy.special import betaln, logsumexp

import _orbit_chart_reference as reference
from evidence.plugin import record
from virgil import orbit_cells
from virgil.mode_search import Mode
from virgil.night_summaries import NightPeak, NightSummary
from virgil.orbits import KeplerOrbit

pytestmark = pytest.mark.x64

S_MAX = 10.0  # ln s uniform on +-ln 10 (design/orbit_alias_cycles.md section 1.1)
ERRORS = np.array([0.3, 0.3, 0.3, 0.3, 0.1])  # mas, mas, mas/d, mas/d, ln f
# position, rate and ln f of a peak are correlated, as they are in real data, and no two of them alike
CORRELATION = np.array(
    [
        [1.00, 0.45, 0.50, -0.10, 0.40],
        [0.45, 1.00, 0.20, 0.35, -0.30],
        [0.50, 0.20, 1.00, -0.25, 0.15],
        [-0.10, 0.35, -0.25, 1.00, -0.20],
        [0.40, -0.30, 0.15, -0.20, 1.00],
    ]
)

# ------------------------------------------------------------------ seeds and caches
#
# Each cached value is asked for through an uncached function that builds its generator every time. So every test that uses a
# seed builds one, which is how the seed sweep (src/evidence/seedsweep.py) knows that it reached the test.


def rng_state(seed):
    """The state ``np.random.default_rng(seed)`` starts from, as a key for a cache."""
    state = np.random.default_rng(seed).bit_generator.state["state"]
    return state["state"], state["inc"]


def rng_from(state):
    """The generator that ``rng_state`` was read from."""
    bits = np.random.PCG64()
    bits.state = dict(bit_generator="PCG64", state=dict(state=state[0], inc=state[1]), has_uint32=0, uinteger=0)
    return np.random.Generator(bits)


def key_words(seed):
    """``PRNGKey(seed)`` as a tuple of integers."""
    return tuple(int(word) for word in np.asarray(jax.random.PRNGKey(seed)))


def key_from(words):
    return jnp.asarray(words, jnp.uint32)


def teardown_module():
    """Free the fits and draws: a shard runs other modules after this one."""
    for cached in (_chart_space, _live_fit, _quadrature, _own_draws):
        cached.cache_clear()


# ------------------------------------------------------------------ the reference itself

CHECK_LIMITS = dict(P_lo=40 / 7, P_hi=8.0, a_lo=4.0, a_hi=9.0, e_max=0.6, f_min=1e-3)
CHECK_T = np.array([0.0, 2.3, 7.1])


@pytest.mark.validates(
    "virgil.orbit_cells.truth_chart",
    "virgil.orbit_cells.block_variance",
    "virgil.orbit_cells.oracle_evidence",
    "virgil.orbit_cells.persist_arrays",
    roots=["mathematics"],
    kind="reference",
)
def test_the_reference_imports_only_numpy_and_scipy():
    """It stands outside ``src/crosscheck``, which is all that ``test_independence.py`` looks at."""
    imported = set()
    for node in ast.walk(ast.parse(pathlib.Path(reference.__file__).read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or ".").split(".")[0])
    assert imported <= {"numpy", "scipy"} | sys.stdlib_module_names, imported


def physical(x):
    """The orbit a chart vector decodes to, with the free radius of y: (ln P, e, M_a, A, B, F, G, |y|, ln f, ln s)."""
    o = reference.decode(x, t_a=3.7, S=S_MAX, **CHECK_LIMITS)
    return np.array([math.log(o.P), o.e, o.M_a, o.A, o.B, o.F, o.G, np.linalg.norm(x[1:5]), o.ln_f, o.ln_s[0]])


def difference(p, q):
    d = p - q
    d[2] = (d[2] + math.pi) % (2 * math.pi) - math.pi
    return d


@pytest.mark.validates(
    "virgil.orbit_cells.truth_chart",
    "virgil.orbit_cells.block_variance",
    "virgil.orbit_cells.oracle_evidence",
    "virgil.orbit_cells.persist_arrays",
    roots=["mathematics"],
    kind="reference",
)
def test_the_references_prior_is_the_declared_one_in_its_chart():
    """Change of variables: the declared prior (ln P, e, M, ln f and ln s uniform, the isotropic one of A, B, F, G, a chi_4
    radius) times the Jacobian of ``decode`` is the sum of ``log_prior_x`` over the vectors that decode to one orbit."""
    lim = CHECK_LIMITS
    uniform = (math.log(lim["P_hi"] / lim["P_lo"]), lim["e_max"], 2 * math.pi, -math.log(lim["f_min"]), 2 * math.log(S_MAX))
    rng, h = np.random.default_rng(6), 1e-5
    for x in np.clip(rng.standard_normal((6, 10)), -2, 2):
        steps = h * np.eye(10)
        jacobian = [
            (8 * difference(physical(x + s), physical(x - s)) - difference(physical(x + 2 * s), physical(x - 2 * s))) / (12 * h)
            for s in steps
        ]
        orbit = physical(x)
        images = [g @ x for g in reference.symmetry_group(10)]
        same = [v for v in images if np.abs(difference(physical(v), orbit)).max() < 1e-9]
        assert len(same) == 8, len(same)  # the other eight have (A, B, F, G) of the opposite sign: the label swap
        got = np.logaddexp.reduce(reference.log_prior_x(np.array(same)))
        expected = float(reference.log_prior_abfg(*orbit[3:7], lim["a_lo"], lim["a_hi"])) + stats.chi(4).logpdf(orbit[7])
        expected += np.linalg.slogdet(jacobian)[1] - sum(math.log(width) for width in uniform)
        assert abs(got - expected) < 1e-6, (got, expected)


def check_nights(inc, errors, correlated, ln_f):
    """Three one-peak nights without noise on an orbit of P 6.6 d, e 0.3, a 6 mas."""
    cov = (CORRELATION if correlated else np.eye(5)) * np.outer(errors, errors)
    A, B, F, G = reference.thiele_innes(6.0, *np.radians([inc, 40.0, 70.0]))
    n = 2 * np.pi / 6.6
    x, y, dx, dy = reference._basis(n * (CHECK_T - 2.0), 0.3, n)
    means = np.stack([B * x + G * y, A * x + F * y, B * dx + G * dy, A * dx + F * dy, np.full(3, ln_f)], 1)
    return [reference.Night(float(t), -20.0, (reference.Peak(m, cov, 0.0, 20.0, 20.0),)) for t, m in zip(CHECK_T, means)]


def prior_under_a_gaussian(mean, cov, a, ln_f_min, rng, n):
    """``(mean, standard error)`` of the prior density of (A, B, F, G), cut to the range of ln f, over a Gaussian in
    (A, B, F, G, ln f).

    With u and V the two circular parts of the orbit, the prior goes as 1 / (|u| |V|). Near face-on one of them is close to
    zero, where Gaussian draws have no finite variance. So half the draws of that pair are uniform in radius and angle, whose
    factor of the radius cancels the pole, and each draw is weighted by the Gaussian over the mixture of the two."""
    to_uv = np.array([[1, 0, 0, 1, 0], [0, 1, -1, 0, 0], [1, 0, 0, -1, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 1.0]])
    m, c = to_uv @ mean, to_uv @ cov @ to_uv.T
    pair = min(([0, 1], [2, 3]), key=lambda ij: np.linalg.norm(m[ij]))
    rest = [i for i in range(5) if i not in pair]
    gain = c[np.ix_(pair, rest)] @ np.linalg.inv(c[np.ix_(rest, rest)])
    conditional = c[np.ix_(pair, pair)] - gain @ c[np.ix_(rest, pair)]
    x = np.empty((n, 5))
    x[:, rest] = m[rest] + rng.standard_normal((n, 3)) @ np.linalg.cholesky(c[np.ix_(rest, rest)]).T
    centre = m[pair] + (x[:, rest] - m[rest]) @ gain.T
    r_max = math.sqrt(np.trace(conditional))
    radius, angle = r_max * rng.random(n), 2 * np.pi * rng.random(n)
    radial = np.stack([radius * np.cos(angle), radius * np.sin(angle)], 1)
    gaussian = centre + rng.standard_normal((n, 2)) @ np.linalg.cholesky(conditional).T
    x[:, pair] = np.where(rng.random((n, 1)) < 0.5, radial, gaussian)
    r = np.linalg.norm(x[:, pair], axis=1)
    p = stats.multivariate_normal(np.zeros(2), conditional).pdf(x[:, pair] - centre)
    q = 0.5 * p + 0.5 * (r < r_max) / (2 * np.pi * r_max * r)
    original = x @ np.linalg.inv(to_uv).T
    inside = (original[:, 4] < 0) & (original[:, 4] > ln_f_min)
    value = p / q * np.exp(reference.log_prior_abfg(*original[:, :4].T, *a)) * inside
    return value.mean(), value.std() / math.sqrt(n)


@pytest.mark.validates(
    "virgil.orbit_cells.oracle_evidence",
    "virgil.orbit_cells.persist_arrays",
    roots=["mathematics"],
    kind="reference",
    alpha=1e-5,
)
@pytest.mark.parametrize("inc,rules", [(55.0, ("_E_gauss_hermite", "_E_polar")), (4.0, ("_E_polar",))])
def test_the_references_amplitude_rules_with_correlated_peaks(inc, rules):
    """The mean of the prior over the Gaussian of (A, B, F, G, ln f) at one period, eccentricity and phase, with ln f close to
    its bound, by both rules and by random draws. Near face-on only the polar rule is used, and only it is right."""
    nights = check_nights(inc, ERRORS, True, -0.05)
    ln_f_min, a = math.log(CHECK_LIMITS["f_min"]), (CHECK_LIMITS["a_lo"], CHECK_LIMITS["a_hi"])
    cfg = dict(a_lo=a[0], a_hi=a[1], La=math.log(a[1] / a[0]), lnfmin=ln_f_min, lnS=0.0, n_polar=16, gh=reference._gh_nodes(5))
    precision = np.linalg.inv(nights[0].peaks[0].cov)
    data = [(precision, precision @ night.peaks[0].m) for night in nights]
    at = [np.array([v]) for v in (math.log(6.6), 0.3, -2.0 * 2 * np.pi / 6.6)]
    normals = reference._night_normals(*at, CHECK_T, 0.0, data)
    peaks = [dict(L=0.0, n=20.0, c=20.0, mPm=float(night.peaks[0].m @ p_m)) for night, (_, p_m) in zip(nights, data)]
    solved = reference._solve_set(reference._Set((0, 1, 2), peaks, cfg), dict(enumerate(normals)))
    cov = np.linalg.inv(sum(lam[0] for lam, _ in normals))
    mean, scale = cov @ sum(g[0] for _, g in normals), 1.5
    value, error = prior_under_a_gaussian(mean, scale**2 * cov, a, ln_f_min, np.random.default_rng(7), 400_000)
    expected, error = math.log(value), error / value
    assert error < 0.005, error
    for rule in rules:
        got = float(getattr(reference, rule)(solved, np.arange(1), np.array([scale]), cfg)[0])
        assert abs(got - expected) < 5 * error + 0.002, (rule, got, expected, error)


@pytest.mark.validates(
    "virgil.orbit_cells.oracle_evidence",
    "virgil.orbit_cells.persist_arrays",
    roots=["mathematics"],
    kind="reference",
    alpha=1e-5,
)
@pytest.mark.parametrize("inc,correlated,s_max", [(55.0, False, 1.0), (55.0, True, S_MAX), (2.0, True, 1.0)])
def test_the_references_evidence_against_draws_from_the_prior(inc, correlated, s_max):
    """``log_evidence`` against the mean of ``log_integrand`` over draws of the declared prior, on three broad nights."""
    nights = check_nights(inc, np.array([6.0, 6.0, 6.0, 6.0, 2.0]), correlated, -0.3)
    lim, n, rng = CHECK_LIMITS, 300_000, np.random.default_rng(8)
    grid = dict(n_P=16, n_e=8, n_M=32, n_polar=12, max_polar=300, max_gh=1000)
    quadrature = reference.log_evidence(nights, **lim, S=s_max, **grid)
    a = np.exp(rng.uniform(math.log(lim["a_lo"]), math.log(lim["a_hi"]), n))
    angles = [np.arccos(rng.uniform(-1, 1, n)), *rng.uniform(0, 2 * np.pi, (2, n))]
    ln_w = reference.log_integrand(
        nights, t_a=0.0, P=np.exp(rng.uniform(math.log(lim["P_lo"]), math.log(lim["P_hi"]), n)), e=rng.uniform(0, lim["e_max"], n),
        M_a=rng.uniform(0, 2 * np.pi, n), **dict(zip("ABFG", reference.thiele_innes(a, *angles))),
        ln_f=rng.uniform(math.log(lim["f_min"]), 0, n), ln_s=rng.uniform(-1, 1, n) * math.log(s_max),
    )  # fmt: skip
    w = np.exp(ln_w - ln_w.max())
    expected, error = ln_w.max() + math.log(w.mean()), w.std() / w.mean() / math.sqrt(n)
    error = math.hypot(error, quadrature["sampling_se"])
    assert error < 0.04, error
    assert abs(quadrature["ln_Z"] - expected) < 5 * error, (quadrature["ln_Z"], expected, error)


# ------------------------------------------------------------------ truth_chart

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


def chart_space(name, marginal):
    """The chart space of one cell, from a public fit of nights without peaks (no search)."""
    return _chart_space(name, marginal, key_words(0))


@functools.lru_cache(maxsize=None)
def _chart_space(name, marginal, key):
    r = RANGES[name]
    nights = tuple(NightSummary(float(t), 0.0, 1, r.blocks, (), -200.0) for t in FIT_TIMES)
    fit = orbit_cells.position_leg(
        nights, -20.0, orbit_cells.Cell(1, r.p[0], r.p[1], 0.0), key_from(key),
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


@pytest.mark.validates("virgil.orbit_cells.truth_chart", roots=["mathematics"])
@pytest.mark.parametrize("marginal", [False, True], ids=["fixed jitter", "marginal jitter"])
@pytest.mark.parametrize("name", list(RANGES))
def test_truth_chart(name, marginal):
    e_max = RANGES[name].e_max
    cases = named_cases(e_max) + random_cases(np.random.default_rng(10), e_max)
    record("truth_chart_error", check_truth_chart(orbit_cells.truth_chart, name, marginal, cases))


@pytest.mark.validates("virgil.orbit_cells.truth_chart", roots=["mathematics"])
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


@pytest.mark.validates("virgil.orbit_cells.truth_chart", roots=["mathematics"], kind="control")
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
HEIGHTS = np.array([-3.0, 0.0])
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
    """Two "importance draws": a decoy, and x*, between the two modes in their fourth image."""
    g = reference.symmetry_group(DIM)[3]
    offset = np.array([1.9, -1.4, 1.1, 1.6, -0.9, 1.3, -1.7, 1.2, 0.8, -1.5, 1.0])
    x_star = g @ (0.5 * (MEANS[0] + MEANS[1]) + 0.5 * np.linalg.cholesky(COVS[0]) @ offset)
    decoy = MEANS[0] + 0.1
    return decoy, x_star


def wrong_choices(x_star):
    """Indices into ``components()`` of the m* of two wrong rules: the nearest, and the largest density without the weights."""
    distance = [float((x_star - m) @ np.linalg.solve(c, x_star - m)) for _, m, c in components()]
    density = [stats.multivariate_t(loc=m, shape=c, df=NU).logpdf(x_star) for _, m, c in components()]
    return {"nearest": int(np.argmin(distance)), "no weights": int(np.argmax(density))}


def dominant(x_star):
    lr = responsibilities(x_star)
    order = np.argsort(lr)
    # premise: x* belongs clearly to one component, so that m* is not a matter of rounding
    assert lr[order[-1]] - lr[order[-2]] > 0.1
    # premise: neither wrong rule picks the mode of m* (``components()`` lists 16 images per mode)
    for rule, index in wrong_choices(x_star).items():
        assert index // 16 != order[-1] // 16, f"{rule} picks the same mode as the responsibility"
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
    """A fit whose log target, ``loglike + logprior``, is ``ln q + b.x``, so that ``ln w = b.x``."""
    slope = jnp.asarray(b)

    def logprior(v):
        return reference.log_prior_x(v, jnp)

    def loglike(v):
        return reference.log_mixture(v, CONSTANTS, xp=jnp) + jnp.dot(slope, v) - logprior(v)

    space = types.SimpleNamespace(d=DIM, dtype=np.dtype("float64"), loglike=loglike, logprior=logprior)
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


@pytest.mark.validates("virgil.orbit_cells.block_variance", roots=["mathematics"])
def test_block_variance():
    failures, worst = check_block_variance(orbit_cells.block_variance)
    assert not failures, "; ".join(failures)
    record("block_variance_relative_error", worst)


@pytest.mark.validates("virgil.orbit_cells.block_variance", roots=["mathematics"])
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
    if fault in ("m* the nearest", "m* without the weights"):
        rule = "nearest" if fault == "m* the nearest" else "no weights"
        ln_w, mean, scale = components()[wrong_choices(x_star)[rule]]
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
        if fault != "prior left out of the target":
            target = target + np.asarray(jax.vmap(fit.space.logprior)(jnp.asarray(x)))
        if fault == "only m* in ln q":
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
    "only m* in ln q": "not zero",
    "prior left out of the target": "not zero",
    "m* the nearest": "value",
    "m* without the weights": "value",
}


@pytest.mark.validates("virgil.orbit_cells.block_variance", roots=["mathematics"], kind="reference")
def test_block_variance_check_passes_the_version_without_a_fault():
    failures, _ = check_block_variance(own_block_variance)
    assert not failures, "; ".join(failures)


@pytest.mark.validates("virgil.orbit_cells.block_variance", roots=["mathematics"], kind="control")
@pytest.mark.parametrize("fault", BLOCK_FAULTS)
def test_block_variance_check_rejects_a_faulty_diagnostic(fault):
    failures, _ = check_block_variance(functools.partial(own_block_variance, fault=fault))
    assert any(f.startswith(BLOCK_FAULTS[fault] + ":") for f in failures), (fault, failures)


# ------------------------------------------------------------------ the live fit: oracle_evidence and persist_arrays

TRUTH = KeplerOrbit(6.6, 2.0, 0.3, 55.0, 40.0, 70.0, 6.0)
NIGHT_T = np.array([0.0, 2.3, 7.1, 12.4, 20.0])
PEAK_COV = CORRELATION * np.outer(ERRORS, ERRORS)
N_OBS = 20.0  # n = chi2 of each night's one error block
B_K = -20.0
LIMITS = dict(P_lo=40 / 7, P_hi=8.0, a_lo=4.0, a_hi=9.0, e_max=0.6, f_min=1e-3, S=S_MAX)
COARSE = dict(n_P=64, n_e=24, n_M=96)  # the quadrature's grid change is measured against this
MOVED, DOUBLE = 3, 2  # the night moved off the orbit, and the night given a second peak
WRONG_PEAK = np.array([3.0, -3.0, 1.0, 1.0, 0.0])
WRONG_ORBIT = KeplerOrbit(7.6, 1.0, 0.1, 120.0, 200.0, 20.0, 8.5)  # in the cell, far from the truth
WRONG_LN_F = -5.0
N_INLIERS_TOL = 0.01  # of the planted mode's four inliers: an integer count
SAME_MODE = 1e-6  # in the chart: two symmetry images of one mode
ONE_PEAK_LABELS = [0, 0, 0, -1, 0]  # one peak a night; night MOVED is an outlier
N_DRAWS = 4000  # virgil's default importance draws
N_ORACLE = 16000  # draws per key of the oracle check (see the spec for why not the default)
ORACLE_PRECISION = 0.04  # n_is is raised until the rms error of the pilot keys is below this (see the spec)
PILOT_KEYS = (96, 97, 98, 99)  # not among the keys of the check, 100 and up
N_ORACLE_MAX = 32 * N_ORACLE
N_KEYS = 16
STUDENT = 6.5  # t, 15 degrees of freedom, two-sided false-alarm rate 1e-5
ESS_FACTOR = 2.0  # virgil's effective sample size against the test-side oracle's, medians over the keys
LAPLACE_TOL = 1e-3  # two Newton runs to one optimum
LN_Z_TOL = 1e-9
LN_W_TOL = 1e-7
CONDITION = 1e6


def states():
    """Each night's (dRA, dDec, rates, ln f): the truth plus noise of covariance ``PEAK_COV``, from normal draws clipped at 2,
    with one night moved off the orbit."""
    rng = np.random.default_rng(0)
    A, B, F, G = reference.thiele_innes(float(TRUTH.a_mas), *np.radians([float(TRUTH.inc), float(TRUTH.omega), float(TRUTH.Omega)]))
    n = 2 * np.pi / float(TRUTH.period)
    x, y, dx, dy = reference._basis(n * (NIGHT_T - TRUTH.t_ref - float(TRUTH.dt_peri)), float(TRUTH.ecc), n)
    m = np.stack([B * x + G * y, A * x + F * y, B * dx + G * dy, A * dx + F * dy, np.full(5, -2.0)], 1)
    m += np.clip(rng.standard_normal((5, 5)), -2, 2) @ np.linalg.cholesky(PEAK_COV).T
    m[MOVED, :4] = [-7, -5, 3, -3] if m[MOVED, 0] > 0 else [7, 5, -3, 3]
    return m


def peaks_of(kind):
    """The peaks of each night: ``one peak``, ``two peaks`` (a wrong one first on night ``DOUBLE``) or ``no peaks``."""
    if kind == "no peaks":
        return [[] for _ in NIGHT_T]
    peaks = [[m] for m in states()]
    if kind == "two peaks":
        peaks[DOUBLE] = [states()[DOUBLE] + WRONG_PEAK, states()[DOUBLE]]
    return peaks


def blind_nights(kind):
    return [
        reference.Night(float(t), B_K, tuple(reference.Peak(m, PEAK_COV, 0.0, N_OBS, N_OBS) for m in night))
        for t, night in zip(NIGHT_T, peaks_of(kind))
    ]


def position_fit(kind, key):
    n, precision = np.array([N_OBS]), np.linalg.inv(PEAK_COV)[None]
    nights = tuple(
        NightSummary(
            float(t), 0.0, 1, ("vis",), tuple(NightPeak(m, PEAK_COV, 0.0, n, n, precision, True) for m in night), -200.0
        )
        for t, night in zip(NIGHT_T, peaks_of(kind))
    )
    return orbit_cells.position_leg(
        nights, B_K, orbit_cells.Cell(2, LIMITS["P_lo"], LIMITS["P_hi"], 0.0), key, t_anchor=0.0, t_nights=NIGHT_T,
        a_range=(LIMITS["a_lo"], LIMITS["a_hi"]), e_max=LIMITS["e_max"], flux_floor=LIMITS["f_min"], posterior_draws=False,
    )  # fmt: skip


def live_fit(kind):
    """``(key, fit)`` of a public ``position_leg`` on the five nights."""
    return _live_fit(kind, key_words(1))


@functools.lru_cache(maxsize=None)
def _live_fit(kind, words):
    key = key_from(words)
    return key, position_fit(kind, key)


def decoded_parameters(x):
    """The blind decoding of chart vectors ``(n, 10)`` as the arrays ``log_integrand`` takes."""
    keys = ("t_a", "P_lo", "P_hi", "a_lo", "a_hi", "e_max", "f_min", "S")
    limits = dict(zip(keys, (0.0, *(LIMITS[k] for k in keys[1:]))))
    decoded = [reference.decode(v, **limits) for v in x]
    out = {k: np.array([getattr(o, k) for o in decoded]) for k in ("P", "e", "M_a", "A", "B", "F", "G", "ln_f")}
    out["ln_s"] = np.array([o.ln_s[0] for o in decoded])
    return out


def blind_log_target(x, nights):
    """The blind log integrand plus the blind chart prior."""
    return reference.log_integrand(nights, t_a=0.0, **decoded_parameters(x)) + reference.log_prior_x(x)


# ------------------------------------------------------------------ oracle_evidence


def quadrature():
    """``(ln Z, grid change)`` of the one-peak nights, with the guards on the reference itself."""
    return _quadrature(tuple(states().ravel()))


@functools.lru_cache(maxsize=None)
def _quadrature(_states):  # the nights' numbers, as the key of the cache
    nights = blind_nights("one peak")
    fine = reference.log_evidence(nights, **LIMITS)
    coarse = reference.log_evidence(nights, **LIMITS, **COARSE)
    carrying = [s["n_effective"] for s in fine["sets"] if s["fraction"] > 0.01]
    assert carrying and min(carrying) >= 50, ("the quadrature grid is too coarse", carrying)
    assert fine["left_out_bound"] < 2e-3, fine["left_out_bound"]
    return fine["ln_Z"], abs(fine["ln_Z"] - coarse["ln_Z"])


def all_outlier_log_z():
    k = len(NIGHT_T)
    return k * B_K + betaln(1 + k, 9) - betaln(1, 9)


# case: (the nights, the modes the fit is left with, the orbit given to the oracle)
ORACLE_CASES = {
    "missed mode": ("one peak", "none", "truth"),
    "mode found": ("one peak", "as found", "truth"),
    "no peaks": ("no peaks", "as found", "truth"),
    "wrong mode only": ("one peak", "wrong", "truth"),
    "wrong truth": ("one peak", "as found", "wrong orbit"),
}


def x_of(fit, orbit, ln_f):
    return np.asarray(orbit_cells.truth_chart(fit.space, orbit, 0.0, ln_f), float)


def wrong_mode(fit, cov_scale=1.0):
    """A mode at the wrong orbit, 1 nat below the fit's best and with ``cov_scale`` times its covariance."""
    best = max(fit.modes, key=lambda m: m.log_target)
    cov = cov_scale * np.asarray(best.cov, float)
    return Mode(x_of(fit, WRONG_ORBIT, WRONG_LN_F), best.log_target - 1.0, cov, 0.0)


def modes_on_the_orbit(modes):
    """How many found modes are the planted orbit: the images of the best, whose blind labels are checked to be the planted
    ones. Only these are converged on the optimum of the truth."""
    best = max(modes, key=lambda m: m.log_target)
    labels = blind_labels(np.asarray(best.x, float), blind_nights("one peak")).tolist()
    assert labels == ONE_PEAK_LABELS, f"premise: the best mode has labels {labels}"
    images = reference.symmetry_group(10) @ np.asarray(best.x, float)
    return sum(bool(np.abs(images - np.asarray(m.x, float)).max(axis=1).min() < SAME_MODE) for m in modes)


ORACLE_COLUMNS = {"log_z", "log_z_error", "ess", "laplace", "gap", "sd", "basin"}  # the docstring's seven, after oracle_


def check_oracle(runs, fit, expected, grid_change, basin, n_is=N_ORACLE):
    """The oracle's columns over ``N_KEYS`` keys against an expected ln Z; return ``(offset, scatter)``."""
    for r in runs:
        assert set(r) == {f"oracle_{c}" for c in ORACLE_COLUMNS}, f"columns: {sorted(r)}"
        assert math.isfinite(r["oracle_laplace"]), f"laplace: {r['oracle_laplace']}"
    ln_z = np.array([r["oracle_log_z"] for r in runs])
    errors = np.array([r["oracle_log_z_error"] for r in runs])
    assert len(runs) == N_KEYS and np.isfinite(ln_z).all(), f"ln Z: not finite, {ln_z}"
    scatter, offset = float(ln_z.std(ddof=1)), float(ln_z.mean() - expected)
    limit = STUDENT * scatter / math.sqrt(N_KEYS) + grid_change
    assert abs(offset) < limit, f"ln Z: mean off by {offset:.4f}, limit {limit:.4f}, scatter {scatter:.4f}"
    assert scatter < 0.1, f"scatter: {scatter:.4f}"
    ratio = scatter**2 / float(np.mean(errors**2))
    assert 0.1 < ratio < 5, f"variance: scatter squared over mean reported variance is {ratio:.3g}"
    for r in runs:
        gap = r["oracle_log_z"] - fit.log_z
        assert abs(r["oracle_gap"] - gap) < LN_Z_TOL, f"gap: {r['oracle_gap']}, not {gap}"
        sd = math.hypot(r["oracle_log_z_error"], fit.log_z_error)
        assert abs(r["oracle_sd"] - sd) < LN_Z_TOL, f"sd: {r['oracle_sd']}, not {sd}"
        assert 0 < r["oracle_ess"] <= n_is, f"ess: {r['oracle_ess']}"
        error = math.sqrt(max(1 / r["oracle_ess"] - 1 / n_is, 0.0))
        assert abs(r["oracle_log_z_error"] - error) < LN_Z_TOL, f"error: {r['oracle_log_z_error']}, not {error}"
        assert r["oracle_basin"] == basin, f"basin: {r['oracle_basin']}, not {basin}"
    return offset, scatter


def draws_for(fit, x_true):
    """The smallest ``n_is``, doubled from ``N_ORACLE``, at which the rms error reported over the pilot keys is at most
    ``ORACLE_PRECISION``, 2.5 times below the limit on the scatter. Measured at each ``n_is``: one key's error, scaled by
    1 / sqrt(n), can be far too small when few draws carry the weight."""
    n_is = N_ORACLE
    while True:
        pilots = [orbit_cells.oracle_evidence(fit, x_true, jax.random.PRNGKey(k), n_is=n_is) for k in PILOT_KEYS]
        if n_is >= N_ORACLE_MAX or np.mean([r["oracle_log_z_error"] ** 2 for r in pilots]) <= ORACLE_PRECISION**2:
            return n_is
        n_is *= 2


def mode_laplace(mode):
    """The Gaussian integral of a mode in its own ten coordinates: height, d/2 ln 2 pi and half the log determinant."""
    return mode.log_target + 5 * math.log(2 * math.pi) + 0.5 * np.linalg.slogdet(np.asarray(mode.cov, float))[1]


@pytest.mark.validates("virgil.orbit_cells.oracle_evidence", roots=["mathematics"], alpha=1e-4)
@pytest.mark.parametrize("case", ORACLE_CASES)
def test_oracle_evidence(case):
    kind, modes, orbit = ORACLE_CASES[case]
    fit = live_fit(kind)[1]
    assert bool(fit.modes) == (kind != "no peaks"), ("premise: the search finds a mode where there are peaks", fit.modes)
    found = modes_on_the_orbit(fit.modes) if fit.modes else 0
    best = max(fit.modes, key=lambda m: m.log_target) if fit.modes else None
    if modes == "none":
        fit = dataclasses.replace(fit, modes=[])
    elif modes == "wrong":
        fit = dataclasses.replace(fit, modes=[wrong_mode(fit)])
    x_true = x_of(fit, TRUTH, -2.0) if orbit == "truth" else x_of(fit, WRONG_ORBIT, WRONG_LN_F)
    n_is = draws_for(fit, x_true)
    record("oracle_n_is", n_is)
    runs = [orbit_cells.oracle_evidence(fit, x_true, jax.random.PRNGKey(100 + k), n_is=n_is) for k in range(N_KEYS)]
    expected, change = (all_outlier_log_z(), 0.0) if kind == "no peaks" else quadrature()
    # the found modes count only if the fit keeps them and the oracle is started at the truth
    basin = found if modes == "as found" and orbit == "truth" else 0
    offset, scatter = check_oracle(runs, fit, expected, change, basin, n_is)
    if best and orbit == "truth":  # the optimum is the planted orbit, so its own Gaussian integral is the best found mode's
        laplace = runs[0]["oracle_laplace"]
        assert abs(laplace - mode_laplace(best)) < LAPLACE_TOL, f"laplace: {laplace}, not {mode_laplace(best)}"
    if case in ("missed mode", "mode found"):  # the mixture is then the one that own_oracle builds, from the same modes
        own_runs = own_oracle(with_found=case == "mode found")[0]
        ess, own_ess = np.median([r["oracle_ess"] for r in runs]) / n_is, np.median([r["oracle_ess"] for r in own_runs]) / N_ORACLE
        record("oracle_ess_ratio", ess / own_ess)
        assert 1 / ESS_FACTOR < ess / own_ess < ESS_FACTOR, f"ess: median share {ess:.3f}, test-side {own_ess:.3f}"
    record("oracle_ln_z_offset", offset)
    record("oracle_ln_z_scatter", scatter)


@pytest.mark.validates("virgil.orbit_cells.oracle_evidence", roots=["mathematics"])
def test_oracle_evidence_basin_leaves_out_a_wrong_mode():
    fit = live_fit("one peak")[1]
    assert fit.modes, "premise: the search finds a mode"
    found = modes_on_the_orbit(fit.modes)
    other = dataclasses.replace(fit, modes=[wrong_mode(fit), *fit.modes])
    # the basin does not depend on the key, and ln Z with a wrong mode is checked above
    out = orbit_cells.oracle_evidence(other, x_of(fit, TRUTH, -2.0), jax.random.PRNGKey(100), n_is=N_ORACLE)
    assert out["oracle_basin"] == found, f"basin: {out['oracle_basin']}, not {found}"


def check_oracle_keeps_the_modes():
    """With a heavy mode elsewhere in the fit, few draws are left for the optimum: the effective sample size must fall as it
    does in the mixture written here."""
    fit = live_fit("one peak")[1]
    assert fit.modes, "premise: the search finds a mode"
    heavy, _ = own_modes("heavy")
    own = [np.median([own_ess(k, modes) for k in range(N_KEYS)]) for modes in ("heavy", False)]
    fall = own[0] / own[1]
    assert fall < 0.2, f"premise: the sample size here falls only to {fall:.3g}"
    x_true = x_of(fit, TRUTH, -2.0)

    def ess(modes):
        kept = dataclasses.replace(fit, modes=modes)
        runs = [orbit_cells.oracle_evidence(kept, x_true, jax.random.PRNGKey(200 + k), n_is=N_ORACLE) for k in range(N_KEYS)]
        return float(np.median([r["oracle_ess"] for r in runs]))

    ratio = ess([heavy]) / ess([]) / fall
    assert 1 / ESS_FACTOR < ratio < ESS_FACTOR, f"modes kept: the sample size falls to {ratio * fall:.3g}, not {fall:.3g}"
    return ratio


@pytest.mark.validates("virgil.orbit_cells.oracle_evidence", roots=["mathematics"], headline="ess_over_expected")
def test_oracle_evidence_keeps_the_fit_s_own_modes_in_the_mixture():
    record("ess_over_expected", check_oracle_keeps_the_modes())


@pytest.mark.validates("virgil.orbit_cells.oracle_evidence", roots=["mathematics"], kind="control")
def test_control_an_oracle_that_drops_the_fit_s_modes_is_rejected(monkeypatch):
    real = orbit_cells._cell_evidence
    monkeypatch.setattr(orbit_cells, "_cell_evidence", lambda space, modes, key, n_is: real(space, modes[-1:], key, n_is))
    with pytest.raises(AssertionError, match="modes kept"):
        check_oracle_keeps_the_modes()


def draw_prior(rng, n):
    """Draws of the blind chart prior."""
    x = rng.logistic(size=(n, 10))
    x[:, 1:5] = rng.standard_normal((n, 4))
    u, angle = rng.random(n), rng.random(n) * 2 * math.pi
    radius = np.sqrt(u / (1 - u))  # P(|q|^2 < t) = t / (1 + t)
    x[:, 6], x[:, 7] = radius * np.cos(angle), radius * np.sin(angle)
    return x


def own_modes(with_found):
    """The modes of the test-side mixture: the best found one, which is the truth's optimum, after the fit's own if asked,
    or after one ``heavy`` mode at the wrong orbit."""
    fit = live_fit("one peak")[1]
    modes = fit.modes
    best = max(modes, key=lambda m: m.log_target)
    if with_found == "heavy":
        return [wrong_mode(fit, cov_scale=2.5), best]
    return [*modes, best] if with_found else [best]


def own_constants(modes):
    return reference.mixture_constants([m.x for m in modes], [m.cov for m in modes], [m.log_target for m in modes])


def own_draws(k, source, with_found=False):
    """``(x, log target)`` of draws from the blind defensive ``mixture``, the ``prior`` alone or the ``modes`` alone."""
    return _own_draws(rng_state(1000 + k), source, with_found)


@functools.lru_cache(maxsize=None)
def _own_draws(state, source, with_found):
    rng = rng_from(state)
    x = draw_prior(rng, N_ORACLE)
    if source != "prior":
        modes = own_modes(with_found)
        which = rng.choice(len(modes), N_ORACLE, p=np.exp(own_constants(modes)["ln_w"]))
        images = reference.symmetry_group(10)[rng.integers(16, size=N_ORACLE)]
        roots = np.array([np.linalg.cholesky(np.asarray(m.cov, float)) for m in modes])[which]
        noise = np.einsum("nij,nj->ni", roots, rng.standard_normal((N_ORACLE, 10)))
        t = np.array([np.asarray(m.x, float) for m in modes])[which] + noise / np.sqrt(rng.chisquare(5, N_ORACLE) / 5)[:, None]
        from_prior = (rng.random(N_ORACLE) < 0.1) & (source == "mixture")
        x = np.where(from_prior[:, None], x, np.einsum("nij,nj->ni", images, t))
    return x, blind_log_target(x, blind_nights("one peak"))


def own_ess(k, with_found):
    """Effective sample size of the test-side mixture."""
    x, target = own_draws(k, "mixture", with_found)
    ln_w = target - reference.log_mixture(x, own_constants(own_modes(with_found)))
    return float(np.exp(2 * logsumexp(ln_w) - logsumexp(2 * ln_w)))


ORACLE_FAULTS = {
    "optimum not added": "ln Z",
    "16-fold split missing from q": "ln Z",
    "prior counted in q but never drawn": "ln Z",
    "gap negated": "gap",
}


def own_oracle(fault=None, with_found=False):
    """The oracle's columns written here, with at most one deliberate fault: for a fit without modes, or with those it found."""
    fit = live_fit("one peak")[1]
    modes = own_modes(with_found)
    constants = own_constants(modes)
    if fault == "16-fold split missing from q":
        constants["ln_coef"] = constants["ln_coef"] + math.log(16)
    source = {"optimum not added": "prior", "prior counted in q but never drawn": "modes"}.get(fault, "mixture")
    runs = []
    for k in range(N_KEYS):
        x, target = own_draws(k, source, with_found)
        ln_q = reference.log_prior_x(x) if fault == "optimum not added" else reference.log_mixture(x, constants)
        ln_w = target - ln_q
        ln_z = float(logsumexp(ln_w) - math.log(N_ORACLE))
        ess = float(np.exp(2 * logsumexp(ln_w) - logsumexp(2 * ln_w)))
        error = math.sqrt(max(1 / ess - 1 / N_ORACLE, 0.0))
        gap = ln_z - fit.log_z
        runs.append(
            dict(
                oracle_log_z=ln_z, oracle_log_z_error=error, oracle_ess=ess, oracle_basin=0,
                oracle_laplace=mode_laplace(modes[-1]),
                oracle_gap=-gap if fault == "gap negated" else gap, oracle_sd=math.hypot(error, fit.log_z_error),
            )  # fmt: skip
        )
    return runs, dataclasses.replace(fit, modes=[])


@pytest.mark.validates("virgil.orbit_cells.oracle_evidence", roots=["mathematics"], kind="reference", alpha=1e-4)
def test_oracle_evidence_check_passes_the_version_without_a_fault():
    runs, fit = own_oracle()
    check_oracle(runs, fit, *quadrature(), 0)


@pytest.mark.validates("virgil.orbit_cells.oracle_evidence", roots=["mathematics"], kind="control")
@pytest.mark.parametrize("fault", ORACLE_FAULTS)
def test_oracle_evidence_check_rejects_a_faulty_oracle(fault):
    runs, fit = own_oracle(fault)
    expected = quadrature()
    with pytest.raises(AssertionError, match=f"^{ORACLE_FAULTS[fault]}: "):
        check_oracle(runs, fit, *expected, 0)


# ------------------------------------------------------------------ persist_arrays

PLANTED = [0, 0, 1, -1, 0]  # the right peak of night DOUBLE is its second; night MOVED is an outlier


def saved(arrays, path):
    """The arrays as a user gets them back: written with ``np.savez``, read without pickles."""
    np.savez(path, **arrays)
    with np.load(path, allow_pickle=False) as loaded:
        return {k: loaded[k] for k in loaded.files}


def shapes(n_modes):
    k, d = len(NIGHT_T), 10
    return dict(
        mode_x=(n_modes, d), mode_cov=(n_modes, d, d), mode_log_target=(n_modes,), mode_n_inliers=(n_modes,),
        mode_labels=(n_modes, k), mode_inliers=(n_modes, k), key=(2,), is_x=(N_DRAWS, d), is_log_w=(N_DRAWS,),
    )  # fmt: skip


def blind_labels(x, nights):
    """Each night's best peak where it beats ``b_k``, else -1, for whichever label sign fits better."""
    p = {k: v[0] for k, v in decoded_parameters(x[None]).items()}
    fits = [reference.best_peaks(nights, sign, t_a=0.0, **p) for sign in (1.0, -1.0)]
    index, _, above = max(fits, key=lambda f: float(np.maximum(f[1], B_K).sum()))
    return np.where(above, index, -1)


def check_entries(arrays, fit):
    """Each saved mode against the fit's mode in the same place: the arrays are copies, so exactly."""
    for name, attribute in (
        ("mode_x", "x"), ("mode_cov", "cov"), ("mode_log_target", "log_target"), ("mode_n_inliers", "n_inliers")
    ):  # fmt: skip
        want = np.array([np.asarray(getattr(m, attribute), float) for m in fit.modes])
        assert np.array_equal(arrays[name], want), f"{name}: differs from the fit's modes"


def check_labels(arrays, nights):
    """The saved labels and inlier set of each saved mode against the blind best peak."""
    for x, labels, inliers in zip(arrays["mode_x"], arrays["mode_labels"], arrays["mode_inliers"]):
        want = blind_labels(x, nights)
        assert np.array_equal(labels, want), f"labels: {labels}, not {want}"
        assert np.array_equal(inliers, want >= 0), f"inliers: {inliers}, not {want >= 0}"


def check_persist(arrays, fit):
    """The loaded arrays against the fit they came from and the blind integrand; return the largest ln w difference."""
    n_modes = len(fit.modes)
    found = {k: v.shape for k, v in arrays.items()}
    assert found == shapes(n_modes), f"shapes: {found}"
    ln_w, nights = arrays["is_log_w"], blind_nights("two peaks")
    ln_z = float(logsumexp(ln_w) - math.log(len(ln_w)))
    assert abs(ln_z - fit.log_z) < LN_Z_TOL, f"ln Z: {ln_z}, not {fit.log_z}"
    ess = float(np.exp(2 * logsumexp(ln_w) - logsumexp(2 * ln_w)))
    assert abs(ess / fit.evidence.ess - 1) < LN_Z_TOL, f"ess: {ess}, not {fit.evidence.ess}"
    error = math.sqrt(max(1 / ess - 1 / len(ln_w), 0.0))
    assert abs(error - fit.log_z_error) < LN_Z_TOL, f"error: {error}, not {fit.log_z_error}"
    condition = max(np.linalg.cond(c) for c in arrays["mode_cov"])
    assert condition <= CONDITION, f"condition: {condition:.3g}"
    constants = reference.mixture_constants(arrays["mode_x"], arrays["mode_cov"], arrays["mode_log_target"])
    ours = blind_log_target(arrays["is_x"], nights) - reference.log_mixture(arrays["is_x"], constants)
    largest = float(np.max(np.abs(ours - ln_w)))
    assert largest <= LN_W_TOL, f"ln w: differs by {largest:.3g}"
    check_labels(arrays, nights)
    best = np.argmax(arrays["mode_log_target"])
    labels, count = arrays["mode_labels"][best], arrays["mode_n_inliers"][best]
    assert labels.tolist() == PLANTED, f"labels: the best mode has {labels}, planted {PLANTED}"
    planted = sum(label >= 0 for label in PLANTED)
    assert abs(count - planted) < N_INLIERS_TOL, f"n_inliers: the best mode has {count}, planted {planted}"
    check_entries(arrays, fit)
    return largest


@pytest.mark.validates("virgil.orbit_cells.persist_arrays", roots=["mathematics"])
def test_persist_arrays(tmp_path):
    key, fit = live_fit("two peaks")
    assert fit.modes, "premise: the search finds a mode"
    arrays = saved(orbit_cells.persist_arrays(fit, key), tmp_path / "cell.npz")
    record("persist_ln_w_difference", check_persist(arrays, fit))
    again = position_fit("two peaks", jnp.asarray(arrays["key"]))
    assert np.array_equal(np.asarray(again.evidence.x, float), arrays["is_x"]), "the stored key does not reproduce the draws"


@pytest.mark.validates("virgil.orbit_cells.persist_arrays", roots=["mathematics"])
def test_persist_arrays_saves_each_mode_in_order(tmp_path):
    key, fit = live_fit("two peaks")
    assert fit.modes, "premise: the search finds a mode"
    nights = blind_nights("two peaks")
    other = wrong_mode(fit, cov_scale=4.0)
    assert blind_labels(other.x, nights).tolist() != PLANTED, "premise: the second mode has other labels"
    two = dataclasses.replace(fit, modes=[other, *fit.modes])
    arrays = saved(orbit_cells.persist_arrays(two, key), tmp_path / "cell.npz")
    assert {k: v.shape for k, v in arrays.items()} == shapes(len(two.modes))
    # not the ln w identity: the draws were not made from a mixture with this mode
    check_entries(arrays, two)
    check_labels(arrays, nights)


@pytest.mark.validates("virgil.orbit_cells.persist_arrays", roots=["mathematics"])
def test_persist_arrays_of_a_fit_without_modes(tmp_path):
    key, fit = live_fit("two peaks")
    arrays = saved(orbit_cells.persist_arrays(dataclasses.replace(fit, modes=[]), key), tmp_path / "cell.npz")
    assert {k: v.shape for k, v in arrays.items()} == shapes(0)


def other_image(covs):
    """Each covariance at a symmetry image that changes it."""
    out = []
    for c in covs:
        images = (g @ c @ g.T for g in reference.symmetry_group(len(c)))
        out.append(next(image for image in images if not np.allclose(image, c, rtol=1e-3, atol=0)))
    return np.array(out)


PERSIST_FAULTS = {
    "normalized weights saved": ("ln Z", lambda a: {"is_log_w": a["is_log_w"] - logsumexp(a["is_log_w"])}),
    "covariance of another image": ("ln w", lambda a: {"mode_cov": other_image(a["mode_cov"])}),
    "labels from 1": ("labels", lambda a: {"mode_labels": np.where(a["mode_labels"] >= 0, a["mode_labels"] + 1, -1)}),
    "inliers as labels > 0": ("inliers", lambda a: {"mode_inliers": a["mode_labels"] > 0}),
    "draws and weights in different orders": ("ln w", lambda a: {"is_log_w": a["is_log_w"][::-1]}),
}


@pytest.mark.validates("virgil.orbit_cells.persist_arrays", roots=["mathematics"], kind="control")
@pytest.mark.parametrize("fault", PERSIST_FAULTS)
def test_persist_arrays_check_rejects_faulty_arrays(fault, tmp_path):
    key, fit = live_fit("two peaks")
    arrays = saved(orbit_cells.persist_arrays(fit, key), tmp_path / "cell.npz")
    check_persist(arrays, fit)  # without the fault the arrays pass
    reason, alter = PERSIST_FAULTS[fault]
    with pytest.raises(AssertionError, match=f"^{reason}: "):
        check_persist({**arrays, **alter(arrays)}, fit)
