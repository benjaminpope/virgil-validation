"""Four ``virgil.orbit_cells`` nodes against documented values (design/trust_specs/tc9_orbit_cells.md).

The expected values come from ``_orbit_cells_reference.py``, written by an agent given only the mathematical statement of the
four items, and from ``crosscheck.orbit_cells_ref.sky_state`` for the orbit. Each check takes the thing under test as an
argument, so that the controls can put a wrong version in its place and require the same check to fail. No random numbers: the
one generator is the key of the real cell fit, and the checks on that fit hold at any key.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
import math
import pathlib
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import expit, logit

import _orbit_cells_reference as reference
from crosscheck.orbit_cells_ref import sky_state
from evidence.plugin import record
from virgil import orbit_cells as voc
from virgil.mode_search import Mode
from virgil.night_summaries import NightPeak, NightSummary
from virgil.orbits import KeplerOrbit

pytestmark = pytest.mark.x64

ROOT = ["mathematics"]
FIT_CHI2 = "virgil.orbit_cells.fit_chi2"
DRAWS = "virgil.orbit_cells.jitter_draws"
QUANTILE = "virgil.orbit_cells.jitter_quantile"
DISTANCE = "virgil.orbit_cells.truth_distance2"

JITTER_LO, JITTER_HI = 1e-3, 3.0  # mas, the documented log-uniform range


def decoded_jitter(w):
    """``sigma_J`` (mas) of the logistic chart coordinate ``w``, log-uniform on the documented range."""
    return JITTER_LO * (JITTER_HI / JITTER_LO) ** expit(np.asarray(w, float))


# ------------------------------------------------------------------ the catalogue

T0 = 60000.0
ORBIT = dict(period=100.0, dt_peri=13.0, ecc=0.35, inc=52.0, omega=70.0, Omega=130.0, a=6.0)
LN_F = -1.2
SIGMA_J = 0.08  # mas
SCALE = 2.0  # the fitted error scale of the mode; neither chi^2 may use it
TIMES = (0.0, 17.0, 33.0, 58.0, 81.0, 90.0)  # days
FRAMES = (3, 1, 3, 1, 3, 3)
OFFSETS = (-0.09, 0.01, 0.08)  # days, mean zero
OUTLIER = 4
LOG_OUTLIER = np.full(len(TIMES), -40.0)
SD = np.array([0.05, 0.07, 0.012, 0.016, 0.1])  # dra, ddec (mas), vra, vdec (mas/d), ln f
PULL = np.array(  # true (p, v) minus the peak's, in units of SD
    [
        [1.3, -0.7, 0.9, -1.1],
        [-0.8, 1.2, 0.0, 0.0],
        [0.4, 0.9, -1.4, -0.3],
        [1.1, 0.6, 0.0, 0.0],
        [-0.5, 0.3, 0.7, 1.0],
        [-1.2, -0.4, 0.2, 1.5],
    ]
)
CELL = voc.Cell(1, 80.0, 130.0, 0.0)


def true_state(k):
    """``(dra, ddec, vra, vdec)`` of night ``k``: the straight-line fit to its frames, or the state itself for one frame."""
    args = (ORBIT["period"], ORBIT["dt_peri"], ORBIT["ecc"], ORBIT["inc"], ORBIT["omega"], ORBIT["Omega"], ORBIT["a"])
    if FRAMES[k] == 1:
        return np.array([x[0] for x in sky_state(TIMES[k], *args)])
    off = np.asarray(OFFSETS)
    dra, ddec, _, _ = sky_state(TIMES[k] + off, *args)
    line = np.stack([np.ones_like(off), off], axis=1)
    coeff = np.linalg.lstsq(line, np.stack([dra, ddec], axis=1), rcond=None)[0]
    return np.array([coeff[0, 0], coeff[0, 1], coeff[1, 0], coeff[1, 1]])


def peak_cov(k):
    """A strongly correlated 5x5 covariance of night ``k``'s peak, with signs that change from night to night."""
    i = np.arange(5)
    corr = 0.8 ** np.abs(i[:, None] - i[None, :])
    sign = np.where((i * (k + 1)) % 3 == 1, -1.0, 1.0)
    sd = SD * (1.0 + 0.1 * k) * sign
    return corr * np.outer(sd, sd)


def make_peak(k, mean):
    cov = peak_cov(k)
    if FRAMES[k] == 1:  # one frame does not constrain the velocity
        keep = np.ix_([0, 1, 4], [0, 1, 4])
        hessian = np.zeros((5, 5))
        hessian[keep] = np.linalg.inv(cov[keep])
    else:
        hessian = np.linalg.inv(cov)
    return NightPeak(
        mean=mean, cov=cov, loglike=0.0, n=np.array([10.0]), chi2=np.array([10.0]), hessian=hessian[None]
    )


def peak_mean(k):
    state = true_state(k) - PULL[k] * SD[:4] * (1.0 + 0.1 * k)
    if FRAMES[k] == 1:
        state[2:] = 1000.0  # no velocity information: must not enter anything
    if k == OUTLIER:
        state[0] += 30.0
    return np.r_[state, LN_F + 0.05]


def make_summaries(label=1.0):
    """The nights. ``label=-1`` negates every ``(p, v)``: the other star taken as the primary."""
    nights = []
    for k, (t, n_frames) in enumerate(zip(TIMES, FRAMES)):
        mean = peak_mean(k)
        mean[:4] *= label
        peaks = [make_peak(k, mean)]
        if k == 0:  # a rival listed first, the mirror image: the best peak under the other star label only
            rival = mean.copy()
            rival[:4] *= -1.0
            peaks.insert(0, make_peak(k, rival))
        offsets = OFFSETS if n_frames > 1 else (0.0,)
        nights.append(
            NightSummary(
                t_ref=T0 + t,
                t_ss=float(np.sum(np.square(offsets))),
                n_frames=n_frames,
                blocks=("vis",),
                peaks=tuple(peaks),
                loglike_null=-1e3,
                offsets=offsets,
            )
        )
    return nights


def split_in_two_blocks(peak):
    """``peak`` with its precision shared unevenly between two error blocks; their sum is the quoted precision."""
    hessian = peak.hessian[0]
    keep = np.flatnonzero(np.diag(hessian) > 0)
    root = np.linalg.cholesky(hessian[np.ix_(keep, keep)])
    share = np.array([0.1, 0.9, 0.2, 0.8, 0.5])[: len(keep)]
    blocks = np.zeros((2, 5, 5))
    blocks[0][np.ix_(keep, keep)] = (root * share) @ root.T
    blocks[1][np.ix_(keep, keep)] = (root * (1.0 - share)) @ root.T
    np.testing.assert_allclose(blocks.sum(axis=0), hessian, rtol=0, atol=1e-9 * np.abs(hessian).max())
    return dataclasses.replace(peak, hessian=blocks, n=np.array([5.0, 5.0]), chi2=np.array([5.0, 5.0]))


def two_blocks(nights):
    return [dataclasses.replace(s, blocks=("vis", "phi"), peaks=tuple(map(split_in_two_blocks, s.peaks))) for s in nights]


def make_space(label=1.0, log_outlier=LOG_OUTLIER, nights=None, jitter=None):
    """A cell's space over another catalogue, as ``position_leg`` builds it (wiring only). ``jitter=None``: marginalized;
    a number: fixed at that value."""
    return voc._Space(
        voc._Catalogue(make_summaries(label) if nights is None else nights, log_outlier), CELL, 0.0, np.asarray(TIMES),
        voc.A_RANGE, voc.E_MAX, voc.FLUX_FLOOR, SIGMA_J if jitter is None else jitter, jnp.float64, jitter is None,
        voc.JITTER_RANGE,
    )  # fmt: skip


@pytest.fixture(scope="module")
def cell_fit():
    """One real ``CellFit`` of one small cell."""
    nights = make_summaries()
    return voc.position_leg(
        nights, LOG_OUTLIER, CELL, jax.random.PRNGKey(0), t_anchor=T0, t_nights=[s.t_ref for s in nights],
        jitter=None, n_is=2000, posterior_draws=False,
    )  # fmt: skip


def true_chart(space, jitter=SIGMA_J):
    """The chart vector of the true orbit (``truth_chart`` does the wiring)."""
    o = ORBIT
    orbit = KeplerOrbit(
        period=o["period"], dt_peri=o["dt_peri"], ecc=o["ecc"], inc=o["inc"], omega=o["omega"], Omega=o["Omega"],
        a_mas=o["a"], t_ref=T0,
    )  # fmt: skip
    return voc.truth_chart(space, orbit, 0.0, LN_F, ln_s=math.log(SCALE), jitter=jitter)


# ------------------------------------------------------------------ reference


@pytest.mark.validates(FIT_CHI2, DRAWS, QUANTILE, DISTANCE, roots=ROOT, kind="reference")
def test_the_reference_passes_its_own_checks_and_imports_only_numpy_and_fractions():
    """Its hand-worked cases, and its imports: it stands outside ``src/crosscheck``, which is all that
    ``test_independence.py`` looks at."""
    imported = set()
    for node in ast.walk(ast.parse(pathlib.Path(reference.__file__).read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or ".").split(".")[0])
    assert imported == {"numpy", "fractions"}
    reference.check_quantile()
    reference.check_groups()
    reference.check_chi2()
    reference.check_mahalanobis()
    assert reference._COUNT["failed"] == 0 and reference._COUNT["passed"] > 0


# ------------------------------------------------------------------ fit_chi2


def chi2_parts(sigma_j=SIGMA_J, nights=None):
    """Residuals, quoted covariances and jitter matrices of the inlier nights."""
    nights = [k for k in range(len(TIMES)) if k != OUTLIER] if nights is None else nights
    res, cov, extra = [], [], []
    for k in nights:
        dims = 2 if FRAMES[k] == 1 else 4
        res.append((true_state(k) - peak_mean(k)[:4])[:dims])
        cov.append(peak_cov(k)[:dims, :dims])
        extra.append(np.diag([1.0, 1.0, 0.0, 0.0][:dims]))
    return res, cov, extra


def expected_chi2(sigma_j=SIGMA_J):
    res, cov, extra = chi2_parts(sigma_j)
    quoted, total = reference.chi2_per_n(res, cov, extra=extra, s=sigma_j)
    return dict(
        quoted=quoted,
        total=total,
        n=sum(len(r) for r in res),
        n_inliers=len(res),
        jitter=sigma_j,
    )


def check_chi2(got, want):
    assert (got["n"], got["n_inliers"]) == (want["n"], want["n_inliers"]), (got, want)
    for key in ("quoted", "total", "jitter"):
        # rtol: the roundoff of the chart, the Kepler solutions and solves of condition < 1e4 is far below this
        assert got[key] == pytest.approx(want[key], rel=1e-7), (key, got[key], want[key])


def mode_at(x, log_target=0.0, cov=None):
    return Mode(x=np.asarray(x, float), log_target=log_target, cov=1e-4 * np.eye(len(x)) if cov is None else cov, n_inliers=5.0)


@pytest.mark.validates(FIT_CHI2, roots=ROOT)
def test_fit_chi2(cell_fit):
    x = true_chart(cell_fit.space)
    assert x[-1] == pytest.approx(logit(math.log(SIGMA_J / JITTER_LO) / math.log(JITTER_HI / JITTER_LO)), rel=1e-12)
    got = voc.fit_chi2(dataclasses.replace(cell_fit, modes=[]), mode_at(x))
    want = expected_chi2()
    assert want["n"] == 16 and want["n_inliers"] == 5  # 4+2+4+2+4; the outlier night is left out
    record("tc9_chi2_max_rel_difference", max(abs(got[k] / want[k] - 1.0) for k in ("quoted", "total", "jitter")))
    check_chi2(got, want)


@pytest.mark.validates(FIT_CHI2, roots=ROOT)
def test_fit_chi2_takes_either_star_label(cell_fit):
    fit = dataclasses.replace(cell_fit, space=make_space(label=-1.0), modes=[])
    check_chi2(voc.fit_chi2(fit, mode_at(true_chart(fit.space))), expected_chi2())


@pytest.mark.validates(FIT_CHI2, roots=ROOT)
@pytest.mark.parametrize("fixed", [0.0, 0.15])
def test_fit_chi2_with_a_fixed_jitter(cell_fit, fixed):
    """``position_leg``'s default mode: ``σ_J`` is a number (default 0), not a coordinate of the chart."""
    space = make_space(jitter=fixed)
    assert space.d == cell_fit.space.d - 1
    fit = dataclasses.replace(cell_fit, space=space, modes=[])
    check_chi2(voc.fit_chi2(fit, mode_at(true_chart(space))), expected_chi2(fixed))


@pytest.mark.validates(FIT_CHI2, roots=ROOT)
def test_fit_chi2_with_two_error_blocks(cell_fit):
    """The quoted covariance is that of both blocks together."""
    space = make_space(nights=two_blocks(make_summaries()))
    assert space.d == cell_fit.space.d + 1
    fit = dataclasses.replace(cell_fit, space=space, modes=[])
    check_chi2(voc.fit_chi2(fit, mode_at(true_chart(space))), expected_chi2())


@pytest.mark.validates(FIT_CHI2, roots=ROOT)
def test_fit_chi2_without_an_inlier_night_or_a_mode(cell_fit):
    fit = dataclasses.replace(cell_fit, space=make_space(log_outlier=np.full(len(TIMES), 1e6)), modes=[])
    got = voc.fit_chi2(fit, mode_at(true_chart(fit.space)))
    assert math.isnan(got["quoted"]) and math.isnan(got["total"])
    assert (got["n"], got["n_inliers"]) == (0, 0)
    assert got["jitter"] == pytest.approx(SIGMA_J, rel=1e-9)
    none = voc.fit_chi2(fit)
    assert all(math.isnan(none[key]) for key in ("quoted", "total", "jitter"))
    assert (none["n"], none["n_inliers"]) == (0, 0)


@pytest.mark.validates(FIT_CHI2, roots=ROOT)
def test_fit_chi2_default_mode_is_the_one_with_the_most_evidence(cell_fit):
    d = cell_fit.space.d
    # Laplace ln Z = log_target + d/2 ln 2pi + 1/2 ln|cov|: the second mode wins although its peak is lower
    narrow = mode_at(true_chart(cell_fit.space, 0.08), 0.0, 1e-4 * np.eye(d))
    broad = mode_at(true_chart(cell_fit.space, 0.3), -5.0, np.eye(d))
    lnz = [m.log_target + 0.5 * d * math.log(2 * math.pi) + 0.5 * np.linalg.slogdet(m.cov)[1] for m in (narrow, broad)]
    assert lnz[1] > lnz[0]
    assert broad.x[-1] == pytest.approx(logit(math.log(0.3 / JITTER_LO) / math.log(JITTER_HI / JITTER_LO)), rel=1e-12)
    check_chi2(voc.fit_chi2(dataclasses.replace(cell_fit, modes=[narrow, broad])), expected_chi2(0.3))


def wrong_chi2(name):
    """The dictionary a wrong implementation would return."""
    want = expected_chi2()
    res, cov, extra = chi2_parts()
    if name == "not-divided-by-n":
        return dict(want, quoted=want["quoted"] * want["n"], total=want["total"] * want["n"])
    if name == "jitter-added-to-sigma":
        wrong = []
        for c, d in zip(cov, extra):
            sd = np.sqrt(np.diag(c))
            grow = (sd + SIGMA_J * np.diag(d)) / sd
            wrong.append(c * np.outer(grow, grow))
        return dict(want, total=reference.chi2_per_n(res, wrong))
    if name == "outlier-night-counted":
        res, cov, extra = chi2_parts(nights=range(len(TIMES)))
        quoted, total = reference.chi2_per_n(res, cov, extra=extra, s=SIGMA_J)
        return dict(want, quoted=quoted, total=total, n=sum(len(r) for r in res))
    assert name == "correlations-ignored"
    quoted, total = reference.chi2_per_n(res, [np.diag(np.diag(c)) for c in cov], extra=extra, s=SIGMA_J)
    return dict(want, quoted=quoted, total=total)


@pytest.mark.validates(FIT_CHI2, roots=ROOT, kind="control")
@pytest.mark.parametrize(
    "name", ["not-divided-by-n", "jitter-added-to-sigma", "outlier-night-counted", "correlations-ignored"]
)
def test_wrong_chi2_is_rejected(cell_fit, name):
    got = voc.fit_chi2(dataclasses.replace(cell_fit, modes=[]), mode_at(true_chart(cell_fit.space)))
    check_chi2(got, expected_chi2())
    with pytest.raises(AssertionError):
        check_chi2(got, wrong_chi2(name))


# ------------------------------------------------------------------ jitter_draws


class StandSpace:
    def decode_jitter(self, x):
        return decoded_jitter(np.asarray(x)[:, -1])


@dataclasses.dataclass
class StandFit:
    """Only the attributes ``jitter_draws`` documents using."""

    x_is: object
    log_w: object
    space: StandSpace = dataclasses.field(default_factory=StandSpace)
    draws: object = None  # the resample-move draws, which jitter_draws must not use


def coords(*last):
    return np.array([[0.5, -0.5, w] for w in last])


INF = np.inf
P = [0.5, 0.3, 0.0, 0.2, 0.1, 0.15, 0.12]


def stand_fits(shift=0.0):
    """Cells A, B and D are used; C has p = 0, E and G no draws, F no finite weight. Each cell with importance draws also
    has posterior draws of the same shape at other values."""
    fits = [
        StandFit(coords(-3.0, -2.0, -1.0), np.array([0.0, 1.0, -1.0]) + shift),
        StandFit(coords(-0.5, 0.25), np.array([5.0, 5.0 + math.log(3.0)])),
        StandFit(coords(3.5, 4.0), np.array([0.0, 0.0])),
        StandFit(coords(0.75, 1.5, 2.0), np.array([-700.0, -701.0, -INF])),
        StandFit(None, np.array([0.0])),
        StandFit(coords(2.5, 3.0), np.array([-INF, -INF])),
        StandFit(coords(2.25), None),
    ]
    return [f if f.x_is is None else dataclasses.replace(f, draws=f.x_is + 1.0) for f in fits]


def check_draws(function, shift=0.0, p=P):
    got = function(stand_fits(shift), p)
    used = [0, 1, 3]
    fits = stand_fits()
    want_w = reference.grouped_weights([fits[i].log_w for i in used], [P[i] for i in used])
    want_w = np.concatenate(want_w)
    want_v = np.concatenate([decoded_jitter(fits[i].x_is[:, -1]) for i in used])
    value, weight = (np.asarray(x, float) for x in got)
    assert value.shape == weight.shape == want_v.shape
    order, ref_order = np.argsort(value), np.argsort(want_v)
    np.testing.assert_allclose(value[order], want_v[ref_order], rtol=1e-12)
    np.testing.assert_allclose(weight[order], want_w[ref_order], rtol=0, atol=1e-12)
    assert weight.sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.validates(DRAWS, roots=ROOT)
@pytest.mark.parametrize("shift, scale", [(0.0, 1.0), (1000.0, 1.0), (-1000.0, 1.0), (0.0, 7.0)])
def test_jitter_draws_weights(shift, scale):
    """A constant in one cell's ``log_w``, or in every ``p``, changes nothing."""
    check_draws(voc.jitter_draws, shift, [scale * x for x in P])


@pytest.mark.validates(DRAWS, roots=ROOT)
def test_jitter_draws_is_none_where_undefined():
    for bad in (np.nan, np.inf):
        assert voc.jitter_draws(stand_fits(), [bad, *P[1:]]) is None
    assert voc.jitter_draws(stand_fits(), [0.0] * len(P)) is None
    assert voc.jitter_draws([stand_fits()[5]], [1.0]) is None


@pytest.mark.validates(DRAWS, roots=ROOT)
def test_jitter_draws_of_a_real_fit_decodes_sigma_j(cell_fit):
    x, log_w = np.asarray(cell_fit.x_is, float), np.asarray(cell_fit.log_w, float)
    want_v = decoded_jitter(x[:, -1])
    value, weight = voc.jitter_draws([cell_fit], [1.0])
    np.testing.assert_allclose(value, want_v, rtol=1e-12)
    np.testing.assert_allclose(weight, reference.grouped_weights([log_w], [1.0])[0], rtol=0, atol=1e-12)
    assert JITTER_LO <= value.min() and value.max() <= JITTER_HI
    # by hand: the middle of the chart is the geometric mean of the range
    middle = x[:1].copy()
    middle[0, -1] = 0.0
    hand = voc.jitter_draws([dataclasses.replace(cell_fit, x_is=middle, log_w=np.zeros(1))], [1.0])
    assert hand[0][0] == pytest.approx(math.sqrt(0.003), rel=1e-12)
    # two cells: each carries its own share, whatever its constant
    other = dataclasses.replace(cell_fit, log_w=log_w + 1000.0)
    _, both = voc.jitter_draws([cell_fit, other], [0.7, 0.3])
    np.testing.assert_allclose(both[: len(x)].sum(), 0.7, rtol=1e-9)
    np.testing.assert_allclose(both[len(x) :].sum(), 0.3, rtol=1e-9)


def draws_normalized_over_all_cells(fits, p):
    used = [(f, pi) for f, pi in zip(fits, p) if pi > 0 and f.x_is is not None and f.log_w is not None]
    used = [(f, pi) for f, pi in used if np.isfinite(f.log_w).any()]
    lw = np.concatenate([f.log_w for f, _ in used])
    share = np.concatenate([np.full(len(f.log_w), pi) for f, pi in used])
    w = share * np.exp(lw - lw.max())
    return np.concatenate([f.space.decode_jitter(f.x_is) for f, _ in used]), w / w.sum()


def draws_ignoring_p(fits, p):
    return voc.jitter_draws(fits, [float(x > 0) for x in p])


def draws_undecoded(fits, p):
    class Raw:
        def decode_jitter(self, x):
            return np.asarray(x)[:, -1]

    return voc.jitter_draws([dataclasses.replace(f, space=Raw()) for f in fits], p)


@pytest.mark.validates(DRAWS, roots=ROOT, kind="control")
@pytest.mark.parametrize("wrong", [draws_normalized_over_all_cells, draws_ignoring_p, draws_undecoded])
def test_wrong_jitter_draws_are_rejected(wrong):
    with pytest.raises(AssertionError):
        check_draws(wrong)


# ------------------------------------------------------------------ jitter_quantile

# (values, weights in fortieths, q away from every tie of cumulative weight)
QUANTILES = [
    # unsorted with a tied value; cumulative 0.25, 0.4 (value 0.1), 0.7, 0.8, 1
    ([0.5, 0.1, 0.3, 0.1, 0.9], [4, 10, 12, 6, 8], [0, 0.1, 0.3, 0.39, 0.41, 0.5, 0.69, 0.71, 0.79, 0.81, 0.99, 1]),
    # equal weights
    ([2.0, 0.02, 1.0, 0.2], [10, 10, 10, 10], [0, 0.1, 0.3, 0.6, 0.9, 1]),
    # one heavy value at the far end
    ([0.01, 0.02, 0.03, 2.5], [1, 1, 1, 37], [0, 0.02, 0.06, 0.08, 0.5, 1]),
    ([0.7], [40], [0, 0.5, 1]),
]


def check_quantile(function):
    for values, weights, qs in QUANTILES:
        pairs = [(v, Fraction(w, 40)) for v, w in zip(values, weights)]
        draws = (np.array(values), np.array(weights) / 40.0)
        for q in qs:
            got, want = function(draws, q), reference.weighted_quantile(pairs, q)
            assert got == want, (values, weights, q, got, want)


@pytest.mark.validates(QUANTILE, roots=ROOT)
def test_jitter_quantile():
    check_quantile(voc.jitter_quantile)


def quantile_unweighted(draws, q):
    val, wt = draws
    return voc.jitter_quantile((val, np.full(len(wt), 1.0 / len(wt))), q)


def quantile_unsorted(draws, q):
    val, wt = draws
    cum = np.cumsum(wt)
    return float(val[min(np.searchsorted(cum, q * cum[-1]), len(val) - 1)])


@pytest.mark.validates(QUANTILE, roots=ROOT, kind="control")
@pytest.mark.parametrize("wrong", [quantile_unweighted, quantile_unsorted])
def test_wrong_quantile_is_rejected(wrong):
    with pytest.raises(AssertionError):
        check_quantile(wrong)


# ------------------------------------------------------------------ truth_distance2


def symmetry_maps(d):
    """The group generated by the documented symmetries of the chart ``(w_P, y_z[4], w_a, y_zeta[2], ...)``."""

    def flip(*idx):
        m = np.eye(d)
        m[list(idx), list(idx)] = -1.0
        return m

    swap = np.eye(d)  # y_z -> (-y1, y0, -y3, y2)
    swap[1:5, 1:5] = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]]
    generators = [flip(1, 2), flip(3, 4), flip(6, 7), swap]
    group = [np.eye(d)]
    for g, h in ((g, h) for g in group for h in generators):  # the list grows while it is walked
        new = h @ g
        if not any(np.array_equal(new, m) for m in group):
            group.append(new)
    return group


MODE_X = np.array([0.3, 1.2, -0.5, 0.4, 0.9, -0.2, 0.6, -0.35, 0.8, 0.5, -0.4])
STEP = np.array([0.11, 0.0, 0.0, 0.0, 0.0, -0.07, 0.05, 0.09, -0.12, 0.06, 0.08])  # not in y_z
RADII = (0.4, 1.0, 3.0)


def mode_cov():
    """Strongly correlated, 11 x 11."""
    i = np.arange(11)
    sd = np.linspace(0.08, 0.2, 11)
    sign = np.where(i % 3 == 1, -1.0, 1.0)
    return 0.9 ** np.abs(i[:, None] - i[None, :]) * np.outer(sd * sign, sd * sign)


def radius(x, factor):
    out = x.copy()
    out[1:5] *= factor
    return out


def turned(x, angle=0.15):
    """``x`` with ``y_z`` turned in its (0, 2) plane: the same radius."""
    out = x.copy()
    c, s = math.cos(angle), math.sin(angle)
    out[1], out[3] = c * x[1] - s * x[3], s * x[1] + c * x[3]
    return out


def distance_cases():
    """``(x_true, expected)``: images of the mode, known displacements and general points."""
    cov = mode_cov()
    maps = symmetry_maps(len(MODE_X))

    def quad(delta):
        return float(delta @ np.linalg.solve(cov, delta))

    cases = []
    for g, factor in itertools.product(maps, RADII):
        cases.append((radius(g @ MODE_X, factor), 0.0))
        cases.append((radius(g @ (MODE_X + STEP), factor), quad(STEP)))
        cases.append((radius(g @ turned(MODE_X), factor), quad(turned(MODE_X) - MODE_X)))
        cases.append((radius(g @ (MODE_X + 0.1 * STEP), factor), quad(0.1 * STEP)))  # a small distance, about 0.25
    general = [MODE_X[::-1].copy(), MODE_X + np.linspace(-1.0, 1.0, 11), np.cos(np.arange(11.0))]
    for x in general:
        same = radius(x, np.linalg.norm(MODE_X[1:5]) / np.linalg.norm(x[1:5]))
        cases.append((x, reference.min_mahalanobis_sq(same, MODE_X, cov, maps)[0]))
    return cases


def check_distance(function, space):
    mode = mode_at(MODE_X, cov=mode_cov())
    for x_true, want in distance_cases():
        got = function(space, mode, x_true.copy())
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12), (x_true, got, want)


@pytest.mark.validates(DISTANCE, roots=ROOT)
def test_truth_distance2(cell_fit):
    assert cell_fit.space.d == len(MODE_X)
    assert len(symmetry_maps(len(MODE_X))) == 16
    cases = distance_cases()
    assert max(want for _, want in cases) > 10.0 and any(0.0 < want < 10.0 for _, want in cases)
    check_distance(voc.truth_distance2, cell_fit.space)


@pytest.mark.validates(DISTANCE, roots=["self-consistency"], kind="guard")
def test_the_likelihood_has_the_documented_symmetries(cell_fit):
    """Shows only that the 16 maps this file builds are symmetries of virgil's likelihood (equal value at every image of a
    point off the truth), so the list the expected distances are minimized over holds no map that is not one. It does not
    call ``truth_distance2`` and is virgil against itself: a guard, which the trust page does not count for the node."""
    x = true_chart(cell_fit.space) + 0.01 * np.cos(np.arange(cell_fit.space.d))
    values = [float(cell_fit.space.loglike(jnp.asarray(g @ x))) for g in symmetry_maps(len(x))]
    np.testing.assert_allclose(values, values[0], rtol=1e-9)


def distance_with_the_covariance_not_inverted(space, mode, x_true):
    return voc.truth_distance2(space, dataclasses.replace(mode, cov=np.linalg.inv(mode.cov)), x_true)


def distance_without_symmetries(space, mode, x_true):
    x = radius(x_true, np.linalg.norm(mode.x[1:5]) / np.linalg.norm(x_true[1:5]))
    return reference.min_mahalanobis_sq(x, mode.x, mode.cov, [np.eye(len(x))])[0]


def distance_without_the_radius_rule(space, mode, x_true):
    return reference.min_mahalanobis_sq(x_true, mode.x, mode.cov, symmetry_maps(len(x_true)))[0]


def distance_with_the_mode_rescaled_instead(space, mode, x_true):
    mean = radius(mode.x, np.linalg.norm(x_true[1:5]) / np.linalg.norm(mode.x[1:5]))
    return reference.min_mahalanobis_sq(x_true, mean, mode.cov, symmetry_maps(len(x_true)))[0]


def distance_not_squared(space, mode, x_true):
    return math.sqrt(voc.truth_distance2(space, mode, x_true))


@pytest.mark.validates(DISTANCE, roots=ROOT, kind="control")
@pytest.mark.parametrize(
    "wrong",
    [
        distance_with_the_covariance_not_inverted,
        distance_without_symmetries,
        distance_not_squared,
        distance_without_the_radius_rule,
        distance_with_the_mode_rescaled_instead,
    ],
)
def test_wrong_distance_is_rejected(cell_fit, wrong):
    with pytest.raises(AssertionError):
        check_distance(wrong, cell_fit.space)
