"""The orbit search's period domain, anchors, cells and night flags (design/trust_specs/tc16b_orbit_search_setup.md).

What virgil's orbit search sets up before it searches, and one night flag, on night summaries and positions built by hand:

* **A**, ``period_domain``: every field, merging of close nights, ``p_floor``, ``p_range``, ``a_range``, ``n0_mass``, refusals;
* **B**, ``choose_anchors``: the two quarters, the fallbacks, refusals;
* **C**, ``make_cells``: labels, limits and prior masses, ``p_edges``;
* **D**, ``sidelobe_flags``: both halves of the rule, the reflection of a flux above 1, its thresholds and covariance;
* **E**, ``CellFit.failed`` and ``NightMotion.take``.

Period limits, anchor indices, cells, the night surface and the flag rule are a blind reference
(``_orbit_search_setup_reference.py``, written from the TC16b reference specification alone). The tolerances are rounding bounds
derived in the specification; D needs only the reference's 30 % margins on both thresholds, which the tests assert first.

The controls put each wrong version the specification lists into virgil and require the check named for it to fail. Most are
wrappers round the real function; the anchor ones replace ``choose_anchors`` with a rule written here (``anchor_rule``), first
shown to pass unaltered, and the ``CellFit.failed`` one replaces the property. The last section holds two cases added after an
adversarial review, not in the specification: a flux above 1 where only reading it as 1/f flags the night, and an anchor case
where the quarter must be of the span of all the nights.

Not covered: the mode search and the evidences; ``sidelobe_flags`` with a resolved primary, correlated closure phases, gains or
extra observables, the clipping of a best peak's flux above 1, or the flag's reason text; values exactly on a boundary;
``n0_mass`` of a one-night ``p_range`` domain.
"""

import ast
import dataclasses
import functools
import itertools
import math
import pathlib

import equinox as eqx
import numpy as np
import pytest

import _orbit_search_setup_reference as reference
import virgil.arcs as varcs
import virgil.epochs as ve
import virgil.night_summaries as vns
import virgil.orbit_cells as voc
from evidence.plugin import record
from virgil.oidata import OIData

pytestmark = pytest.mark.x64


EPS = 2.2e-16
SAFETY = 4
T0 = 60000.0  # MJD


def within(got, expected, tolerance):
    """``|got - expected| <= tolerance``, both finite; a zero tolerance asks for equality. Returns the difference in units of
    the tolerance."""
    got, expected = float(got), float(expected)
    assert math.isfinite(got) and math.isfinite(expected) and math.isfinite(tolerance), (got, expected, tolerance)
    if tolerance == 0:
        assert got == expected, f"{got!r}, expected {expected!r}"
        return 0.0
    ratio = abs(got - expected) / tolerance
    assert ratio <= 1, f"{got!r}, expected {expected!r}: {ratio:.3g} times the bound {tolerance:.3g}"
    return ratio


# =============================================================== night summaries


def covariance(s1, s2, rho):
    return np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])


def with_error(sigma):
    """An isotropic covariance: every definition of the position error gives ``sigma``."""
    return covariance(sigma, sigma, 0.0)


def peak(position_covariance, loglike=90.0):
    """A night peak with the given 2x2 position covariance; the velocity and flux variances are unlike it."""
    cov = np.diag([0.0, 0.0, 9.0, 4.0, 0.25])
    cov[:2, :2] = position_covariance
    return vns.NightPeak(
        mean=np.array([5.0, -3.0, 0.2, 0.1, -2.0]),
        cov=cov,
        loglike=loglike,
        n=np.array([20.0]),
        chi2=np.array([20.0]),
        hessian=np.linalg.inv(cov)[None, :, :],
    )


def summary(time, position_covariance, second=None):
    peaks = () if position_covariance is None else (peak(position_covariance),)
    if second is not None:
        peaks += (peak(second, loglike=50.0),)
    return vns.NightSummary(t_ref=time, t_ss=0.05, n_frames=5, blocks=("vis",), peaks=peaks, loglike_null=0.0)


def shuffled(nights, seed):
    """``(times, covariances)`` of ``nights`` (``(days after T0, covariance or None)``) in a shuffled order."""
    order = np.random.default_rng(seed).permutation(len(nights))
    return [T0 + nights[i][0] for i in order], [nights[i][1] for i in order]


def summaries_of(times, covariances):
    return [summary(t, c) for t, c in zip(times, covariances)]


# =============================================================== A. period_domain

# Days after T0. Three are a chain (gaps 0.45 and 0.3 d, ends 0.75 d apart) whose mean, median, midpoint and first time all
# differ; the smallest error is in no merged night and the largest is the last observation. The errors are isotropic and the
# first and last nights stand alone, so neither the definition of a position error nor the order of merging and taking the span
# matters.
MAIN = [
    (0.0, with_error(0.23)),
    (6.3, with_error(0.035)),
    (10.8, with_error(0.16)),
    (13.2, with_error(0.12)),
    (13.65, with_error(0.19)),
    (13.95, with_error(0.30)),
    (22.0, with_error(0.45)),
]
# Here both matter: unequal, correlated errors, and the chain ends the span.
UNEVEN = [
    (0.0, covariance(0.30, 0.12, 0.7)),
    (6.3, covariance(0.045, 0.019, -0.8)),
    (10.8, covariance(0.11, 0.20, 0.6)),
    (13.2, covariance(0.08, 0.15, -0.5)),
    (13.65, covariance(0.25, 0.09, 0.9)),
    (13.95, covariance(0.50, 0.40, 0.3)),
]
PEAKLESS = [(8.0, None), (26.0, None)]  # one makes the closest pair of nights, one ends the span
CLOSE = [(0.0, with_error(0.1)), (0.05, with_error(0.2)), (3.0, with_error(0.3)), (9.0, with_error(0.15))]
WIDE = [(t, with_error(300.0)) for t, _ in MAIN]  # position errors of 300 mas: P_max below the span


def check_domain(nights, seed=1, n0=True, **options):
    """``period_domain`` against the reference, field by field. Returns the worst difference in units of its bound."""
    times, covariances = shuffled(nights, seed)
    expected = reference.period_limits(times, covariances, **options)
    summaries = summaries_of(times, covariances)
    # A second, worse peak with a far smaller error: only a night's best peak counts.
    summaries[0] = summary(times[0], covariances[0], None if covariances[0] is None else with_error(1e-4))
    got = voc.period_domain(summaries, **options)
    assert got.overridden is expected["overridden"]
    assert got.binding == expected["binding"]
    exact_limits = expected["overridden"]
    derived_floor = expected["binding"] == "p_floor"
    delta_cut = 0.0 if exact_limits or derived_floor else SAFETY * 2 * (2 * len(times) + 2) * EPS * max(map(abs, times))
    ratios = [
        within(got.p_cut, expected["p_cut"], delta_cut),
        within(got.p_max, expected["p_max"], 0.0 if exact_limits else 40 * EPS * expected["p_max"]),
        within(got.a_hi, expected["a_hi"], 0.0),
        within(got.span, expected["span"], 4 * EPS * expected["span"]),
    ]
    if math.isnan(expected["sigma_min"]):
        assert math.isnan(got.sigma_min)
    else:
        ratios.append(within(got.sigma_min, expected["sigma_min"], 16 * EPS * expected["sigma_min"]))
    if n0:
        mass = expected["n0_mass"]
        width = math.log(expected["p_max"] / expected["p_cut"])
        tolerance = 0.0 if mass in (0.0, 1.0) else SAFETY * (2 * (12 * EPS + delta_cut / expected["p_cut"]) / width + 3 * EPS)
        ratios.append(within(got.n0_mass, mass, tolerance))
    return max(ratios)


def check_a1():
    got = reference.period_limits(*shuffled(MAIN, 1))
    # the premises: the chain sets the closest pair, the pair is not the floor, and the prior upper end is 30 mas
    assert got["binding"] == "2dt_min" and got["a_hi"] == 30.0 and abs(got["p_cut"] - 5.6) < 1e-9
    return check_domain(MAIN)


def check_conventions():
    """Two choices no public page states, read from virgil's source: an anisotropic night's position error is sqrt(trace/2), and
    the span is that of the observations before close ones are merged. This pins them; it is no independent evidence."""
    got = reference.period_limits(*shuffled(UNEVEN, 1))
    assert abs(got["span"] - 13.95) < 1e-9  # not 13.6, the last merged night
    return check_domain(UNEVEN)


def check_a2():
    worst, cuts = 0.0, []
    for gap_days in (0.5, 0.35, 3.0):
        cuts.append(reference.period_limits(*shuffled(MAIN, 2), gap_days=gap_days)["p_cut"])
        worst = max(worst, check_domain(MAIN, seed=2, gap_days=gap_days))
    np.testing.assert_allclose(cuts, [5.6, 1.2, 12.6], rtol=1e-9)  # each merging gives another limit
    return worst


def check_a3():
    cases = [
        (CLOSE, {"gap_days": 0.01}, "p_floor", 0.2),  # twice 0.05 d is below the default floor
        (CLOSE, {"gap_days": 0.01, "p_floor": 0.05}, "2dt_min", 0.1),
        (MAIN, {"p_floor": 9.0}, "p_floor", 9.0),
        (MAIN, {"p_floor": 5.0}, "2dt_min", 5.6),
    ]
    worst = 0.0
    for nights, options, binding, p_cut in cases:
        expected = reference.period_limits(*shuffled(nights, 3), **options)
        assert expected["binding"] == binding and abs(expected["p_cut"] - p_cut) < 1e-9
        worst = max(worst, check_domain(nights, seed=3, **options))
    return worst


def check_a4():
    worst = max(
        check_domain(MAIN, p_range=(6.0, 30.0)),
        check_domain([(t, None) for t, _ in MAIN], p_range=(6.0, 30.0)),  # no peak: sigma_min is nan
    )
    # One night: span 0. Its n0_mass is not asserted (see the specification).
    return max(worst, check_domain([MAIN[1]], n0=False, p_range=(6.0, 30.0)))


def check_a5():
    nights = MAIN + PEAKLESS
    expected = reference.period_limits(*shuffled(nights, 5))
    assert abs(expected["span"] - 26.0) < 1e-9 and abs(expected["p_cut"] - 3.4) < 1e-9  # the peakless nights count
    worst = check_domain(nights, seed=5)
    for a_range in [(1.0, 25.0), (0.001, 25.0), (24.9, 25.0), (1.0, 40.0)]:
        worst = max(worst, check_domain(nights, seed=5, a_range=a_range))
    return worst


def check_a6():
    worst = 0.0
    for p_range, mass in [((6.0, 100.0), None), ((1.0, 5.0), 0.0), ((25.0, 100.0), 1.0)]:
        expected = reference.period_limits(*shuffled(MAIN, 6), p_range=p_range)["n0_mass"]
        assert 0 < expected < 1 if mass is None else expected == mass
        worst = max(worst, check_domain(MAIN, seed=6, p_range=p_range))
    derived = reference.period_limits(*shuffled(WIDE, 6))
    assert derived["p_max"] < derived["span"] and derived["n0_mass"] == 0.0  # the whole domain below the span
    return max(worst, check_domain(WIDE, seed=6))


TWO_PEAKS = "two nights with a peak"
EMPTY = "is empty"
CHAIN = [(10.0, with_error(0.1)), (10.2, with_error(0.2)), (10.4, with_error(0.3))]
# name: (nights, options, fragment of the message that shows which check fired; virgil's wording, not a documented contract)
REFUSED_DOMAINS = {
    "one-peak": ([MAIN[0]] + [(t, None) for t, _ in MAIN[1:]], {}, TWO_PEAKS),
    "no-peak": ([(t, None) for t, _ in MAIN], {}, TWO_PEAKS),
    "one-group": (CHAIN, {}, "gap_days apart"),
    "large-errors": ([(t, with_error(1000.0)) for t, _ in MAIN], {}, EMPTY),
    "floor-above-p-max": (MAIN, {"p_floor": 1e6}, EMPTY),
    "p-range-no-width": (MAIN, {"p_range": (10.0, 10.0)}, EMPTY),
    "p-range-reversed": (MAIN, {"p_range": (10.0, 5.0)}, EMPTY),
    "p-range-from-zero": (MAIN, {"p_range": (0.0, 5.0)}, EMPTY),
}


@pytest.mark.validates("virgil.orbit_cells.period_domain", roots=["mathematics"], headline="difference_over_bound")
def test_every_field_of_the_period_domain():
    record("difference_over_bound", check_a1())


@pytest.mark.validates("virgil.orbit_cells.period_domain", roots=["self-consistency"])
def test_the_error_of_an_uneven_night_and_the_span_before_merging():
    check_conventions()


@pytest.mark.validates("virgil.orbit_cells.period_domain", roots=["mathematics"], headline="difference_over_bound")
def test_observations_closer_than_gap_days_are_one_night_at_their_mean_time():
    record("difference_over_bound", check_a2())


@pytest.mark.validates("virgil.orbit_cells.period_domain", roots=["mathematics"])
def test_the_period_floor_binds_above_twice_the_closest_pair():
    check_a3()


@pytest.mark.validates("virgil.orbit_cells.period_domain", roots=["mathematics"])
def test_p_range_replaces_both_limits():
    check_a4()


@pytest.mark.validates("virgil.orbit_cells.period_domain", roots=["mathematics"])
def test_only_the_largest_semimajor_axis_matters_and_a_night_without_a_peak_counts_in_the_times():
    check_a5()


@pytest.mark.validates("virgil.orbit_cells.period_domain", roots=["mathematics"])
def test_the_mass_of_the_periods_longer_than_the_span():
    check_a6()


@pytest.mark.parametrize("case", list(REFUSED_DOMAINS))
@pytest.mark.validates("virgil.orbit_cells.period_domain", roots=["self-consistency"])
def test_a_period_domain_that_cannot_be_set_is_refused(case):
    nights, options, message = REFUSED_DOMAINS[case]
    times, covariances = shuffled(nights, 7)
    with pytest.raises(ValueError):
        reference.period_limits(times, covariances, **options)
    with pytest.raises(ValueError, match=message):
        voc.period_domain(summaries_of(times, covariances), **options)


# =============================================================== B. choose_anchors

# name: (nights as (days after T0, covariance), the days of the two anchors)
ANCHOR_CASES = {
    "1-quarters": (
        [
            (0.0, with_error(0.30)),
            (10.0, None),
            (20.0, with_error(0.10)),
            (30.0, with_error(0.05)),  # between a quarter and a third
            (50.0, with_error(0.01)),  # the best of all
            (70.0, with_error(0.06)),  # between two thirds and three quarters
            (80.0, with_error(0.12)),
            (90.0, None),
            (100.0, with_error(0.40)),
        ],
        (20.0, 80.0),
    ),
    "2-first-quarter-empty": (
        [(0.0, None), (5.0, None), (40.0, with_error(0.2)), (50.0, with_error(0.01)), (90.0, with_error(0.1)),
         (100.0, with_error(0.3))],
        (40.0, 90.0),
    ),
    "2-last-quarter-empty": (
        [(100.0, None), (95.0, None), (60.0, with_error(0.2)), (50.0, with_error(0.01)), (10.0, with_error(0.1)),
         (0.0, with_error(0.3))],
        (10.0, 60.0),
    ),
    "2-both-quarters-empty": (
        [(0.0, None), (40.0, with_error(0.2)), (50.0, with_error(0.01)), (60.0, with_error(0.3)), (100.0, None)],
        (40.0, 60.0),
    ),
    "3-one-night-last": ([(0.0, None), (9.0, with_error(0.05)), (10.0, with_error(0.2))], (9.0, 10.0)),
    "3-one-night-first": ([(0.0, with_error(0.2)), (1.0, with_error(0.05)), (10.0, None)], (0.0, 1.0)),
}
# The same rule where the undocumented sqrt(trace/2) of an anisotropic covariance decides.
UNEVEN_ANCHORS = (
    [
        (0.0, with_error(0.30)),
        (5.0, covariance(0.30, 0.02, 0.9)),  # the smallest determinant of its quarter, not the smallest error
        (20.0, covariance(0.12, 0.075, -0.6)),
        (50.0, with_error(0.01)),
        (80.0, covariance(0.14, 0.096, -0.8)),
        (100.0, with_error(0.40)),
    ],
    (20.0, 80.0),
)
REFUSED_ANCHORS = {
    "one-peak": [(0.0, with_error(0.1)), (5.0, None)],
    "one-time": [(3.0, with_error(0.1)), (3.0, with_error(0.2)), (10.0, None)],
    "no-peak": [(0.0, None), (5.0, None)],
}


def check_anchors(case):
    nights, days = UNEVEN_ANCHORS if case == "uneven-errors" else ANCHOR_CASES[case]
    for seed in (11, 12, 13):
        times, covariances = shuffled(nights, seed)
        expected = reference.anchor_indices(times, covariances)
        assert tuple(times[i] - T0 for i in expected) == days  # the case does what it says
        got = voc.choose_anchors(summaries_of(times, covariances))
        assert tuple(int(i) for i in got) == expected, f"{case}, seed {seed}: {got}, expected {expected}"


def check_refused_anchors(case):
    times, covariances = shuffled(REFUSED_ANCHORS[case], 14)
    with pytest.raises(ValueError):
        reference.anchor_indices(times, covariances)
    with pytest.raises(ValueError, match="two nights with a peak"):
        voc.choose_anchors(summaries_of(times, covariances))


@pytest.mark.parametrize("case", list(ANCHOR_CASES))
@pytest.mark.validates("virgil.orbit_cells.choose_anchors", roots=["mathematics"])
def test_the_anchor_nights(case):
    check_anchors(case)


@pytest.mark.validates("virgil.orbit_cells.choose_anchors", roots=["self-consistency"])
def test_the_anchor_nights_with_uneven_errors():
    check_anchors("uneven-errors")


@pytest.mark.parametrize("case", list(REFUSED_ANCHORS))
@pytest.mark.validates("virgil.orbit_cells.choose_anchors", roots=["self-consistency"])
def test_anchors_need_two_times_with_a_peak(case):
    check_refused_anchors(case)


# =============================================================== C. make_cells

T_A, T_B = T0 + 3.0, T0 + 23.0  # T = 20 d
# name: (p_cut, p_max, labels). Both ends lie inside a cell; the second stops below 2T = 40 d, so it has no N = 0 cell.
CELL_DOMAINS = {"with-n0": (3.1, 150.0, list(range(7))), "below-2t": (3.1, 27.0, list(range(1, 7)))}
EDGES = [19.0, 9.5, 6.1, 4.2, 3.3]  # for below-2t, instead of 40/3, 8, 40/7, 40/9, 40/11


def make_cells(name, p_edges=None):
    """virgil's cells and the reference's."""
    p_cut, p_max, labels = CELL_DOMAINS[name]
    domain = voc.PeriodDomain(p_cut, p_max, True)
    got = voc.make_cells(T_A, T_B, domain) if p_edges is None else voc.make_cells(T_A, T_B, domain, p_edges=p_edges)
    expected = reference.cells(T_A, T_B, p_cut, p_max, p_edges)
    assert [c["n"] for c in expected] == labels
    return got, expected


def check_limits(got, expected, exact=False):
    assert [c.n for c in got] == [c["n"] for c in expected]
    worst = 0.0
    for cell, ref in zip(got, expected):
        for name in ("p_lo", "p_hi"):
            value = ref[name]
            worst = max(worst, within(getattr(cell, name), value, 0.0 if exact else 12 * EPS * value))
    return worst


def check_masses(got, expected, p_cut, p_max):
    assert len(got) == len(expected)
    total = math.log(p_max / p_cut)
    worst = 0.0
    for cell, ref in zip(got, expected):
        width = math.log(ref["p_hi"] / ref["p_lo"])
        tolerance = SAFETY * (8 * EPS / width + 2 * EPS / total + 2 * EPS * (1 + abs(ref["log_mass"])))
        worst = max(worst, within(cell.log_mass, ref["log_mass"], tolerance))
    return worst


def check_c1():
    return max(check_limits(*make_cells(name)) for name in CELL_DOMAINS)


def check_c2():
    worst = 0.0
    for name, (p_cut, p_max, _) in CELL_DOMAINS.items():
        worst = max(worst, check_masses(*make_cells(name), p_cut, p_max))
    return worst


def check_c3():
    got, expected = make_cells("below-2t", p_edges=EDGES)
    check_limits(got, expected, exact=True)
    assert [c.p_lo for c in got[:-1]] == EDGES and [c.p_hi for c in got[1:]] == EDGES
    p_cut, p_max, _ = CELL_DOMAINS["below-2t"]
    return check_masses(got, expected, p_cut, p_max)


REFUSED_EDGES = {
    "too-few": EDGES[:-1],
    "too-many": EDGES + [3.2],
    "two-exchanged": [19.0, 6.1, 9.5, 4.2, 3.3],
    "ascending": EDGES[::-1],
    "above-p-max": [30.0] + EDGES[1:],
    "below-p-cut": EDGES[:-1] + [3.0],
}


@pytest.mark.validates("virgil.orbit_cells.make_cells", roots=["mathematics"], headline="difference_over_bound")
def test_the_cells_are_t_over_p_half_integers_cut_to_the_domain():
    record("difference_over_bound", check_c1())


@pytest.mark.validates("virgil.orbit_cells.make_cells", roots=["mathematics"], headline="difference_over_bound")
def test_each_cell_has_its_own_share_of_the_log_uniform_period_prior():
    record("difference_over_bound", check_c2())


@pytest.mark.validates("virgil.orbit_cells.make_cells", roots=["mathematics"])
def test_given_edges_replace_the_boundaries():
    check_c3()


@pytest.mark.parametrize("case", list(REFUSED_EDGES))
@pytest.mark.validates("virgil.orbit_cells.make_cells", roots=["self-consistency"])
def test_wrong_edges_are_refused(case):
    p_cut, p_max, _ = CELL_DOMAINS["below-2t"]
    with pytest.raises(ValueError):
        reference.cells(T_A, T_B, p_cut, p_max, REFUSED_EDGES[case])
    with pytest.raises(ValueError, match="edges"):
        voc.make_cells(T_A, T_B, voc.PeriodDomain(p_cut, p_max, True), p_edges=REFUSED_EDGES[case])


# =============================================================== D. sidelobe_flags

K_SIGMA, DELTA_NATS = 3.0, 10.0  # sidelobe_flags's defaults
TRUTH = (3.1, -2.2, 0.3)  # mas East, mas North, companion/primary
MARGIN = 1.5  # factor between a moved threshold and the reference value: 1/1.5 and 1.5 are both outside 1 -+ 0.3


def observed(position, flux, sigma_v2, sigma_cp, seed):
    """Three telescopes, six hour angles and three channels of a binary, with Gaussian noise of the quoted size.
    ``sigma_cp=None``: squared visibilities only."""
    legs = np.array([[31.0, 12.0], [9.0, 47.0]])
    legs = np.vstack([legs, legs.sum(axis=0)])  # ab, bc, ac
    u, v, wavel = [], [], []
    for angle, wavelength in itertools.product(np.linspace(-0.6, 0.6, 6), [2.0e-6, 2.2e-6, 2.4e-6]):
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        uv = legs @ rotation.T
        u += list(uv[:, 0])
        v += list(uv[:, 1])
        wavel += [wavelength] * 3
    n_closure = len(u) // 3
    data = {"u": np.array(u), "v": np.array(v), "wavel": np.array(wavel), "d_vis": np.full(len(u), sigma_v2)}
    if sigma_cp is not None:
        data.update(d_phi=np.full(n_closure, sigma_cp), i_cps1=np.arange(n_closure) * 3)
        data.update(i_cps2=data["i_cps1"] + 1, i_cps3=data["i_cps1"] + 2, phi=np.zeros(n_closure))
    v2, closure = reference.squared_and_closure(*position, flux, data)
    rng = np.random.default_rng(seed)
    data["vis"] = v2 + sigma_v2 * rng.standard_normal(v2.size)
    if sigma_cp is not None:
        data["phi"] = closure + sigma_cp * rng.standard_normal(closure.size)
    return data


def night(predicted, flux=TRUTH[2], sigma_v2=0.02, sigma_cp=0.02, cov=None, seed=0):
    """A night whose best peak is at the truth (with ``flux``), its covariance, and the orbit's prediction for it."""
    position = TRUTH[:2]
    return {
        "data": observed(position, flux, sigma_v2, sigma_cp, seed),
        "peak": (*position, flux),
        "cov": covariance(0.12, 0.07, 0.6) if cov is None else cov,
        "predicted": predicted,
    }


def four_nights():
    x, y, f = TRUTH
    return [
        night((x, y, f), seed=101),  # (i) the orbit is on the peak
        night((-x, -y, f), sigma_cp=None, seed=102),  # (ii) V^2 cannot tell r from -r
        night((x + 4.0, y + 3.0, f), seed=103),  # (iii) far, and the surface much worse
        # (iv) predicted flux 1.25: the same pair with the labels exchanged is at (-x, -y) with 0.8, on the peak
        night((-(x + 0.03), -(y + 0.02), 1.25), flux=0.8, sigma_v2=0.05, sigma_cp=None, seed=104),
    ]


def reference_rule(item, **options):
    out = reference.night_rule(item["data"], item["peak"], item["cov"], item["predicted"], **options)
    assert math.isfinite(out["distance"]) and math.isfinite(out["gap"]), out
    return out


def decided(item, **options):
    """The reference's decision, at least 30 % from both thresholds."""
    out = reference_rule(item, **options)
    k_sigma, delta_nats = options.get("k_sigma", K_SIGMA), options.get("delta_nats", DELTA_NATS)
    assert out["distance"] <= 0.7001 * k_sigma or out["distance"] >= 1.2999 * k_sigma, (out, k_sigma)
    assert out["gap"] <= 0.7001 * delta_nats or out["gap"] >= 1.2999 * delta_nats, (out, delta_nats)
    return out["flagged"]


def positions_of(nights):
    n = len(nights)
    dra, ddec, flux = (np.array([item["peak"][k] for item in nights]) for k in range(3))
    return ve.EpochPositions(
        names=tuple(f"n{i}" for i in range(n)),
        mjd=T0 + np.arange(n, dtype=float),
        dra=dra,
        ddec=ddec,
        cov=np.array([item["cov"] for item in nights]),
        flux=flux,
        gap_marginal=np.zeros(n),
        chi2_raw=({},) * n,
        scale=({},) * n,
    )


def flags_of(nights, **options):
    data = [OIData(item["data"]) for item in nights]
    assert all(d.cp_noise is None for d in data)  # three telescopes: no correlated closure phases
    predicted = tuple(np.array([item["predicted"][k] for item in nights]) for k in range(3))
    out = ve.sidelobe_flags(data, positions_of(nights), predicted, **options)
    assert len(out) == len(nights)
    return out


def check_flags(nights, expected, **options):
    """virgil flags the nights the reference flags, and those are ``expected``."""
    assert [decided(item, **options) for item in nights] == expected
    got = flags_of(nights, **options)
    assert [flag is not None for flag in got] == expected, got
    return got


def check_d_night(index, expected):
    """One of the four nights, in the one call of four."""
    nights = four_nights()
    assert decided(nights[index]) is expected
    got = flags_of(nights)
    assert (got[index] is not None) is expected, (index, got[index])


def check_d_premises():
    """What night (iv) would be without the reflection, or with the sign of the position kept: flagged."""
    swap = four_nights()[3]
    x, y, f = swap["predicted"]
    for predicted in [(x, y, min(f, 1.0)), (x, y, 1.0 / f)]:
        assert decided(dict(swap, predicted=predicted)) is True


def check_d1():
    check_d_premises()
    check_flags(four_nights(), [False, True, False, False])


def check_d2():
    flag = flags_of(four_nights())[1]
    assert isinstance(flag, ve.NightFlag)
    assert flag.code == "orbit-prefers-secondary"
    assert flag.blocking is False
    assert ve.NightFlag("orbit-prefers-secondary", "made without blocking").blocking is True


def check_d3_distance():
    item = four_nights()[1]
    distance = reference_rule(item)["distance"]
    assert distance > 10 * K_SIGMA
    check_flags([item], [True], k_sigma=distance / MARGIN)
    check_flags([item], [False], k_sigma=MARGIN * distance)


def check_d3_gap():
    item = four_nights()[2]
    gap = reference_rule(item)["gap"]
    assert gap > MARGIN * DELTA_NATS
    check_flags([item], [True], delta_nats=MARGIN * gap)
    check_flags([item], [False], delta_nats=gap / MARGIN)


def check_d3_dof():
    item = four_nights()[2]
    gap = reference_rule(item)["gap"]
    assert gap > MARGIN * DELTA_NATS  # so that both fractions below are at most 1
    check_flags([item], [True], dof=DELTA_NATS / (MARGIN * gap))
    check_flags([item], [False], dof=MARGIN * DELTA_NATS / gap)


def correlated_night():
    """A prediction along the minor axis of a correlated covariance: 4.7 sigma away, 1.5 sigma if the correlation is ignored."""
    sx, sy, rho, step = 0.6, 0.3, 0.9, 1.06
    x, y, f = TRUTH
    return night((x + step * sx, y - step * sy, f), cov=covariance(sx, sy, rho), seed=105)


def check_d4():
    item = correlated_night()
    gap = reference_rule(item)["gap"]
    assert gap > 0
    options = {"delta_nats": MARGIN * gap}
    diagonal = dict(item, cov=np.diag(np.diag(item["cov"])))
    assert decided(diagonal, **options) is False  # the premise: ignoring the correlation changes the outcome
    check_flags([item], [True], **options)


def closure_night():
    """The orbit predicts (-x, -y, f), as in night (ii), but the closure phases are measured: squared visibilities cannot tell
    the two positions apart, closure phases change sign, so the surface there is much worse and nothing is flagged."""
    x, y, f = TRUTH
    return night((-x, -y, f), sigma_cp=0.005, seed=107)


def check_closure_phases():
    item = closure_night()
    phases_dropped = dict(item, data={**item["data"], "phi": np.empty(0), "d_phi": np.empty(0)})
    # the premises: with squared visibilities alone the two positions tie and the night is flagged
    assert abs(reference_rule(phases_dropped)["gap"]) < 1e-9
    assert decided(phases_dropped) is True
    check_flags([item], [False])


D_NIGHTS = {"i-on-the-peak": (0, False), "ii-close-surface": (1, True), "iii-worse-surface": (2, False), "iv-flux-above-one": (3, False)}


@pytest.mark.parametrize("case", list(D_NIGHTS))
@pytest.mark.validates("virgil.epochs.sidelobe_flags", roots=["mathematics"])
def test_each_of_four_nights_in_one_call(case):
    check_d_night(*D_NIGHTS[case])


@pytest.mark.validates("virgil.epochs.sidelobe_flags", roots=["mathematics"])
def test_the_four_nights_and_what_the_flux_flip_saves_the_last_from():
    check_d1()


@pytest.mark.validates("virgil.epochs.sidelobe_flags", roots=["self-consistency"])
def test_the_flag_is_reported_and_does_not_block():
    check_d2()


@pytest.mark.validates("virgil.epochs.sidelobe_flags", roots=["mathematics"])
def test_k_sigma_across_the_distance():
    check_d3_distance()


@pytest.mark.validates("virgil.epochs.sidelobe_flags", roots=["mathematics"])
def test_delta_nats_across_the_gap():
    check_d3_gap()


@pytest.mark.validates("virgil.epochs.sidelobe_flags", roots=["mathematics"])
def test_dof_scales_the_gap_across_delta_nats():
    check_d3_dof()


@pytest.mark.validates("virgil.epochs.sidelobe_flags", roots=["mathematics"])
def test_the_distance_uses_the_full_covariance():
    check_d4()


@pytest.mark.validates("virgil.epochs.sidelobe_flags", roots=["mathematics"])
def test_closure_phases_tell_a_position_from_its_reflection():
    check_closure_phases()


# =============================================================== E. CellFit.failed, NightMotion.take


def cell_fit(at_floor, **flags):
    return voc.CellFit(
        cell=voc.Cell(1, 10.0, 20.0, -1.0),
        log_z=-5.0,
        log_z_error=0.1,
        modes=[],
        draws=None,
        log_w=None,
        x_is=None,
        at_floor=at_floor,
        undersampled=flags.pop("undersampled", False),
        search_evaluations=0,
        is_evaluations=0,
        **flags,
    )


def check_e1():
    for at_floor, nonfinite in itertools.product([False, True], repeat=2):
        assert cell_fit(at_floor, nonfinite=nonfinite).failed is (at_floor or nonfinite), (at_floor, nonfinite)
    assert cell_fit(False, unreliable=True).failed is False
    assert cell_fit(False, undersampled=True).failed is False
    assert cell_fit(False, unreliable=True, undersampled=True).failed is False
    plain = cell_fit(False)
    assert plain.unreliable is False and plain.nonfinite is False


FIELDS = ("mjd", "vel", "cov", "measured")


def motion_arrays():
    n = 5
    return {
        "mjd": T0 + np.array([0.0, 2.0, 5.0, 11.0, 17.0]),
        "vel": np.arange(2 * n, dtype=float).reshape(n, 2) + 0.5,
        "cov": np.arange(4 * n, dtype=float).reshape(n, 2, 2) - 7.0,
        "measured": np.array([True, False, False, True, True]),
    }


SELECTIONS = {
    "mask": np.array([True, False, True, True, False]),
    "indices-out-of-order": [3, 0, 4],
    "permutation": [4, 2, 0, 1, 3],
}


def check_e2(selection):
    keep = SELECTIONS[selection]
    arrays = motion_arrays()
    motion = varcs.NightMotion(**{name: value.copy() for name, value in arrays.items()})
    got = motion.take(np.asarray(keep))
    assert isinstance(got, varcs.NightMotion)
    assert [f.name for f in dataclasses.fields(got)] == list(FIELDS)  # all of them are per night
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(got, name), arrays[name][np.asarray(keep)], strict=True, err_msg=name)
        np.testing.assert_array_equal(getattr(motion, name), arrays[name], strict=True, err_msg=name)


@pytest.mark.validates("virgil.orbit_cells.CellFit", roots=["self-consistency"])
def test_a_cell_fails_at_the_floor_or_with_a_non_finite_target_only():
    check_e1()


@pytest.mark.parametrize("selection", list(SELECTIONS))
@pytest.mark.validates("virgil.arcs.NightMotion", roots=["self-consistency"])
def test_take_selects_every_field(selection):
    check_e2(selection)


# =============================================================== the reference


@pytest.mark.validates("virgil.orbit_cells.period_domain", "virgil.orbit_cells.choose_anchors", "virgil.orbit_cells.make_cells", "virgil.epochs.sidelobe_flags", roots=["mathematics"], kind="reference")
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


def groups(times, gap_days=0.5):
    """The documented merging, for the wrong versions that need it: chains of times no more than ``gap_days`` apart."""
    t = np.sort(times)
    return np.split(t, np.flatnonzero(np.diff(t) > gap_days) + 1)


def all_covariances(summaries, change):
    """The summaries with every best-peak covariance altered."""
    out = []
    for s in summaries:
        if s.peaks:
            first = dataclasses.replace(s.peaks[0], cov=change(s.peaks[0].cov))
            s = dataclasses.replace(s, peaks=(first, *s.peaks[1:]))
        out.append(s)
    return out


def _trace(real):
    return lambda summaries, **options: real(all_covariances(summaries, lambda c: 2 * c), **options)


def _largest_error(real):
    def wrong(summaries, **options):
        worst = max((s.peaks[0].cov for s in summaries if s.peaks), key=lambda c: np.trace(c[:2, :2]), default=None)
        return real(all_covariances(summaries, lambda c: worst), **options)

    return wrong


def _largest_axis(real):
    """The largest axis of the error ellipse: the same as sqrt(trace/2) for an isotropic error only."""
    return lambda summaries, **options: real(
        all_covariances(summaries, lambda c: np.linalg.eigvalsh(c[:2, :2])[-1] * np.eye(len(c))), **options
    )


def _no_factor_two(real):
    def wrong(summaries, **options):
        out = real(summaries, **options)
        return dataclasses.replace(out, p_cut=out.p_cut / 2) if out.binding == "2dt_min" else out

    return wrong


def _first_time(real):
    def wrong(summaries, **options):
        out = real(summaries, **options)
        if out.binding != "2dt_min":
            return out
        firsts = [g[0] for g in groups([s.t_ref for s in summaries], options.get("gap_days", 0.5))]
        return dataclasses.replace(out, p_cut=float(2 * np.min(np.diff(firsts))))

    return wrong


def _no_merging(real):
    return lambda summaries, **options: real(summaries, **{**options, "gap_days": 0.0})


def _floor_ignored(real):
    return lambda summaries, **options: real(summaries, **{**options, "p_floor": 0.0})


def _lower_axis(real):
    def wrong(summaries, **options):
        lo = options.get("a_range", (1.0, 30.0))[0]
        return real(summaries, **{**options, "a_range": (lo, lo)})

    return wrong


def _merged_span(real):
    def wrong(summaries, **options):
        out = real(summaries, **options)
        nights = [g.mean() for g in groups([s.t_ref for s in summaries], options.get("gap_days", 0.5))]
        span = float(nights[-1] - nights[0])
        if out.overridden:
            return dataclasses.replace(out, span=span)
        return dataclasses.replace(out, span=span, p_max=out.p_max * span / out.span)

    return wrong


def _twice_the_span(real):
    def wrong(summaries, **options):
        out = real(summaries, **options)
        mass = math.log(out.p_max / (2 * out.span)) / math.log(out.p_max / out.p_cut) if out.span > 0 else 0.0
        return dataclasses.replace(out, n0_mass=min(1.0, max(0.0, mass)))

    return wrong


# wrong version: (its replacement for period_domain, the checks that must then fail)
WRONG_DOMAIN = {
    "2-no-factor-two": (_no_factor_two, [check_a1]),
    "3-first-time": (_first_time, [check_a2]),
    "4-no-merging": (_no_merging, [check_a2]),
    "5-floor-ignored": (_floor_ignored, [check_a3]),
    "6-lower-semimajor-axis": (_lower_axis, [check_a1, check_a5]),
    "8-largest-error": (_largest_error, [check_a1]),
    "9-twice-the-span": (_twice_the_span, [check_a6]),
}


@pytest.mark.parametrize("wrong", list(WRONG_DOMAIN))
@pytest.mark.validates("virgil.orbit_cells.period_domain", roots=["mathematics"], kind="control")
def test_control_a_wrong_period_domain_is_rejected(monkeypatch, wrong):
    replace, checks = WRONG_DOMAIN[wrong]
    for check in checks:
        check()
    monkeypatch.setattr(voc, "period_domain", replace(voc.period_domain))
    for check in checks:
        rejects(check)


# The two conventions of check_conventions, each changed.
WRONG_CONVENTIONS = {"1-trace": _trace, "1-largest-axis": _largest_axis, "7-merged-span": _merged_span}


@pytest.mark.parametrize("wrong", list(WRONG_CONVENTIONS))
@pytest.mark.validates("virgil.orbit_cells.period_domain", roots=["self-consistency"], kind="control")
def test_control_another_error_or_span_convention_is_rejected(monkeypatch, wrong):
    check_conventions()
    monkeypatch.setattr(voc, "period_domain", WRONG_CONVENTIONS[wrong](voc.period_domain))
    rejects(check_conventions)


def anchor_rule(summaries, window=0.25, empty="own end", distinct=True):
    """The documented rule with one part changed: the window as a fraction of the span, what an empty window gives, and
    whether two equal choices are replaced."""
    t = np.array([s.t_ref for s in summaries])
    error = np.array([math.sqrt(np.trace(s.peaks[0].cov[:2, :2]) / 2) if s.peaks else np.inf for s in summaries])
    have = np.flatnonzero(np.isfinite(error))
    earliest, latest = int(have[np.argmin(t[have])]), int(have[np.argmax(t[have])])
    best = int(have[np.argmin(error[have])])
    fallback = {"own end": (earliest, latest), "other end": (latest, earliest), "none": (best, best)}[empty]
    quarter = window * np.ptp(t)
    picks = []
    for near, default in zip([t <= t.min() + quarter, t >= t.max() - quarter], fallback):
        pool = have[near[have]]
        picks.append(int(pool[np.argmin(error[pool])]) if pool.size else default)
    if distinct and picks[0] == picks[1]:
        picks = [earliest, latest]
    return tuple(picks)


# wrong version: (arguments of anchor_rule, the cases that must then fail)
WRONG_ANCHORS = {
    "10-no-quarters": ({"window": 1.0}, ["1-quarters"]),
    "11-a-third": ({"window": 1 / 3}, ["1-quarters"]),
    "12-fallback-removed": ({"empty": "none"}, ["2-first-quarter-empty", "2-last-quarter-empty"]),
    "12-fallback-swapped": ({"empty": "other end"}, ["2-first-quarter-empty", "2-last-quarter-empty"]),
    "13-same-night-kept": ({"distinct": False}, ["3-one-night-last", "3-one-night-first"]),
}


@pytest.mark.parametrize("wrong", list(WRONG_ANCHORS))
@pytest.mark.validates("virgil.orbit_cells.choose_anchors", roots=["mathematics"], kind="control")
def test_control_a_wrong_anchor_rule_is_rejected(monkeypatch, wrong):
    change, cases = WRONG_ANCHORS[wrong]
    for case in ANCHOR_CASES:  # unaltered, the rule written here passes every case
        with monkeypatch.context() as patch:
            patch.setattr(voc, "choose_anchors", anchor_rule)
            check_anchors(case)
    for case in cases:
        check_anchors(case)
    monkeypatch.setattr(voc, "choose_anchors", functools.partial(anchor_rule, **change))
    for case in cases:
        rejects(check_anchors, case)


def _limits_swapped(real):
    def wrong(*args, **kwargs):
        return [dataclasses.replace(c, p_lo=c.p_hi, p_hi=c.p_lo) for c in real(*args, **kwargs)]

    return wrong


def _mass_not_divided(real):
    def wrong(*args, **kwargs):
        return [dataclasses.replace(c, log_mass=math.log(math.log(c.p_hi / c.p_lo))) for c in real(*args, **kwargs)]

    return wrong


def _edges_ignored(real):
    return lambda t_a, t_b, domain, p_edges=None: real(t_a, t_b, domain)


WRONG_CELLS = {
    "14-limits-swapped": (_limits_swapped, check_c1),
    "15-mass-not-divided": (_mass_not_divided, check_c2),
    "16-edges-ignored": (_edges_ignored, check_c3),
}


@pytest.mark.parametrize("wrong", list(WRONG_CELLS))
@pytest.mark.validates("virgil.orbit_cells.make_cells", roots=["mathematics"], kind="control")
def test_control_wrong_cells_are_rejected(monkeypatch, wrong):
    replace, check = WRONG_CELLS[wrong]
    check()
    monkeypatch.setattr(voc, "make_cells", replace(voc.make_cells))
    rejects(check)


def _no_gap_test(real):
    return lambda data, positions, predicted, **options: real(data, positions, predicted, **{**options, "delta_nats": np.inf})


def _no_reflection(real):
    def wrong(data, positions, predicted, **options):
        x, y, f = predicted
        return real(data, positions, (x, y, np.minimum(f, 1.0)), **options)

    return wrong


def _sign_kept(real):
    def wrong(data, positions, predicted, **options):
        x, y, f = predicted
        return real(data, positions, (x, y, np.where(f > 1, 1 / f, f)), **options)

    return wrong


def _diagonal_covariance(real):
    def wrong(data, positions, predicted, **options):
        diagonal = np.array([np.diag(np.diag(c)) for c in positions.cov])
        return real(data, dataclasses.replace(positions, cov=diagonal), predicted, **options)

    return wrong


def _blocking(real):
    def wrong(*args, **options):
        return [None if f is None else dataclasses.replace(f, blocking=True) for f in real(*args, **options)]

    return wrong


def _dof_dropped(real):
    return lambda data, positions, predicted, **options: real(data, positions, predicted, **{**options, "dof": 1.0})


def _closure_phases_dropped(real):
    return lambda data, positions, predicted, **options: real([d.select(observables="vis") for d in data], positions, predicted, **options)


def _closure_phases_negated(real):
    def wrong(data, positions, predicted, **options):
        return real([eqx.tree_at(lambda d: d.phi, d, -d.phi) for d in data], positions, predicted, **options)

    return wrong


WRONG_FLAGS = {
    "17-no-gap-test": (_no_gap_test, [(check_d_night, 2, False)]),
    "18-no-reflection": (_no_reflection, [(check_d_night, 3, False)]),
    "19-sign-kept": (_sign_kept, [(check_d_night, 3, False)]),
    "20-diagonal-covariance": (_diagonal_covariance, [(check_d4,)]),
    "21-blocking": (_blocking, [(check_d2,)]),
    "22-dof-dropped": (_dof_dropped, [(check_d3_dof,)]),
    "25-closure-phases-dropped": (_closure_phases_dropped, [(check_closure_phases,)]),
    "26-closure-phases-negated": (_closure_phases_negated, [(check_closure_phases,)]),
}


@pytest.mark.parametrize("wrong", list(WRONG_FLAGS))
@pytest.mark.validates("virgil.epochs.sidelobe_flags", roots=["mathematics"], kind="control")
def test_control_a_wrong_flag_rule_is_rejected(monkeypatch, wrong):
    replace, checks = WRONG_FLAGS[wrong]
    for check, *args in checks:
        check(*args)
    monkeypatch.setattr(ve, "sidelobe_flags", replace(ve.sidelobe_flags))
    for check, *args in checks:
        rejects(check, *args)


@pytest.mark.validates("virgil.orbit_cells.CellFit", roots=["self-consistency"], kind="control")
def test_control_a_failed_property_without_nonfinite_is_rejected(monkeypatch):
    check_e1()
    monkeypatch.setattr(voc.CellFit, "failed", property(lambda self: bool(self.at_floor)))  # 23
    rejects(check_e1)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.validates("virgil.arcs.NightMotion", roots=["self-consistency"], kind="control")
def test_control_take_that_drops_one_selection_is_rejected(monkeypatch, field):
    for selection in SELECTIONS:
        check_e2(selection)
    real = varcs.NightMotion.take

    def wrong(self, keep):  # 24
        return dataclasses.replace(real(self, keep), **{field: getattr(self, field)})

    monkeypatch.setattr(varcs.NightMotion, "take", wrong)
    for selection in SELECTIONS:
        rejects(check_e2, selection)


# =============================================================== added after an adversarial review


def flux_flip_night():
    """The prediction is the best peak's position with the flux written as 1/f = 3.33. Read as documented, that is flux f at
    (-x, -y): 2 |r| (tens of sigma) from the peak, and with squared visibilities only the surface there equals the peak's, so
    the night is flagged."""
    x, y, f = TRUTH
    return night((x, y, 1 / f), sigma_cp=None, seed=106)


def check_flux_flip():
    item = flux_flip_night()
    x, y, _ = item["predicted"]
    # the premise: with the position reflected but the flux only cut to 1, the night would not be flagged
    assert decided(dict(item, predicted=(-x, -y, 1.0))) is False
    check_flags([item], [True])


def check_full_span_anchors():
    """By hand: the nights span 100 d, so the quarters are days 0 to 25 and 75 to 100. Day 24 (0.1 mas) beats day 20 (0.3) in the
    first and day 76 (0.12) beats day 80 (0.4) in the last. A quarter of the 60 d span of the nights with a peak would leave
    both windows empty and give days 20 and 80."""
    nights = [
        (0.0, None),
        (20.0, with_error(0.3)),
        (24.0, with_error(0.1)),
        (76.0, with_error(0.12)),
        (80.0, with_error(0.4)),
        (100.0, None),
    ]
    for seed in (11, 12, 13):
        times, covariances = shuffled(nights, seed)
        expected = (times.index(T0 + 24.0), times.index(T0 + 76.0))
        assert reference.anchor_indices(times, covariances) == expected
        got = voc.choose_anchors(summaries_of(times, covariances))
        assert tuple(int(i) for i in got) == expected, f"seed {seed}: {got}, expected {expected}"


@pytest.mark.validates("virgil.epochs.sidelobe_flags", roots=["mathematics"])
def test_a_flux_above_one_is_read_as_its_inverse():
    check_flux_flip()


@pytest.mark.validates("virgil.orbit_cells.choose_anchors", roots=["mathematics"])
def test_the_quarters_are_of_the_span_of_all_the_nights():
    check_full_span_anchors()


@pytest.mark.validates("virgil.epochs.sidelobe_flags", roots=["mathematics"], kind="control")
def test_control_a_flux_above_one_left_uninverted_is_rejected(monkeypatch):
    check_flux_flip()
    real = ve.sidelobe_flags

    def position_only(data, positions, predicted, **options):
        x, y, f = predicted
        moved = (np.where(f > 1, -x, x), np.where(f > 1, -y, y), np.minimum(f, 1.0))
        return real(data, positions, moved, **options)

    monkeypatch.setattr(ve, "sidelobe_flags", position_only)
    rejects(check_flux_flip)


@pytest.mark.validates("virgil.orbit_cells.choose_anchors", roots=["mathematics"], kind="control")
def test_control_a_quarter_of_the_span_of_the_nights_with_a_peak_is_rejected(monkeypatch):
    def quarter_of_the_peak_span(summaries):
        every = [s.t_ref for s in summaries]
        peaked = [s.t_ref for s in summaries if s.peaks]
        return anchor_rule(summaries, window=0.25 * np.ptp(peaked) / np.ptp(every))

    with monkeypatch.context() as patch:  # unaltered, the rule written here passes
        patch.setattr(voc, "choose_anchors", anchor_rule)
        check_full_span_anchors()
    check_full_span_anchors()
    monkeypatch.setattr(voc, "choose_anchors", quarter_of_the_peak_span)
    rejects(check_full_span_anchors)
