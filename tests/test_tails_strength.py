"""Strength checks added to the registered second-route tests (tests/test_tails.py, unchanged).

The registered tests there pass if the two simulators' tail estimates are consistent with each other within their
(wide) errors; these add what they leave out, each as a new test: our own simulator's draws against the linear statistic
S, virgil's own tail rates against the nominal probabilities (not only against ours), and a bound on how wide the
importance-sampling ratio interval may be, so that an imprecise run cannot pass by being uninformative.
"""

import importlib.util
import pathlib

import numpy as np
import pytest

from crosscheck import tails
from evidence.plugin import record

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.x64


@pytest.fixture(scope="module")
def dc():
    spec = importlib.util.spec_from_file_location("detection_campaign", ROOT / "scripts" / "detection_campaign.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.validates("virgil.detection.detection_statistics", roots=["statistics"])
def test_delta_chi2_is_the_linear_statistic_on_draws_of_our_own_simulator(dc, tmp_path):
    """The identity delta_chi2 = S within 0.05, on files our simulator writes (read by OIData as in the campaign), not
    only on virgil's gaussian_null draws."""
    from virgil.oidata import OIData

    diffs = []
    for k in range(8):
        path = tmp_path / f"{k}.fits"
        dc.observe(path, 0.0, 0.0, 0.0, np.random.default_rng(700 + k))
        data = OIData(str(path))
        diffs.append(dc.stats_of(data, dc.GRID)["delta_chi2"] - dc.reference()["search"].statistic(dc.residual(data))[0])
    record("max_abs_delta_chi2_minus_S_ours", float(np.max(np.abs(diffs))))
    assert np.max(np.abs(diffs)) < 0.05


@pytest.mark.slow
@pytest.mark.validates("virgil.detection.gaussian_null", roots=["statistics"], tier="B")
def test_virgils_own_tail_rates_match_the_nominal_probabilities(dc):
    """virgil's gaussian_null, against the Gaussian reference and not only against our simulator: the exceedance rate
    of S above 13.93 and 19.03 is within 25% (1e-2, 2e5 draws, s.e. 2%) and 40% (1e-3, s.e. 7%) of nominal."""
    theirs = np.array(dc.draw_proxy("virgil", 5, 200000))
    for name, nominal, tol in (("1e-2", 1e-2, 0.25), ("1e-3", 1e-3, 0.40)):
        rate = float(np.mean(theirs >= dc.criteria()["thresholds"][name]))
        record(f"virgil_rate_over_nominal_{name}", rate / nominal)
        assert abs(rate / nominal - 1) < tol


@pytest.mark.slow
@pytest.mark.validates("virgil.detection.gaussian_null", roots=["statistics"], tier="B")
def test_importance_sampling_is_anchored_to_the_nominal_and_precise_enough_to_mean_something(dc, tmp_path):
    """At 1e-3 and 5 sigma, 1000 importance draws per simulator: virgil's estimate (not only ours) is within a factor 2
    of nominal, and the 95% interval on the ratio is narrower than 1.3^2 (the equivalence margin on each side), so
    that agreement is informative."""
    import jax

    from virgil import detection, models
    from virgil.oidata import OIData

    template = tmp_path / "template.fits"
    dc.observe(template, 0.0, 0.0, 0.0, None)
    sim = detection.gaussian_null(models.BinaryModelCartesian(0.0, 0.0, 0.0), OIData(str(template)))
    for name in ("1e-3", "5sigma"):
        t = dc.criteria()["thresholds"][name]
        mine = [dc.draw_is(60_000 + k, name, tmp_path) for k in range(1000)]
        theirs = [dc.draw_virgil_is(70_000 + k, name, sim) for k in range(1000)]
        est_m = tails.estimate([r["proxy"] for r in mine], [r["logw"] for r in mine], t)
        est_v = tails.estimate([r["proxy"] for r in theirs], [r["logw"] for r in theirs], t)
        assert 0.5 < est_v[0] / dc.NOMINAL[name] < 2.0
        ratio, lo, hi = tails.rate_ratio_interval(est_m[0], est_m[1], est_v[0], est_v[1])
        record(f"is_ci_width_{name}", hi / lo)
        assert lo < 1.0 < hi and hi / lo < 1.3 ** 2
