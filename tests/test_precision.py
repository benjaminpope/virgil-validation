"""Precision helpers (src/crosscheck/precision.py) and the power calculations of the pull addendum
(scripts/precision_power.py; design/pull_campaign_precision.yml; rationale design/precision_targets.md).
Ported from review/integration (tests/test_precision.py) for the pull campaign only; the margins are Ben's of
2026-12-07 (pull mean within 0.2, pull sd within [0.8, 1.2], 1250 draws per cell), and the numbers of the original
0.1 margin addendum are kept as the post hoc statement about v1."""

import importlib.util
import json
import pathlib

import numpy as np
import pytest
import yaml
from scipy import stats

from crosscheck import precision as P

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("precision_power", ROOT / "scripts" / "precision_power.py")
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)

PULL = yaml.safe_load((ROOT / "design" / "pull_campaign_precision.yml").read_text())


@pytest.mark.validates("evidence", roots=["mathematics"], kind="reference")
def test_exact_interval_helpers():
    # k = 0: the one-sided upper limit is 1 - alpha^(1/n) (rule of three at alpha 0.05)
    assert P.cp_upper(0, 100, 0.05) == pytest.approx(1 - 0.05 ** (1 / 100), rel=1e-12)
    lo, hi = P.cp_interval(10, 100, 0.025)
    assert (lo, hi) == pytest.approx((0.0490, 0.1762), abs=2e-4)  # the textbook 95% interval of 10/100
    # coverage of an exact one-sided limit: P(limit >= true) >= 1 - alpha for every true rate
    n, alpha = 200, 0.05
    for p in (0.01, 0.05, 0.2):
        ks = np.arange(n + 1)
        ucl = stats.beta.ppf(1 - alpha, ks + 1, np.maximum(n - ks, 1))
        ucl[-1] = 1.0
        assert stats.binom.pmf(ks, n, p)[ucl >= p].sum() >= 1 - alpha - 1e-12
    # the power functions are probabilities that a Monte Carlo reproduces
    rng = np.random.default_rng(0)
    k = rng.binomial(1000, 0.02, 20000)
    assert np.mean(k <= P.max_failures_below(1000, 0.04, 0.01)) == pytest.approx(P.power_upper_below(1000, 0.04, 0.02, 0.01), abs=0.01)
    x = rng.standard_normal((4000, 400))
    mean_ci = stats.norm.isf(0.05) / np.sqrt(400)
    inside = np.abs(x.mean(1)) + mean_ci <= 0.1
    assert inside.mean() == pytest.approx(P.power_mean_equivalence(400, 0.1, 0.0, 0.05), abs=0.02)
    sd = x.std(1, ddof=1)
    half = stats.norm.isf(0.05) * sd * np.sqrt(2 / (4 * 400))
    assert ((sd - half >= 0.9) & (sd + half <= 1.1)).mean() == pytest.approx(P.power_sd_equivalence(400, 0.9, 1.1, 1.0, 0.05), abs=0.03)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_pull_counts_give_the_stated_power_at_bens_margins():
    e = PULL["equivalence"]
    assert (e["sd_interval"], e["mean_margin"], e["alpha"], e["tests"]) == ([0.8, 1.2], 0.2, 0.05, 40)
    assert pp.PULL_MARGINS == {"mean_margin": 0.2, "sd_interval": (0.8, 1.2)}
    nmin, nplan = PULL["counts"]["min_draws_per_cell"], PULL["counts"]["draws_per_task"] * PULL["counts"]["tasks_per_cell"]
    assert (nmin, nplan) == (1000, 1250)  # v1's count: no increase to 1875
    for n in range(nmin, nplan + 1):
        assert pp.pull_joint(n) >= e["design_power"]
    assert pp.pull_joint(1250) == pytest.approx(1.0, abs=1e-4) and pp.pull_joint(1000) > 0.999
    v1 = json.loads((ROOT / "trust" / "campaigns" / "pull_campaign.json").read_text())
    assert sum(len(c["params"]) for c in v1["cells"].values()) * 2 == e["tests"]


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_original_addendum_numbers_are_reproduced():
    """The 0.1 margin addendum of 2026-10-12 as registered (kept for the post hoc statement about v1)."""
    o = pp.PULL_MARGINS_ORIGINAL
    assert pp.pull_joint(1250, **o) == pytest.approx(0.29, abs=5e-3) and pp.pull_joint(1750, **o) == pytest.approx(0.80, abs=5e-3)
    assert pp.pull_power(1250, **o)["mean"] == pytest.approx(0.941, abs=5e-4)
    assert pp.pull_power(1875, **o)["mean"] == pytest.approx(0.993, abs=5e-4)
    assert pp.pull_joint(1000, **o) == pytest.approx(0.06, abs=5e-3)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_pull_v1_achieved_precision():
    """The post hoc statement about v1, recomputed from the committed summary: at the original 0.1 margin one
    parameter (star_rim_fit rim.inc) is marginal; at Ben's margins all 20 parameters' intervals are inside."""
    v1 = json.loads((ROOT / "trust" / "campaigns" / "pull_campaign.json").read_text())
    rows, worst = pp.pull_achieved()
    assert len(rows) == 20 and all(r["n"] == 1250 for r in rows)
    assert all(r["sd_inside_0.9_1.1"] for r in rows) and sum(r["mean_inside_0.1"] for r in rows) == 19
    odd = next(r for r in rows if not r["mean_inside_0.1"])
    assert (odd["cell"], odd["param"]) == ("star_rim_fit", "rim.inc")
    assert odd["mean_ci"][0] == pytest.approx(0.009, abs=5e-4) and odd["mean_ci"][1] == pytest.approx(0.104, abs=5e-4)
    assert worst["smallest_mean_margin_certified"] == pytest.approx(0.1036, abs=5e-4)
    assert worst["smallest_sd_margin_certified"] == pytest.approx(0.0896, abs=5e-4)
    rows2, _ = pp.pull_achieved(**pp.PULL_MARGINS)
    assert all(r["mean_inside_margin"] and r["sd_inside_margin"] for r in rows2)
