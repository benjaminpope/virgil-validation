"""The recorded N6 noise-scale run (criteria design/n6_noise_criteria.yml, script
scripts/n6_noise.py), which FAILED: its check 5 had three cross-validation fits
that did not converge (ledger F41). The summary read here is the repeat at the
0.4.3 release commit 65c80a0a; the first run, at fdcee744, is kept in
trust/campaigns/n6_noise_run1_fdcee744.json. One test reads the committed summary and
pins what it records; the other says the campaign passed, and is expected to
fail."""

import json
import pathlib

import pytest
import yaml

from crosscheck.preregistration import criteria_commit
from evidence.plugin import record, stamp_campaign

ROOT = pathlib.Path(__file__).resolve().parents[1]
CRITERIA = ROOT / "design" / "n6_noise_criteria.yml"
SUMMARY = ROOT / "trust" / "campaigns" / "n6_noise.json"
FAILED_SEEDS = {f"cv_seed{seed}": ["cv did not converge"] for seed in (5, 164, 175)}


def recorded():
    summary = json.loads(SUMMARY.read_text())
    stamp_campaign(summary)  # the evidence record carries the summary's commits
    return summary


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard", tier="C")
def test_n6_is_recorded_as_failed():
    summary, crit = recorded(), yaml.safe_load(CRITERIA.read_text())
    assert summary["criteria_commit"] == criteria_commit(CRITERIA), "criteria changed after the campaign ran"
    assert summary["set"] == "real" and summary["verdict"] == "failed"
    assert summary["failed_seeds"] == FAILED_SEEDS
    # cv_by_seed reads "passed", but it leaves the failed seeds out
    assert summary["cv_by_seed"]["n"] + len(summary["failed_seeds"]) == crit["check5_cv"]["seeds"]["count"]
    assert summary["tests_present"] == summary["family_size"] == len(summary["p_values"]) == crit["family"]["size"]
    assert summary["rejected"] == summary["failed"] == []
    record("failed_seeds", len(summary["failed_seeds"]))
    record("cv_by_seed_n", summary["cv_by_seed"]["n"])


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="F41: three cross-validation fits of the N6 run did not converge")
@pytest.mark.validates("virgil.fitting.fit", "virgil.crossval.cv_task", roots=["mathematics"], kind="finding", tier="C")
def test_n6_campaign_passed():
    summary = recorded()
    assert summary["verdict"] == "passed", summary["failed_seeds"]
