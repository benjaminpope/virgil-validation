"""A campaign test stamps its summary's commits into its evidence record (evidence.plugin.stamp_campaign), and a summary
that is not gate evidence skips."""
import json
import subprocess
import sys
import textwrap

import pytest

V, C = "a" * 40, "b" * 40

INNER = """
import json, pytest
from evidence.plugin import stamp_campaign

@pytest.mark.validates("virgil.x", roots=["statistics"], tier="C")
def test_campaign():
    stamp_campaign(json.loads(open("summary.json").read()))
"""


def run(tmp_path, summary, inner=INNER):
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "test_inner.py").write_text(textwrap.dedent(inner))
    out = tmp_path / "evidence.jsonl"
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--evidence", str(out),
                    str(tmp_path / "test_inner.py")], cwd=tmp_path, check=False, capture_output=True)
    return [json.loads(line) for line in out.read_text().splitlines()][1:]


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_a_summary_with_commits_is_stamped_into_the_record(tmp_path):
    (rec,) = run(tmp_path, {"virgil_commit": V, "criteria_commit": C, "virgil_dirty": False})
    assert rec["outcome"] == "passed" and rec["virgil_commit"] == V and rec["criteria_commit"] == C
    assert rec["virgil_dirty"] is False


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
@pytest.mark.parametrize("summary", [
    {"virgil_commit": V, "virgil_dirty": False}, {"criteria_commit": C, "virgil_dirty": False},
    {"virgil_commit": V, "criteria_commit": None, "virgil_dirty": False},
    {"virgil_commit": V, "criteria_commit": C},  # virgil_dirty missing
    {"virgil_commit": V, "criteria_commit": C, "virgil_dirty": True}])
def test_a_summary_without_both_commits_skips_and_is_not_stamped(tmp_path, summary):
    (rec,) = run(tmp_path, summary)
    assert rec["outcome"] == "skipped" and "virgil_commit" not in rec and "criteria_commit" not in rec


REQUIRES = INNER.replace("stamp_campaign(json.loads(open(\"summary.json\").read()))",
                         "stamp_campaign(json.loads(open(\"summary.json\").read()), requires=\"%s\")")
GOOD = {"virgil_commit": V, "criteria_commit": C, "virgil_dirty": False}


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_a_campaign_whose_feature_is_missing_from_virgil_skips_and_is_not_stamped(tmp_path):
    """The M87 ring-feature campaign is excluded from a release that does not ship ``ring_features``: keyed to the
    feature's absence, the record skips (the pin check ignores a skipped record)."""
    (rec,) = run(tmp_path, GOOD, REQUIRES % "json.no_such_feature")
    assert rec["outcome"] == "skipped" and "virgil_commit" not in rec


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_a_campaign_whose_feature_is_present_is_still_stamped_so_a_stale_summary_fails_the_gate(tmp_path):
    """Control: where the feature exists the exclusion does not apply; the record carries the summary's commit, which
    ``check_evidence_pin.py --release`` fails when it is not the release's."""
    (rec,) = run(tmp_path, GOOD, REQUIRES % "json.dumps")
    assert rec["outcome"] == "passed" and rec["virgil_commit"] == V
