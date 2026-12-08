"""A worker that spins must fail with a message, not run to the job cap (VR-1: ehtim shard 5 hung three times)."""

import subprocess

import pytest

from external_bridge import _subprocess as sp


def _fake_run(seen):
    def run(args, *a, **kw):
        seen.append(kw.get("timeout"))
        raise subprocess.TimeoutExpired(args, kw["timeout"])
    return run


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
@pytest.mark.parametrize("name, want", [("ehtim", 1200), ("mpol", 3600)])
def test_default_timeout_is_below_the_job_cap_for_ehtim(monkeypatch, name, want):
    seen = []
    monkeypatch.setattr(sp.subprocess, "run", _fake_run(seen))
    with pytest.raises(RuntimeError, match="timed out"):
        sp.run(name, "ehtim_worker.py", {"task": "reconstruct"})
    assert seen == [want]


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_a_named_timeout_wins_and_a_timeout_is_an_error_not_a_skip(monkeypatch):
    seen = []
    monkeypatch.setattr(sp.subprocess, "run", _fake_run(seen))
    with pytest.raises(RuntimeError, match=r"ehtim worker ehtim_worker.py .*'reconstruct'.* timed out after 7 s"):
        sp.run("ehtim", "ehtim_worker.py", {"task": "reconstruct"}, timeout=7)
    assert seen == [7]
