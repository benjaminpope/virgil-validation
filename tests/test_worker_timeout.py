"""A worker that spins must fail with a message, not run to the job cap (VR-1: ehtim shard 5 hung three times)."""

import subprocess

import pytest

from external_bridge import _subprocess as sp


def _expire(monkeypatch):
    """Make every ``subprocess.run`` of the bridge time out at once, returning the list of timeouts it was given."""
    seen = []

    def run(args, *a, **kw):
        seen.append(kw.get("timeout"))
        raise subprocess.TimeoutExpired(args, kw["timeout"])

    monkeypatch.setattr(subprocess, "run", run)
    return seen


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_the_default_timeout_of_ehtim_is_20_minutes(monkeypatch):
    seen = _expire(monkeypatch)
    with pytest.raises(RuntimeError, match="timed out"):
        sp.run("ehtim", "ehtim_worker.py", {"task": "reconstruct"})
    assert seen == [1200]


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_a_named_timeout_wins_and_a_timeout_is_an_error_not_a_skip(monkeypatch):
    seen = _expire(monkeypatch)
    with pytest.raises(RuntimeError, match=r"ehtim worker ehtim_worker.py .*'reconstruct'.* timed out after 7 s"):
        sp.run("ehtim", "ehtim_worker.py", {"task": "reconstruct"}, timeout=7)
    assert seen == [7]


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_ehtim_worker_runs_single_threaded_unless_told_otherwise(monkeypatch):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    env = sp._env("ehtim")
    assert [env[v] for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")] == ["1"] * 3
    assert "OPENBLAS_NUM_THREADS" not in sp._env("mpol")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    assert sp._env("ehtim")["OPENBLAS_NUM_THREADS"] == "4"


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_orbitize_worker_runs_single_threaded_blas(monkeypatch):
    """Its parallelism is its own processes (ORBITIZE_NUM_THREADS)."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    env = sp._env("orbitize")
    assert [env[v] for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")] == ["1"] * 3
