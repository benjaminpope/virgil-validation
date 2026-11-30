"""Thread pinning: the core choice, the threads_held verdict, and (Linux only) that a pinned child really stays pinned."""

import os
import sys

import pytest

import common
import thread_probe


@pytest.mark.parametrize("ratio,threads,aff,require,held", [
    (0.98, 1, 1, True, True),      # pinned to one core, used one core
    (1.0, 1, None, False, True),   # macOS: no affinity, judged on cpu/wall alone
    (1.0, 1, None, True, False),   # node: pinning is the method, no affinity reported -> not held
    (1.0, 1, 4, True, False),      # worker widened its own affinity to 4 cores
    (1.35, 1, 1, True, False),     # cpu/wall above 1.2 even on one core (counts an outer process) -> refused
    (2.1, 2, 2, True, True),
    (2.6, 2, 2, True, False),
    (None, 1, None, True, None),   # nothing measured
])
def test_thread_verdict(ratio, threads, aff, require, held):
    got, flags = common.thread_verdict(ratio, threads, aff, require_affinity=require)
    assert got is held
    assert flags == (["threads_not_held"] if held is False else [])


def test_thread_verdict_none_on_gpu(monkeypatch):
    monkeypatch.setattr(common, "DEVICE", "gpu")
    assert common.thread_verdict(5.0, 1, 64, require_affinity=True) == (None, [])
    assert common.pin_cores(1) is None


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="Linux only")
def test_pin_cores_skips_harness_cores_and_honours_override(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)))
    assert common.pin_cores(1) == [2] and common.pin_cores(2) == [2, 3]
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1})
    assert common.pin_cores(2) == [0, 1]
    monkeypatch.setenv("BENCH_CPUSET", "5")
    assert common.pin_cores(1) == [5]
    with pytest.raises(ValueError):
        common.pin_cores(2)


def test_timed_process_marks_unpinned_node_row_not_held(monkeypatch):
    """On the node a row whose worker reports no affinity and was not pinned is refused as threads_not_held."""
    monkeypatch.setattr(common, "ON_NODE", True)
    monkeypatch.setattr(common, "pin_cores", lambda n: None)
    res = common.timed_process([sys.executable, "-c", 'print(\'BENCH_INNER {"t_cold": 0.1}\')'], timeout=60)
    assert res["status"] == "ok" and res["threads_held"] is False and "threads_not_held" in res["flags"]


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity") or len(os.sched_getaffinity(0)) < 2, reason="Linux, 2+ cores")
def test_pinned_child_cannot_exceed_one_core(monkeypatch):
    """A numpy BLAS loop that would use every core, pinned to one: affinity 1 and cpu/wall within the 1-thread limit,
    even with the BLAS thread variables deliberately left high."""
    monkeypatch.setattr(common, "ON_NODE", True)
    monkeypatch.setattr(common, "thread_env", lambda n: {"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8"})
    r = thread_probe.probe("numpy", 1)
    assert r["affinity_n"] == 1 and r["cpu_over_wall"] <= common.cpu_limit(1) and r["threads_held"] is True


def test_preflight_fails_when_any_probe_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(thread_probe, "HERE", tmp_path)
    fake = {("jax", 1): True, ("numpy", 1): False, ("julia", 1): None}
    monkeypatch.setattr(thread_probe, "probe", lambda k, n: {"kind": k, "n": n, "threads_held": fake[(k, n)]})
    ok, rows = thread_probe.preflight(threads=(1,))
    assert ok is False and (tmp_path / "results" / "thread_probe.json").exists()
    fake[("numpy", 1)] = True
    assert thread_probe.preflight(threads=(1,), write=False)[0] is True   # a skipped (None) probe does not fail
