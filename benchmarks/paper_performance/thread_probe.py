"""Does each kind of worker stay on the stated thread count? The matrix runs this before any timed row (``preflight``).

One small program per runtime the benchmarks use, each in a fresh process with exactly the environment and CPU pinning
that ``common.timed_process`` gives a timed row:

  jax     a jitted FFT + matmul loop (virgil workers);
  numpy   BLAS matmuls (PMOIRED and eht-imaging workers);
  julia   a threaded loop over a BLAS matmul (Octofitter workers; skipped if ``julia`` is not on PATH).

Each probe's CPU time over wall comes from ``os.wait4`` (the whole process, every thread); the Python probes also report
the cores they may run on (``sched_getaffinity``). ``common.thread_verdict`` decides ``threads_held``. A run whose preflight
fails is refused (``matrix.py`` exits before the first timed row).

  $BENCH_PYTHON thread_probe.py [--threads 1 2]     # prints a table, writes results/thread_probe.json, exit 1 if any fails
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import common

HERE = Path(__file__).resolve().parent

_PY_TAIL = r"""
wall = time.perf_counter() - t0; r1 = resource.getrusage(resource.RUSAGE_SELF)
cpu = (r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime)
aff = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
try:
    nt = len(os.listdir("/proc/self/task"))
except OSError:
    nt = None
print("PROBE", json.dumps({"wall": wall, "cpu": cpu, "cpu_over_wall": cpu / wall, "affinity_n": aff, "os_threads": nt}))
"""
JAX_WORKER = r"""
import os, resource, time, json
import jax, jax.numpy as jnp
@jax.jit
def f(x):
    for _ in range(6):
        x = jnp.fft.ifft2(jnp.fft.fft2(x) * 0.99).real + 0.01 * (x @ x.T) / x.shape[0]
    return x.sum()
x = jnp.ones((384, 384))
t0 = time.perf_counter(); r0 = resource.getrusage(resource.RUSAGE_SELF)
f(x).block_until_ready()
for _ in range(30): f(x).block_until_ready()
""" + _PY_TAIL
NUMPY_WORKER = r"""
import os, resource, time, json
import numpy as np
a = np.random.default_rng(0).standard_normal((700, 700))
t0 = time.perf_counter(); r0 = resource.getrusage(resource.RUSAGE_SELF)
for _ in range(25): a = (a @ a.T) / 700.0
""" + _PY_TAIL
JULIA_WORKER = r"""
using LinearAlgebra
a = randn(700, 700)
s = zeros(8)
Threads.@threads for i in 1:8
    s[i] = sum((a * a') ./ 700)
end
println("PROBE_DONE ", sum(s))
"""

WORKERS = {"jax": JAX_WORKER, "numpy": NUMPY_WORKER, "julia": JULIA_WORKER}


def _cmd(kind: str, n: int) -> list[str] | None:
    if kind == "julia":
        jl = shutil.which("julia")
        return [jl, "-t", str(n), "-e", JULIA_WORKER] if jl else None
    return [os.environ.get("BENCH_PYTHON", sys.executable), "-c", WORKERS[kind]]


def probe(kind: str, n: int = 1, timeout: float = 300) -> dict:
    """One fresh pinned process of ``kind`` at ``n`` threads, judged by ``common.thread_verdict``."""
    cmd = _cmd(kind, n)
    if cmd is None:
        return {"kind": kind, "n": n, "skipped": "not installed", "threads_held": None}
    env = {**os.environ, **common.thread_env(n)}
    cores = common.pin_cores(n)
    t0 = time.perf_counter()
    out, err, rc, wall, u, s, _rss, timed_out = common._wait4_run(cmd, env, None, timeout, cores=cores)
    line = next((ln for ln in out.splitlines() if ln.startswith("PROBE ")), None)
    inner = json.loads(line[6:]) if line else {}
    outer_ratio = (u + s) / wall if wall else None
    aff = inner.get("affinity_n", len(cores) if cores else None)
    held, flags = common.thread_verdict(outer_ratio, n, aff, require_affinity=common.ON_NODE or cores is not None)
    if rc != 0 or timed_out:
        held, flags = False, ["threads_not_held"]
    return {"kind": kind, "n": n, "cores": cores, "affinity_n": aff, "cpu_over_wall": outer_ratio,
            "cpu_over_wall_inner": inner.get("cpu_over_wall"), "os_threads": inner.get("os_threads"), "wall": wall, "proc_wall": time.perf_counter() - t0,
            "returncode": rc, "threads_held": held, "flags": flags,
            **({"stderr_tail": err[-300:]} if rc != 0 else {})}


def preflight(threads=(1, 2), kinds=("jax", "numpy", "julia"), write=True) -> tuple[bool, list[dict]]:
    """Probe every worker kind at every thread count. ``ok`` is False if any probe that ran did not hold."""
    rows = [probe(k, n) for n in threads for k in kinds]
    ok = all(r["threads_held"] is not False for r in rows)
    if common.ON_NODE:                # on the node every runtime the matrix uses must be present and probed
        ok = ok and all(r["threads_held"] is True for r in rows)
    if write:
        (HERE / "results").mkdir(exist_ok=True)
        (HERE / "results" / "thread_probe.json").write_text(json.dumps(
            {"loadavg_1m_at_start": os.getloadavg()[0], "on_node": common.ON_NODE, "ok": ok, "rows": rows},
            indent=1, default=float) + "\n")
    return ok, rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--kinds", nargs="+", default=["jax", "numpy", "julia"], choices=sorted(WORKERS))
    a = ap.parse_args(argv)
    ok, rows = preflight(tuple(a.threads), tuple(a.kinds))
    for r in rows:
        print({k: r.get(k) for k in ("kind", "n", "cores", "affinity_n", "cpu_over_wall", "threads_held", "skipped")})
    print("THREAD_PROBE", "ok" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
