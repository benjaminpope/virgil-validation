"""Temporary (VR-1 ehtim spin diagnosis): log every worker call's task hash, time and run log; cap ehtim at 900 s."""
import hashlib, json, os, sys, time
from external_bridge import _subprocess as sp

_real = sp.run
def run(name, worker, task, timeout=None):
    h = hashlib.sha256(json.dumps(task, default=str, sort_keys=True).encode()).hexdigest()[:12]
    t0 = time.time()
    print(f"\n[repro] {name} {task.get('task')} sha={h} w={task.get('beta_tv2')} -> start", file=sys.stderr, flush=True)
    try:
        res = _real(name, worker, task, timeout=900 if name == "ehtim" and task.get("task") == "reconstruct" else timeout)
    except BaseException as e:
        print(f"[repro] {name} {task.get('task')} sha={h} FAILED after {time.time()-t0:.0f}s: {str(e)[:200]}", file=sys.stderr, flush=True)
        raise
    extra = ""
    if isinstance(res, dict) and "log" in res:
        extra = " runs=%d log=%s" % (len(res["log"]), [(r["flux_weight"], r["cost"]) for r in res["log"]])
    print(f"[repro] {name} {task.get('task')} sha={h} done in {time.time()-t0:.1f}s{extra}", file=sys.stderr, flush=True)
    return res
sp.run = run
