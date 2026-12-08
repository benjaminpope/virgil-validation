#!/usr/bin/env python
"""Re-apply the scale-aware GP gradient gate (``alma_gp_fit.GP_CERT['grad_scaled']``) to existing ``certificate.json`` files, offline.

    dsharp_gp_regate.py OUT_DIR [--threshold 2e-3] [--csv FILE]

A new certificate has ``grad_scaled`` (``g_s = max_i |g_i| / sqrt(G_ii)``) and is read as is. An old one has no ``g`` or ``G``, so ``g_s`` is bounded by
Cauchy-Schwarz, ``g_s <= sqrt(2 * decrement)`` (``decrement = 1/2 g' G^-1 g``): the run passes if the bound is below the threshold, which is sufficient, not
necessary. The other certificate tests (decrement, Hessian PD, nuisance) are read from the file; restart agreement (``restarts[*].agree``) is reported alongside.
Prints one row per certificate and a summary; exits 1 unless every certificate passes the full new rule (gradient, the other tests, restarts). Pure numpy and json: no JAX, runs in well under a second."""

import argparse
import csv
import json
import math
import pathlib
import sys

THRESHOLD = 2e-3  # alma_gp_fit.GP_CERT["grad_scaled"], restated so this script needs no JAX import


def regate(cert, threshold=THRESHOLD):
    """``dict(g_s, source, gradient, others, restarts, new_certified)`` for one certificate record. ``source`` is 'measured' or 'bound'."""
    if cert.get("grad_scaled") is not None:
        g_s, source = float(cert["grad_scaled"]), "measured"
    else:
        dec = float(cert["decrement"])
        g_s, source = (math.sqrt(2.0 * dec) if dec >= 0 else math.inf), "bound"
    t = cert.get("tests", {})
    others = all(v for k, v in t.items() if k != "gradient") and math.isfinite(float(cert.get("J", 0.0)))
    rs = cert.get("restarts") or []
    restarts = bool(rs) and all(r.get("agree") for r in rs) if rs else None
    gradient = g_s < threshold
    return dict(g_s=g_s, source=source, gradient=gradient, others=bool(others), restarts=restarts, new_certified=bool(gradient and others and restarts is not False),
                old_gradient=bool(t.get("gradient")), grad_inf=cert.get("grad_inf"), decrement=cert.get("decrement"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    p.add_argument("--csv", type=pathlib.Path, default=None)
    args = p.parse_args(argv)
    files = sorted(args.out.rglob("certificate.json"))
    if not files:
        print(f"no certificate.json under {args.out}", file=sys.stderr)
        return 2
    rows = []
    for f in files:
        r = regate(json.loads(f.read_text()), args.threshold)
        r["path"] = str(f.parent.relative_to(args.out))
        rows.append(r)
        print(f"{'PASS' if r['gradient'] else 'FAIL'}  g_s{'<=' if r['source'] == 'bound' else '= '}{r['g_s']:.3e}  old {'ok  ' if r['old_gradient'] else 'FAIL'}  "
              f"others {'ok' if r['others'] else 'FAIL'}  restarts {r['restarts']}  {r['path']}")
    n, ng = len(rows), sum(r["gradient"] for r in rows)
    print(f"\n{n} certificates: gradient test passes {ng}/{n} under g_s < {args.threshold:g} (old absolute test passed {sum(r['old_gradient'] for r in rows)}/{n}); "
          f"largest g_s {max(r['g_s'] for r in rows):.3e} ({sum(r['source'] == 'bound' for r in rows)} bounded from the decrement, "
          f"{sum(r['source'] == 'measured' for r in rows)} measured); the other tests pass {sum(r['others'] for r in rows)}/{n}; "
          f"restarts agree {sum(r['restarts'] is not False for r in rows)}/{n} (no restart record counts as agreeing); "
          f"full new rule (gradient, other tests, restarts) certifies {sum(r['new_certified'] for r in rows)}/{n}")
    if args.csv:
        with args.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0 if all(r["new_certified"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
