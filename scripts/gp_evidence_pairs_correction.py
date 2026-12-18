"""Post-review correction of the evidence-pairs check, from stored outputs only (numpy; no fits).

The check compares, for neighbouring dense-grid cells i, i2 with at least ``min_cell_count`` NUTS draws each,
the difference of Laplace log evidence with the log ratio of NUTS draw counts. The NUTS count in a cell is
proportional to the posterior mass, evidence times the *prior mass of the cell*. The cells are the geometric
midpoints around the grid points with the ends on the box (``mid_edges``), so a cell on an edge of the grid is
half as wide in the logarithm (a corner cell a quarter as wide in area) and carries half (a quarter) of the
prior mass of an interior cell (``evidence_weights`` uses the same trapezoid widths). The registered check
compared the counts with the bare ``log_z`` difference, which is off by ln 2 (edge against interior) or ln 4
(corner against interior) for any pair that has an edge cell. Corrected: the log prior cell mass is added to
``log_z`` for each cell (the ``corrected`` rows); a second variant skips every pair that has an edge cell.

    python scripts/gp_evidence_pairs_correction.py --out DATA_DIR --write RESULT.json
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as onp

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("drv", HERE / "gp_hyper_weights_vs_nuts.py")
drv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(drv)


def summarize(pairs):
    a = onp.array(pairs)
    if len(a) == 0:
        return {"n": 0}
    return {
        "n": len(a),
        "median_abs_diff": float(onp.median(onp.abs(a[:, 0] - a[:, 1]))),
        "max_abs_diff": float(onp.abs(a[:, 0] - a[:, 1]).max()),
        "slope_nuts_on_laplace": float(onp.polyfit(a[:, 0], a[:, 1], 1)[0]) if len(a) > 2 else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--write", default=None)
    args = p.parse_args()
    out = Path(args.out)
    crit = drv.criteria()
    axes, ls, ss, table, meta = drv.load_grid(out)
    box = axes["box"]
    # the registered analysis used all NUTS blocks (the registered extension): the same draws here
    chains = drv.load_chains(out, "nuts")
    sig = onp.concatenate([c["sigma"] for c in chains.values()])
    ell = onp.concatenate([c["length_mas"] for c in chains.values()])
    h, _, _, _ = drv.tv_and_counts(onp.zeros((len(ls), len(ss))), ls, ss, box, sig, ell)
    le, se = drv.mid_edges(ls, *box["length_mas"]), drv.mid_edges(ss, *box["sigma"])
    lm = onp.log(onp.diff(onp.log(le)))[:, None] + onp.log(onp.diff(onp.log(se)))[None, :]
    min_count = crit["descriptive"]["min_cell_count"]
    n_l, n_s = len(ls), len(ss)
    is_edge = lambda i, j: i in (0, n_l - 1) or j in (0, n_s - 1)  # noqa: E731
    old, new, skip, detail = [], [], [], []
    for i in range(n_l):
        for j in range(n_s):
            for di, dj in ((1, 0), (0, 1)):
                i2, j2 = i + di, j + dj
                if i2 >= n_l or j2 >= n_s or h[i, j] < min_count or h[i2, j2] < min_count:
                    continue
                dn = float(onp.log(h[i, j] / h[i2, j2]))
                dw = float(table[i, j] - table[i2, j2])
                dc = dw + float(lm[i, j] - lm[i2, j2])
                old.append((dw, dn))
                new.append((dc, dn))
                edge = is_edge(i, j) or is_edge(i2, j2)
                if not edge:
                    skip.append((dw, dn))
                detail.append({"cells": [[i, j], [i2, j2]], "edge": bool(edge), "dw": dw, "dw_corrected": dc, "dn": dn, "counts": [int(h[i, j]), int(h[i2, j2])]})
    res = {
        "registered_as_run": summarize(old),
        "corrected_log_prior_cell_mass": summarize(new),
        "edge_pairs_skipped": summarize(skip),
        "n_pairs_with_an_edge_cell": int(sum(d["edge"] for d in detail)),
        "pairs": detail,
    }
    print(json.dumps({k: v for k, v in res.items() if k != "pairs"}, indent=1))
    if args.write:
        json.dump(res, open(args.write, "w"), indent=1)


if __name__ == "__main__":
    main()
