# GP hyperparameter evidence weights against joint NUTS

Criteria: `design/gp_hyper_weights_vs_nuts.yml` (committed before any production run;
revision 1 before NUTS production). Driver: `scripts/gp_hyper_weights_vs_nuts.py`.
Pilot-only strip scan: `scripts/gp_box_pilot_scan.py` (not a result).

## Result

**The pre-registered primary criterion failed on all six quantiles.** The NUTS run met its
requirements only on the registered extension (all eight blocks, 4 x 4000 draws).

| quantity | q | weights (dense) | NUTS | W - NUTS | NUTS MCSE | tolerance |
|---|---|---|---|---|---|---|
| ln sigma | 0.16 | 1.243 | 1.550 | -0.306 | 0.014 | 0.15 |
| ln sigma | 0.50 | 1.407 | 2.016 | -0.609 | 0.015 | 0.15 |
| ln sigma | 0.84 | 1.571 | 2.495 | -0.923 | 0.014 | 0.15 |
| ln length | 0.16 | 2.797 | 4.807 | -2.010 | 0.017 | 0.15 |
| ln length | 0.50 | 2.852 | 5.353 | -2.502 | 0.017 | 0.15 |
| ln length | 0.84 | 3.235 | 5.929 | -2.694 | 0.021 | 0.15 |

Full tables: `results.md`, `results.json`, `coarse.json`. Figures: `marginals.png`, `cells.png`.

## What is and is not established

- The disagreement is not a grid-resolution effect: the 4 x 4, 6 x 6 and 8 x 8 grids and the
  41 x 41 grid (and its every-second-point subsample) all fail by similar amounts.
- Weights put 0.59 of their mass on box edges, essentially all on the lowest-length row
  (ell = 16.4 mas, below the 20.9 mas pixel scale), where NUTS has almost no mass
  (`cells.png`). NUTS sits on a sigma-ell ridge at ell of about 100-1000 mas.
- Within cells where NUTS has at least 200 draws, differences of Laplace log evidence between
  adjacent cells track NUTS log mass ratios (27 pairs, median |difference| 0.11 nat, max 0.35).
- Not established: which arm is right at sub-pixel ell. The pilot strip scan (jagged log Z, up
  to about 10 nat between neighbouring fits at ell of 3-14 mas, saturation below about 2 mas)
  points at the Laplace evidence there, but NUTS missing a narrow low-ell mode is not
  excluded: all four chains hit the maximum tree depth (1023 steps) and none was started at
  sub-pixel ell.
- NUTS mass also reaches the sigma = 16 upper box edge at large ell; three divergences (chain 0).

## Provenance

virgil `89628a43c1fb327af444f189fe480c26fb4cc112` (#850 tip), virgil-validation
`8ba0d7efd5d4bcbd3ef3781b52e725f3183dac6c`, jax 0.12.1, numpyro 0.22.0, x64. Box: sigma 0.25-16,
ell 16.40-1049.37 mas. Run on the Pro. Chains and per-point fits are not committed.

## Exploratory follow-up

`exploratory/README.md`: post hoc diagnosis of the disagreement (Laplace-draw log-weights, chi-squared of
Laplace draws, NUTS started at the weights' favourite point, evidence gradients). Exploratory, outside the
registered design, no gate. It does not change the result above.

## Post-review correction: edge cells in the evidence-pairs check

A review comment noted that the cells are the geometric midpoints around the grid points with the ends
on the box (`mid_edges`), so an edge cell has half the prior mass of an interior cell (ln 2 in the log
ratio of counts; ln 4 for a corner), and the registered check compared the count ratio with the bare
`log_z` difference. Recomputed from the stored outputs (`scripts/gp_evidence_pairs_correction.py`,
`exploratory/evidence_pairs_correction.json`; the registered driver is unchanged), with the log prior cell
mass (log of the product of the cell widths in ln ell and ln sigma) added to `log_z` for each cell, and
again with every pair that has an edge cell skipped:

| | pairs | median abs. difference | max abs. difference | slope (NUTS on Laplace) |
|---|---|---|---|---|
| as registered and reported | 27 | 0.1133 | 0.3486 | 0.7796 |
| corrected for the log prior cell mass | 27 | 0.1133 | 0.3486 | 0.7796 |
| edge-cell pairs skipped | 27 | 0.1133 | 0.3486 | 0.7796 |

**No number changes.** None of the 27 pairs has an edge cell: the pair condition needs at least 200
NUTS draws in both cells, and NUTS has essentially no mass on the edge rows and columns of the box
at ell below 1 pixel, with the large-sigma edge likewise below the threshold. The ln 2 offset is real in
principle and would affect any pair with an edge cell, but it does not touch this result.
