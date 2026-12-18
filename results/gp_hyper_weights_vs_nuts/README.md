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
