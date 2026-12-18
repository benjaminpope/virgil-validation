# GP hyperparameter weights against joint NUTS

NUTS draws used: all blocks (the registered extension); requirements met: True.

## Primary criterion

| quantity | q | weights (dense) | NUTS | diff | NUTS MCSE | tolerance | ok |
|---|---|---|---|---|---|---|---|
| log sigma | 0.16 | 1.243 | 1.550 | -0.306 | 0.014 | 0.150 | NO |
| log sigma | 0.50 | 1.407 | 2.016 | -0.609 | 0.015 | 0.150 | NO |
| log sigma | 0.84 | 1.571 | 2.495 | -0.923 | 0.014 | 0.150 | NO |
| log length | 0.16 | 2.797 | 4.807 | -2.010 | 0.017 | 0.150 | NO |
| log length | 0.50 | 2.852 | 5.353 | -2.502 | 0.017 | 0.150 | NO |
| log length | 0.84 | 3.235 | 5.929 | -2.694 | 0.021 | 0.150 | NO |

Pass: False (requires the NUTS diagnostics below to be met too).

## NUTS diagnostics

```json
{
 "log_sigma": {
  "rhat": 1.0071792616862634,
  "ess_bulk": 1147.945369605279
 },
 "log_length": {
  "rhat": 1.007043525830297,
  "ess_bulk": 1201.6151551935752
 },
 "flux": {
  "rhat": 0.9999247900453491,
  "ess_bulk": 8408.017497749286
 },
 "divergences": {
  "0": 3,
  "1": 0,
  "2": 0,
  "3": 0
 },
 "median_steps": 1023.0,
 "draws_per_chain": {
  "0": 4000,
  "1": 4000,
  "2": 4000,
  "3": 4000
 }
}
```

## Coarse grid round0 (4, 4) (max weight 0.51, TV 0.612)

| quantity | q | diff (W-NUTS) |
|---|---|---|
| log sigma | 0.16 | -0.608 |
| log sigma | 0.50 | -0.546 |
| log sigma | 0.84 | -0.550 |
| log length | 0.16 | -0.971 |
| log length | 0.50 | -0.707 |
| log length | 0.84 | -0.574 |

## Coarse grid round1 (6, 6) (max weight 0.22, TV 0.638)

| quantity | q | diff (W-NUTS) |
|---|---|---|
| log sigma | 0.16 | -0.610 |
| log sigma | 0.50 | -0.732 |
| log sigma | 0.84 | -0.807 |
| log length | 0.16 | -1.221 |
| log length | 0.50 | -0.989 |
| log length | 0.84 | -0.982 |

## Coarse grid round2 (8, 8) (max weight 0.14, TV 0.664)

| quantity | q | diff (W-NUTS) |
|---|---|---|
| log sigma | 0.16 | -0.499 |
| log sigma | 0.50 | -0.755 |
| log sigma | 0.84 | -0.884 |
| log length | 0.16 | -1.216 |
| log length | 0.50 | -1.048 |
| log length | 0.84 | -1.084 |

## Dense grid: TV distance 0.905; NUTS fraction in box 1.000

```json
{
 "grid_flags": {
  "points": 1681,
  "non_converged": 0,
  "max_weight": 0.2116033921582463,
  "edge_mass": 0.5943150235280258
 },
 "evidence_pairs": {
  "n": 27,
  "median_abs_diff": 0.11330866383605732,
  "max_abs_diff": 0.34858439435211025,
  "slope_nuts_on_laplace": 0.779615266936305
 },
 "images": {
  "pixels": 519,
  "mean_diff_in_nuts_std": {
   "median": 0.8196021379126225,
   "max": 7.604324193828314
  },
  "std_ratio_w_over_nuts": {
   "median": 8.58381182356047,
   "min": 0.6261846526406162,
   "max": 94.29572917396987
  },
  "w_draws": 1000,
  "nuts_draws": 16000,
  "hyper_weights_n_eff": 9.793573376310398,
  "hyper_weights_warnings": [
   "The grid does not resolve the hyperposterior (largest weight 0.21, edge mass 0.59). Set EnsembleSpec.gp_refine to refine it around the best point.",
   "The grid does not resolve the hyperposterior (largest weight 0.21, edge mass 0.59). Set EnsembleSpec.gp_refine to refine it around the best point."
  ]
 },
 "prior_only": {
  "diagnostics": {
   "log_sigma": {
    "rhat": 1.0000578495585764,
    "ess_bulk": 30072.07404314233
   },
   "log_length": {
    "rhat": 0.9998830140292022,
    "ess_bulk": 23402.181423011614
   },
   "flux": {
    "rhat": 1.0000560004115162,
    "ess_bulk": 9127.228723389922
   },
   "divergences": {
    "0": 0,
    "1": 0,
    "2": 0,
    "3": 0
   },
   "median_steps": 31.0,
   "draws_per_chain": {
    "0": 4000,
    "1": 4000,
    "2": 4000,
    "3": 4000
   }
  },
  "ks_sigma": 0.005916886348304229,
  "ks_length": 0.005661951089765749,
  "n": 16000,
  "sigma_q": [
   0.4867184691437857,
   2.0145202386315244,
   8.335542367681908
  ],
  "length_q": [
   31.579741924022215,
   131.03401542207234,
   548.0298256243891
  ]
 },
 "divergent_draws": {
  "n": 3,
  "sigma": [
   14.197889328001835,
   14.311529599191473,
   14.431158050603049
  ],
  "length_mas": [
   246.33562916755074,
   237.48827321795864,
   231.47180983063026
  ]
 }
}
```
