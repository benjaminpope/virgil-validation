# TC16c: a bridge-free check for each of three pipelines

`pipeline:synthetic-vlti-fit`, `pipeline:dlux-masking-fit` and `pipeline:pmoired-identical-fits`. Their present tests all
import `virgil_bridge`, so they cannot count. The new tests (`tests/test_pipelines_direct.py`) write each scene in the test
and call virgil's public API directly. No test or helper imports `virgil_bridge`. The old tests stay as they are.

This file is committed before the new tests first run against virgil.

## This is not a blind test

The existing tests of these pipelines have been read, and their recorded results (`trust/evidence/latest.jsonl`) pass.
`trust/campaigns/pull_campaign.json` exists and its criteria were read. virgil is expected to pass.

Criteria already committed for these pipelines, none of which is changed or replaced here:

| Where | Criterion |
|---|---|
| `tests/test_vlti.py::test_noise_free_recovery` | rtol 1e-6, atol 1e-8 |
| `tests/test_limb_darkening.py::test_noise_free_recovery` | error at most 1e-3 sigma |
| `tests/test_vlti.py::test_noisy_pulls_are_unit_normal` | 60 draws: pull mean within 0.5, sd in (0.7, 1.35) |
| `design/pull_campaign.yml`, `design/pull_campaign_precision.yml` | pull sd in [0.8, 1.2], mean within 0.2 (and v1's Holm tests) |
| `tests/test_nrm_injection.py` | noise-free bias below 0.1 sigma at sigma_V2 = 0.02, sigma_CP = 1 deg |
| `tests/test_pmoired_fits.py` | best fits within 0.25 sigma; 3 telescopes: sigma ratio within 4 %, correlations within 0.05 |

A single noisy realisation cannot test calibration as the campaigns do. Where an existing noise-free or agreement criterion
applies to a new scene, the new test repeats it.

## Method

The expected value is the injected truth, and for PMOIRED also PMOIRED's own fit to the same file.

**Predicted standard deviations** `p` are computed in the test from `crosscheck` closed forms and the injected noise alone:
`p = sqrt(diag(F^-1))`, with `F` the Fisher matrix at the truth. V² noise is Gaussian, `sigma_V2`. `crosscheck.simulate`
draws phase noise per baseline, `sigma_CP / sqrt(3)`, so the closure phases of one snapshot and channel have covariance
`C = sigma_CP^2 / 3 T T^t` (T the triangle-by-baseline matrix, rank (N-1)(N-2)/2); `F` uses the pseudo-inverse of C.

Each noisy fit must pass all of:

1. **Values:** every parameter within `4 p` of the truth.
2. **Errors:** virgil's Laplace sigma `s` satisfies `1/L <= s/p <= L` for every parameter, with `L = 1.1` for
   synthetic-vlti-fit and `L = 1.2` for dlux-masking-fit and pmoired-identical-fits.
3. **Chi-squared:** the sum of squares of `virgil.likelihood.whitened_residuals` at the fit is within `4 sqrt(2 nu)` of
   `nu = n_V2 + rank(T) x n_snapshot x n_channel - n_parameter`.

**Why these factors.** virgil's `s` comes from the observed Hessian at the optimum, `p` from its expectation at the
truth. Two things separate them: (a) the residual term, `-sum (C^-1 r) d2mu`, and (b) the Jacobian being taken at the
optimum, about `p` from the truth. The smallest scale on which the model varies, lambda_min / (2 pi B_max), is in units of
`p` of the offsets at least 48 (VLTI), 22 (PMOIRED) and 15 (dLux). The size of `s/p - 1` expected from (a) and (b)
together was computed from the `crosscheck` closed forms alone, without virgil: 1000 noise draws per scene, each fitted
by Gauss-Newton from the truth, with the Hessian taken by finite differences at its optimum. Largest `|s/p - 1|` over the
parameters:

| scene | rms per parameter, at most | 99 % of draws below | 99.9 % below | lowest s/p seen |
|---|---|---|---|---|
| synthetic-vlti-fit | 1.3 % | 3.2 % | 4.4 % | 0.956 |
| pmoired-identical-fits | 0.8 % | 2.2 % | 2.5 % | 0.975 |
| dlux-masking-fit | 3.5 % | 9.1 % | 12.6 % | 0.901 |

- **VLTI, 1.1:** more than twice the 99.9 % point; none of the 1000 draws is outside it.
- **dLux, 1.2:** kept. A correct pipeline reaches `s/p = 0.90` here, and 1.8 % of the draws fall outside 1.09. A limit
  near 1.09 would therefore fail correct fits, and **this dLux check does not catch an error fault that moves `s/p` by
  less than about 17 %** (an example: one closure-phase leg with the wrong sign in virgil's noise correlation, which a
  reviewer reports gives 0.917 at worst here).
- **PMOIRED, 1.2:** kept; the comparison with PMOIRED's own errors (4 %) is the tighter test.

All three factors exclude a factor 2 and the ratios (0.50 to 0.70) that V² errors believed half their size would give.

**What the chi-squared window can reject.** For dLux (nu = 32) it is 32 +- 64: it rejects only values above 64.

**Noise size.** The noise is small enough that `4 p` is a small physical amount (tables below), and large enough that
optimiser termination and the dLux field edge (below 0.1 p) do not decide the result.

**Errors stated too small.** Each file is written with its errors divided by a known factor k, and the pipeline restores
them with `OIData.with_error_scale`, so a broken error scale shows.

**Controls, in each test; each must be rejected:**

- data simulated with the East axis mirrored (rejected by values);
- data simulated rotated by 180 deg about the primary, that is both offsets negated (rejected by values);
- the same data with errors scaled by a further 2 (rejected by errors), and by 1/2 (rejected by errors and, when
  `nu >= 100`, by chi-squared). Chi-squared is not asked to reject the factor 2: it divides chi-squared by 4, which the
  window `nu +- 4 sqrt(2 nu)` still contains when `nu <= 57` (dLux, nu = 32: the window reaches zero). Halved errors
  multiply chi-squared by 4, so leaving the window needs the main fit's chi-squared above `(nu + 4 sqrt(2 nu)) / 4`.
  For dLux that is 16, and a correct fit falls below it in 0.8 % of draws; at `nu = 100` the chance is below 1e-8.
  In both cases the values must still pass and the errors and chi-squared be finite, because a NaN fails every criterion.

The first two control fits must also pass "values" against their own truth, so the rejection is due to the geometry.
They start from their own truth plus the same start offset.

**False alarms.** Each test declares `alpha = 0.005`, an upper bound on the chance that a correct pipeline fails for
some noise seed. For dLux, the largest of the three: values, 4 parameters in 3 scenes at 4 sigma, 7.6e-4; chi-squared
in one window at nu = 32, 6.6e-4; errors, below 1e-3 (99.9 % of the draws above are within 12.6 %, and the limit is
20 %). The sum is 2.4e-3. The seed sweep uses this figure.

The noise seed is fixed per scene. The start offset is added to the truth; the model template holds other, neutral values.

## Scenes, noise and predicted errors

`p` was computed from `crosscheck` before this file was committed, to choose the noise; virgil was not run.

### synthetic-vlti-fit

Uniform disk (2.4 mas) at the centre and a point companion 7.0 mas West and 4.0 mas North, flux ratio 0.15
(`virgil.models.System`). Four UTs, hour angles -2.5, -0.5, 1.5, 3.0 h, declination -40 deg, 5 channels from 1.5 to 2.3 um.
`sigma_V2 = 0.01`, `sigma_CP = 1 deg`, seed 20261224. nu = 176.

| Parameter | truth | start offset | p | 4p |
|---|---|---|---|---|
| star.diam (mas) | 2.4 | -0.4 | 0.0035 | 0.014 |
| comp.dra (mas) | -7.0 | +0.3 | 0.0062 | 0.025 |
| comp.ddec (mas) | 4.0 | +0.3 | 0.0079 | 0.032 |
| comp.flux | 0.15 | -0.05 | 0.00091 | 0.0037 |

Options: file errors divided by 2 (V²) and 4 (closure phase), restored with `with_error_scale({"vis": 2, "phi": 4})`;
`fit(init=...)`; `whitened_residuals` with `vis_scale=2, phi_scale=4` on the unscaled data must give the same chi-squared
as on the scaled data (rtol 1e-8). The same scene without noise must be recovered to rtol 1e-6, atol 1e-8, and 1e-3 p.

### dlux-masking-fit

Uniform disk (60 mas) and a point companion 150 mas West and 95 mas North, flux ratio 0.08. The images are dLux's, through
`crosscheck.nrm` (7 holes, 4.8 um, 30 mas pixels), calibrated by a dLux point source; one snapshot.
`sigma_V2 = 0.02`, `sigma_CP = 1 deg`, seed 20261225. nu = 32 (chi-squared window: only values above 64 are
rejected). lambda / B_max is about 190 mas.

| Parameter | truth | start offset | p | 4p |
|---|---|---|---|---|
| star.diam (mas) | 60 | -15 | 1.55 | 6.2 |
| comp.dra (mas) | -150 | +20 | 1.98 | 7.9 |
| comp.ddec (mas) | 95 | +15 | 1.96 | 7.8 |
| comp.flux | 0.08 | -0.03 | 0.0025 | 0.0099 |

Options: file errors divided by 3, restored with `with_error_scale(3)`; `fit(method="lbfgs", init=...)`.
The same scene without noise must have `|bias| < 0.05 p`: the limit is the pipeline's claim in `trust/graph.yml` ("biases of at most
0.05 sigma"), and p, the Fisher error, does not depend on virgil.

### pmoired-identical-fits

Point primary and point companion 5.0 mas West and 3.5 mas North, flux ratio 0.12 (`virgil.models.BinaryModelCartesian`).
Three UTs (one closure phase per snapshot, where the two packages' definitions agree), 5 hour angles from -3 to 3 h,
declination -50 deg, 6 channels from 1.5 to 2.4 um (30 samples per baseline). `sigma_V2 = 0.01`, `sigma_CP = 1 deg`
(the noise of `tests/test_pmoired_fits.py`), seed 20261226. nu = 117.

| Parameter | truth | start offset | p | 4p |
|---|---|---|---|---|
| dra (mas) | -5.0 | +0.3 | 0.022 | 0.088 |
| ddec (mas) | 3.5 | -0.25 | 0.0135 | 0.054 |
| flux | 0.12 | -0.04 | 0.00082 | 0.0033 |

Options: file errors divided by 2, restored with `with_error_scale(2)`; `fit(init=...)`. PMOIRED
(`external_bridge.pmoired_models.fit`) reads the file as written and starts from the same values, so its sigmas are
multiplied by 2. A missing PMOIRED fails the test (no skip); the `external` marker selects where it runs. In
addition to 1-3:

- `|virgil - PMOIRED| < 0.25 s` for every parameter;
- `|s / (2 s_PMOIRED) - 1| < 0.04`, and the correlation matrices agree to 0.05;
- PMOIRED's own values are within `4 p` of the truth.

Controls of the comparison itself, each small enough to pass the checks above: virgil's values moved by 0.5 s must fail the 0.25 s
agreement; its errors multiplied by 1.1 must fail the 4 % agreement.

## Change log

| commit | what changed | changed after seeing a result | note |
|---|---|---|---|
| first | the file as above | no | before any run of the tests against virgil |
| second | control "errors times 2": rejected by errors only, no longer also by chi-squared | yes | The first run (virgil 1ef68e71) showed the dLux control's chi-squared, 10.3, inside 32 +- 32. An arithmetic mistake in the first version: that window cannot exclude chi-squared / 4. virgil met its limits; no limit on virgil's fit changed. |
| third | each test asserts the criteria before recording its metrics | yes | Seen with a planted fit that returns its start: a NaN covariance made record() raise before the dLux criterion was asserted. No limit or scene changed. |
| fourth | PMOIRED scene: `sigma_CP` 3 deg to 1 deg; all limits for it unchanged | yes | From an independent review of dcbbbdba (reported by the reviewer): at 3 deg the closure phases hardly constrain the fit, and virgil reading `T3PHIERR` without the degree-to-radian factor passed. |
| fourth | error factor for synthetic-vlti-fit 1.2 to 1.1; dLux kept at 1.2, with what it misses written down | yes | Same review: a sign flipped in `_closure._incidence` passed with ratios 0.865 to 0.951 (VLTI) and 0.917 (dLux). The factors now follow from the expected departures computed above, which were computed after the results were seen. |
| fourth | model-variation scale corrected from "at least 50 p" to 15, 22 and 48 p; the dLux chi-squared window's reach stated | yes | The first figure was wrong (reviewer's arithmetic, recomputed here). It was one of the reasons given for the factor 1.2. |
| fourth | `pytest.importorskip("pmoired")` to be removed from the test | yes | It counted as an added skip. |
| PR review | dLux noise-free bias: limit 0.1 s to 0.05 p (tighter, the graph's claim); PMOIRED comparison: two controls that the earlier checks already implied replaced by a 0.5 s shift and a 10 % error | yes | The bias was known to be 0.016 s when the limit was tightened. The new controls follow from the limits, not from a result. |
| second PR review | "exchanged" renamed "rotated by 180 deg"; chi-squared no longer required of halved errors when `nu < 100`; the error-scale controls must be finite and keep their values; `alpha` declared | yes | The control is the same scene under its correct name. The chi-squared condition follows from the chi-squared distribution (0.8 % of correct dLux draws would have failed), not from a result. No limit on virgil's fit changed. |
| second PR review | roots: `statistics` dropped from all three; dLux is credited with the model and the fit only, mathematics with `laplace_cov`; headlines named; `slow` dropped, so the tests run on every PR | no | One noise draw is not an ensemble, and dLux only makes the images. |
