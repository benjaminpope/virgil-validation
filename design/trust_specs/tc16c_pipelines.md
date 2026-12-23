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
2. **Errors:** virgil's Laplace sigma `s` satisfies `1/1.2 <= s/p <= 1.2` for every parameter.
3. **Chi-squared:** the sum of squares of `virgil.likelihood.whitened_residuals` at the fit is within `4 sqrt(2 nu)` of
   `nu = n_V2 + rank(T) x n_snapshot x n_channel - n_parameter`.

**Why a factor 1.2.** virgil's `s` comes from the observed Hessian at the optimum, `p` from its expectation at the truth.
They differ by (a) the residual term, `-sum (C^-1 r) d2mu`, which has zero mean and whose rms relative to `F`, computed from
the independent model, is at most 0.05 in these scenes (so about 3 % in `s`); and (b) the Jacobian being taken at the optimum,
about `p` from the truth, while the model varies on scales of lambda / (2 pi B), here at least 50 p. So `|s/p - 1|` should be
a few per cent. 1.2 is several times that, is the 20 % margin VR-1 already uses for the pull sd, and excludes a factor 2 and the
ratios (0.50 to 0.70) that V² errors believed half their size would give.

**Noise size.** The noise is small enough that `4 p` is a small physical amount (tables below), and large enough that
optimiser termination and the dLux field edge (below 0.1 p) do not decide the result.

**Errors stated too small.** Each file is written with its errors divided by a known factor k, and the pipeline restores
them with `OIData.with_error_scale`, so a broken error scale shows.

**Controls, in each test; each must be rejected:**

- data simulated with the East axis mirrored (rejected by values);
- data simulated with companion and primary exchanged, that is both offsets negated (rejected by values);
- the same data with errors scaled by a further 2 (rejected by errors), and by 1/2 (rejected by errors and by
  chi-squared). Chi-squared is not asked to reject the factor 2: it divides chi-squared by 4, which the window
  `nu +- 4 sqrt(2 nu)` still contains when `nu <= 57` (dLux, nu = 32: the window reaches zero).

The first two control fits must also pass "values" against their own truth, so the rejection is due to the geometry.
They start from their own truth plus the same start offset.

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
`sigma_V2 = 0.02`, `sigma_CP = 1 deg`, seed 20261225. nu = 32. lambda / B_max is about 190 mas.

| Parameter | truth | start offset | p | 4p |
|---|---|---|---|---|
| star.diam (mas) | 60 | -15 | 1.55 | 6.2 |
| comp.dra (mas) | -150 | +20 | 1.98 | 7.9 |
| comp.ddec (mas) | 95 | +15 | 1.96 | 7.8 |
| comp.flux | 0.08 | -0.03 | 0.0025 | 0.0099 |

Options: file errors divided by 3, restored with `with_error_scale(3)`; `fit(method="lbfgs", init=...)`.
The same scene without noise must have `|bias| < 0.1 s`, the existing criterion at the same noise and data volume.

### pmoired-identical-fits

Point primary and point companion 5.0 mas West and 3.5 mas North, flux ratio 0.12 (`virgil.models.BinaryModelCartesian`).
Three UTs (one closure phase per snapshot, where the two packages' definitions agree), 5 hour angles from -3 to 3 h,
declination -50 deg, 6 channels from 1.5 to 2.4 um (30 samples per baseline). `sigma_V2 = 0.01`, `sigma_CP = 3 deg`,
seed 20261226. nu = 117. V² carries most of the information.

| Parameter | truth | start offset | p | 4p |
|---|---|---|---|---|
| dra (mas) | -5.0 | +0.3 | 0.023 | 0.094 |
| ddec (mas) | 3.5 | -0.25 | 0.0145 | 0.058 |
| flux | 0.12 | -0.04 | 0.00086 | 0.0034 |

Options: file errors divided by 2, restored with `with_error_scale(2)`; `fit(init=...)`. PMOIRED
(`external_bridge.pmoired_models.fit`) reads the file as written and starts from the same values, so its sigmas are
multiplied by 2. In addition to 1-3:

- `|virgil - PMOIRED| < 0.25 s` for every parameter;
- `|s / (2 s_PMOIRED) - 1| < 0.04`, and the correlation matrices agree to 0.05;
- PMOIRED's own values are within `4 p` of the truth.

The mirrored and exchanged virgil fits must also fail the 0.25 s agreement with PMOIRED's fit of the true data.

## Change log

| commit | what changed | changed after seeing a result | note |
|---|---|---|---|
| first | the file as above | no | before any run of the tests against virgil |
| second | control "errors times 2": rejected by errors only, no longer also by chi-squared | yes | The first run (virgil 1ef68e71) showed the dLux control's chi-squared, 10.3, inside 32 +- 32. An arithmetic mistake in the first version: that window cannot exclude chi-squared / 4. virgil met its limits; no limit on virgil's fit changed. |
| third | each test asserts the criteria before recording its metrics | yes | Seen with a planted fit that returns its start: a NaN covariance made record() raise before the dLux criterion was asserted. No limit or scene changed. |
