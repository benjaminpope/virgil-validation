# TC16e: five functions whose present tests are weak

An audit found that the present tests of `gauss_newton_mass`, `write_oifits` (given an `OIData`), `gp_priors`,
`resample_move` / `Move` and `numpyro_model` would pass plausible mistakes. The new tests are
`tests/test_weak_node_checks.py`. This file is committed before they first run against virgil.

## This is not a blind test

virgil's source was read (the planted mistakes are lines of it), and virgil is expected to pass. Every expected value comes
from arithmetic, the OIFITS column definitions or the test's own code written from virgil's documentation, never from
virgil's output. Sources: the docstrings of the six objects, `docs/gauss_newton_mass.md`, `docs/common_arguments.md`,
`docs/oifits_files.md` ("Writing") and `docs/conventions.md` ("Likelihood normalization").

All tests run in float64 (`x64`). Simulated files come from `crosscheck.simulate.observe` (three VLT unit telescopes, so one
closure triangle per frame and channel, and uncorrelated closure phases); they are read for the expected values with astropy
alone, and the point-source binary is `crosscheck.sky.vis_point`: V = (V(0) + f V(dra, ddec)) / (1 + f).

## 1. `virgil.fitting.gauss_newton_mass`

**Expected** (`gauss_newton_mass.md`): the inverse mass is F^-1 with F = J^T J + diag(P) in numpyro's unconstrained
coordinates z. The rows are
- V²: (V²_model - V²_data) / s_k, and closure phase: 2 sin(D/2) / s_k, D = model - data, with the diagonal error s_k **held
  fixed** (not differentiated);
- with fitted error terms, sqrt(2) ln s_k for every V² and every closure phase, differentiated;
- s_k = hypot(vis_scale sigma_k, vis_error_rel V²_model,k) for V² and hypot(phi_scale sigma_k, phi_error) for phases, with
  the terms that are fitted.

J is taken by central differences (step 1e-6 in z) of the test's own rows. P is each coordinate's second derivative of
-ln p(x(z)) - ln |dx/dz|, clipped at 0 (virgil's docstring of the curvature; no coordinate here is negative, so the clip is
not tested). Written analytically:

| prior | numpyro's x(z) | P |
|---|---|---|
| Normal(mu, w) | z | 1 / w² |
| LogNormal(mu, w) | exp z | 1 / w² |
| Uniform(a, b) | a + (b - a) t, t = 1 / (1 + e^-z) | 2 t (1 - t): the Jacobian term alone |
| LogUniform(a, b) | a + (b - a) t | (b - a) t' (1 - 2t) / x - ((b - a) t' / x)² + 2 t', t' = t (1 - t) |

Data: binary dra 3.0, ddec 2.0 mas, f 0.2; hour angles -3, -1, 1, 3 h; 1.9 and 2.3 um (24 V², 8 closure phases); noise
sigma_V2 = 0.03, sigma_CP = 3 deg. The curvature is taken at dra 3.03, ddec 1.98, f 0.205, a small offset from the truth, so
the residuals are of order 1 sigma (assert chi²/32 at the quoted errors in [0.2, 3]; chi² with 32 degrees of freedom has
sd 0.25 about 1). Priors: dra Normal(3, 0.5), ddec Normal(2, 0.5), f Uniform(0.17, 0.23).

Two cases of free errors: **G1** vis_scale (LogUniform(0.2, 5), at 1.2) and phi_scale (LogNormal(0, 0.5), at 0.85): F has
2 N_V2 = 48 and 2 N_CP = 16 in ln s, and no cross term with the scene. **G2** vis_error_rel (LogUniform(1e-3, 0.3), at
0.04) and phi_error (LogUniform(1e-3, 0.3), at 0.02 rad): the normalizer rows depend on the model, so there are cross terms.

| | What | Expected | Limit |
|---|---|---|---|
| G-a | every entry C_ij of the returned matrix, in the site order virgil returns | C_ref = F^-1 | \|C_ij - C_ref,ij\| / sqrt(C_ref,ii C_ref,jj) <= 1e-6 |
| G-b | `condition` | the condition number of C_ref scaled to unit diagonal | 1e-5 relative |
| G-c | what is returned | sites are the five sampled names; `dense_mass == [sites]`; `adapt_mass_matrix` present and `False`; `flat_coordinates` False | exact |

The limits are rounding: virgil's derivatives are automatic in float64, and a central difference with step 1e-6 has
truncation of order 1e-12 and rounding of order 1e-10.

**Controls**, on the same data, so that G-a is known to see each difference:
- G1 only: the reference that differentiates the data rows through the scale (the one in
  `test_042_svi_cv_likelihood.py`) differs from C_ref by more than 0.05 in the normalized (ln s_V) diagonal entry. It adds
  the sum of the squared V² residuals, about N_V2 / 1.44, to the 2 N_V2 of that coordinate.
- G1: C_ref with P of f set to 0 (the Jacobian term left out) differs by more than 1e-4 (a hundred times the limit).

## 2. `virgil.oifits.write_oifits` given an `OIData`

`OIData` is built from a dictionary with known, asymmetric values: four stations numbered 11, 3, 8 and 6, two frames
(MJD 60123.1234567 and 60125.7654321), six baselines and four triangles (ABC, ABD, ACD, BCD) a frame, three channels
(1.52, 1.67, 2.21 um) with different widths, unequal u and v from station positions, every V², phase and error drawn
separately, three V² samples and two phases flagged. Two cases: closure phases (`OI_T3`) and absolute phases
(`OI_VIS` `VISPHI`).

The file is read with astropy only. Rows are identified by (station indices, frame by MJD), so no row order is assumed, and
each expected key must occur exactly once. Checked: `EFF_WAVE` and `EFF_BAND` (2e-7 relative: float32 columns, documented
6e-8); `UCOORD`, `VCOORD`, `U1COORD`, `V1COORD`, `U2COORD`, `V2COORD` (1e-9 m); `VIS2DATA`, `VIS2ERR` (1e-12); phases and
their errors in degrees (1e-10 deg); `FLAG` equal to the flags given, and flagged values NaN (documented); `MJD` (1e-9 d);
`STA_INDEX`, also present in `OI_ARRAY`. Closure triangle (a, b, c): (U1, V1) is baseline ab, (U2, V2) is bc.

**Overwrite.** `overwrite=False` on an existing file raises `OSError` and leaves its bytes as they were; on a new path it
writes. **Control:** the default replaces the same file with different bytes.

## 3. `virgil.models.gp_priors`

A scene with a `System` (point source, disk with a `RadialGP` profile, `Harmonics` with a `MultipoleKernel`, a
`RadialGPFunction` spectral index), and a `Rotated` disk with a `Gap` over a `RadialGP` and a `RadialGPFunction` harmonic
coefficient, so both kinds of wrapper and every kind of GP part occur. Bounds: sigma (0.07, 2.5), ell (0.6, 9),
ell_theta (1.7, 31), all different.

| | What | Expected |
|---|---|---|
| P1 | the keys | the latents, and `sigma` / `ell` (radial processes), `prior.sigma` / `prior.ell_r` / `prior.ell_theta` (kernel); each resolves with `scene.get` |
| P2 | each hyperparameter's log density at lo (1 + 1e-6), 1.3 lo, sqrt(lo hi), 0.7 hi, hi (1 - 1e-6) | -ln x - ln ln(hi / lo), its own bounds; 1e-12 |
| P3 | each hyperparameter's support | holds those points; excludes lo / 10, lo (1 - 1e-6), hi (1 + 1e-6), 10 hi |
| P4 | each latent prior | `shape()` is the latents' shape; log density at zero, at random values and at 30 is the sum of -x²/2 - ln(2 pi)/2 (1e-9) |
| P5 | only sigma, only ell, only ell_theta, none | exactly the latents plus the named hyperparameters |

numpyro's `log_prob` is not -inf outside the support unless argument validation is on, so the bounds are checked through
`support`.

## 4. `virgil.mode_search.resample_move` and `Move`

The `Evidence` passed in is made by the test (its public fields `x` and `log_w`).

| | What | Expected | Limit and reason |
|---|---|---|---|
| R1 | 40 distinct points, log weights 3 N(0, 1) + 700, four of them -inf; N = 4000 draws, `n_moves=0` | every draw is one of the points; the count of point i is within 1 of N w_i, w normalized (systematic resampling); 0 for -inf | 1 + 1e-9, exact for any seed |
| R2 | target Gaussian with mean and covariance below, passed as `theta`; 3000 points from a Gaussian of 4 times the covariance, offset by (0.8, -0.5), log weights ln target - ln proposal; N = 2000, `n_moves=5` | draws have the target's mean and covariance; almost no duplicates; `n_moves` 5, acceptance in (0.5, 1], not stuck | 5 sd of N independent draws: mean 5 sqrt(S_ii / N); covariance 5 sqrt((S_ij² + S_ii S_jj) / N); distinct rows >= 0.99 N |
| R3 | points (k, 0) and a target that is 0 where x_1 == 0 and -inf elsewhere, so that every HMC proposal is rejected; `n_moves=5` | acceptance 0, `stuck` True, draws still the resampled points (count within 1) | exact |
| M1 | `Move(..., acceptance, ..., n_moves)` | stuck is True for (0.19, 5), (0.09, 5), (0.0, 5), (0.5, 1), (NaN, 5), (NaN, 0); False for (0.2, 5), (0.21, 5), (1.0, 1), (0.9, 5) | exact |

Target: mean (1.5, -0.7), covariance [[1.0, 0.6], [0.6, 0.8]]. **Controls:** in R2 the source points' covariance, and their
resampled set with `n_moves=0`, fail the covariance limit and the duplicates limit respectively.

For NaN acceptance the expected `stuck` is a reading of "fewer than one move per particle is accepted on average": with no
acceptance measured, nothing shows that one was accepted.

R2's limit is that of N independent draws, which needs the moves to forget most of the starting set. They do not forget all
of it (see "Observed"): a remaining correlation rho with the start, itself an importance sample of effective size ESS, adds
about rho² N / ESS to the variance of a mean, about 0.1 for rho = 0.25 and N / ESS = 2, so the 5 sd limit stands.

## 5. `virgil.likelihood.numpyro_model`

`numpyro.infer.util.log_density` at five parameter points against the sum, written out by the test, of
- the priors: dra Normal(3, 1), ddec Uniform(0, 4), f LogUniform(0.05, 0.6), and each sampled noise term's;
- V²: Gaussian, -r²/2 - ln s - ln(2 pi)/2, r = (model - data) / s;
- closure phase: von Mises, -2 sin²(D/2) / s² - ln(2 pi i0e(1 / s²)) (`conventions.md`, exact normalizer);
- s = hypot(vis_scale sigma, vis_error_rel V²_model) and hypot(phi_scale sigma, phi_error), for the terms present;
- each regularizer: -`value(model)`; each plain likelihood callable: -r²/2 (`common_arguments.md`);
- a tied noise term's `log_prior(values)`, once.

No constant is dropped, so the values are compared absolutely: 1e-8 nats (rounding on values of order 100). Two datasets
(24 + 8 and 18 + 6 points). The regularizers are the test's own, two Gaussian pulls with `probabilistic = True`, the
documented requirement; a `Centroid` needs an image, which a point-source binary has not.

| | Case |
|---|---|
| N1 | one noise dict (vis_scale, phi_error) for both datasets, fixed option `vis_error_rel=0.02`, two regularizers, one likelihood callable |
| N2 | N1 with `flat_coordinates=True`: the same density at the same values (documented) |
| N3 | a noise list: vis_scale on the first dataset, phi_scale on the second |
| N4 | phi_error tied to the flux, with a `log_prior`, the same object for both datasets |
| N5 | a regularizer with `probabilistic = False` is refused with `ValueError` (documented) |

The sample sites of each model are also asserted by name. **Control:** the expected value with any one of the data term, a
noise prior or a regularizer left out differs by more than 1e-3 nats at every point.

## Planted mistakes

Each alone in a private copy of virgil; each must fail the named check.

| | Mistake | Check |
|---|---|---|
| 1 | `adapt_mass_matrix` `True`, or omitted | G-c |
| 2 | the bijection's Jacobian term dropped from the prior's curvature | G-a |
| 3 | `UCOORD` and `VCOORD` swapped in `_oidata_tables` | section 2 |
| 4 | `overwrite` always `True` | section 2, overwrite |
| 5 | the harmonics' `ell_theta` given the radial bounds | P2 |
| 6 | latents Normal(0, 10) | P4 |
| 7 | `Move.stuck` threshold 0.1 | M1 |
| 8 | `stuck` is `n_moves == 0` | M1, R3 |
| 9 | uniform resampling | R1 |
| 10 | the moved positions discarded | R2 |
| 11 | the data factor dropped from `numpyro_model` | N1 |
| 12 | noise priors or regularizers ignored | N1 |

## Not covered

`gauss_newton_mass`: the diagonal mass above 4096 coordinates and its warning, `SingularCurvature`, angle-vector priors,
likelihood terms, gains and closure offsets, `flat_coordinates=True` (tested elsewhere for LogUniform), four or more
telescopes, the clip of a negative prior curvature. `write_oifits`: the refusals (gains, projected data, extras, station
limit), data without times or stations, placeholder stations, repeated baselines, `BANDEST`, reading the file back with
virgil. `gp_priors`: bad bounds, a scene with no GP part, `RadialSum` and `VonMises` parts. `resample_move`: the mass matrix
and step-size adaptation (they change efficiency, not the target), a multimodal target. `numpyro_model`: angle vectors,
`reject_unphysical`, correlated closure phases, gains, models that return one scene per dataset.

## Change log

| commit | what changed | changed after seeing a result | note |
|---|---|---|---|
| 23cd594f | the file as above | no | before any run of the tests against virgil |
| second | the tests added; all passed on their first run at c24a2026 | - | |
| second | N1's plain likelihood callable pulls f to 0.25, not 0.21 | yes: after the first run, not prompted by it | at 0.21 the control "leaving this term out moves the value by more than 1e-3" could fail for about one seed in twenty |
| second | R2: the reason for the limit rewritten; the limit unchanged | yes | the first text claimed that one accepted move leaves at most 0.31 of the start; the probe below shows that the trajectory is not that short |

## Observed (c24a2026)

15 passed in 8 s; 45 passed with every random seed moved by 1000, 2000 and 3000.

| Quantity | Value |
|---|---|
| largest normalized entry error of the mass matrix | 1.7e-9 (G1), 3.3e-9 (G2) |
| control: differentiating through the scale | 0.20 in the (ln s_V, ln s_V) entry |
| control: the Jacobian term left out | 0.071 (the term is 0.14 of the precision of f) |
| largest log-density error: `gp_priors`, `numpyro_model` | 4e-16, 1e-13 nats |
| largest count error, systematic resampling | 0.97 (limit 1) |
| largest moment error after the moves | 1.0 sd (limit 5) |
| correlation of the moved draws with their starting points, four seeds (a separate probe; step 1.25, acceptance 0.91-0.92) | -0.24 to -0.02 |

The same 15 pass at 1ef68e71.

**Planted mistakes** (each alone in a private copy of c24a2026, the edit confirmed by diff; every failure is an assertion
about the result): all twelve fail through the check named above. Also planted and caught: `noise_prior` of a tied term left
out (N4), and multinomial in place of systematic resampling (R1, R3).

## Found while running

Nothing: virgil agreed with its documentation in every check.
