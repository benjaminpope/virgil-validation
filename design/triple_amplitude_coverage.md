# Validation of virgil's triple amplitudes beside closure phases

Status: plan, 2026-12-31. No held-out run has been made. The numbers that decide are in
[triple_amplitude_coverage.yml](triple_amplitude_coverage.yml); this page gives the reasons.

**The method under test changed after a practice result.** This study was first registered for `OIData.with_bispectrum` (virgil PR 926). A pilot on
practice seeds showed that it is biased with many channels, and that closure phases beside a corrected `T3AMP` are not (last section). Ben decided
on 2026-12-31 to fix virgil's `T3AMP` block and remove the bispectrum, and later that day that the bispectrum stays, with a corrected likelihood
([design](bispectrum_likelihood.md)). No held-out run starts until that design is settled, so that one study can cover both. This study tests the `T3AMP` block. The pass limits, sample
sizes and seeds are the ones registered before the pilot.

**Under test:** closure phases and `T3AMP` without V², `OIData(record).select(observables=("phi", "t3amp"))`, with two changes in virgil itself: the
correlation |T||T|ᵀ/3 between the amplitudes of triangles that share baselines, and a correction for the noise bias of `T3AMP`. Are the error bars right?

**The study does not need to know how virgil corrects the bias.** The simulator gives `T3AMP` as measured, with its bias, and its true error; the bridge
passes both on unchanged; only the fitted parameters are scored. A correction of the data and one of the model, √(m² + T3AMPERR²), are judged
alike. If virgil makes the correction an option, the bridge turns it on, and nothing else.

**Not covered:** images, which virgil's documentation will call not validated; V² from the same frames, which count the same photons twice; a
`T3AMP` whose pipeline has already removed the bias; more than 4 telescopes with many channels.

## Simulation

`src/crosscheck/triple_product_sim.py` puts noise on the complex visibilities and multiplies them into triple products. Quoted errors are the
true standard deviations, so a failure is the likelihood's and not an error estimate's. Three kinds of noise:

- `circular`: additive complex noise. T3AMP and T3PHI have equal fractional errors, so 0.33 rad means T3AMP / T3AMPERR = 3 on the worst triangle.
- `phase`: 5 % additive noise plus phase jitter on each baseline, so the amplitude is better known than the phase.
- `averaged`: the mean of 100 triple products of low signal-to-noise ratio, where the noise is not first order.

**Sources.** A binary (position and flux ratio free; flux ratio and separation scored) and a uniform disk (diameter).

## Cells

92 cells; `scripts/triple_amplitude_coverage.py cells` lists them. Each row is run for both sources.

| Cells | Telescopes | Channels | Station noise | Noise | Closure-phase error of the worst triangle, rad |
|---|---|---|---|---|---|
| 0–55 | 4 and 6 | 1 | equal, unequal | circular | 0.05, 0.1, 0.2, 0.33 |
| | | | | phase | 0.1, 0.2, 0.33 |
| 56–83 | 4 | 40 | equal, unequal | circular | 0.05, 0.1, 0.2, 0.33 |
| | | | | phase | 0.1, 0.2, 0.33 |
| 84–91 | 4 and 6 | 1 | unequal | averaged | 0.1, 0.33 |

- **4 telescopes** (VLTI, 24 triangles in 6 frames) and **6** (CHARA, 80 in 4).
- **Unequal**: the baselines of one telescope are four times noisier. virgil's correlations assume equal noise, for closure phases too, so this is where they
  are most likely to be wrong.
- **40 channels**: a bias left on each triangle does not average down while the error bars shrink, so many triangles show it best.
- **0.33 rad**: the bias correction is second order, so it is least exact at low signal-to-noise ratio.

**No triangle is dropped.** A cut on the measured T3AMP / T3AMPERR keeps the triangles that noise has made brighter, which is itself a bias. In the cells at 0.33 rad
some triangles therefore fall below 3. If the corrected block refuses such data, that is a finding to settle before the held-out run, with an entry in
the change log. Keeping every triangle also keeps the array shapes, so that virgil compiles once per cell.

**Control.** For the binary, the closure phases alone are fitted to the same draws. Where they fail too, the cell is `untestable`: `T3AMP` is not
blamed, but the cell does not count as validated either. The closure phases of a centred disk are 0 or π and do not fix its diameter, so the disk has no control.

## Pass limits

| Quantity | Limit | Reason |
|---|---|---|
| Coverage of 68 % intervals | 95 % one-sided bounds inside 63.7–77.0 % | error bars at most 10 % too small or 20 % too large |
| Coverage of 95 % intervals | 95 % one-sided bounds inside 92.5–98.1 % | the same |
| Failed or unconverged fits | at most 1 %, each counted as not covering | 1 point of coverage is all they can then hide, a fifth of the 68 % margin |

- **10 % too small**: a data set with 45 independent residuals fixes its own error scale only to 1/√90 = 11 %, so a smaller
  error of the likelihood could not be noticed by its user.
- **20 % too large**: this loses sensitivity but makes no false claim, so it may be looser.
- **No correction for many tests**: the claim needs every test to pass, so each can stay at 5 %.

**Size.** 2000 data sets per cell; a cell that does not pass on them gets 2000 more and is scored on all 4000. The binomial standard
error with 2000 is 1.04 points at 68 % and 0.49 points at 95 %. With exact error bars, all of the 138 scored quantities then pass more than 99.9 % of the
time; error bars exactly at the 10 % limit pass 1.4 % of the time.

## What each result would mean

A condition is one row of telescopes, station noise, kind of noise and channels. It is validated up to the largest phase error at which it and every
smaller one pass, for both sources. The script applies these rules.

- **Validated**: every cell passes. virgil's documentation may say that the error bars were checked over this range.
- **Recommend repair to Ben**: a failure with equal station noise at 0.05 or 0.1 rad. That is the case the method is made for.
- **Narrow**: any other failure. The documentation states the validated range of each condition. Because that range was chosen on the held-out draws, the cells
  inside the narrowed ones are run again on the confirmation seeds and must all pass.

## Seeds

`numpy.random.default_rng([root, cell, replicate])`.

| Set | Root | Use |
|---|---|---|
| practice | 926001 | code, timing, and one run on the corrected virgil before anything held out; never enters the decision |
| held-out | 926101 | once; the script refuses it while `pending` in the criteria has an entry |
| confirmation | 926201 | once, only after a narrowing |

A failure in the practice run goes to the virgil worker before any held-out seed is used.

## Reused and new

Reused: `crosscheck.array`, `orbit_population` (stations), `sky`, `precision`, `preregistration`, and the binary
fit and Laplace errors of `virgil_bridge.noise_scale`. New, because no simulator here multiplies noisy visibilities into
T3AMP with its error: `crosscheck.triple_product_sim`, `virgil_bridge.triple_amplitude` and the script.

**Disclosure.** The author read virgil's `T3AMP` and bispectrum blocks, and wrote the prototype with both corrections (arm C below). The simulator is written from the definition of the triple
product and shares no code or noise formula with virgil.

**After `vr1-results`:** add the script to `GATES` in `tests/test_gate_criteria.py` (a protected file now).

## Expected result

Calculated without virgil after the plan was committed (7f05be01), with a separate seed: linear least squares on the simulated triple products, both
correlations as virgil assumes them (T Tᵀ/3 and |T||T|ᵀ/3), and the model-side bias correction. It covered 45 of the 92 cells. It does not test virgil, and nothing was changed after it.

- **Equal station noise**: bias at most 0.07 of the quoted error and widths right to 3 % in the cells tried, also with 40 channels at 0.33 rad.
- **Unequal station noise**: the quoted errors are off by up to 10 % either way, because the correlations assume equal noise. The closure phases alone are
  affected too: their quoted errors are up to 19 % too large, close to the 20 % limit.
- **Cells 12 and 13 should not pass.** With 4 telescopes, unequal noise and phase jitter at 0.2 and 0.33 rad, the flux ratio's error bars are 10 % too small, exactly the limit
  (coverage 63.9 and 92.5 %), and such a cell passes about 1 % of the time. Cell 11, the same at 0.1 rad (65.0 and 93.3 %), could go either way. The
  closure-phase control is near its own limit there, so these cells may be called `untestable` instead of `fail`; the validated range is the same.
- So the likely decision is **narrow**, for that one condition. The limits stay as they are.

## Cost

**About 3 core-hours for the first look, and at most about 12 for everything**: practice, 4000 data sets in every cell, and every cell confirmed. Measured with
practice seeds on this Mac (an M-series laptop), 40 data sets in each of 8 cells, virgil f7ab9311 before the correction and `XLA_FLAGS=--xla_backend_optimization_level=0`:

| Cells | Seconds per data set, all fits | First look, 2000 per cell, hours |
|---|---|---|
| 32 binary, 1 channel | 0.03 | 0.5 |
| 32 disk, 1 channel | 0.012 | 0.2 |
| 14 binary, 40 channels | 0.07 | 0.5 |
| 14 disk, 40 channels | 0.033 | 0.3 |

That is 1.6 hours of wall time at 1.7 cores, plus 1–4 s of compilation per new shape. The corrected block will do a little more work per fit; the practice run
measures it. Memory peaked at 1.0 GB.

**It can run on this Mac or the Pro, without OzSTAR.** One `pyslot` job works through the cells. Each takes 0.5 to 2.5 minutes for 2000 data sets and is written when done, so the
job can be stopped and started again at any cell.

## Why the method changed: the pilot (practice seeds, not evidence)

The code that made these two tables is at commit f1a70b13 of this repository. The bispectrum they test is the one of virgil PR 926, which is to be replaced.

Run once at criteria commit ab7d8038 with virgil f7ab9311: 500 data sets in each of 12 cells with 4 telescopes and equal errors. No triangle was
refused and no fit failed. The binomial standard error is 2.1 points at 68 % and 1.0 at 95 %. Bias is the mean error in units of the quoted error, known to 0.05.
Each entry is the bispectrum / the closure-phase control.

| Q | Channels | Noise, rad | Quantity | 68 % | 95 % | Bias |
|---|---|---|---|---|---|---|
| 0.25 | 1 | circular, 0.05 | flux ratio | 66.6 / 67.0 | 94.6 / 96.6 | +0.10 / +0.01 |
| 0.25 | 1 | circular, 0.05 | separation | 67.2 / 68.2 | 95.0 / 95.4 | −0.06 / −0.01 |
| 0.25 | 1 | circular, 0.05 | diameter | 68.8 | 94.4 | +0.03 |
| 0.49 | 1 | circular, 0.10 | flux ratio | 67.8 / 70.2 | 93.8 / 95.4 | +0.05 / −0.01 |
| 0.49 | 1 | circular, 0.10 | separation | 66.4 / 67.2 | 94.4 / 94.0 | +0.05 / +0.02 |
| 0.49 | 1 | circular, 0.10 | diameter | 65.6 | 93.6 | +0.21 |
| 0.61 | 1 | phase, 0.10 | flux ratio | 69.6 / 66.6 | 96.2 / 93.4 | −0.14 / +0.08 |
| 0.61 | 1 | phase, 0.10 | separation | 68.8 / 69.2 | 93.8 / 94.8 | +0.03 / +0.08 |
| 0.61 | 1 | phase, 0.10 | diameter | 66.4 | 94.4 | −0.15 |
| 1.55 | 40 | circular, 0.05 | flux ratio | 62.8 / 65.8 | 93.8 / 94.0 | **+0.41** / −0.01 |
| 1.55 | 40 | circular, 0.05 | separation | 66.8 / 69.6 | 93.6 / 95.8 | −0.05 / −0.01 |
| 1.55 | 40 | circular, 0.05 | diameter | 66.2 | 92.2 | **+0.42** |
| 3.11 | 40 | circular, 0.10 | flux ratio | **54.0** / 70.8 | **86.2** / 94.8 | **+0.76** / −0.04 |
| 3.11 | 40 | circular, 0.10 | separation | 66.2 / 67.8 | 93.6 / 95.6 | −0.09 / −0.03 |
| 3.11 | 40 | circular, 0.10 | diameter | **43.2** | **81.4** | **+1.06** |
| 3.88 | 40 | phase, 0.10 | flux ratio | **55.6** / 69.4 | **87.8** / 93.6 | **−0.74** / −0.01 |
| 3.88 | 40 | phase, 0.10 | separation | 68.0 / 71.0 | 93.4 / 93.4 | −0.00 / +0.05 |
| 3.88 | 40 | phase, 0.10 | diameter | **50.2** | **85.4** | **−0.84** |

(The diameter has no control: closure phases of a centred disk are 0 or π.)

- The harm is a bias of the flux ratio and the diameter that grows with Q. The widths of the error bars are right to 8 % throughout, and the
  separation is not measurably affected. The control is unbiased on the same data.
- In real terms the biases are small, at most 0.33 % of the flux ratio or 0.17 % of the diameter, but the quoted errors are as small.
- Q = √(Σq²), with q = (σ_φ² + ρ²) / 2ρ and ρ = T3AMPERR / T3AMP, is the expected offset of all triangles together in standard deviations.

### Amplitude and phase fitted separately, on the same draws

Asked for after the pilot, and run once at commit 0ebfafa1 on the same draws. No fit failed. These arms are not part of the decision. All leave V² out:

- **A**: closure phases beside virgil's `T3AMP` block, with `T3AMP` as simulated;
- **B**: the same, after subtracting the noise bias T3AMPERR² / (2 T3AMP) from `T3AMP`;
- **C**: B with the correlation |T||T|ᵀ/3 between the amplitudes of triangles that share baselines. virgil's own block treats triangles as
  independent, so C uses a small block written here (`CorrelatedAmplitude`) on the whitening virgil builds for the bispectrum.

Each entry is the bias in quoted errors, the 68 % and 95 % coverage, and the median quoted error relative to the bispectrum's.

| Q | Channels | Noise, rad | Quantity | A | B | C |
|---|---|---|---|---|---|---|
| 0.25 | 1 | circular, 0.05 | flux ratio | −0.06, 58.0, 87.4, 0.85 | +0.03, 57.6, 88.8, 0.85 | +0.05, 66.4, 94.6, 1.00 |
| 0.25 | 1 | circular, 0.05 | separation | −0.05, 72.0, 97.2, 1.12 | −0.05, 72.0, 97.2, 1.12 | −0.06, 67.2, 94.8, 1.00 |
| 0.49 | 1 | circular, 0.10 | flux ratio | −0.25, 53.8, 87.0, 0.85 | −0.06, 54.8, 87.6, 0.85 | −0.05, 68.0, 95.6, 1.00 |
| 0.49 | 1 | circular, 0.10 | separation | +0.05, 69.8, 96.4, 1.12 | +0.05, 69.4, 96.4, 1.12 | +0.05, 66.0, 94.0, 1.00 |
| 0.61 | 1 | phase, 0.10 | flux ratio | −0.12, 61.0, 89.6, 0.83 | −0.02, 61.0, 89.6, 0.83 | −0.03, 71.2, 96.2, 1.00 |
| 0.61 | 1 | phase, 0.10 | separation | +0.02, 74.0, 96.4, 1.16 | +0.01, 73.6, 96.4, 1.16 | +0.01, 70.0, 94.2, 1.00 |
| 0.25 | 1 | circular, 0.05 | diameter | −0.18, 52.8, 84.6, 0.78 | −0.07, 52.6, 85.4, 0.78 | −0.04, 68.0, 94.4, 1.00 |
| 0.49 | 1 | circular, 0.10 | diameter | −0.15, 53.6, 84.6, 0.77 | +0.08, 50.6, 84.0, 0.78 | +0.05, 68.0, 95.0, 1.00 |
| 0.61 | 1 | phase, 0.10 | diameter | −0.12, 52.4, 82.4, 0.77 | −0.00, 53.6, 83.0, 0.77 | −0.01, 67.4, 95.2, 1.00 |
| 1.55 | 40 | circular, 0.05 | flux ratio | −0.56, 53.2, 84.8, 0.84 | +0.06, 54.2, 87.8, 0.84 | +0.03, 67.2, 94.0, 1.00 |
| 1.55 | 40 | circular, 0.05 | separation | +0.01, 66.2, 92.2, 1.04 | −0.03, 64.8, 92.2, 1.04 | −0.02, 66.8, 93.8, 1.00 |
| 3.11 | 40 | circular, 0.10 | flux ratio | −1.25, 39.2, 69.2, 0.83 | +0.00, 51.6, 84.6, 0.84 | −0.03, 64.2, 93.8, 1.00 |
| 3.11 | 40 | circular, 0.10 | separation | +0.08, 67.2, 93.0, 1.04 | −0.00, 64.8, 92.6, 1.04 | −0.02, 67.8, 94.2, 1.00 |
| 3.88 | 40 | phase, 0.10 | flux ratio | −0.61, 49.6, 81.4, 0.81 | +0.05, 52.6, 84.4, 0.81 | +0.03, 68.0, 94.2, 1.00 |
| 3.88 | 40 | phase, 0.10 | separation | −0.00, 65.2, 92.6, 1.06 | −0.02, 64.4, 92.6, 1.06 | −0.03, 68.4, 93.8, 1.00 |
| 1.55 | 40 | circular, 0.05 | diameter | −0.81, 45.6, 76.0, 0.77 | −0.09, 53.4, 85.2, 0.77 | −0.05, 69.2, 94.8, 1.00 |
| 3.11 | 40 | circular, 0.10 | diameter | −1.35, 37.8, 66.8, 0.77 | +0.11, 52.2, 87.0, 0.77 | +0.07, 69.4, 96.4, 1.00 |
| 3.88 | 40 | phase, 0.10 | diameter | −0.66, 46.2, 77.0, 0.77 | +0.06, 51.8, 82.6, 0.77 | +0.05, 65.6, 93.8, 1.00 |

- **A is biased** by up to 1.35 quoted errors: the noise makes |T3AMP| too large on average.
- **B removes the bias** (at most 0.11), but its error bars are wrong. For the flux ratio and the diameter they are 0.77 to 0.85 of the
  bispectrum's, while the estimates scatter 1.04 to 1.10 times as much. Coverage is 51 to 61 % and 83 to 90 %, also with 1 channel. The
  missing correlation is the cause, since restoring it (C) is the only difference.
- **C is right in every cell**: bias at most 0.07, coverage 64 to 71 % and 94 to 96 %, and the same quoted error as the bispectrum to 1 %, so no
  precision is lost.
- The correction assumes a `T3AMP` that still has its noise bias. A pipeline that has already removed it would be corrected twice.
- The arms were tested at `T3AMP`/`T3AMPERR` of about 10 and above, 4 telescopes and equal errors only.
