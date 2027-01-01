# Validation of virgil's two routes to triple amplitudes

**Status: closed, 2027-01-01. Failed: repair recommended; Ben chose to document the limits.** We tested whether the error bars of virgil's two routes to `T3AMP`, the bispectrum and the corrected `T3AMP`, are right on simulated data.
The bispectrum failed one of its ten most important held-out cells, by one fit of 4000, so the run stopped there. `t3amp` was never run on held-out data, because its practice fits had shown error bars 5 to 10 % too small.
Ben decided that virgil 0.5.0 documents the measured limits of both and repairs neither (relayed by the coordinating session). **Neither method may be called validated.**

The numbers that decide are in [triple_amplitude_coverage.yml](triple_amplitude_coverage.yml), left exactly as it stood for the run; this page gives the reasons. See [the closing notes](#closed-what-was-not-run-and-what-a-repair-would-need).

**Under test:** two ways to use `T3AMP` and `T3PHI` without V², on the same simulated data. Are their error bars right?

- **`bispectrum`**: virgil's bispectrum block as [designed](bispectrum_likelihood.md) on 2026-12-31. The covariance is constant during a fit. The first fit takes it from
  a point source; the second and last takes it from the first fit. The amplitude scale of each exposure is marginalized under virgil's default prior, N(1, 0.5²).
- **`t3amp`**: closure phases beside virgil's `T3AMP` block, with two corrections made in virgil: the noise bias of `T3AMP`, and the correlation |T||T|ᵀ/3 between triangles
  that share baselines. It is tested as it ships in 0.5.0, **without smoothing of the quoted errors**. The scales are free here too, through `with_gains`, which has no default width: it is told the true 0.05.

**What virgil ships is what is tested**: its default prior on the scales, not the true scatter of 0.05, which would hide a bias of the marginalization.

**The method has changed twice after practice results, and never after a held-out one.** The study was registered for virgil PR 926's bispectrum, moved to `T3AMP`
when a pilot showed that bispectrum to be biased (last section), and now covers both. The pass limits, sample sizes and seeds are those registered before the
pilot. The change log in the criteria lists everything seen so far.

**Not covered:** images; V² from the same frames; a `T3AMP` whose pipeline has already removed the noise bias; `T3AMP` that has lost coherence and was not
calibrated for it, which biases every route; phase jitter in a single frame, which no average has made Gaussian; phase calibration errors shared by triangles or channels.

## Simulation

`src/crosscheck/triple_product_sim.py` puts noise on the complex visibilities, multiplies them into triple products and averages those. It uses no formula of virgil's.

- **Additive noise** has the same size on every baseline, whatever the visibility there, so triangles near a null are faint. **Phase jitter** is per baseline
  and short frame. Its known mean coherence loss is divided out, as calibration does.
- **Calibration**: `T3AMP` of each exposure is multiplied by N(1, 0.05). The bispectrum block is not told that number; `t3amp` is. Some cells also rotate each averaged
  bispectrum by a random phase of 0.1 rad; `T3PHIERR` includes it.
- **Quoted errors are the true scatter**, measured on 4000 separate draws (1.1 % per triangle), so a failure is the likelihood's and not an error estimate's. Files disagree
  on what `T3AMPERR` is: here it is the scatter of |B| (as in GRAVITY and MIRC-X files), or, in `nulls_along`, the scatter along the mean phase (PIONIER). The
  two differ only near a zero, where the first is 0.655 of the second.
- **In the `same_frames` cells they are estimates**, as in real files: the standard errors along and across the mean of the very frames that are averaged. They follow the
  noise of the data, which [biases both routes](bispectrum_likelihood.md#errors-estimated-from-the-same-frames) unless they are smoothed, as the bispectrum block does and `T3AMP` does not.

**Noise.** S/N is |B| / `T3AMPERR` of the median triangle of the source without nulls.

| Name | Short frames | Jitter per baseline, rad | S/N | Median `T3PHIERR`, rad |
|---|---|---|---|---|
| `additive_10` | 1 | 0 | 9 | 0.11 |
| `additive_3` | 1 | 0 | 2.6 | 0.4 |
| `averaged` | 50 | 0.5 | 9 | 0.15 |
| `faint` | 60 | 0 | 9 | 0.11 |
| `steady` | 50 | 0.2 | 32 | 0.11 with the rotation |

**Sources.** Binaries of flux ratio 0.3 (`wide`), 0.9 and 0.98 (position and flux ratio free; flux ratio and separation scored), and a uniform disk past its first null (diameter).

## Cells

60 cells; `scripts/triple_amplitude_coverage.py cells` lists them. Each row is run with 4 telescopes (VLTI, 24 triangles in 6 exposures, 40 channels) and 6 (CHARA, 80
in 4, 20 channels).

| Cells | Block | Sources | Noise | What it asks |
|---|---|---|---|---|
| 0–5 | `base` | `wide` | `additive_10`, `additive_3`, `averaged` | the ordinary case, away from zeros |
| 6–17 | `nulls` | 0.9, 0.98, disk | `additive_10`, `averaged` | bispectra near and through zero |
| 18–21 | `nulls_along` | 0.9, 0.98 | `averaged` | the same with the other meaning of `T3AMPERR` |
| 22–27 | `q` | `wide` | `faint`, true q = 0.30 | virgil told q = 0.15, 0.3 and 0.6 |
| 28–31 | `phase_calibration` | `wide`, 0.9 | `steady` | an extra phase error of 0.1 rad |
| 32–35 | `error_scale` | `wide`, 0.9 | `averaged` | quoted errors 1.5 times too small, scale fitted by virgil |
| 36–43 | `one_channel` | `wide`, 0.9 | `additive_10`, `averaged` | one channel instead of many |
| 44–47 | `unequal` | `wide` | `additive_10`, `averaged` | the first telescope's baselines four times noisier |
| 48–51 | `same_frames` | `wide` | `averaged`, `faint` | errors estimated from the averaged frames |
| 52–55 | `same_frames_null` | 0.9 | `averaged`, `faint` | the same near a zero |
| 56–59 | `same_frames_one_channel` | `wide` | `averaged`, `faint` | the same with one channel, where little can be averaged |

- **Many channels** by default: a bias left on each triangle does not average down while the error bars shrink.
- **q** is the noise power of a baseline over the mean |V|². `T3AMP` has no such setting, so cells 22, 24, 25 and 27 run the bispectrum only. So do 52–59: `t3amp` is expected to fail already in 48–51, which document that limit.
- **No triangle is dropped.** A cut on the measured S/N keeps the triangles that noise has made brighter, which is itself a bias. If a block refuses such data, that is
  settled before the held-out run, with an entry in the change log.

**Control.** Closure phases alone are fitted to the same draws. Where `t3amp` fails and they fail too, the cell is `untestable` for `t3amp`: it is not blamed, but not
validated either. The bispectrum replaces the closure-phase likelihood, so it has no such excuse. The closure phases of a centred disk do not fix its
diameter, so the disk has no control. There is no excuse in the `same_frames` cells either: such errors can spoil both fits, and they are what is tested.

## Pass limits

Unchanged since the first version.

| Quantity | Limit | Reason |
|---|---|---|
| Coverage of 68 % intervals | 95 % one-sided bounds inside 63.7–77.0 % | error bars at most 10 % too small or 20 % too large |
| Coverage of 95 % intervals | 95 % one-sided bounds inside 92.5–98.1 % | the same |
| Failed or unconverged fits | at most 1 %, each counted as not covering | 1 point of coverage is all they can then hide, a fifth of the 68 % margin |

- **10 % too small**: a data set with 45 independent residuals fixes its own error scale only to 1/√90 = 11 %, so a smaller
  error of the likelihood could not be noticed by its user.
- **20 % too large**: this loses sensitivity but makes no false claim, so it may be looser.
- **No correction for many tests**: the claim needs every test to pass, so each can stay at 5 %.

**Size.** 2000 data sets per cell. A route that passes on them is done; otherwise it is scored on all 4000. Of 2000 draws, 65.5–75.4 % and 93.55–97.55 % must be
covered. Exact error bars pass 99.6 % of the time at 68 % and 99.8 % at 95 %, and more than 99.999 % on 4000; error bars at either limit pass at most 5 % of the time.

## What each result would mean

Decided for each route on its own, by the script. A condition is everything a user knows about the data except how close the bispectrum comes to zero. It is
validated down to the smallest |B| / `T3AMPERR` of any triangle at which its cell, and every cell with a larger one, passes.

- **Validated**: every cell passes.
- **Recommend repair to Ben**: a `fail` in `base`, the case each route is made for, or, for the bispectrum, in `same_frames`, the same with errors as files have them. For `t3amp` a failure
  there is a limit accepted in advance (coordinator, 2026-12-31): virgil ships it without smoothing, which would need a reference fit.
- **Narrow**: a failure anywhere else. **The limits stay and the documented range shrinks.** Because the range was then chosen on held-out draws, the passing cells of the
  narrowed conditions are run again on the confirmation seeds and must all pass.

| Failure in | What virgil's documentation would then say |
|---|---|
| `nulls` or `nulls_along`, 0.98 or the disk | error bars checked only while every triangle of the model has an S/N above the lowest value that passed; not below it |
| the same, 0.9 as well | checked only where no triangle comes near a zero |
| `nulls` but not `nulls_along` | the range depends on what the file's `T3AMPERR` means |
| `q` | the user must set q from the data, to better than the factor that failed |
| `phase_calibration` | not checked for data whose phase calibration error is comparable with the noise |
| `error_scale` | a fitted error scale is not validated with this route; quoted errors must be right |
| `one_channel` | the validated range starts at many channels |
| `unequal` | not checked when one telescope is much noisier |
| `same_frames`, `t3amp` | not valid with errors estimated from a few tens of averaged frames, as most files have: use the bispectrum |
| `same_frames_null` | checked near zeros only if the errors do not come from the averaged frames |
| `same_frames_one_channel` | the validated range starts at many channels when the errors come from the averaged frames |

If one route passes where the other fails, the documentation names the one that passed. Bias, scatter and the quoted errors of both are reported, but do not decide.

**The closure phases beside every bispectrum result.** `aggregate` also writes a table (`--out` with the suffix `.md`) that sets each bispectrum result beside the closure phases alone on the same draws, and says where
they are worse, better or conservative. It is for the reader: closure phases that fail do not excuse the bispectrum, and no decision uses the table. Cells 22, 24, 25, 27 and 52–59 and the disks have no control.

## The held-out run

The coordinating session's go-ahead of 2026-12-31 is for this run only (`heldout_run` in the criteria):

- **The bispectrum, with the closure phases as its control. `t3amp` is not in it.** That was decided after the practice run had shown that `t3amp` would very likely fail `base` cells, its error bars being 5 to 10 % too small.
  virgil may therefore not call that route validated. Its practice results stay in the report. Ben had yet to choose between documenting the limit and repairing it; a repaired one would be a new method, with its own seeds.
  What this plan says about `t3amp` below and above is kept as registered.
- **Order.** Cells 0–5 and 48–51, whose failure means repair, run first, and each is settled fully. If one fails, the run stops there and is reported, because the others would test a method that is about to change.
- **Computing limit.** 24 core-hours, practice run included. A run heading past it stops and is reported. This is not a criterion.

## Held-out result: the ten repair cells (2027-01-01)

**Cell 3 fails, so the run stopped after these ten cells** (virgil efffc78b03e3a89f0006284d48cdfc855c2e0b97, criteria 7142cf26, 1.6 core-hours). The decision for the bispectrum is "recommend to Ben: repair". The other 50 cells
were not run, so nothing outside these ten has a held-out result, and `t3amp` has none at all.

- **Cell 3** (six telescopes, additive noise at S/N 10) fails one of its four tests, by one fit: 3728 of 4000 95 % intervals cover the flux ratio and 3729 were needed. Coverage 93.20 % (bounds 92.51 to 93.84, limit 92.52); scatter 1.060
  of the quoted error, bias −0.01.
- **Cell 50** failed on its first 2000 fits and passes on all 4000, as the plan scores it. The other eight pass on 2000.

| Cell | Data | Quantity | Bispectrum: 68 / 95 %, bias, scatter | Closure phases | Closure phases are |
|---|---|---|---|---|---|
| 0 | base, wide, additive_10, 4 telescopes | flux ratio | 69.0 / 94.8, +0.02, 1.00 | 67.3 / 94.8, +0.03, 0.99 | no clear difference |
| 0 | base, wide, additive_10, 4 telescopes | separation | 66.6 / 93.8, -0.01, 1.05 | 66.0 / 94.2, +0.00, 1.03 | no clear difference |
| 1 | base, wide, additive_3, 4 telescopes | flux ratio | 71.8 / 96.8, +0.02, 0.92 | 69.6 / 95.1, +0.09, 0.98 | no clear difference |
| 1 | base, wide, additive_3, 4 telescopes | separation | 69.7 / 96.2, +0.01, 0.97 | 69.3 / 94.7, -0.02, 0.99 | no clear difference |
| 2 | base, wide, averaged, 4 telescopes | flux ratio | 66.0 / 94.5, +0.05, 1.05 | 68.3 / 95.0, +0.06, 1.00 | no clear difference |
| 2 | base, wide, averaged, 4 telescopes | separation | 68.3 / 94.4, +0.01, 1.01 | 69.1 / 95.0, +0.01, 0.99 | no clear difference |
| 3 | base, wide, additive_10, 6 telescopes | flux ratio | 65.0 / 93.2, -0.01, 1.06 | 70.2 / 95.6, -0.01, 0.97 | conservative |
| 3 | base, wide, additive_10, 6 telescopes | separation | 67.2 / 94.4, -0.05, 1.03 | 67.9 / 94.6, -0.04, 1.01 | no clear difference |
| 4 | base, wide, additive_3, 6 telescopes | flux ratio | 69.5 / 96.4, +0.01, 0.97 | 69.4 / 95.4, +0.03, 1.00 | no clear difference |
| 4 | base, wide, additive_3, 6 telescopes | separation | 70.6 / 95.2, -0.01, 0.97 | 66.5 / 94.0, -0.02, 1.05 | no clear difference |
| 5 | base, wide, averaged, 6 telescopes | flux ratio | 67.3 / 94.7, +0.02, 1.01 | 68.8 / 96.5, +0.00, 0.96 | no clear difference |
| 5 | base, wide, averaged, 6 telescopes | separation | 67.0 / 93.7, -0.01, 1.05 | 70.6 / 96.0, +0.02, 0.95 | conservative |
| 48 | same_frames, wide, averaged, 4 telescopes | flux ratio | 66.6 / 94.5, +0.06, 1.03 | 65.5 / 93.3, +0.05, 1.05 | no clear difference |
| 48 | same_frames, wide, averaged, 4 telescopes | separation | 68.6 / 94.7, -0.00, 1.02 | 65.9 / 94.6, -0.00, 1.03 | no clear difference |
| 49 | same_frames, wide, faint, 4 telescopes | flux ratio | 68.5 / 94.9, +0.06, 0.99 | 67.6 / 94.4, +0.05, 1.02 | no clear difference |
| 49 | same_frames, wide, faint, 4 telescopes | separation | 68.2 / 95.2, -0.01, 0.99 | 67.9 / 94.6, +0.01, 1.02 | no clear difference |
| 50 | same_frames, wide, averaged, 6 telescopes | flux ratio | 65.6 / 94.7, +0.04, 1.03 | 68.2 / 95.3, +0.04, 0.99 | better |
| 50 | same_frames, wide, averaged, 6 telescopes | separation | 65.8 / 94.2, -0.00, 1.04 | 67.0 / 94.8, +0.00, 1.02 | no clear difference |
| 51 | same_frames, wide, faint, 6 telescopes | flux ratio | 68.2 / 94.5, +0.03, 1.01 | 70.9 / 95.8, +0.01, 0.95 | conservative |
| 51 | same_frames, wide, faint, 6 telescopes | separation | 67.8 / 94.9, -0.00, 1.01 | 69.2 / 94.9, +0.02, 0.98 | no clear difference |

## Diagnosis: why cell 3 fails, and what a repair could do

Linear calculations with throwaway seeds, and full fits of 500 practice draws. No held-out draw was used. Entries are the true scatter over the quoted error.

**Cell 3's excess is the default q.** Its true noise power is 0.0067, not 0.3. A large q tells virgil that part of the noise is not shared between triangles, which makes the error bars too small.

| Cause | Flux ratio | Separation |
|---|---|---|
| Linear calculation, as shipped | 1.045 | 1.027 |
| True q | 0.999 | 0.999 |
| Full fits, as shipped (± 0.036) | 1.040 | 1.029 |
| Full fits, true q: change from shipped (flux ratio) | −0.036 ± 0.007 | |
| Full fits, reference at the true model: change from shipped (flux ratio) | −0.001 | |
| Full fits, Gaussian noise of the same covariance: change from shipped (flux ratio) | −0.006 ± 0.049, too coarse to say | |

The held-out 1.060 ± 0.012 is 0.015 above the linear value. That is unexplained, and consistent with chance.

**No single change mends everything.** Linear calculation, larger of the two quantities where there are two:

| Cells | Shipped (q 0.3) | q 0.1 | q 0.03 | Noise per baseline from the quoted errors | The same, overall level held at q 0.3 | True noise per baseline (not available to a user) |
|---|---|---|---|---|---|---|
| 3: base, additive S/N 10, 6 telescopes | 1.05 | 1.01 | 1.00 | 1.00 | 1.05 | 1.00 |
| 2, 5: base, averaged | 1.05, 1.04 | 1.07, 1.06 | 1.09, 1.15 | **1.39, 4.73** | **1.41**, 1.04 | 1.06, 1.06 |
| 10, 16: disk, additive | 1.28, 1.54 | 1.22, 1.34 | 1.17, 1.16 | 1.14, 1.12 | 1.41, 1.54 | 1.11, 1.10 |
| 11, 17: disk, averaged | 1.18, 1.24 | 1.13, 1.12 | 1.12, 1.27 | 1.19, 1.09 | 1.25, 1.21 | 1.13, 1.12 |
| 44, 46: unequal, additive | 1.11, 1.11 | 1.40, 1.41 | 2.23, 2.30 | 0.99, 1.00 | 0.99, 0.99 | 1.00, 1.00 |
| 45, 47: unequal, averaged | 1.10, 1.25 | 1.55, 1.97 | 3.00, 3.89 | 1.04, 1.24 | 1.04, 1.13 | 1.01, 1.20 |
| 28, 30: phase calibration | 1.06, 1.06 | 1.08, 1.06 | 1.09, 1.13 | 1.20, **4.23** | 1.18, 1.07 | 1.10, 1.21 |
| 29, 31: phase calibration, 0.9 | 1.07, 1.17 | 1.11, 1.31 | 1.32, 2.15 | 1.33, **2.64** | 1.24, 1.16 | 1.36, **2.65** |

- **Why the noise cannot be read off the quoted errors:** they give the noise of the average, and the noise power of one short frame also needs the number of frames averaged, which OIFITS files do not usually record (not checked). The fit is
  then free to choose a very small noise power (0.01 of the true one in cell 5), and the error bars come out several times too small.
- **Treating the extra phase error as independent for each triangle** protects cells 29 to 31 (1.09 or less) but not cell 5 (2.20) or cell 28 (1.14).
- **The disk needs a second repair.** With the true noise it is still 1.10 to 1.13. With the exact scatter along and across the bispectrum as well, it is 0.99 to 1.00. So the rest comes from turning `T3AMPERR` and `T3PHIERR` into those errors near a null.

## Closed: what was not run, and what a repair would need

- **Never run:** the other 50 held-out cells, `t3amp` on any held-out draw, and every confirmation seed (root 926201). What this page says about them comes from practice fits and calculations.
- **Spent:** the held-out seeds of cells 0–5 and 48–51 (root 926101). They have been seen and cannot test a changed method.
- **A future repair is a new method.** It needs a new seed root and its own registration, before it is run.
- **A repair of the bispectrum would need** the noise power of a short frame on each baseline, or the number of frames averaged, from which it could be estimated ("OIFITS files don't usually record the frame count" is not checked); and, near a null, the
  exact scatter along and across the bispectrum, which `T3AMPERR` and `T3PHIERR` do not give there. Even with both, calculations leave error bars up to 5 % too small for averaged data with equal noise, and worse with unequal noise or phase
  calibration errors, so these would have to be treated too.
- **A repair of `t3amp` would need** the true correlation between triangles that share a baseline, in place of the assumed 1/3.

## Expected result

From prototypes in this repository ([design](bispectrum_likelihood.md)), not from virgil, on 250 to a few hundred fits per case and with free scales that had no prior. Written down so
that a failure is not explained afterwards.

- **Bispectrum, flux ratio 0.98 with `T3AMPERR` = scatter of |B| (cells 8, 9, 14, 15): expected to fail.** The prototype covered 58 to 59 %, with a scatter 1.21 times the
  quoted error: that `T3AMPERR` is too small near a zero. Consequence: a narrower range, as above. With one fit and one refit on fewer channels it covered 63 to 65 %.
- **Bispectrum, 0.9 with 6 telescopes, and 0.98 with `T3AMPERR` along the mean phase (cells 12, 13, 20, 21): could fail.** The flux ratio's scatter was 1.12 to 1.15 times the quoted
  error and its coverage 61 to 62 %. The other cases near zeros gave 65 to 68 %.
- **`t3amp` near zeros (cells 6–21): expected to fail**, at 0.98 (9 to 14 % of flux ratios covered with the scatter of |B|, 57 to 63 % of all quantities with that along the phase) and also at 0.9
  (57 to 64 %). So its range should end where no triangle comes near a zero.
- **`t3amp` in `averaged` noise with 4 telescopes (cell 2): could fail.** The prototype's scatter was up to 1.16 times the quoted error and its coverage down to 61 %. This
  is a `base` cell, so a `fail` would go to Ben as a repair, and not be narrowed away.
- **Unequal noise (44–47): expected to fail.** Both correlations assume equal noise. The bispectrum prototype covered 60 % with one telescope four times noisier and errors known (seen after these cells were registered). The worker on
  virgil PR 934 finds the assumed correlation within 5 % for an offset common to all triangles, but up to about 30 % off for differences between triangles, with one station twice as noisy (reported, not checked here).
- **`t3amp` with errors from the same frames (48–51): expected to fail.** With 50 frames the prototype covered 51 to 60 %, with a bias of up to +0.82 quoted errors. The documentation then says so and points to the bispectrum.
- **Bispectrum, errors from the same frames (48–59): expected to pass** in `same_frames` (prototype 68 to 69 % with smoothing) and `same_frames_null` (67 %). One channel is less sure: with 24 exposures and both changes
  the prototype covered 70 % with a bias of +0.04, but there are 4 or 6 exposures here, so less to smooth over.
- **The default prior, ten times wider than the scatter: expected to do no harm.** Without the determinant the prototype's bias was at most 0.08 and its coverage 68 to 70 %, for a binary and a disk. If amplitudes
  alone fixed a quantity, a wide prior would make its error bars too large; a disk with 20 channels showed none of that (coverage 70 %, scatter 0.99).
- **No expectation**: the disk past its null, fitted error scales. Neither was tried.

**Not predicted above, and seen in the practice run** (virgil 38f5e0ce, 500 fits per cell, 68 % coverage ± 2.1 points; recorded before any held-out seed was used). The bispectrum failed in:

| Cells | Coverage of 68 % intervals | Scatter / quoted error |
|---|---|---|
| 10, 11, 16, 17: disk past its null | 60, 58, 50, 57 % | 1.28, 1.20, 1.49, 1.23 |
| 31: phase calibration error, flux ratio 0.9, 6 telescopes | flux ratio 59 %, separation 63 % | 1.16, 1.09 |
| 42: one channel, flux ratio 0.9, additive noise, 6 telescopes | flux ratio 58 %, separation 62 % | 1.18, 1.12 |

Cells 27, 30 and 40 were also low without a prediction (61 to 66 %), but less clearly.
These were expected to pass, or had no expectation, when the plan was written. Held-out failures there are now likely, but they do not count as predicted. In the disk cells with additive noise a linear calculation puts most of
the excess down to q = 0.3 where the simulated noise power is 0.0067; 9 to 12 % is left unexplained. The limits, sample sizes, seeds and decision rules did not change because of any of this.

## Seeds

`numpy.random.default_rng([root, cell, replicate])`, and `[root, cell, 0, 1]` for the quoted errors.

| Set | Root | Use |
|---|---|---|
| practice | 926001 | code, timing, and one run on virgil's new code before anything held out; never enters the decision |
| held-out | 926101 | once; the script refuses it while `pending` in the criteria has an entry |
| confirmation | 926201 | once, only after a narrowing |

A failure in the practice run that is not expected above goes to the virgil worker before any held-out seed is used.

## Reused and new

Reused: `crosscheck.array`, `orbit_population` (stations), `sky`, `precision`, `preregistration`, and the binary fit, Laplace errors and fitted error scales of
`virgil_bridge.noise_scale`. New, because no simulator here multiplies noisy visibilities into
T3AMP with its error: `crosscheck.triple_product_sim`, `virgil_bridge.triple_amplitude` and the script.

**Connected** to virgil 38f5e0ce9f5cb9278e5dcaf5268cc6f47342ccf9 (PR 935 with PR 934 merged in) for the practice run, and to efffc78b03e3a89f0006284d48cdfc855c2e0b97, the commit after its review, for the held-out run. The pinned virgil of
this repository has neither route, so the fits run with `PYTHONPATH` at that commit's `src/`, and record it with `--virgil-commit`.

**Disclosure.** The author read virgil's `T3AMP` and bispectrum blocks, designed the bispectrum likelihood under test, and wrote the prototypes of both routes. The simulator is written from the
definition of the triple product and shares no code or noise formula with virgil.

**After `vr1-results`:** add the script to `GATES` in `tests/test_gate_criteria.py` (a protected file now).

## Cost

**About 7.5 core-hours for the first look, and about 17 for everything:** 1.9 for the practice run, and at most 15.0 when every cell runs a second set of 2000, either to
settle it or to confirm it. A cell that passes only on its second look and is then confirmed adds up to 0.24 (0.93 with a fitted error scale). **If the practice run
predicts more than 20 in all, the held-out run waits for a new decision.** (It did; the limit is now 24, set by the coordinating session.)

Measured on this Mac with virgil f7ab9311, whose old bispectrum block stood in for the new one (same array sizes, two fits), 25 data sets per cell on a seed outside this study, no result read, and
`XLA_FLAGS=--xla_backend_optimization_level=0`. The new code may be slower; the practice run measures it.

**Measured since.** The practice run took 5.4 core-hours on virgil 38f5e0ce, which compiled one route again for every data set with a fitted error scale. efffc78b does not, and gives the same fits (cells 3, 10 and 40, and
50 of cell 34). Prediction for the held-out run from the CPU time of every route in every cell. The lower number is scaled to complete runs of four cells, which took 0.68 of the time predicted from the separate routes; the upper is unscaled.

| Core-hours | First look | Everything (4000 fits in every cell) | Everything, with the practice run |
|---|---|---|---|
| Both routes and the closure phases | 7.5–11.0 | 15.0–22.1 | 20.4–27.4 |
| Without `t3amp`, closure phases kept | 5.9–8.6 | 11.7–17.3 | 17.1–22.7 |

The confirmation run after a narrowing is not included. No cell needs splitting: cell 34 peaked at 0.81 GB for 50 fits and 0.97 GB for 250, so about 2.4 GB for 2000 (extrapolated).

| Cells | Seconds per data set, all routes | First look, wall hours |
|---|---|---|
| 36 with many channels, all routes | 0.13 | 2.6 |
| 8 with many channels, bispectrum only | 0.07 | 0.3 |
| 4 with a fitted error scale | 0.49 | 1.1 |
| 12 with one channel (4 of them bispectrum only, counted alike) | 0.06 | 0.4 |

That is 4.4 hours of wall time at an assumed 1.7 cores, the ratio of the earlier pilot. Memory peaked at 0.7 GB. It can run on this Mac or the Pro without OzSTAR: one `pyslot` job works through the
cells, each a file of 2 to 16 minutes, or smaller with `--replicates`, so it can be stopped and started again at any cell.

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
