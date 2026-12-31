# Validation of virgil's bispectrum likelihood

Status: design and criteria, 2026-12-31. No held-out run has been made; a pilot on practice seeds has. The numbers that decide are in
[bispectrum_coverage.yml](bispectrum_coverage.yml); this page gives the reasons.

`OIData.with_bispectrum` (virgil PR 926, merge 05d4f326) ships in virgil 0.5.0 as opt-in and experimental, for data with
missing or poor V² and precise closure phases. Two questions are open: are its error bars right, and does an image made with
it agree with an independent package?

## 1. Error bars

**Simulation** (`src/crosscheck/bispectrum_sim.py`). Noise goes on the complex visibilities, which are then multiplied into
triple products. Quoted errors are the true standard deviations, so a failure is the likelihood's and not an error estimate's.
Three kinds of noise:

- `circular`: additive complex noise. T3AMP and T3PHI have equal fractional errors.
- `phase`: 5 % additive noise plus phase jitter on each baseline, so the amplitude is better known than the phase. A 5 % error
  on T3AMP is what V² calibrated to about 6 % on each baseline implies.
- `averaged`: the mean of 100 triple products of low signal-to-noise ratio, where the noise is not first order.

**Sources.** A binary (position and flux ratio free; flux ratio and separation scored) and a uniform disk (diameter).

**Varied.** 4 telescopes (VLTI, 24 triangles) and 6 (CHARA, 80); equal errors, or one telescope whose baselines are four times
noisier; closure-phase error of the worst triangle 0.05 to 0.33 rad (virgil refuses above 1/3); V² missing, poor (0.2) or
present (0.02, from separate exposures); 1 or 40 spectral channels. `scripts/bispectrum_coverage.py cells` lists the cells.

**Why 40 channels.** The elliptical noise replaces an arc by its tangent. That offsets each triangle by about
q = (σ_φ² + ρ²) / 2ρ standard deviations, with ρ = T3AMPERR / T3AMP. The offset does not average down, but the error bars
shrink, so the harm should grow as Q = √(Σq²), that is with the square root of the number of triangles. The offset per triangle agrees with
simulated triple products (`tests/test_bispectrum_coverage.py`), and the pilot below supports the growth with Q for 4 telescopes. If it is right, a limit on the closure-phase error alone cannot protect the user, and coverage with 24 triangles says
little about a spectrally dispersed data set.

**Triangles virgil refuses.** With additive noise at 0.33 rad many triangles have T3AMP / T3AMPERR below 3, and virgil then refuses the
whole data set. The study drops those triangles, as a user would, and gives the same triangles to every likelihood. An
`untrimmed` arm (`min_snr=0`, nothing dropped) is reported and not scored.

**Comparison.** The ordinary closure-phase likelihood is fitted to the same draws, triangles and V². It is also the control: where it
fails as well, the cell says nothing about the bispectrum and is `untestable`. A disk without V² has no such control, because
its closure phases are only 0 or π.

**Size.** 2000 data sets per cell; a cell that does not pass on them gets 2000 more and is scored on all 4000. The binomial standard
error with 2000 is 1.04 points at 68 % and 0.49 points at 95 %. A flat 2000 would not do: with exact error bars one quantity misses its limits
0.6 % of the time, so a perfect likelihood would pass all of the roughly 190 quantities only one time in three. With the second look it does
so 99.9 % of the time, and error bars exactly at the 10 % limit pass 1.4 % of the time (0.9 % with a flat 4000).

**Order.** The cells that can lead to a recommendation to drop run first; if one fails, the study ends. The rest run in order of Q. By the
rule below, a cell with Q above that of a failed cell cannot change the decision, so it is not run. `aggregate` lists what is left.

**Cut** (numbered, never run):

| Cells | What | What is lost |
|---|---|---|
| 27, 71 | 6 telescopes, equal errors, 0.33 rad, additive noise | that corner at the refusal limit; unequal errors at 0.33 rad and equal errors at 0.25 rad stay |
| 91, 93, 102, 104 | 40 channels, additive noise, 0.2 and 0.33 rad | how the harm changes with the level when many triangles are refused; 0.25 rad stays |
| 134, 135 | V² from the same frames, declared independent | the size of that harm, which was never scored |

### Pass limits

| Quantity | Limit | Reason |
|---|---|---|
| Coverage of 68 % intervals | 95 % one-sided bounds inside 63.7–77.0 % | error bars at most 10 % too small or 20 % too large |
| Coverage of 95 % intervals | 95 % one-sided bounds inside 92.5–98.1 % | the same |
| Failed or unconverged fits | at most 1 %, each counted as not covering | 1 point of coverage is all they can then hide, a fifth of the 68 % margin |

- **10 % too small**: a data set with 45 independent residuals fixes its own error scale only to 1/√90 = 11 %, so a smaller
  error of the likelihood could not be noticed by its user. It is about the least that matters.
- **20 % too large**: this loses sensitivity but makes no false claim, so it may be looser.
- **No correction for many tests**: the claim needs every test to pass, so each can stay at 5 %.
- **Power**: with 4000 data sets, one point below nominal passes with probability 0.999 (68 %) and 0.98 (95 %).

### What each result would mean

- **Keep**: every testable cell passes.
- **Recommend to Ben that it be dropped or repaired** (he ruled on 2026-12-31 that it ships in 0.5.0): a failure with one channel and no V² at 0.05 or 0.1 rad, or with 40 channels at
  0.05 rad. That is the use it is offered for. If precise closure phases are not enough there, no limit on the error rescues it.
- **Narrow**: any other failure. The new limit is on Q, which follows from the quoted errors: the largest Q of a passing cell
  that is below the Q of every failing cell. If there is none, the recommendation is to drop or repair. The limit was chosen on the held-out draws, so the cells that
  pass it are run again on the confirmation seeds and must all pass; if they do not, the recommendation is again to drop or repair.

The script applies these rules.

## Pilot (practice seeds, not evidence)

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
- At 0.1 rad with 40 channels the likelihood fails. At 0.05 rad with 40 channels, which decides between keeping and recommending a drop or
  repair, the pilot's bias implies true coverage of about 64 % and 93 %, just inside the limits. A full run could show that only with
  luck: both cells would pass with a probability of about 5 %.
- Q orders the cells well over this range. Whether it does so for 6 telescopes or unequal errors is untested.
- The 26 cells that can lead to a recommendation to drop refuse no triangles, so they need only about 3 core-hours together.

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
- Images are open. In one practice draw on a coarse 16 × 16 grid, the bispectrum fit converged and B and C did not, nor did C when started from the
  bispectrum's image. No fit described the data well there, so this does not say which is better, only that the separate form may be harder to optimize.

## 2. One image against BSMEM

On hold until the error bars have passed (2026-12-31): nothing is to be built or submitted before then.

**No BSMEM reference exists here.** The repository holds BSMEM's published contest scores (2004), which are for data with V²,
and no BSMEM image or installation. None of the other packages used here is a substitute, and none will be used silently.

**BSMEM can be run.** Version 2.3.0 is public with its MemSys kernel (gitlab.com/jsy1001/bsmem, CC BY-NC-ND 4.0: use
unmodified, do not redistribute changes). It suits this test: it can fit T3 alone (`USE_VIS2 = NONE`), and its default bispectrum
errors are the "classic elliptic approximation", the noise virgil uses. It treats triangles as independent; virgil does not.
It needs:

1. a build with gfortran, CMake, GLib, CFITSIO, FFTW, NFFT, PGPLOT and OIFITSlib 2.6.2, none of it tried yet. JMMC's public
   Dockerfile (`JMMC-OpenDev/oimaging-uws-server`) gives the steps for Ubuntu. The Macs have no container program and the Air has no
   gfortran or CMake, so the choices are a Linux container image or a conda or MacPorts build on the Pro;
2. a small writer for its input file (our OIFITS with T3AMP, a parameter table, the default image);
3. or, without a build, JMMC's OImaging application, which runs BSMEM on their server: 20 submissions by hand.

**Test.** A disk with an off-centre spot and a companion, 6 telescopes, 160 triangles, 0.05 rad, no V². Twenty noise draws, both
codes on each. Both use the same pixels, Gaussian default image and entropy; BSMEM chooses its own weight, and virgil's
weight is set to reach the same misfit, computed by our code. Images are registered (triple products do not fix position) and convolved to the resolution
λ/B before they are compared.

| | Limit | Reason |
|---|---|---|
| I1 | median rms difference between the codes ≤ the smaller of their median rms errors against the truth | the choice of code must matter less than the error of either image |
| I2 | companion flux and position: mean difference ≤ 2 noise standard deviations of one image | a user with one data set could not tell them apart |
| I3 | virgil's median rms error ≤ 1.2 × BSMEM's | an rms error 20 % larger is what about 1.4 times less data would give; beyond that a user should prefer the other code |

Controls: BSMEM's own images rotated by 180° (the wrong sign of the closure phase) must fail. If I1, I2 or I3 fails, virgil's documentation keeps
"not validated for images"; the likelihood is not dropped for that alone, because a different entropy scale could cause it.

## Seeds

`numpy.random.default_rng([root, cell, replicate])`; the image is cell 9000.

| Set | Root | Use |
|---|---|---|
| practice | 926001 | code, timing and the pilot; never enters the decision |
| held-out | 926101 | once; the script refuses it while `pending` in the criteria has an entry |
| confirmation | 926201 | once, only after a narrowing |

## Reused and new

Reused: `crosscheck.array`, `orbit_population` (stations), `sky`, `precision`, `image_metrics`, `preregistration`, and the binary
fit and Laplace errors of `virgil_bridge.noise_scale`. New, because no simulator here multiplies noisy visibilities into
T3AMP with its error, or has six telescopes with unequal noise: `crosscheck.bispectrum_sim`, `virgil_bridge.bispectrum` and
the script.

**Disclosure.** The author read `with_bispectrum`, `BispectrumBlock` and their tests, as the task asked. The simulator is written from
the definition of the triple product and shares no code or noise formula with them.

**After `vr1-results`:** add the script to `GATES` in `tests/test_gate_criteria.py` (a protected file now), and a test that runs
virgil itself once this repository's pinned virgil has `with_bispectrum`.

## Cost

**At most about 40 core-hours**, if every cell has to run; less if a cell fails early. Measured with practice seeds, virgil f7ab9311 and one
XLA setting, `XLA_FLAGS=--xla_backend_optimization_level=0`, which nearly halves the compilation and changes no result beyond rounding:

| Part | Basis | Core-hours |
|---|---|---|
| Fits | 128 cells × 2000 data sets × 0.1–0.25 s | 12 |
| Compilation, 1 channel | 5–11 s for each new array shape, about 3700, when triangles are refused | 9 |
| Compilation, 40 channels at 0.25 rad | 12 s (binary) or 6 s (disk) for every data set | 10 |
| Splitting into tasks of 500 data sets | start-up, and shapes met again | 7 |

virgil's arrays change shape with the triangles refused, and each new shape is compiled. Grouping data sets by shape does not help with 6
telescopes, where nearly every one is new. Filling up with triangles at zero baseline does not either: the arrays also depend on the number of
groups and their ranks.

Run it as an array of 512 tasks on OzSTAR, which Ben submits: 2 CPUs, 8 GB and 2 hours each. Memory grew by some 10 MB per compilation over
ten of them, so one task of cell 92 should go first, on practice seeds.
