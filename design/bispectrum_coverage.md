# Validation of virgil's bispectrum likelihood

Status: design and criteria, 2026-12-31. No held-out run has been made. The numbers that decide are in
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
simulated triple products (`tests/test_bispectrum_coverage.py`); that the harm follows Q is a derivation and untested. If it is right, a limit on the closure-phase error alone cannot protect the user, and coverage with 24 triangles says
little about a spectrally dispersed data set.

**Triangles virgil refuses.** With additive noise at 0.33 rad many triangles have T3AMP / T3AMPERR below 3, and virgil then refuses the
whole data set. The study drops those triangles, as a user would, and gives the same triangles to every likelihood. An
`untrimmed` arm (`min_snr=0`, nothing dropped) is reported and not scored.

**Comparison.** The ordinary closure-phase likelihood is fitted to the same draws, triangles and V². It is also the control: where it
fails as well, the cell says nothing about the bispectrum and is `untestable`. A disk without V² has no such control, because
its closure phases are only 0 or π.

**Size.** 4000 data sets per cell. The binomial standard error is 0.74 points at 68 % and 0.34 points at 95 %.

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
- **Power**: with exactly nominal coverage a test passes with probability above 0.999. One point below nominal, it passes with
  probability 0.999 (68 %) and 0.98 (95 %).

### What each result would mean

- **Keep**: every testable cell passes.
- **Recommend to Ben that it be dropped or repaired** (he ruled on 2026-12-31 that it ships in 0.5.0): a failure with one channel and no V² at 0.05 or 0.1 rad, or with 40 channels at
  0.05 rad. That is the use it is offered for. If precise closure phases are not enough there, no limit on the error rescues it.
- **Narrow**: any other failure. The new limit is on Q, which follows from the quoted errors: the largest Q of a passing cell
  that is below the Q of every failing cell. If there is none, the recommendation is to drop or repair. The limit was chosen on the held-out draws, so the cells that
  pass it are run again on the confirmation seeds and must all pass; if they do not, the recommendation is again to drop or repair.

The script applies these rules. V² taken from the same frames as T3AMP but declared independent is reported in two cells, to
show the size of the harm, and is not scored.

## 2. One image against BSMEM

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

**Error bars: about 110 hours of jobs with 2 threads each (220 core-hours)**, and at most the same again if the range is narrowed.
Practice seeds and virgil f7ab9311 on the Air gave:

| Part | Basis | Hours |
|---|---|---|
| Fits | 136 cells × 4000 data sets × 0.1–0.4 s, all arms | 30 |
| Compilation, 1 channel | 4–12 s whenever dropping triangles gives virgil's error blocks a shape not seen before; about 20 000 times | 40 |
| Compilation, 40 channels at 0.2 rad and above, `circular` | every data set: 7 s (binary), 4 s (disk) | 35 |
| Starting the pieces | 1088 × 15 s | 5 |

Run it as an array on OzSTAR, which Ben submits: 1088 tasks (`--cells N --replicates 0:500`, and so on), each about 1 hour or less, 2 CPUs
and 8 GB. The peak was 0.8 GB after ten compilations; its growth over 500 is not measured, so one task of cell 93 should go
first, on practice seeds. The Pro could do it in about 20 hours with
all six slots, over the 12-hour limit for jobs there. The extrapolation from a few data sets per cell is good to
perhaps a factor of 2.

