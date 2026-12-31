# A likelihood for the bispectrum in virgil

Status: design for Ben's decision, 2026-12-31. Prototype only, on throwaway seeds; nothing in virgil has changed and no held-out draw has been made.
Code: [prototype](bispectrum_likelihood_prototype.py) (likelihoods and simulator) and [checks](bispectrum_likelihood_checks.py) (zeros and images).

## Recommendation

Replace virgil's `BispectrumBlock` likelihood with a Gaussian in the complex plane whose error ellipse points along the **model's** bispectrum
and becomes a circle where the model passes through zero. For each frame and channel, with model visibilities V and model bispectra B:

1. **Residual:** T3AMP·exp(i T3PHI) − B, real and imaginary parts of every triangle together.
2. **Error sizes, from the file:** σ_along = T3AMPERR and σ_across = |T3AMP|·T3PHIERR, constants of the fit.
3. **Correlation, from the model:** R = J Jᵀ, plus what is needed to put 1 on the diagonal. J is the derivative of the triple products with respect to
   the real and imaginary parts of V, each row divided by √(Σ|V_b V_c|² + p Σ|V_b|² + p²), with p = q × the frame's mean |V|².
4. **Covariance:** C = W R Wᵀ, where W stretches each triangle's noise to σ_along along B and to s across it, with
   s² = σ_along² + (σ_across² − σ_along²)·|B|²(|B|² + 2σ_along²)/(|B|² + σ_along²)². At B = 0, s = σ_along.
5. ln L = −½ rᵀC⁻¹r − ½ ln det C − n ln 2π, for n triangles (the prototype omits the constant).

The one new constant, **q**, is the noise power per baseline in one short frame, relative to |V|². Noise that enters a triple product once is shared
by triangles with a common baseline; products of two or three noises are not. So q sets the correlation c of neighbouring triangles,
3c = 3/(3 + 3q + q²): 1/3 for q = 0, 0.25 for q = 0.3. **Default 0.3, settable.** It also makes C invertible, so no triangles need to be dropped.

It is for bispectra averaged over many frames and calibrated for coherence loss, which is what the pipelines below write.

## Evidence

Fringes with phase jitter and circular noise are multiplied round triangles, averaged, and divided by the known coherence loss. Bias is in quoted errors for
240 independent frames × channels (6 frames × 40 channels); its Monte Carlo error is 0.12 with 4 telescopes. "Width" is true scatter / quoted error. Both are
first order in the parameters. "Model axes" and "polar" are the coordinating session's two candidates; all but the proposal use the correlation 1/3.

Four telescopes, one amplitude scale, bias (width):

| Noise | virgil PR 926 | Model axes | Polar | **Proposal** |
|---|---|---|---|---|
| Additive, S/N 10 | −1.27 (1.03) | −0.05 (0.99) | −0.06 (1.00) | **−0.05 (1.06)** |
| Additive, S/N 3 | −7.26 (1.59) | −0.04 (0.97) | −0.18 (0.99) | **−0.03 (1.03)** |
| Mean of 100 noisy frames | −0.82 (0.95) | +0.05 (0.93) | +0.05 (0.93) | **+0.06 (0.99)** |
| Mean of 50 frames with jitter, calibrated | +1.20 (0.87) | +0.11 (0.85) | +1.23 (0.85) | **+0.11 (0.91)** |
| The same, unequal baselines | +1.11 (0.87) | +0.09 (0.85) | +1.21 (0.84) | **+0.10 (0.90)** |
| One frame with jitter, not averaged | +10.98 (1.11) | −13.77 (1.21) | −0.06 (1.00) | **−14.71 (1.29)** |
| 50 frames with jitter, **not** calibrated | −84.6 | −85.7 | −84.4 | **−91.6** |

- **Binary** (flux ratio 0.25 and position), 4 telescopes, the first five rows: bias at most 0.17, except −0.33 in the flux ratio at S/N 3; widths 0.95 to 1.05.
- **Six telescopes** (400 draws, Monte Carlo error 0.32), three noises, scale and binary: bias within 0.6, except −0.98 in the flux ratio for additive noise at S/N 10, where
  model axes give −0.12. Widths 0.85 to 1.09. That −0.98 is the largest bias left in averaged or additive noise, and a full study should measure it better.
- **q need not be known well.** From 0.1 to 1.2 the bias of the scale moves by at most 0.03 in the first five rows. Widths rise by 0.15 to 0.18, so too large a q quotes errors that are too small.

**Polar fails for the usual case, averaged jitter.** The mean of many frames has Gaussian noise in the plane, so |B| is raised by the scatter across the
phase as well. Polar corrects only for T3AMPERR. It is the best choice for single frames, which no pipeline examined here writes.

### The mean lowered by exp(−(T3PHIERR² − ρ²)/2): no

This is right for one frame: −0.08 instead of −13.8 with model axes. For averages it is wrong. T3PHIERR is then the error of the mean, about √n smaller than the jitter
of one frame, so the formula gives a loss about n times too small in the exponent: −84.4 instead of −85.7 where the loss was left in. Where the calibrator had already removed the loss,
it adds a bias (+1.15 instead of +0.11).

The table's last row is the real danger. **Uncalibrated coherence loss biases every form by tens of errors**, and the file does not say how large it is.
Seeing that changes between star and calibrator does the same on a smaller scale. So the block needs a free amplitude scale per exposure, with a prior from the
calibration error, before T3AMP is trusted on real data. Closure phases are not affected.

## Where the model passes through zero

- **Gradients:** finite and smooth. Model axes and polar divide by |B|: their gradient is NaN at zero and up to 3,500 and 10,000 near it, for a datum of 3σ. The proposal's is about 3.
- **False minima:** none over the plane of B, for one triangle at T3PHIERR 0.1, 0.33 and 1 rad. Model axes have two at 1 rad.
- **Normalization:** the density integrates to 1.000 in six cases with S/N 0 to 10, given the two reported errors. PR 926 gives up to 2.0 near zero. (Polar is normalized in amplitude and
  phase, not in the plane, so its evidence is not comparable.) Fitted scales on the two errors keep this by construction; I have not tested a fit of them.
- **Coverage** for nearly equal binaries, flux ratio fitted alone, 400 draws (Monte Carlo error 0.02):

| Flux ratio, lowest S/N, meaning of T3AMPERR | PR 926 | Model axes | Polar | **Proposal** |
|---|---|---|---|---|
| 0.90, 1.9, scatter of \|B\| | 0.58, 0.87 | 0.64, 0.94 | 0.67, 0.96 | **0.68, 0.94** |
| 0.90, 1.7, scatter along the mean phase | 0.59, 0.87 | 0.66, 0.95 | 0.68, 0.96 | **0.71, 0.95** |
| 0.98, 0.5, scatter of \|B\| | 0.57, 0.87 | 0.66, 0.91 | 0.67, 0.93 | **0.77, 0.96** |
| 0.98, 0.3, scatter along the mean phase | 0.71, 0.94 | 0.77, 0.98 | 0.82, 0.98 | **0.81, 0.98** |

With all three binary parameters free, widths are 0.99 to 1.17 for the proposal, 1.05 to 1.40 for model axes, and up to 86 for PR 926. The proposal's worst case has S/N 0.6.

## What other software does

Read in source code by a subagent. I checked the BSMEM, GRAVITY and MIRC-X lines myself; the rest are reported, not checked.

| Code | Noise model for the bispectrum |
|---|---|
| BSMEM | ellipse along the **datum's** phase; default errors T3AMPERR and T3AMP·T3PHIERR; an option changes both errors and raises the amplitude for the noise bias. Triangles independent |
| MiRA | the same ellipse along the datum's phase, or phases alone (von Mises and two others). Triangles independent |
| SQUEEZE, OITOOLS.jl | separate Gaussians in amplitude and wrapped phase. Triangles independent |
| Thiébaut & Young (2017, Eq. 53), [arXiv:1708.08390](https://arxiv.org/abs/1708.08390) | ellipse along the datum's phase, chosen because it is convex in B. No correction for amplitude bias found |

So virgil's present form is the standard one. Its bias matters less for images from few channels; it accumulates with many channels. No code examined includes the
correlation of triangles. Meimon et al. (2005), credited for BSMEM's bias option, could not be read.

| Pipeline | T3AMP | Errors | Calibrated |
|---|---|---|---|
| PIONIER (pndrs) | mean bispectrum along its own phase / flux norm | bootstrap scatter of that ratio, and of the phase | yes |
| GRAVITY | \|mean bispectrum\| / flux and coherence factors | bootstrap scatter of \|B\| and of the phase | yes |
| MIRC-X, MYSTIC | \|mean bispectrum\| / flux | bootstrap scatter of \|B\| and of the phase (20 samples) | yes |
| AMICAL | **zeros**, with zero errors | phase: scatter across the mean / \|B\| | phase only |
| JWST AMI | product of mean fringe amplitudes, not a bispectrum | radial and tangential scatter / √N | phase only |

- **virgil must refuse T3AMP that is all zero, or has zero errors** (AMICAL).
- JWST's T3PHIERR may lack a division by T3AMP. This was inferred from reading the code and has not been tested. Use closure phases there.
- MATISSE and AMBER sources were not found.

## Complex averages, and Keck

**One likelihood can serve both.** A reducer that has the complex averages should supply, per triangle, the scatter along and across the mean bispectrum; these are σ_along and σ_across
with no conversion. Only the correlation differs, and there are two ways to set it:

- **q alone.** Correlations of 0.10 to 0.16 between Keck closure phases (figure from the coordinating session) correspond to q = 1.5 to 0.84.
- **A baseline kernel G**, so that R comes from J G Jᵀ. `keck-reduce` needs this: its fitted model puts 0.6 of the variance in near-identical triangles, 0.2 in shared or neighbouring
  baselines and 0.2 in independent noise. A kernel over the uv plane covers the second; the first needs one more matrix term. **Not prototyped.**

A full covariance measured from the 20 blocks is not usable. It has rank 19 at most, and even 6 telescopes have 40 numbers per frame. Use the blocks for the two errors, and a model for the
correlation. A frame of 595 Keck triangles needs one 1190 × 1190 Cholesky factorization per evaluation.

## Closure phases with T3AMP, and the bispectrum: one likelihood

**Yes: one block for OI_T3.** For averaged data the separate form is the polar column, and the two agree except where polar is wrong. Two answers would only
confuse users. Asking for `t3amp` beside closure phases should build this block. Closure phases alone keep their present likelihood, which needs no T3AMP and is immune to amplitude calibration.
The separate `t3amp` correction is still worth having now. It is right for noisy frames, but not for averaged jitter: 1.2 errors of bias at 240 frames × channels and T3PHIERR 0.15.

## Images

The earlier failure was mostly the test, not the likelihood. The old probe fitted a 16 × 16 grid with pixels four times too coarse for the source, and no form fitted it well.

- **Grid that can hold the source** (16 × 16, 72 bispectra): all four forms reach the same loss from six starts, to 0.1. All use the full 3,000 steps, because entropy leaves nearly flat directions.
- **Grid that cannot** (8 × 8): every form, the proposal included, stops in different minima up to 1,000 or more apart. Model axes and polar also return NaN as the model crosses zero.
- Starting with errors ×10, then ×3, did not reliably help.

So: pixels fine enough for the longest baseline, several starts, L-BFGS on the full likelihood (C depends on the model, so least squares is not the likelihood), and a loss-based stopping rule.
A warning when χ² per datum stays far above 1 would have caught the probe. These were small prototype fits; virgil's own imaging was not rerun.

## V² from the same frames

**Refuse by default, as now.** To first order |B|² is the product of three V², so bright T3AMP adds nothing to V² from the same frames. Counting both as independent makes the error of an
amplitude scale √2 too small for 4 telescopes with equal noise (arithmetic, not simulated). With V², fit V² and closure phases. J extends naturally to V² (derivative 2V), which would model the shared noise,
but V² and T3AMP are debiased and calibrated separately, so leave that for later. `vis="independent"` should go.

## To build, and to settle first

1. The block above, with q; refusals for zero T3AMP or errors and for V²; no S/N cut. The docs must say that single frames with jitter are not covered, since a file does not show it. The block needs the model's visibilities, not only its bispectra.
2. A free amplitude scale per exposure.
3. One held-out study covering this block and the corrected `t3amp`: 4 and 6 telescopes, near-zero bispectra, averaged jitter, q wrong by a factor of 2, fitted error scales.

**Not tested:** noise in the reported errors themselves (MIRC-X uses 20 bootstrap samples), correlated channels, fitted error scales, free phases, real data, and virgil's own optimizer and sampler.
