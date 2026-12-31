# A likelihood for the bispectrum in virgil

Status: accepted design, 2026-12-31, being built for virgil 0.5.0. The numbers here are from prototypes on throwaway seeds; no held-out draw has been made.
Code: [prototype](bispectrum_likelihood_prototype.py) (likelihoods and simulator), [checks](bispectrum_likelihood_checks.py) (zeros and images) and
[error estimates](bispectrum_error_estimates.py), [scale prior](bispectrum_scale_prior.py). **Two changes were made after the design was accepted**, smoothed errors and no determinant for the scales: see [Errors estimated from the same frames](#errors-estimated-from-the-same-frames).

## Recommendation

**Away from zeros, closure phases beside corrected `T3AMP` are enough**, given a free amplitude scale per exposure and triangle correlations in both blocks.
**Near zeros they are not.** For the bispectrum block, replace virgil's likelihood by a Gaussian in the complex plane with a **covariance held constant during the fit**. For each frame and channel:

1. **Residual** r: T3AMP·exp(i T3PHI) − (scale of the exposure)·B, real and imaginary parts of every triangle together. The scale is free by default; it absorbs calibration errors of amplitude and phase.
2. **Reference:** visibilities V of an earlier fit, scale included, with bispectra B_ref. Everything below uses these, never the model being fitted.
3. **Error sizes:** σ_along = T3AMPERR and σ_across = |B_ref|·T3PHIERR.
4. **Correlation:** R = J Jᵀ, plus what is needed to put 1 on the diagonal. J is the derivative of the triple products with respect to
   the real and imaginary parts of V, each row divided by √(Σ|V_b V_c|² + p Σ|V_b|² + p²), with p = q × the frame's mean |V|².
5. **Covariance:** C = W R Wᵀ, where W stretches each triangle's noise to σ_along along B_ref and to s across it, with
   s² = σ_along² + (σ_across² − σ_along²)·|B_ref|²(|B_ref|² + 2σ_along²)/(|B_ref|² + σ_along²)². At B_ref = 0, s = σ_along.
6. ln L = −½ rᵀC⁻¹r − ½ ln det C − n ln 2π, for n triangles. C is factorized once, so each step costs only a matrix product.

**First fit:** a point source as the reference. **Then refit once** with the first fit as the reference. Use one C for all models whose evidence is compared.
The mean of r is zero at the truth whatever C is, so for averaged, calibrated data a poor reference costs correct errors, not bias.

*Earlier versions of this note let all of C, then all but R, follow the model. The tables marked "proposal" below are for those versions; "plane" is this one.*

The one new constant, **q**, is the noise power per baseline in one short frame, relative to |V|². Noise that enters a triple product once is shared
by triangles with a common baseline; products of two or three noises are not. So q sets the correlation c of neighbouring triangles,
3c = 3/(3 + 3q + q²): 1/3 for q = 0, 0.25 for q = 0.3. **Default 0.3, settable.** It also makes C invertible, so no triangles need to be dropped.

It is for bispectra averaged over many frames and calibrated for coherence loss, which is what the pipelines below write.

## Is polar enough? All forms with a free scale per exposure

A binary with everything free: flux ratio, position (x, y), and one scale for each of 6 frames. First order, 240 frames × channels. Flux ratio 0.25 in the first five cases; the others are near zeros.
Bias is of the flux ratio, in quoted errors; widths, 68 % coverages and ratios of quoted errors are for flux ratio, x, y. Monte Carlo errors: bias 0.10 (4 telescopes) and 0.14 (6), widths about 1 and 2 %.
"\|B\|" and "along" say what T3AMPERR measures: scatter of |B| (GRAVITY, MIRC-X) or along the mean phase (PIONIER). Polar is √(m² + T3AMPERR²) for the amplitude, a wrapped phase term, and
correlation 1/3 between triangles in both.

| Case (T3AMPERR), telescopes | Lowest S/N | Polar: bias | width | coverage | quoted error / plane | **Plane: bias** | **width** | **coverage** |
|---|---|---|---|---|---|---|---|---|
| additive S/N 10, 4 | 8.3 | +0.18 | 1.08, 1.04, 1.02 | 0.64, 0.66, 0.67 | 0.94, 1.00, 0.98 | +0.15 | 1.01, 1.03, 0.99 | 0.67, 0.66, 0.69 |
| additive S/N 10, 6 | 8.0 | +0.08 | 1.11, 1.03, 1.04 | 0.63, 0.64, 0.66 | 0.98, 1.00, 1.01 | +0.11 | 1.07, 1.03, 1.04 | 0.65, 0.64, 0.66 |
| additive S/N 3, 4 | 2.4 | +0.19 | 1.07, 1.03, 1.00 | 0.64, 0.67, 0.68 | 0.98, 1.02, 1.01 | +0.13 | 1.02, 1.03, 0.98 | 0.67, 0.67, 0.69 |
| additive S/N 3, 6 | 2.3 | +0.20 | 1.11, 1.05, 1.06 | 0.62, 0.64, 0.64 | 1.00, 1.01, 1.02 | +0.13 | 1.06, 1.03, 1.04 | 0.65, 0.65, 0.66 |
| 100 noisy frames, 4 | 8.5 | -0.04 | 1.09, 0.99, 1.05 | 0.64, 0.69, 0.66 | 0.94, 1.00, 0.98 | -0.01 | 1.01, 0.97, 1.01 | 0.68, 0.69, 0.68 |
| 100 noisy frames, 6 | 8.0 | -0.14 | 1.05, 1.00, 0.99 | 0.65, 0.68, 0.69 | 0.97, 1.00, 1.01 | -0.11 | 0.99, 0.97, 0.97 | 0.68, 0.70, 0.69 |
| 50 frames, jitter, 4 | 8.5 | +0.13 | 1.15, 1.04, 1.07 | 0.61, 0.66, 0.64 | 0.93, 0.98, 0.96 | +0.12 | 1.07, 1.02, 1.02 | 0.65, 0.67, 0.66 |
| 50 frames, jitter, 6 | 8.1 | -0.07 | 1.07, 1.02, 1.00 | 0.65, 0.67, 0.68 | 0.96, 0.98, 0.99 | -0.10 | 1.00, 1.00, 0.98 | 0.68, 0.67, 0.69 |
| 50 frames, jitter, unequal, 4 | 6.7 | +0.11 | 1.16, 1.04, 1.07 | 0.61, 0.66, 0.64 | 0.93, 0.99, 0.97 | +0.09 | 1.07, 1.02, 1.02 | 0.65, 0.67, 0.66 |
| 50 frames, jitter, unequal, 6 | 6.4 | -0.09 | 1.05, 1.04, 0.98 | 0.66, 0.66, 0.69 | 0.96, 1.00, 1.00 | -0.09 | 1.00, 1.03, 0.97 | 0.68, 0.66, 0.69 |
| flux ratio 0.90 (\|B\|), 4 | 2.8 | -0.05 | 1.10, 1.16, 1.16 | 0.63, 0.61, 0.61 | 1.02, 0.90, 0.88 | +0.03 | 1.07, 1.02, 1.01 | 0.65, 0.67, 0.67 |
| flux ratio 0.90 (\|B\|), 6 | 2.0 | -0.37 | 1.17, 1.23, 1.22 | 0.58, 0.58, 0.57 | 1.05, 0.89, 0.91 | -0.15 | 1.15, 1.05, 1.05 | 0.61, 0.66, 0.63 |
| flux ratio 0.90 (along), 4 | 2.7 | +0.01 | 1.09, 1.15, 1.16 | 0.64, 0.61, 0.61 | 1.03, 0.90, 0.88 | +0.03 | 1.06, 1.02, 1.01 | 0.65, 0.67, 0.68 |
| flux ratio 0.90 (along), 6 | 1.8 | -0.23 | 1.15, 1.23, 1.22 | 0.61, 0.58, 0.57 | 1.06, 0.89, 0.91 | -0.16 | 1.14, 1.04, 1.05 | 0.62, 0.66, 0.64 |
| flux ratio 0.90, fainter (\|B\|), 4 | 1.4 | -0.96 | 1.03, 1.14, 1.12 | 0.49, 0.62, 0.61 | 1.09, 0.96, 0.93 | -0.04 | 1.05, 1.01, 1.01 | 0.66, 0.68, 0.68 |
| flux ratio 0.90, fainter (\|B\|), 6 | 0.8 | -1.59 | 1.09, 1.20, 1.19 | 0.29, 0.59, 0.60 | 1.11, 0.93, 0.94 | -0.15 | 1.05, 1.01, 1.04 | 0.65, 0.68, 0.65 |
| flux ratio 0.90, fainter (along), 4 | 1.2 | -0.32 | 0.97, 1.11, 1.09 | 0.67, 0.63, 0.63 | 1.10, 0.95, 0.94 | -0.04 | 0.99, 1.00, 0.99 | 0.69, 0.68, 0.69 |
| flux ratio 0.90, fainter (along), 6 | 0.6 | -0.61 | 1.05, 1.17, 1.17 | 0.58, 0.61, 0.60 | 1.10, 0.93, 0.94 | -0.19 | 1.01, 0.99, 1.03 | 0.67, 0.69, 0.66 |
| flux ratio 0.98 (\|B\|), 4 | 0.8 | -2.22 | 1.16, 1.34, 1.19 | 0.14, 0.51, 0.59 | 1.31, 1.11, 0.89 | -0.03 | 1.21, 1.16, 1.03 | 0.59, 0.61, 0.67 |
| flux ratio 0.98 (\|B\|), 6 | 0.7 | -2.61 | 1.21, 1.33, 1.24 | 0.09, 0.53, 0.58 | 1.20, 0.96, 0.92 | -0.17 | 1.22, 1.15, 1.08 | 0.58, 0.62, 0.62 |
| flux ratio 0.98 (along), 4 | 0.5 | -0.36 | 1.04, 1.20, 1.17 | 0.63, 0.59, 0.60 | 1.19, 0.96, 0.89 | -0.00 | 1.05, 1.06, 1.01 | 0.66, 0.65, 0.67 |
| flux ratio 0.98 (along), 6 | 0.5 | -0.56 | 1.10, 1.26, 1.24 | 0.58, 0.57, 0.57 | 1.12, 0.92, 0.91 | -0.17 | 1.12, 1.07, 1.06 | 0.62, 0.65, 0.63 |

- **Away from zeros, polar is enough.** The free scale absorbs its bias on averaged jitter. The true scatter exceeds its quoted errors by up to 16 % with 4 telescopes and 11 % with 6, against 7 % for the plane.
  Position biases, at most 0.33, are the same for both forms and come from the shared draws.
- **Polar needs triangle correlations in `T3AMP`.** With independent amplitudes, the scatter with 6 telescopes exceeds the quoted errors by up to 29 % away from zeros and 43 % near them. With 4 telescopes independence is harmless away from zeros.
- **Near zeros polar fails**, by up to 2.6 quoted errors when T3AMPERR is the scatter of |B| and 0.6 when it is the scatter along the mean phase, with a position scatter 9 to 34 % above the quoted errors.
  Trouble starts where the lowest S/N of a bispectrum is about 2. √(m² + T3AMPERR²) is the root mean square of |B|, not its mean, and the scatter of |B| is itself too small at a zero.
- **The plane is unbiased everywhere here** (at most 0.19 in the flux ratio). Its worst widths, 1.21 and 1.22, are at flux ratio 0.98 with the scatter of |B|, because that error is too small.
- **The previous version fails too** with free scales at flux ratio 0.98: bias +1.5, and 65 % of fits did not converge. It took the across-error from the measured |B|, which is sometimes near zero by chance.
- **Complete fits** to 6 frames × 8 channels agree: with the plane every fit converged except 1 % at S/N 3. Started with a point source as the reference and refitted once, widths are 0.95 to 1.13 in three cases
  (additive S/N 3, and flux ratios 0.90 fainter and 0.98). Without the refit they are 0.6 to 1.4.
- Model axes, not in the table: unbiased, but widths 1.03 to 2.53, and 71 % of fits did not converge at flux ratio 0.98.

**Does it matter for real data?** Nulls are common on resolved discs, near-equal binaries and long baselines, and pipelines write those triangles. Dropping them by measured S/N would select on the noise.
- **Keck:** `keck-reduce` writes V² and closure phases, no T3AMP. The plane would help only if it also exported the calibrated complex averages, and only for sources with nulls on the ring. Not tested on Keck data.
- **Imaging:** no advantage shown. On a fine enough grid all forms reach the same image; the plane, with two or more refits, gives an image error of 0.33 to 0.35 against 0.30 to 0.32. Its gradient is defined
  where a model bispectrum is exactly zero; polar's is not, and polar returned NaN on the coarse grid.

## Evidence for the earlier versions, scale fixed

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

- **Binary** (flux ratio 0.25 and position), 4 telescopes, the first five rows: bias at most 0.11, widths 0.94 to 1.05.
- **Six telescopes**, binary, three noises (2,000 to 4,000 draws, Monte Carlo error 0.10 to 0.14): bias at most 0.19, widths 0.91 to 1.10.
- **q need not be known well.** From 0.1 to 1.2 the bias of the scale moves by at most 0.03 in the first five rows. Widths rise by 0.15 to 0.18, so too large a q quotes errors that are too small.

**Polar fails for the usual case, averaged jitter.** The mean of many frames has Gaussian noise in the plane, so |B| is raised by the scatter across the
phase as well. Polar corrects only for T3AMPERR. It is the best choice for single frames, which no pipeline examined here writes.

### Why the correlation is not allowed to follow the model

The first version had a bias of −0.98 ± 0.32 in the flux ratio (6 telescopes, additive noise, S/N 10). With 4,000 new draws it is real. Bias of the flux ratio in quoted errors, 240 frames × channels:

| Variant | 6 telescopes (±0.11) | 4 telescopes (±0.10) |
|---|---|---|
| Model axes | −0.14 | −0.06 |
| **R follows the model (first version)** | **−0.86** | −0.14 |
| The same, 100 complete fits instead of first order (±0.12) | −0.86 | −0.13 |
| q = 0.03 | −1.13 | −0.20 |
| q = 0.0067, the value simulated | −0.70 | −0.23 |
| Across-error from the true \|B\| | −0.86 | −0.12 |
| ln det C held at the truth | −0.35 | −0.09 |
| All of C held at the truth | −0.13 | −0.06 |
| **Only R held at the truth** | **−0.13** | −0.06 |
| **R updated from each fit, 100 complete fits started 10 errors away** | **−0.13** | not run |

The cause is R changing with the parameters, in χ² as well as in ln det C: the fit shifts the model to make R look more like the scatter in the data. It is not q or the first-order method.
The bias is a fixed fraction of the error per datum, so it grows as the square root of the number of channels.

For the version with only R held fixed, the reference must come from a fit. With one 0.1 off in flux ratio and 0.5 mas off in each coordinate (over 100 quoted errors), the position is biased by 0.7 and quoted errors are up to 1.2 times
too small. With a point source as reference the flux ratio is biased by −1.39. With all of C constant a wrong reference causes no such bias, only wrong quoted errors (widths up to 1.7).

### Phase calibration error

T3PHIERR often includes a calibration error, added in quadrature, that rotates the averaged bispectrum. Simulated as an independent random rotation of each triangle, frame and channel,
included in T3PHIERR: 4 telescopes, 440 frames averaged, S/N 26 to 28, phase noise 0.05 rad. A rotation by δ lowers the mean along the model by exp(−δ²/2).
Bias in quoted errors for 240 frames × channels (±0.12):

| Fitted | Rotation (rad) | PR 926 | Model axes | Polar | **Proposal** | Proposal, rotation known |
|---|---|---|---|---|---|---|
| Amplitude scale | 0 | +0.34 | −0.05 | +0.32 | **−0.05** | −0.05 |
| | 0.05 | +1.22 | −0.81 | +0.32 | **−0.86** | −0.05 |
| | 0.1 | +3.48 | −3.08 | +0.32 | **−3.29** | −0.05 |
| Binary, flux ratio | 0 | −0.29 | −0.03 | −0.29 | **−0.01** | −0.01 |
| | 0.05 | −0.90 | +0.55 | −0.26 | **+0.64** | +0.01 |
| | 0.1 | −2.54 | +2.22 | −0.25 | **+2.53** | +0.02 |
| Binary with a free scale per exposure | 0 | −0.06 | −0.06 | −0.06 | **−0.05** | −0.05 |
| | 0.05 | −0.01 | −0.03 | −0.02 | **−0.01** | −0.01 |
| | 0.1 | +0.03 | −0.03 | +0.00 | **−0.02** | −0.01 |

- **Without a free scale the proposal is biased**, about as much as model axes. Polar is nearly immune to rotation.
- **A free scale per exposure removes the bias in every form**, because the loss is the same for all triangles of a frame. The cost is a quoted error of the flux ratio 1.8 to 2.0 times larger, and
  of position 1.1 to 1.3 times. That is information the uncalibrated amplitude never held. A prior on the scale recovers part of it, but it must be wide enough to include exp(−δ²/2).
- With free scales, widths are 1.02 to 1.07 for the proposal and 1.05 to 1.18 for the others. Position biases are at most 0.23 in every case.
- **If the calibration term is known separately**, multiplying the model by exp(−δ²/2) also removes the bias. A reducer such as `keck-reduce` can supply it; an OIFITS file does not.
- **Not covered:** rotations that differ in size between triangles of a frame, which one scale cannot absorb, and rotations shared by channels. The bias would be the same for shared ones, but any likelihood that
  treats channels as independent would quote errors that are too small.

### The mean lowered by exp(−(T3PHIERR² − ρ²)/2): no

This is right for one frame: −0.08 instead of −13.8 with model axes. For averages it is wrong. T3PHIERR is then the error of the mean, about √n smaller than the jitter
of one frame, so the formula gives a loss about n times too small in the exponent: −84.4 instead of −85.7 where the loss was left in. Where the calibrator had already removed the loss,
it adds a bias (+1.15 instead of +0.11). It does correct a phase calibration error nearly in full, but only because that is a true rotation, and a file does not say which part of T3PHIERR is which.

The table's last row is the real danger. **Uncalibrated coherence loss biases every form by tens of errors**, and the file does not say how large it is.
Seeing that changes between star and calibrator does the same on a smaller scale. So the block needs a free amplitude scale per exposure before T3AMP is trusted on real data. Closure phases are not affected.

## Where the model passes through zero

With C constant, ln L is quadratic in B: gradients are finite, one triangle has no false minimum, and the density integrates to 1 exactly. The rest of this section tested the earlier version, scale fixed.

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

These proposal rows let R follow the model; with R from a first fit, coverage changes by at most 0.01.
With all three binary parameters free, widths are 0.99 to 1.15 for the proposal with R fixed, 1.05 to 1.40 for model axes, and up to 86 for PR 926. The proposal's worst case has S/N 0.6.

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

**Yes in principle: they are two approximations to one likelihood, and agree away from zeros.** If virgil 0.5.0 must carry only one, polar with a free scale is the smaller change and is right away from zeros;
the plane is right in both. Closure phases alone keep their present likelihood, which needs no T3AMP and is immune to amplitude calibration.
The separate `t3amp` correction is still worth having now. It is right for noisy frames, but not for averaged jitter: 1.2 errors of bias at 240 frames × channels and T3PHIERR 0.15.

## Images

The earlier failure was mostly the test, not the likelihood. The old probe fitted a 16 × 16 grid with pixels four times too coarse for the source, and no form fitted it well.

- **Grid that can hold the source** (16 × 16, 72 bispectra): all four forms reach the same loss from six starts, to 0.1. All use the full 3,000 steps, because entropy leaves nearly flat directions.
- **Grid that cannot** (8 × 8): every form, the proposal included, stops in different minima up to 1,000 or more apart. Model axes and polar also return NaN as the model crosses zero.
- Starting with errors ×10, then ×3, did not reliably help.

So: pixels fine enough for the longest baseline, several starts, L-BFGS on the full likelihood (C depends on the model, so least squares is not the likelihood), and a loss-based stopping rule.
A warning when χ² per datum stays far above 1 would have caught the probe. These were small prototype fits, with C following the model; virgil's own imaging was not rerun. With C constant, take it from the previous stage of the fit.

## Errors estimated from the same frames

Everything above gives the fit the true errors. Files have errors estimated from the scatter of the frames that were averaged, and **both routes are then biased**. Found by the
worker building the block (virgil PR 935, commit 232655ef). The prototype gives the same bias, and virgil's code at that commit gives it on the same draws
(100 fits: +0.53 ± 0.13 with free scales, +2.34 ± 0.12 with the scale fixed at 1), so it is not a fault of the build.

**Cause.** Products of noises make the triple product skewed along B, so the mean of the frames and their variance move together (correlation +0.51 in pure additive noise, −0.32 in
jitter). Low amplitudes get small errors and too much weight. Errors from *other* frames, just as noisy, give no bias, only error bars that are too small. T3PHIERR
adds no bias either; its noise costs coverage. The bias in quoted errors falls about as 1/√frames when each frame's noise stays the same: from 2.36 to 0.85 (scale 1) and from 0.51 to 0.23
(free) between 50 and 500 frames, less the bias with known errors. It is therefore not constant, as the worker's first numbers suggested. Adding channels makes it worse.

Bias of the flux ratio in quoted errors, then 68 % coverage. Free scales, prior width 0.5; 4 telescopes; 800 to 1500 fits, so ±0.02 to 0.06 and ±0.011 to 0.018:

| Case (short frames; exposures × channels) | Lowest S/N | Known errors | Same frames | Other frames | Same, smoothed | T3AMP route: known | same | smoothed |
|---|---|---|---|---|---|---|---|---|
| Additive (50; 4 × 20) | 3.2 | +0.07, 0.70 | **+0.58, 0.53** | +0.04, 0.58 | +0.13, 0.68 | +0.05, 0.67 | **+0.82, 0.51** | +0.01, 0.67 |
| the same, scale fixed at 1 | 3.2 | +0.05, 0.71 | **+2.41, 0.10** | +0.03, 0.62 | +0.27, 0.67 | | | |
| Additive (500; 4 × 20) | 10 | +0.06, 0.71 | +0.29, 0.69 | +0.06, 0.69 | +0.08, 0.69 | +0.05, 0.67 | +0.31, 0.64 | +0.04, 0.66 |
| the same, scale fixed at 1 | 10 | +0.03, 0.73 | **+0.88, 0.54** | +0.04, 0.72 | +0.11, 0.72 | | | |
| Additive (10; 4 × 20) | 3.3 | +0.07, 0.66 | **+1.02, 0.39** | +0.07, 0.44 | +0.17, 0.66 | +0.06, 0.64 | **+1.40, 0.34** | +0.17, 0.64 |
| Jitter 0.5 rad (50; 4 × 20) | 8.6 | +0.01, 0.69 | +0.24, 0.63 | +0.01, 0.64 | +0.05, 0.69 | +0.01, 0.65 | +0.31, 0.60 | +0.19, 0.66 |
| Flux ratio 0.9 (50; 4 × 20) | 0.4 | +0.00, 0.68 | **+0.47, 0.53** | +0.00, 0.57 | +0.02, 0.67 | −0.19, 0.64 | +0.17, 0.59 | −0.15, 0.63 |
| One channel (50; 24 × 1) | 3.3 | **+0.60, 0.61** | **+0.72, 0.48** | +0.52, 0.54 | **+0.66, 0.59** | **+0.59, 0.59** | **+1.02, 0.45** | **+0.60, 0.59** |

**Change 1: smooth the errors, for both routes.** For each triangle take σ_along² = T3AMPERR² and σ_across² = (|T3AMP|·T3PHIERR)², separately:

1. divide by the size of additive noise at the reference visibilities, Σ|V_b V_c|² + p Σ|V_b|² + p², which J already uses;
2. replace the ratio by (mean of its exposure) × (mean of its channel) × (mean of its triangle) / (overall mean)²;
3. multiply by the size again, and use |T3AMP|·T3PHIERR here in place of |B_ref|·T3PHIERR, because the noise of |T3AMP| then cancels.

The factors need no setting. They keep noise that differs between exposures, channels or telescopes, and follow the reference near a null. With true errors nothing is lost (coverage and error bars
unchanged; error bars 7 % larger at flux ratio 0.9). Simpler choices were tried and are worse: a mean over channels gives error bars 50 % too large at flux ratio 0.9, and one level
per exposure gives error bars 1.8 to 2.6 times too large when the band edges or one telescope are noisier. For `T3AMP` beside closure phases, the
reference is a first fit with the quoted errors, and T3PHIERR is the smoothed σ_across over the reference |B|.

**What stays a limit.** Smoothing needs several exposures or channels. The bias left is up to 0.17 with free scales and 4 × 20 data (0.19 for T3AMP), 0.47 with 10 frames and the scale fixed, and 0.48
with one channel and the scale fixed. Errors common to all channels (piston rather than independent jitter) give error bars too small
whatever is done here (coverage 0.45 with known errors): the model has no correlation between channels.

**Change 2: drop the log-determinant of the marginalized scale.** The one-channel row is biased with *known* errors too. Integrating each scale over N(1, 0.5²) leaves a factor of about 1/|model| per exposure,
which favours faint models, once per exposure. Leaving out −½ ln(1 + scale_sd² c), with c the whitened model squared, amounts to a prior flat in ln(scale). Bias then goes from +0.60 ± 0.02 to −0.00 ± 0.02 with known
errors and from +0.66 ± 0.03 to +0.04 ± 0.03 with smoothed ones (coverage 0.70), and nothing else changes in the other cases. The bias grows with the number of exposures: with 200 of
one channel it is +0.87 for a binary and +1.33 for a disk, and −0.04 and −0.03 without the determinant. Evidences then lack one term per scale that is
only nearly the same for all models of the same data: it varied by 0.04 to 0.06 in ln L per exposure between binaries of flux ratio 0 to 0.9 (found by the reviewer of virgil 38f5e0ce; reported, not checked here).
Over 100 exposures that could reach about 5 in ln L, so do not compare evidences of many exposures more finely than that.
`T3AMP` with scales under the same prior has the same bias (+0.59). virgil 0.5.0 has both changes in the bispectrum block and neither in `T3AMP`.

**The determinant is dropped because the prior is a loose one.** If the scales really scatter by the prior width, the determinant belongs there, and leaving it out favours bright models
([check](bispectrum_scale_prior.py); known errors, 1500 fits, so bias ± 0.03; bias and 68 % coverage of the flux ratio of a binary or the diameter of a disk):

| Exposures × channels | Prior width | Scatter of the scales | Binary: with ln det | without | Disk: with ln det | without |
|---|---|---|---|---|---|---|
| 24 × 1 | 0.5 | 0.05 | +0.29, 0.68 | −0.03, 0.68 | +0.42, 0.67 | −0.08, 0.70 |
| 24 × 1 | 0.5 | 0.2 | +0.25, 0.66 | −0.07, 0.67 | +0.34, 0.68 | −0.15, 0.69 |
| 24 × 1 | 0.2 | 0.2 | +0.05, 0.67 | −0.22, 0.66 | −0.01, 0.69 | **−0.42, 0.66** |
| 24 × 1 | 0.05 | 0.05 | +0.12, 0.69 | +0.03, 0.69 | +0.09, 0.68 | −0.04, 0.67 |
| 200 × 1 | 0.5 | 0.05 | **+0.87, 0.54** | −0.04, 0.68 | **+1.33, 0.35** | −0.03, 0.69 |
| 4 × 20 | 0.5 | 0.05 | +0.11, 0.69 | +0.08, 0.70 | −0.00, 0.70 | −0.03, 0.70 |

So keep the default of 0.5, and do not advise narrowing it to a scatter that is large and well known. Holding the variance of the scale at the reference model, which would make the determinant constant, was tried and is worse:
the fit is unstable when scales scatter by 0.2 (scatter up to 3.3 times the quoted error).

### Do virgil's gains and flux scales have this bias?

Measured with virgil main (4e08403a) on V² alone, or on correlated fluxes, with known errors: 4 telescopes, 24 frames, one channel, 1000 fits, S/N of 20 to 50 for V² = 1, a binary's flux ratio or a disk's diameter. Bias in quoted
errors (± 0.03 unless given), 68 % coverage; positive is fainter. The two numbers are the disk and the binary.

- **`with_flux_scale`: no.** Its template is normalized to a mean of 1, so the determinant does not see the amplitude. Bias at most 0.16, the same with and without the determinant.
- **`with_gains`, width stated correctly: the determinant is right.** With gains that follow virgil's linear model exactly, bias is at most 0.06 and coverage 0.68 to 0.70 at widths of 0.05 and 0.2, for either group. Without the determinant it is −0.4 to −3.3.
- **`with_gains`, width stated too large: yes, biased towards faint models.**

| Group | Stated width | True width | Bias | Coverage |
|---|---|---|---|---|
| telescope | 0.05 | 0 | +0.42, +0.33 | 0.63, 0.67 |
| telescope | 0.2 | 0.05 | +0.41, +0.38 | 0.61, 0.63 |
| baseline | 0.05 | 0 | +0.80, +0.61 | 0.73, 0.78 |
| baseline | 0.2 | 0.05 | **+3.29, +2.84** (± 0.01) | 0.00, 0.00 |

- **A second limit, not the determinant: gains on log \|V\| that are not small.** virgil's stated model multiplies V² by exp(2g), but marginalizes it to first order. With the width stated correctly:

| Group | Width | Bias | Coverage |
|---|---|---|---|
| telescope | 0.05 | −0.10 (± 0.04), −0.09 | 0.64, 0.68 |
| telescope | 0.2 | scatter at least 9 times the quoted error | 0.08, 0.11 |
| baseline | 0.05 | −0.47, −0.39 | 0.60, 0.63 |
| baseline | 0.1 | −0.99 (disk only) | 0.46 |
| baseline | 0.2 | −2.25, −2.16 (± 0.05) | 0.18, 0.21 |

The first order is described in `virgil.gains` as good for widths up to about 0.2. Here, where V² is the only information, it is not good at 0.1. Not tested: closure phases beside V², many channels, fitted widths, \|V\| rather than V².

## V² from the same frames

**Refuse by default, as now.** To first order |B|² is the product of three V², so bright T3AMP adds nothing to V² from the same frames. Counting both as independent makes the error of an
amplitude scale √2 too small for 4 telescopes with equal noise (arithmetic, not simulated). With V², fit V² and closure phases. J extends naturally to V² (derivative 2V), which would model the shared noise,
but V² and T3AMP are debiased and calibrated separately, so leave that for later. `vis="independent"` should go.

## To build, and to settle first

1. The block above, with q and a stored constant covariance; refusals for zero T3AMP or errors and for V²; no S/N cut. The docs must say that single frames with jitter are not covered, since a file does not show it. The block needs the model's visibilities, not only its bispectra.
2. A free amplitude scale per exposure, on by default.
3. One held-out study covering this block and the corrected `t3amp`: 4 and 6 telescopes, near-zero bispectra, averaged jitter, phase calibration errors with free scales, q wrong by a factor of 2, fitted error scales.

**Not tested:** bootstrap errors (MIRC-X uses 20 samples; [estimates from the same frames](#errors-estimated-from-the-same-frames) were), a likelihood with correlated channels, fitted error scales, free phases, real data, and virgil's own optimizer and sampler.
