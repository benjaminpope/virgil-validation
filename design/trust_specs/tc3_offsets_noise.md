# TC3: `virgil.gains.offsets_noise`

The first version was written and committed before the test first ran against virgil. These parts came later:

- the corrected sizes under "Tolerances": after the first run;
- "Changes after review of the pull request": committed together with the test changes it lists;
- "The premises hold at any seed", with the file's errors, jitter and model steps under "Data": committed before the commit of
  the test change it describes;
- "The second file", "Changes after the second review" and the rewritten note on the fourth wrong version: committed before
  their tests first ran.

## Node

The closure-phase noise structure that closure-phase offsets are whitened with. With four or more telescopes it is the data's own
`cp_noise`, which is checked elsewhere. With three telescopes the data have none (`cp_noise is None`), and the function builds one.
That case is what this check is about.

## Expected values and where they come from

Three telescopes give one closure phase per frame and channel, φ = φ12 + φ23 − φ13, with independent errors σ. So:

- **Structure.** Every closure phase is its own group, the groups cover every closure phase once, the number of independent
  combinations is the number of closure phases, the correlation matrix is the identity, and whitening divides each residual by its
  own σ (up to a sign) and returns σ as its effective error.
- **Covariance.** With an offset of width τ common to the channels of a frame, the covariance of the closure phases is
  diag(σ²) + τ² on every pair of the same frame, and zero between frames. With independent offsets of width b on the three
  baselines of a frame, the added block is 3 b².
- **Likelihood.** Differences in log likelihood between models are those of the Gaussian density of the residuals with that
  covariance, marginalized over the offsets.
- **Selection.** All of the above holds for a subset of frames and of channels, whether the subset is taken before or after the
  offsets are added.
- **Four telescopes.** `offsets_noise(data) is data.cp_noise`. One assertion.

The covariance and the Gaussian density come from a reference written by a Sonnet subagent in an empty folder, from the reference
spec of the TC3 brief alone (NumPy and SciPy only). It has not seen virgil. The model closure phases are computed from
`crosscheck.sky` at the (u, v) in the file.

## Data

`crosscheck.simulate.observe`: three stations, four frames (two nights of two frames), five channels, so 20 closure phases.
Afterwards the file's `T3PHIERR` is set to 20 values evenly spaced from 0.8° to 2.5°, in a seeded order (so every phase has its
own error, and any two differ by 1.6e-3 rad), and `T3PHI` to the true closure phase plus bounded jitter, uniform within
±5e-5 rad. The models compared with the truth (diameter 1.5 mas, companion flux 0.05 at (6.00, −4.00) mas) are a flux of
0.05065 and a position of (6.01, −3.99) mas. Offsets: triangle τ = 0.05 rad, baseline b = 0.02 rad, both comparable with σ.

## The premises hold at any seed

Changed after review of the pull request: the first fixture had Gaussian jitter of 2 mrad and errors drawn at random, so a seed
sweep could break the two premises of the likelihood comparison. They are now bounded from the file's geometry alone. Write J for
the jitter (|J_i| ≤ 5e-5) and δ for a model's closure phases minus the truth's, which no seed changes.

1. **Small residuals.** A residual is J − δ, and max |δ| is below 1.5e-3, so no residual exceeds 1.6e-3, against the 6e-3 that
   the test asserts.
2. **Each difference is at least 100 times its tolerance.** The reference's difference is b = δᵀC⁻¹J − ½δᵀC⁻¹δ. By
   Cauchy–Schwarz, |b| ≥ r(½r − j) with r² = δᵀC⁻¹δ and j² = JᵀC⁻¹J, and the right side grows with r for r > j.
   - In each frame C = diag(σ²) + v 11ᵀ, with v = τ² or 3b², is at most σ_max² I + v 11ᵀ, so
     r² ≥ Σ_frames [Σ(δ − δ̄)²/σ_max² + n δ̄²/(σ_max² + n v)].
   - C is at least diag(σ²), so j² ≤ (5e-5)² Σ 1/σ² over the n largest of the 20 values of 1/σ².
   - The tolerance is at most (7/24) n [(max|δ| + 5e-5)⁴ + (5e-5)⁴]/σ_min² + 1e-10.

   Evaluated for both pairs of models, the four selections and both widths, the lower bound on |b| is at least 10 times
   100 × tolerance. The worst case is the flux pair on the selection of frames and channels, with the triangle width:
   |b| ≥ 1.25e-5 against a tolerance of 1.25e-8. The max |δ| in that tolerance is over the selected phases, as the test takes it;
   with max |δ| over all 20 phases the margin would be 2.5, not 10.

The steps are half those of the first fixture, not larger: b grows as the step squared and the tolerance as its fourth power.
These bounds do not cover how far a wrong version is from the reference. That is measured, at 20 seed offsets.

## Tolerances

- Structure: integers and booleans exactly; correlation and whitening to 1e-14 (a few rounding errors on a 1×1 factor).
- Covariance: 1e-12 of its largest entry (float64 sums of products).
- Log-likelihood differences: virgil documents a small-offset form, the sines of the residuals in the Gaussian and a periodic
  penalty (1 − cos Δ)/s with s ≥ σ. The covariance is at least diag(σ²), |sin Δ − Δ| ≤ |Δ|³/6 and 1 − cos Δ ≤ Δ²/2, so for n
  phases one model's log likelihood differs from the reference by at most (7/24) n max|Δ|⁴ / min σ². The tolerance for a
  difference between two models is the sum of their two bounds plus 1e-10 for rounding. The test asserts that each compared
  difference is at least 100 times its tolerance. (This file first guessed the sizes of the tolerance and the differences
  wrongly; the formula and the factor 100 have not changed.)
- The absolute normalization is not compared (virgil documents that with three telescopes it differs from data without offsets).

## Wrong versions that must be rejected

1. `offsets_noise` returns `None`.
2. All channels of a frame are one correlated group.
3. Two frames are merged.
4. Stations or wavelengths are lost, so that a later selection picks the wrong phases.

A note on the fourth, rewritten after the second review. The returned structure holds group indices and 1×1 factors, not
stations or wavelengths. virgil uses stations, frames and wavelengths only to pair a sample (a, b) with the sample (b, a) of the
same frame and wavelength, which is the first's negated phase. An `offsets_noise` that only *forgets* to pass them on changes no
likelihood for a three-telescope file with one instrument table and one closure phase per frame and channel, as both files here
are. One that passes *wrong* ones does, on a file with a baseline stored reversed: pairing a
sample with another frame's or another channel's puts closure phases that are independent into one group. The first file stores
every baseline forward, so it cannot tell. The second file can, and has a control for wrong frame labels and one for wrong
wavelength labels inside `offsets_noise`. The two earlier controls, labels lost in the data a later selection reads, stay.

## The second file

The first file with two edits. The V² rows of baseline (1, 3) are stored as (3, 1), with u and v negated, so the data hold both
(3, 1) from `OI_VIS2` and (1, 3) from the closing leg of `OI_T3`. Four closure phases are flagged, at (frame, channel) (0, 1),
(2, 0), (2, 3) and (3, 2), so the frames have 4, 5, 3 and 4 channels (the reviewer's pattern, which keeps the bounds below). Our
loader does not read flags, so the test reads which phases are flagged from the file and leaves them out on our side.

Every positive check of the first file is run on it too: structure and covariance of each selection, and the likelihood
differences, before and after the offsets are added. In addition, on this file:

- **Two offset widths, one model.** log L at width w₁ minus log L at width w₂, for the flux model, with the triangle width 0.05
  against 0.02 and the baseline width 0.02 against 0.008. This compares the offsets' log determinant, which differences between
  models cancel. Tolerance, derived before running: each log L is within (7/24) n max|Δ|⁴ / min σ² of the reference's by the
  argument under "Tolerances", which holds at any width since C is at least diag(σ²); so the tolerance is twice that bound plus
  1e-10. From the geometry alone the difference is at least 1.7 and the tolerance at most 2.7e-7.
- **Both widths at once.** Triangle 0.05 and baseline 0.02 together. The two offsets are independent, so their variances add:
  the reference is its closure-offset form with τ² + 3b². Covariance and likelihood differences between models.

The bounds of "The premises hold at any seed", recomputed for this file with its flagged phases left out of each selection and
with v = τ² + 3b² for both widths, give a lower bound on |b| of at least 12 times 100 × tolerance.

## Changes after review of the pull request

- The four-telescope identity compares virgil with itself, so its root is `self-consistency`, not `mathematics`.
- The reference's own checks and its imports are now a `reference` test, so that they run on every pull request.
- The two controls for the fourth wrong version are unchanged; their docstrings now say that they change the data, not
  `offsets_noise`.
- The headline of the likelihood comparison is the larger, over the two pairs of models, of error divided by tolerance.
- With offsets added, the structure and covariance are also read from the data's own `cp_noise` and `phase_offsets`, so that
  selecting after adding the offsets checks the objects virgil subsets.

## Changes after the second review

- The second file, the checks on it and its two controls, as above.
- The reference's Monte Carlo self-checks ask for |z| < 5, which can fail by chance, about 3e-5 per seed. Its docstring says so;
  the reference is unchanged.
- Not tested: `scale_penalty=False`.
