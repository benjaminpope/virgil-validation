# TC3: `virgil.gains.offsets_noise`

Written and committed before the test first ran against virgil.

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
   |b| ≥ 1.25e-5 against a tolerance of 1.25e-8.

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

A note on the fourth, from the definitions and before any run. The returned structure holds group indices and 1×1 factors, not
stations or wavelengths. virgil uses those two only to alias a baseline stored in reverse, and with one closure phase per frame
and channel there is nothing to alias into another group. So an `offsets_noise` that only forgets to pass them on should give the
same likelihood for every three-telescope file, and no data can reject it. What can be rejected is the loss itself in the data
that the later selection reads: wavelength labels scrambled within each frame (the selection then keeps other phases), and station
labels that differ between channels (the triangle offset then stops being common to a frame's channels). These two are the
controls for the fourth version.

## Changes after review of the pull request

- The four-telescope identity compares virgil with itself, so its root is `self-consistency`, not `mathematics`.
- The reference's own checks and its imports are now a `reference` test, so that they run on every pull request.
- The two controls for the fourth wrong version are unchanged; their docstrings now say that they change the data, not
  `offsets_noise`.
- The headline of the likelihood comparison is the larger, over the two pairs of models, of error divided by tolerance.
- With offsets added, the structure and covariance are also read from the data's own `cp_noise` and `phase_offsets`, so that
  selecting after adding the offsets checks the objects virgil subsets.
