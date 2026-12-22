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
Afterwards the file's `T3PHIERR` is set to errors drawn between 0.8° and 2.5° (different for every phase), and `T3PHI` to the true
closure phase plus jitter of about 2 mrad, so that residuals have parts that are and are not common to a frame's channels.
Offsets: triangle τ = 0.05 rad, baseline b = 0.02 rad, both comparable with σ.

## Tolerances

- Structure: integers and booleans exactly; correlation and whitening to 1e-14 (a few rounding errors on a 1×1 factor).
- Covariance: 1e-12 of its largest entry (float64 sums of products).
- Log-likelihood differences: virgil documents a small-offset form, the sines of the residuals in the Gaussian and a periodic
  penalty (1 − cos Δ)/s with s ≥ σ. The covariance is at least diag(σ²), |sin Δ − Δ| ≤ |Δ|³/6 and 1 − cos Δ ≤ Δ²/2, so for n
  phases one model's log likelihood differs from the reference by at most (7/24) n max|Δ|⁴ / min σ². The tolerance for a
  difference between two models is the sum of their two bounds plus 1e-10 for rounding. The test asserts that each compared
  difference is at least 100 times its tolerance. (Corrected after the first run: this file first guessed the tolerance at 1e-6 or
  less and the differences at 0.01 to 1. The formula and the factor 100 are unchanged; the measured values are tolerances of 6e-7 to
  3e-5, differences of 1e-3 to 8e-3, and virgil within 2e-9 to 6e-8 of the reference.)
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
