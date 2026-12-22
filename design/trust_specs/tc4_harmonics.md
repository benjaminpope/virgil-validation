# TC4: ten `virgil.harmonics` nodes

Written and committed before the test first ran against virgil. These checks were chosen after VR-1's first look, aimed at nodes
the trust graph showed as unverified.

## Nodes

`reflection_coefficients`, `step_up`, `step_down`, `latents_from_reflection`, `image_harmonics_from_h`, `linear_from_image`,
`image_from_linear`, `von_mises_image_harmonics`, `auto_von_mises_degree`, `spectral_factor` (all in `virgil.harmonics`). One check
per node, in `tests/test_harmonics_recursions.py`. Conventions (argument order, shapes, defaults, what is refused) are taken from
virgil's docstrings and `docs/api/harmonics.md`.

## Expected values and where they come from

A reference written by a Sonnet subagent in an empty folder, from the reference spec of the TC4 brief (NumPy and SciPy only). It
has not seen virgil. It works from the definitions: elementary functions for k = w tanh|w|/|w| and its inverse; the Levinson order
update for h, and two routes back to k (step-down, and the Toeplitz normal equations of the autocorrelation); quadrature in θ for
I_m of |h|²/Σ|h_j|²; `scipy.special.ive` for the von Mises harmonics; `numpy.roots` for the spectral factor. The message that
started the subagent added to the spec only how accurate the functions had to be (degrees 20 or more, |w| up to about 5, a root at
|z| = 1.01, κ to 200, tol to 1e-10) and where to work; one later message corrected a mistake of ours on which autocorrelation the
normal equations use. The file is `tests/_harmonics_reference.py`, unchanged.

Inputs: random complex values from a seeded generator, degrees M = 1, 2, 5 and 20, and a trailing batch shape for the functions
whose documentation allows one (not `step_down` or `spectral_factor`, which take one polynomial or profile).

| node | compared | inputs beyond the random ones |
|---|---|---|
| `reflection_coefficients` | k against the reference; k = 0 and dk/dw = 1, i at w = 0 (from k = w(1 − \|w\|²/3 + …)) | \|w\| = 0, 1e-12, 1e-8, 1e-4, 0.0099, 0.0101, 0.1, 5 |
| `latents_from_reflection` | w against the reference | \|k\| = 0, 1e-13, 1e-11, 1e-6, tanh 3 |
| `step_up` | h against the reference | |
| `step_down` | k against the reference's step-down and Toeplitz routes, and against the k that made h | h_0 ≠ 1; a root at \|z\| = 1.01; clipping |
| `image_harmonics_from_h` | I_m against the reference's quadrature | h_0 ≠ 1; a root at \|z\| = 1.01 |
| `linear_from_image` | (c, s) against the reference | |
| `image_from_linear` | I_m against the reference; I_0 = 1 | |
| `von_mises_image_harmonics` | I_m against the Bessel ratios; the dropped power against the same ratios summed to high order | κ = 0, 1e-3, 0.5, 1, 5, 20, 50, 200; θ0 of both signs and beyond 2π |
| `auto_von_mises_degree` | the degree against the reference's | several κ at once; the cap; tol = 1e-3, 1e-6 (default), 1e-9 |
| `spectral_factor` | h against the reference's roots and against the h that made the image | a root at \|z\| = 1.01; I_0 ≠ 1; a degree higher than the true one; refusals |

Documented behaviour checked with them:

- `spectral_factor` raises `ValueError` for a profile that is negative somewhere (minimum −0.2 and −1e-3 of the mean) and for
  I_0 = 0 or I_0 < 0.
- `step_down` sets `clipped` when \|k_j\| > 1 − 1e-6 (a root on or inside the circle) and returns that k_j with modulus 1 − 1e-6
  and its phase kept; otherwise `clipped` is false.
- `auto_von_mises_degree` warns when the cap truncates and returns the cap; it does not warn otherwise. At κ = 0 the expected
  degree is 1, the signature's default `minimum`.
- The dropped power is not compared at κ = 0, where its documented formula is 0/0.

Round trips (step-up then step-down, and so on) are asserted after the comparison with the reference, as extra evidence only.

## Tolerances

- `reflection_coefficients`: 1e-12 relative to \|k\|. Elementary functions in float64; virgil documents a series for small \|w\|,
  which must not cost more than this.
- `latents_from_reflection`: 1e-12 relative to \|w\|. The slope dw/dk = 1/(1 − \|k\|²) is at most about 100 here, times rounding.
- `step_up`: 1e-12 of Σ\|h_j\| (rounding over at most 20 orders).
- `step_down`: 1e-15 × Π(1 + \|k_j\|)/(1 − \|k_j\|), at least 1e-12. The backward recursion divides by 1 − \|k_j\|² at every order,
  so this product is how much a rounding error in h can grow. Random k have \|k\| ≤ 0.6.
- `image_harmonics_from_h`: 1e-12 (\|I_m\| ≤ 1; the quadrature of a trigonometric polynomial is exact).
- `linear_from_image`, `image_from_linear`: 1e-14 of the largest value (a factor of 2 and a sign).
- `von_mises_image_harmonics`: 1e-12 in I_m and in the dropped power, with `n_fft` = 512 (the documented aliasing error
  I_{512−m}/I_0 is below 1e-100 for m ≤ 100 at κ = 200).
- `auto_von_mises_degree`: exact. The test asserts that no |I_m|/I_0 of an input lies within 1e-6 (relative) of tol, so rounding
  cannot move the answer.
- `spectral_factor`: 1e-8 of the largest \|h_j\|. Both sides find roots of a polynomial of degree up to 40; near the unit circle a
  pair of roots z, 1/z̄ is close and rounding is amplified.

## Wrong versions that must be rejected

Each is put in place of the node's function, and the same check must fail.

| wrong version | nodes it is tried on |
|---|---|
| a missing complex conjugate | `step_up`, `step_down`, `image_harmonics_from_h` |
| the sign of the sine coefficient | `linear_from_image`, `image_from_linear` |
| harmonics off by one order | `image_harmonics_from_h`, `linear_from_image`, `image_from_linear`, `von_mises_image_harmonics`, `auto_von_mises_degree` |
| a missing factor 2 in the linear form | `linear_from_image`, `image_from_linear` |
| roots taken inside the unit circle | `spectral_factor` |
| exp(+imθ0) | `von_mises_image_harmonics` |

`reflection_coefficients` and `latents_from_reflection` have no named wrong version: none of the six can occur in a real map of
one complex number onto another (there is no conjugate, order or coefficient pairing in k = w tanh\|w\|/\|w\| to get wrong).
*[Wrong: conj(k) is a missing conjugate. See the last section.]*

## Changes after review of the pull request, and for the seed rule

Added after the first run against virgil. Everything above is as committed before it, apart from one marked correction. VR-1 reruns every test that builds a
random generator at 20 seed offsets nobody chooses, so the file has to pass at any seed; a study over many seeds and two
reviews of the pull request led to these changes. No tolerance and no random input changed.

- **Reference.** `h_from_I` rejected some valid profiles whose top I_m are zero or at rounding level (its final root test
  divided by the top coefficient, about 1e-34). Its writer was sent that objection, with a reproduction built from the
  reference's own functions and the test's inputs, and no virgil code or output. Its new version is copied unchanged; it also
  changes the root test of `k_from_h_toeplitz` in the same way. The writer's own self-check
  (`python tests/_harmonics_reference.py`) passes with its fixed seeds but failed at 2 of 4 other seeds tried, so the suite
  does not run it.
- **`step_down`.** The reference's Toeplitz route is compared only where its docstring says it applies (every root more than
  about 1e-5 outside the circle; the test asks for 2e-5). In 5 of 2000 seeds, random |k| ≤ 0.6 at degree 20 came closer and
  the route raised. The comparisons with the reference's step-down and with the k that made h always run.
- **Reference test.** The reference against closed forms and quadrature at fixed inputs, and its imports (NumPy and SciPy
  only), with `kind="reference"`.
- **Controls.** Each must fail on a comparison of values or of degrees, not on any assertion. Their markers carry literal node
  names, and the controls on fixed inputs are a separate test.
- **`von_mises_image_harmonics`.** The dropped power must be finite at κ = 0.

A review suggested smaller |k| and better separated roots at degree 20, and a separate tolerance for the Toeplitz route. The
inputs are kept, because smaller |k| would test easier polynomials and the measured rate below is small; inside its domain the
Toeplitz route stays within the `step_down` tolerance with room to spare (largest error over tolerance at degree 20: 0.0015).

## Seeds

Premises that hold by construction:

- `reflection_coefficients`: |w| ≤ 5 and a relative tolerance; the errors are rounding and the series below |w| = 0.01, whose
  next term is about 5e-14.
- `latents_from_reflection`: |w| ≤ 3, so |k| ≤ tanh 3 < 1 and dw/dk ≤ cosh² 3 ≈ 101; times rounding, about 1e-14.
- `linear_from_image`, `image_from_linear`: a factor of 2 and a sign.
- `image_harmonics_from_h`: |I_m| ≤ 1 for any h ≠ 0, so the errors are rounding only.
- `step_down` clipping: the top coefficient is set, not drawn, and lies above 1 − clip.
- `von_mises_image_harmonics`, `auto_von_mises_degree`, the reference test: no random input.

Statistical margins: `step_up`, `step_down` and `spectral_factor`. Their tolerances are not proven bounds for every draw (with
all phases aligned, Π(1 + |k|)/(1 − |k|) reaches 4^20 at degree 20).

- `step_up` and `step_down`: the test's own check functions were run with their seeds replaced as the sweep replaces them (seed
  XOR a hash, source `tc4-margin`), 2000 seeds each: no failure, so each fails by chance at fewer than 1.5e-3 of seeds (95%
  confidence). The largest error over tolerance was 2.4e-4 and 0.075.
- `spectral_factor` at degree 20 **does fail by chance**. The second review measured 2 of 48,042 seeds over the 1e-8 tolerance,
  by at most 1.94 times: about 4e-5 per seed, about 0.1% over the 20 offsets of a sweep. It comes from ill-conditioning (the
  review found the error at most 6.3 times machine epsilon times the condition number over 9,552 polynomials), not from a fault
  in virgil. One of the two, `VV_SEED_SOURCE=rev-c VV_SEED_OFFSET=1326`, was reproduced here: virgil's factor is 1.94 times the
  tolerance from the h that made the image, and 2.11 times from the reference's. The tolerance is unchanged; loosening it needs
  Ben's agreement. (The first version of this section gave only a bound from 2000 seeds with no failure.)

The controls on random inputs rejected their wrong version at all of 300 seeds.

## Cases added after the second review

A second review of the pull request (Opus, 2026-12-22) found that broken copies of virgil pass these tests. Every gap and extra
case below came from that review, and **the reviewer had already seen virgil 0.4.2 pass its own version of them**, so they are
not blind predictions: they pin behaviour that the first version left open. This section was committed before the new tests
first ran. Expected values are closed forms or the reference's, never virgil's. No existing input or tolerance changes, and
every new input is fixed.

| added to | case and expected value | tolerance | what passed before |
|---|---|---|---|
| `reflection_coefficients` | reverse-mode derivatives of Re k and Im k at w = 0: the identity matrix | 1e-15 | a square root that gives a NaN gradient |
| `step_down` | \|k_1\| = 1.3 with \|k_j\| = 0.3 above it, degrees 2, 5, 20: k_1 comes back with modulus 1 − 1e-6 and its phase, every other k_j unchanged, `clipped` true | 1e-15 × Π(1 + \|k_j\|)/\|1 − \|k_j\|\|, at least 1e-12 | clipping at the top order only |
| `step_down` | without `clip`: \|k\| = 1 − 1e-5 unchanged and not flagged; 1 − 1e-7 flagged, modulus 1 − 1e-6 | 1e-12 | a default `clip` of 1e-3 or 1e-9 |
| `spectral_factor` | [1, 0.5(1 + 5e-7)] accepted (minimum −5e-7; the factor is not compared, as the profile touches zero); [1, 0.5(1 + 2e-6)] refused | | `negative_tol` of 0 or 5e-4, or its sign flipped |
| `spectral_factor` | I_m = −0.06 (1 − m/21) e^{−0.4im}, m = 1 … 20, refused: the profile is 1.06 − 0.06 F(θ − 0.4) with F the Fejér kernel, peak 21, so its minimum is −0.2 | | a test grid of 8 points |
| `spectral_factor` | von Mises harmonics I_0 … I_10 at κ = 1, θ0 = 0.7 (I_10 about 3e-10); h_j = (κ e^{−iθ0}/2)^j / j!, because exp[κ cos(θ − θ0)] = \|exp(κ e^{−iθ0} e^{iθ}/2)\|² | 1e-8 (the truncation moves h by about 1e-11) | top harmonics trimmed below 1e-6 or 1e-3 |
| `von_mises_image_harmonics` | κ = 2000 on 512 points and κ = 1e4 on 2056 points, degree 100: the Bessel ratios | 1e-12 | no −1 in the exponent; `n_fft` ignored |
| `latents_from_reflection` | \|k\| = 1e-4, 0.0099, 0.0101, 0.1: the reference's w | 1e-12 relative | \|k\| below 1e-2 returned unchanged |
| `auto_von_mises_degree` | `minimum=7` at κ = 0.5 gives 7 (the reference's degree is below 7); `minimum=2` at κ = 5 gives the reference's degree; κ = 3e5 with `cap=None` gives the reference's degree, about 2900 | exact | `minimum` ignored; the grid never enlarged |

**Correction: two more wrong versions.** The text above says that none of the six mistakes can occur in
`reflection_coefficients` or `latents_from_reflection`. That is wrong: conj(k) is a missing conjugate. conj(k), and tanh (or
artanh) applied to the real and imaginary parts separately, are added as controls on both. They use the checks' random inputs,
and differ from the right function unless every phase drawn is real (conj) or on an axis (parts), which has probability zero,
so they are rejected at any seed.
