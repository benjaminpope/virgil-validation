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
