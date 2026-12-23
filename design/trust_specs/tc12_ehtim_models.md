# TC12: the eht-imaging analytic-model worker

Written and committed before the test first ran. Node: `external_bridge.ehtim_models_worker`, which other checks use as a
reference for virgil (`tests/test_external_equivalents.py`) and nothing checked directly. virgil is not used.

## Expected values

With q = √(u² + v²) (u, v in wavelengths), sizes and offsets in radians, flux F0, the textbook transforms (mpmath, 30 digits):

| shape | parameters | V at x0 = y0 = 0 |
| --- | --- | --- |
| `disk` | diameter d | F0 · 2 J₁(a)/a, a = π d q |
| `ring` | diameter d | F0 · J₀(π d q) |
| `thick_ring` | diameter d, FWHM α | F0 · J₀(π d q) · exp(−(π α q)²/(4 ln 2)) |
| `circ_gauss` | FWHM w | F0 · exp(−(π w q)²/(4 ln 2)) |

At q = 0 every shape is F0. A source at (x0, y0) multiplies by exp(+2πi(u x0 + v y0)): x0 pairs with u, y0 with v. The plus sign
is eht-imaging's Fourier convention as pinned in `docs/method/ehtim.md` (the `add_*` docstrings do not state it). Sizes being a
diameter or a FWHM in radians is from the `add_*` docstrings of eht-imaging 1.3.2.

## Inputs

F0 = 2.7. Disk d = 9 mas, ring d = 7 mas, thick ring d = 8 mas and α = 1.7 mas, Gaussian FWHM 2.5 mas. Offset x0 = +1.3 mas,
y0 = −2.9 mas. 37 (u, v) pairs, unordered: 32 from a seeded generator in ±1.7e8, then (0, 0), two points on each axis
(both signs), all shuffled. One worker call per shape centred and one offset: 8 calls.

## Tolerance (set before running)

Per point, |V − expected| ≤ |F0| · ε · (32 + 8 (a + |φ|)), ε = 2.22e-16, a = π d q (the Bessel argument; 0 for the Gaussian),
φ = 2π(u x0 + v y0). 32 ε = 7e-15 covers SciPy's Bessel functions (Cephes states peak errors of a few 1e-16 for J₀ and J₁
on 0-30; a few ε more for other routines at these arguments), the Gaussian factor (z e^−z ≤ 0.37) and the products. 8 ε (a + |φ|)
covers roundoff in the Bessel argument (|J′| < 1) and in the phase. At the largest a and |φ| here this is below 3e-13.

## Checks

1. `test_amplitude_matches_textbook`: centred calls, signed values, per shape.
2. `test_offset_phase_matches_textbook`: offset calls, complex values, per shape.
3. `test_zero_spacing_order_and_length`: length of the output, F0 at (0, 0), point-by-point agreement in the input order.
4. `test_wrong_readings_are_rejected` (controls): diameter read as radius, FWHM read as σ, the opposite phase sign, and x0, y0
   exchanged each differ from the worker by more than 0.05 F0 somewhere, for every shape they apply to.

All values must be finite. No skips: without eht-imaging the checks fail.

## Not covered

eht-imaging's other models (elliptical, stretched, crescent, m-ring), polarisation, `Model.sample_uv`, several components in one
model, and which sky direction +x0 is (only its pairing with u).
