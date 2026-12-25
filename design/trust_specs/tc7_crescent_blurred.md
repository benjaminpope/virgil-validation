# TC7: `virgil.models.Crescent` and `virgil.models.Blurred`

Written and committed before the test first ran against virgil. These checks were chosen after VR-1's first look, aimed at nodes
the trust graph showed as unverified.

One module, `tests/test_crescent_blurred.py`, with separate checks for the two nodes. Roots: mathematics. No test builds a random
generator: every input is fixed, so there is nothing to sweep over seeds.

## Expected values and where they come from

`tests/_crescent_reference.py` is written by a Sonnet subagent in an empty folder from the reference spec of the TC7 brief
(NumPy and SciPy only). It has not seen virgil. It integrates the brightness over each disk by quadrature and states its error;
its self-checks compare with closed forms.

### Mapping to virgil's conventions

virgil's `docs/conventions.md`, "Baselines and the Fourier sign": V = ∬ I exp[−2πi(ux + vy)] dx dy / ∬ I dx dy, "with x = `dra`
and y = `ddec` in radians and u, v in cycles per radian", and models take u, v and the wavelength in metres. A source offset to
(dra, ddec) has the factor exp[−2πi(u·dra + v·ddec)]. "Sky coordinates and images": `dra` is positive East, `ddec` positive
North, position angle runs from North through East, and `render` puts row 0 at the top (North) and column 0 on the left (East).
The `Crescent` docstring: `pa` is the "position angle of the bright (thick) side in degrees, North to East".

So the reference's n is virgil's `pa` unchanged, and

    V_virgil(u, v, λ) = V_ref(u/λ, v/λ) · exp[−2πi (u·dra + v·ddec)/λ]   (dra, ddec in radians).

The disks, the displacement e(R − r) and the slash 1 − f/2 + f·x/(2R) are stated in the same words in the docstring and in
`docs/api/models/notes.md`, "Crescent" (R = `r_out`, r = `r_in`, e = `ecc`, f = `fade`).

## `virgil.models.Crescent`

R = 10 mas. Baselines: |q| such that z = 2π|q|R is 0, 0.5, 2, 3.83, 5.5, 7.02, 10, 17 and 25 (past the second null of the
uniform disk, z = 7.02), at seven azimuths, evaluated at 1.65 and 2.2 µm in turn. Cases: uniform ring (`ecc` = `fade` = 0);
filled disk (`r_in` = 0); `ecc` = 1; `fade` = 1; general shapes at `pa` 35°, 125°, 215° and 305°; one with `dra`, `ddec` and a
`flux` other than 1.

- **Visibility.** Complex values against the reference. Tolerance 1e-8 in |ΔV|: the reference's quadrature is good to 1e-10 or
  better and float64 arithmetic to about 1e-13, so a larger difference is not the reference's. A crescent wrong in any of the ways
  below differs by more than 1e-2.
- **Zero baseline.** V = 1 to 1e-12.
- **Brightness centroid from the phase.** At z = 1e-3 the phase is −2πq·c, with c the centroid (first order in q; the next term
  is of relative order z², about 1e-6 of c ≲ 3 mas). The centroid from virgil's phase must match the reference's to 1e-4 mas, and
  for each quadrant case its East and North signs must be those of sin `pa` and cos `pa`.
- **Brightness centroid from `render`** (independent of the phase sign). 512² pixels over 25 mas (h = 0.049 mas), the four
  quadrant cases. Same signs, and the reference's centroid to 0.05 mas (about one pixel: a hard-edged disk drawn on pixel
  centres).
- **Refusals** (docstring: "0 <= r_in < r_out", `ecc` and `fade` "in [0, 1]"): `ValueError` for `r_in` = `r_out`, `r_in` >
  `r_out`, `r_in` < 0, and `ecc` and `fade` just outside each end of [0, 1]; `is_physical()` false for the same values put in
  with `.set`.

**Wrong versions** (the visibility check must reject each). Each is the test's own quadrature of a brightness with one thing
changed; with nothing changed it must match the reference to 1e-9, so that each differs from the truth only by its own change.

1. inner disk displaced towards the bright side;
2. slash of the wrong sign;
3. slash scaled by R instead of 2R;
4. the inner disk's slash measured from its own centre;
5. `pa` measured North to West;
6. displacement e·R instead of e(R − r).

## `virgil.models.Blurred`

**Expected value** (mathematics, the convolution theorem): the visibility of the unblurred source times the transform of a
unit-flux circular Gaussian of the stated FWHM, from the reference.

- A centred uniform disk, an offset uniform disk, an offset crescent, a two-component `System`, and wrappers of a wrapper
  (`Blurred(Rotated(·))`, `Rotated(Blurred(·))`, `Blurred(Blurred(·))`), at FWHM 0.3, 1.5 and 4 mas. Tolerance 1e-8 (as above).
  Here the unblurred values are virgil's own: the check is of the blur.
- A blurred point source, centred and offset, against the closed form exp[−(πw|q|)²/(4 ln 2)]·exp(−2πiq·d), with no virgil value
  on the expected side. Tolerance 1e-12.
- `fwhm` = 0 gives the source's visibilities to 1e-14.
- `Blurred(Blurred(s, a), b)` equals `Blurred(s, √(a² + b²))` to 1e-12.
- **`render`.** A blurred uniform disk, centred and offset, has the exact continuum brightness P(|p + σZ| < R) (a noncentral χ²
  cumulative distribution, two degrees of freedom; σ = w/(2√(2 ln 2))) divided by πR². 800² pixels over 40 mas (h = 0.05 mas),
  R = 3 mas, w = 4 mas. Compared more than 3w from every edge of the field, after scaling `render`'s unit sum by 1/h². Tolerance
  h/σ = 0.029 of the peak expected brightness: the drawn disk has a hard edge sampled at pixel centres, so it differs from the
  true disk in a band about h wide, and the Gaussian averages that band over a length of order σ.
- Wrapping an `Image` or a `LinearImage` that has `blur_fwhm_mas` set warns (`UserWarning`); wrapping one without does not.
- `fwhm` < 0 raises `ValueError`.

**Wrong versions** (the visibility checks must reject each): the FWHM used as the standard deviation; the taper applied twice;
the Gaussian centred on the source's offset, which adds the phase of that offset a second time. The first two must also be
rejected by the `render` comparison.

## Changes after the first run: an independent review

The first version passed at both virgil commits, with a largest `render` error of 3.0e-4 of the peak. An Opus 5.6 review of it
then named wrong versions that would still pass: the taper missing from `model_on_grid`; a wrapper that reports unit weight
inside a `System`; a `render` shifted by a pixel or 3 % too wide; a `render` without zero padding; a `Crescent` image with a hole
2 % too large. The text below was committed after that review and before the new checks first ran. The tolerance of the `render`
comparison is tightened; no other tolerance, expected value or input above changes.

### `Blurred`

- **`model_on_grid`** (`OIData` calls it for data on a uv lattice). `Blurred(s, w).model_on_grid(u, v, λ, None)` passes the same
  check as `model`, for every source above, whose own `model_on_grid` is its `model`. Wrong version: the taper left out.
- **Weight inside a `System`.** `System(star=PointSource(), d=Blurred(UniformDisk(flux=0.5, ...), w))` against
  (1 + 0.5 D G)/1.5, with D = 2J₁(x)/x · exp(−2πiq·d), x = πθ|q|, and G the Gaussian's transform, all worked out in the test.
  Tolerance 1e-8. Wrong version: the disk weighted by 1.
- **Bandwidth smearing** (`smeared_model`). A blurred offset point source in a `System`: the blur multiplies the point's smeared
  phasor, G · exp(−2πiq·d) · sinc(π Δλ (u·d)/λ²), with the boxcar envelope of virgil's `smeared_model` docstring and Δλ = 0.3 µm.
  Tolerance 1e-10. Wrong version: the taper left out. virgil's documentation lists the models that smearing supports and does not
  name `Blurred`; the expected value is that of the convolution.
- **`is_physical`** is false for `fwhm` < 0 put in with `.set`, and for a blurred source that is itself unphysical.
- **`render`, tolerance.** It replaces h/σ. A disk drawn on pixel centres differs from the true disk only in the cells its edge
  crosses, by (indicator at the centre − covered fraction), taken as uniform on [−1/2, 1/2] (variance 1/12). An arc R dθ crosses
  (|cos θ| + |sin θ|) R dθ / h cells. After the blur and the unit-sum normalization, with g the Gaussian's density, B the
  expected brightness and A = πR², the standard deviation of the error at p is

      s(p) = (h^{3/2}/A) · √[ (R/12) ∮ (|cos θ| + |sin θ|) (g(p − R e_θ) − B(p))² dθ ].

  Both disks are centred on a pixel corner, where the lattice's eight symmetries repeat each boundary cell's error up to eight
  times, so s is multiplied by √8. The tolerance is 3√8 max s(p), as a fraction of the peak, plus h²/(12σ²) for the midpoint
  rule on the cells inside: 3.2e-3 here. It is a three-standard-deviation estimate, not a rigorous bound (that is
  4h/(πR) = 2e-2, with every cell wrong the same way).
  Added wrong versions: the image shifted East, and North, by one pixel; the FWHM 3 % too large.
- **No wrap-around.** A disk of 6 mas diameter at (17, 17) mas, blurred by 4 mas, in the 40 mas field: the strips x < −14 and
  y < −14 mas, at least 16σ from the disk, hold less than 1e-10 of the peak pixel (FFT round-off is about 1e-16). Wrong version:
  the unblurred image convolved circularly by the test, with no zero padding.

### `Crescent`

- **The image, pixel by pixel.** `render` against `reference.brightness` at the pixel centres, both at unit sum, for every case
  above: 512² pixels over 48 mas. Tolerance 1e-12 of the peak (float64 roundoff; no pixel centre is within 1e-9 mas of an edge,
  which the test asserts). Wrong version: the inner radius 2 % too large, at the four quadrant cases.

## Changes after the pull-request review

Four further gaps, found by the automated review of the first version; committed before the added checks first ran.

- **The `Crescent` flux** of the offset case is invisible in a single component, whose V is normalized. It is now checked in
  `System(star=PointSource(), ring=crescent)` against (2.5 V_ref exp(−2πiq·d) + 1)/3.5, tolerance 1e-8. Wrong version: the
  crescent weighted by 1.
- **Where `Crescent.render` puts its origin.** The centroid tolerance (0.05 mas) is as large as a 512² pixel over 25 mas; the
  pixel-by-pixel comparison above pins the geometry. Added wrong version of that comparison: shifted East by half a pixel.
- **Two widths in quadrature** compared virgil with virgil, and holds for any Gaussian scale. `Blurred(Blurred(s, 1.5), 4.0)`
  is now compared with `s` times the reference's Gaussian at the quadrature sum of the widths, tolerance 1e-8.

## Not covered

`Blurred.model_on_grid` with a lattice (`Image` sources); smearing through `OIData`; gradients; time-dependent sources; the
accuracy of `Crescent` at z beyond 25.

Change of labels, after the runs (no check, value or limit changed): the tests of refused shapes and widths, of the double-blur warning and of `is_physical` have the root `self-consistency`. They check documented behaviour; every numerical check keeps `mathematics`.
