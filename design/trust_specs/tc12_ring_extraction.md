# TC12: the ring-feature extractor

Written and committed before the test first ran. Node: `crosscheck.ring_extraction` (`ring_features`, `ring_image`), whose only
checks sit in a file that imports `virgil_bridge`. `tests/test_ring_extraction_direct.py` imports neither that bridge, the
pre-registration module nor virgil.

The test makes its own images: I = exp(−(r − R)²/2σ²) (1 + a cos(θ − pa)), r and θ = atan2(East, North) about (East, North),
row 0 North, column 0 East, each pixel the mean over 8 × 8 midpoint sub-samples (the `ring_image` docstring). Pixel h = 225/64 μas.

## Expected values

**`ring_image`** equals that generator to 1e-12 (roundoff: the same sample points).

**Centre, diameter, pa, asymmetry** on five rings (pa in all four quadrants, East ≠ North): 2R, pa, a/2, the offsets. The radial
and azimuthal factors separate, so r_pk = R and every radius has A = a/2. Tolerances as `tests/test_m87_rings.py`: 0.25 h,
1°, 0.01, 0.25 h.

**Sampling.** Pixel averaging (variance h²/12) and bilinear sampling (on average h²/6) broaden the radial profile to
σe² = σ² + h²/4, and lower a ring's peak to σ/σe.

**Width** (eq 6), a = 0: FWHM of I − I_floor, I_floor the brightness at 2R.
- Ring on a pedestal b = 0.5 everywhere (R = 21, σ = 5): I_floor = b and W = 2.3548 σe. (Without subtraction the half level
  gives 2σe √(2 ln(2/(1 − b σe/σ))), 1.8 pixels wider.) Tolerance one pixel; `floor` = b within 0.01.
- Ring (σ = 3) on a uniform inner floor 0.1 for r < 12: I_floor = 0, W = 2.3548 σe (one pixel); f_c = 0.1 σe/σ (0.02).

**Central fraction** (eq 9) depends on the disk radius only if the interior is not uniform. Interior b (1 − r²/ρ²) for r < ρ
(b = 0.4, ρ = 13; ring R = 21, σ = 3). The mean over r < D is b (1 − D²/2ρ²); smoothing adds ½ (h²/4) ∇²I = −b h²/(2ρ²).
So f_c = b (1 − (D² + h²)/(2ρ²)) σe/σ with D = fc_radius · 21, for fc_radius 0.2 and 0.4. Tolerance 0.02.

**`diameter_std`**: a ring with r_pk(θ) = R (1 + e cos 2(θ − φ)), R = 21, e = 0.1, σ = 4. Mean radius R (diameter 2R), standard
deviation R e/√2, so `diameter_std` = √2 R e. Both to 0.25 h.

**`pa_std`**: orientation twisting with radius, pa(r) = pa₀ + κ (r − R)² (a = 0.3, σ = 5, κ = 0.8°/μas²). A linear twist would be
degenerate with a shifted centre; a quadratic one leaves r_pk = R. Smoothing g(u) e^{iκu²}, u = r − R, with variance v = h²/4
gives the phase κ_e u² + const, κ_e = κ (σ²/(σ² + v))² / (1 + 4κ²s⁴), s² = σ² v/(σ² + v). The band is u uniform in ±L,
L = W/2 = 1.1774 σe; `pa_std` is the circular SD of κ_e u² over it (about 7°). Tolerance 1.5°: the band's edges are only known
to half a radial sample (h/8), which moves L² by 14 %.

**Units.** pixel_scale × 1000 scales centre, diameter, width and their SDs by 1000 and leaves pa, pa_std, asymmetry and central
fraction unchanged. Tolerance from the optimiser's xatol (1e-3 h): 2e-3 h in lengths (before scaling), 0.02° in angles, 1e-3 in
ratios.

**Controls**, each outside tolerance on all five rings: North-South flip (pa → 180° − pa, North → −North), East-West flip
(pa → −pa, East → −East), radius as diameter, a as the asymmetry, East and North of the centre exchanged.

## Not covered

`width_std`, `asymmetry_std`, non-default `floor_factor`, `n_theta`, `oversample`, `r_min` and `search`, noisy or
multi-component images, and width or central fraction with a ≠ 0.

## After the first run (2026-12-24)

Original expectation: pa within 1° on all five rings on the 64-pixel grid. Ring 1 (R = 20, σ = 3, a = 0.3, pa = 130°, centre
(−6, 4) μas) gave 131.65°; the other 21 checks passed. Its fitted centre, (−6.27, 3.92), is within tolerance, and about the true
centre the module's samples give 129.91°; on 128 pixels it gives 130.00°.

A sweep of 60 random rings (reported by the coordinator; script not committed) found, at 64 pixels, 1 of 23 with a = 0.3 over 1°
(max 1.21°) and 0 of 37 with a ≥ 0.6; at 128 pixels over the same field, none (max 0.16°). The method converges; the pixel size
limits it.

Changed, with no ring or tolerance altered: the full check including pa runs on all five rings on 128 pixels of the same field
(length tolerances still in the 3.52 μas pixel); on 64 pixels diameter, asymmetry and centre are asserted and the pa error is
only recorded (changed again below: four of the five rings are asserted).

**After review of the PR.** The test that ring 1's pa error at 128 pixels is under a quarter of that at 64 was removed: it passed
only while the 64-pixel error stayed large, so a better extractor would have failed it. The 1° limit on 128 pixels stays.

**Finding, open (ledger C5).** Ring 1 at 64 pixels breaks criterion 1d of `design/m87_replication.md` (|Δη| ≤ 1° on a rendered analytic ring),
on the grid that stage 1 uses, and uses most of the 2° allowed in 1b and 1c. It is a limit of our extractor, not of virgil. The entry is
ruled `crosscheck`, so the node is not verified while it is open. On 64 pixels the four other rings are now held to the 1° limit
again, which they met on the first run; ring 1's error is only recorded. A strict expected-failure test for ring 1 is added after
the tag `vr1-results`, because the VR-1 freeze excludes new xfails until then. Any change to 1d is the project owner's.

## Asymmetric ring on a pedestal (added 2026-12-24, before its first run)

The coordinator planted two mistakes that passed all 28 checks: (A) eq 8 applied to I − I_floor instead of I; (B) the floor read
near the image edge instead of at 2 r_pk. No asymmetric ring sat on a pedestal, and the width's pedestal was uniform.

Image (64 pixels): ring R = 20, σ = 4, a = 0.6, pa = 130°, centre (3, −2) μas, plus b = 0.5 inside a disk of radius 60 μas about
the ring's centre (past 2R = 40, inside the 112 μas half-field). With σe² = σ² + h²/4 (σe = 4.37) and the smoothed profile
s(u) = (σ/σe) exp(−u²/2σe²), u = r − R:

- floor = b + s(R) = 0.5000 (the ring's tail at 2R is 3e-5). Tolerance 0.01.
- width = 2.3548 σe = 10.29 μas. Tolerance one pixel.
- asymmetry = mean over u in ±W/2 of (a/2) s/(s + b). s/(s + b) is 0.647 at u = 0, 0.606 at ±W/4 and 0.478 at ±W/2, so by
  Simpson A = 0.3 × 0.592 = 0.178 (the test integrates it numerically). Tolerance 0.01.

Sensitivity: (A) gives a/2 = 0.300, off by 0.122, more than twice 0.01. (B) reads outside the disk and ring, floor = 0, off by
0.5, more than twice 0.01. Controls reject both values.
