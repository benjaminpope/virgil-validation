# TC23: two on-sky orientation conventions against published objects

Written and committed before the tests first ran. Test file: `tests/test_orientation_published_objects.py`. The author had
read an earlier search report that had already run virgil's spiral curve against both loci, so the spiral result was not
blind. The numbers and tolerances below come from the papers, re-read on arXiv, not from that run. All inputs are
deterministic.

Roots: `mathematics` for every check but one. `trust/roots.yml` says a formula transcribed from a paper is `mathematics`, and
here the published numbers enter through our own conversions. For the spiral, A and C even cancel: with θ = φ + C/A both
sides are the curve 1000 A θ (sin, cos)(270° − C/A + θ) for any A and C. The PDS 70 geometry checks likewise compare pa
with pa ± 90° for any pa. The exception is the comparison with the ring offset Hashimoto et al. measured, which is
`literature`: it sets the near side from the gas and planet b against an independent measurement in scattered light. It
tests the side only. Nothing here re-reduces the authors' data.

## 1. `virgil.models.ArchimedeanSpiral`, `winding_sense`: AFGL 3068

**Published** (outside Ben Pope's group):

- Mauron & Huggins 2006 (arXiv:astro-ph/0602623), sect. 4.3.4 and 5: radius θ = 0.364(±0.001) φ + 0.38(±0.01) arcsec,
  φ in radians measured counter-clockwise from West; traced to 12″; arm widths below about 0.5″. North up, East left
  (Fig. 1 caption). Image centre known to ±0.15″ (appendix A).
- Kim et al. 2017 (arXiv:1704.00449), Fig. 2: r = 0.5 + 9φ/(8π) arcsec, φ from West (−x) counter-clockwise; detected to
  10″. A line "to guide the eyes", with no stated uncertainty. North up, East left (Fig. 1).

**Conversion.** With North up and East left, West is to the right and counter-clockwise goes West, North, East, South. So a
point of the locus is East = −r cos φ, North = r sin φ. Its position angle, North through East, is 270° + φ. virgil's arm
starts at r = 0, which the line reaches at φ₀ = −C/A, so virgil gets pitch = +2πA and pa = 270° + φ₀ (Mauron & Huggins:
+2287 mas, 210.2°; Kim: +2250 mas, 190.0°). Face-on, fade 0. Each paper is compared with a virgil arm set from that paper.

**Tolerance: 0.15″** for every position, the largest uncertainty either paper states (the centre). The slope and offset
uncertainties give less than 0.04″ at 12″. Kim states none, so the same 0.15″ is used.

**Checks.**

- Curve: the largest distance from virgil's `curve()` to the published locus, and from the locus to the curve, both ≤ 0.15″.
  Distances are from a point to the nearest line segment, so they do not depend on the spacing of the nodes.
- Rendered image (3 turns, width 0.5″, 16″ field, 320 pixels): on rays every 15° of position angle, every published
  winding with radius from 1″ to 0.5″ inside the end of the arm has a brightness maximum, and the flux-weighted radius
  within ±0.5″ of that maximum is within 0.15″ of the published radius.
- Fourier model (3 turns): the flux-weighted position (photocentre) from the phase of virgil's visibilities at very short
  baselines is within 0.15″ of that of the published locus, weighted by arc length.

**Controls, each required to miss by more than 0.15″:** negative pitch, at every departure angle in steps of 5°; φ counted
from North instead of West; East and West exchanged. For the Fourier model, negative pitch. The North control only shows
that the two readings of φ differ; it is not evidence for either.

**What this does not test.** That positive `pitch` means counter-clockwise comes from virgil's documentation. With both the
code and the entered sign reversed every check still passes, so the label stays a definition (ledger D26), as `pa` does for
the disks (D24, below).

## 2. `FlaredDiskHG`, `FlaredDiskGaussian`, `FlaredDiskPowerLaw`, `near_side`: PDS 70

**What in virgil's code is tested** (not the docstring):

- `FlaredDisk._centred_image`: the surface term `(y + z sin i)² + z²`, with y towards pa + 90°. Its sign makes a raised
  surface appear shifted away from the near side. This needs no scattering.
- the phase functions, which peak where y > 0.

**Published** (outside the group):

- Keppler et al. 2019 (arXiv:1902.07639): CO fit PA = 160.4 ± 0.1° (statistical), i = 51.7°; Fig. 5 shows the
  south-south-east end redshifted.
- Keppler et al. 2018 (arXiv:1806.11568), Table 5: position angle of planet b at five epochs, 2012 to 2016. Sect. 5.1: the
  planet moves in the sense of the disk's rotation.
- Mueller et al. 2018 (arXiv:1806.11567), Table C.1: the same eight rows, and 2018-02-24 at 147.0 +- 2.4 and 146.8 +- 2.4 deg.
  The text calls the observed motion clockwise. (Added after the first run; see the change log.)
- Hashimoto et al. 2012 (arXiv:1208.2075): ellipse fit to the peaks of radial profiles every 5°; PA 158.6 ± 0.7°,
  i = 49.7 ± 0.3°; the ellipse centre is 44 ± 3 mas from the star at PA 87.9°, the minor axis being at 68.6°.

**The near side, with no brightness or scattering argument.** Take axes (North, East, towards us), which are right-handed.
The planet's position angle decreases with time, so its angular momentum points away from us. Assume (sect. 5.1) that the
disk turns the same way. A point on the line of nodes at PA 160.4° recedes only if the disk normal's projection on the sky
is at PA 250.4°. The plane with that normal comes towards us in the direction of PA 250.4°. So the near side is at 250.4°.
Had the planet moved counter-clockwise it would be at 70.4°.

**What this does and does not test.** The papers supply the near side. virgil's documentation supplies what `pa` means: the
near side is at pa + 90° (`FlaredDisk` docstring), so this disk is entered as pa = 160.4°, its redshifted end. The tests show
that the code obeys that label and moves the raised ring away from the bright, forward-scattering side. They do not test the
label: with both the code and the entered `pa` reversed, every check still passes (turning `pa` by 180° flips y), so the
label stays a definition. Whether these tests close ledger D24 (`near_side`) or D26 (`winding_sense`) is Ben's decision. So the tests carry no `property="near_side"`
or `"winding_sense"`: `scripts/trust.py` takes a passing `literature` check with that property as confirming the convention, which
would settle it at the next evidence regeneration. If Ben accepts them, add the property and update D24, D26 and the graph
together.

**Checks.**

- Rotation sense: the weighted linear fit of the six epochs' position angles has a negative slope, by more than 3σ. The two
  filters of one epoch are averaged first, with their errors taken as fully correlated. The sign of the slope sets the
  rotation from which the near side is computed; it is pa + 90°.
- Raised surface, isotropic scattering (g = 0; σ_θ = 10⁶°; n = 0), for all three models: radius 500 mas, FWHM 150 mas,
  aspect 0.13 (see below), flaring 1.25, i = 51.7°, pa = 160.4°. Fit an ellipse to the brightness
  maxima on rays every 5°. Its centre lies within **1°** of the far side, PA 70.4°, and more than one pixel from the star.
  virgil is given pa exactly, so the published spread of position angles does not enter. The shift is 31 mas, so 1° is 0.5 mas,
  a fifteenth of a pixel, left for the pixels and the ellipse fit.
- Forward scattering on a flat disk (aspect 0; g = 0.5, σ_θ = 60°, n = 3), all three models: the photocentre is within 1°
  of the near side, 250.4°.
- Measured offset, major axis 158.6°, i = 49.7°: an ellipse does not say which end is which, so `pa` is the end whose near
  side is within 90° of the one found above. The offset is more than one pixel (8 mas), and virgil's ellipse-centre offset and Hashimoto's are on the same side (less than
  90° apart). Only the side is tested: the measured offset is 19° off the minor axis, and virgil uses sin i where an exact
  surface has tan i, so neither its direction nor its size is compared more closely. This check does not notice East and
  North exchanged in the disk (the angle becomes about 66°); the other three do.

**Aspect.** Keppler et al. 2018, Table 3 and eq. 4, give their radiative-transfer model a small-grain scale height
h = 13 au × (r / 100 au)^1.25. So 0.13 is h/r at 100 au for the dust, not a measured height of a scattering surface, and it
is used only as a value of the right order. The side does not depend on it: the shift goes as z sin i, so it takes the sign
of the height.

**Visibilities** (added after review; tolerance fixed here before the check first ran). The image checks above call only
`render`. Sky convention, as `crosscheck.sky` and OIFITS: V(u, v) = Σ I exp[−2πi (uE + vN)/λ], with u and E towards East, v
and N towards North. To first order at short baselines, arg V = −2π (u⟨E⟩ + v⟨N⟩)/λ, so ⟨E⟩ = −λ arg V(u, 0) / (2πu), and
likewise ⟨N⟩. A point at PA 250.4° put through `crosscheck.sky.visibility` must come back at PA 250.4°. For the three
forward-scattering flat disks above, the flux centre from `model()` at 100 cycles per radian lies within one pixel (8 mas)
of the line towards PA 250.4°, and more than one pixel along it towards the near side. 8 mas is the discretization: the
model transforms its own 8 mas pixels. The first-order error of the phase is below 1e-5 of the offset at this baseline.
Controls, each required to fail that criterion: the conjugate visibility (the other sign in the exponent), and u → −u (East
mirrored).

**Controls:** pa = 340.4° (the blueshifted end) puts the offset and the photocentre more than 90° from the sides above, and
the offset of pa = 338.6° is on the far side of Hashimoto's.

## Planted mistakes

In a private copy of virgil: the sign of pitch flipped in `ArchimedeanSpiral.curve`; East and North exchanged (in the curve,
and in the flared disk's pixel coordinates); the sign of the height flipped in `FlaredDisk._centred_image`; `uu` to `-uu` in
`_PixelRendered._centred_cvis` (added after review). A named test must fail for each.

## Changes after the first run

| commit | change | made after seeing a result | note |
| --- | --- | --- | --- |
| 982fc470 | Rotation-sense guard: added the two 2018 rows of Mueller et al. 2018 to Keppler et al. 2018's eight. The eight alone give -2.60 +- 0.89 deg/yr (2.9 sigma), under the 3 sigma fixed beforehand; the threshold is unchanged. With the ten rows: -2.64 +- 0.54 (4.9 sigma); with one row per epoch, as the paired filters are not independent, 3.9 sigma. Sign, near side and every virgil tolerance are unchanged. | yes | |
| 1e62a5bd | Review corrections: Table 4 to Table 5 for planet b; wording of what `pa` and the root mean, of the aspect and of the North control; a visibility check added, with its tolerance, before it first ran. No earlier tolerance changes. | yes | |
| 02466109 | Tests: the visibility check and its two controls, as fixed in 1e62a5bd; wording. | no | |
| the commit "TC23: leave the conventions to Ben" | `property=` removed from seven tests; angle tolerance 5° to 1°; curve distance measured to segments, not nodes. | yes | From the PR review. The angle error was known to be 0.04° when the limit was tightened. |
| second PR review | Roots `literature` to `mathematics`, except the comparison with Hashimoto et al.'s offset. One datum per epoch in the planet fit: -2.62 +- 0.68 deg/yr, 3.9 sigma (ten rows as independent: 4.9). Every ring offset must exceed one pixel; the end of Hashimoto's axis is chosen from the near side. D26 named. | yes | The significance per epoch was already in the first row of this table. The 3 sigma limit and every virgil tolerance are unchanged. |

**Order of the 3σ amendment, as git shows it.** c2ea98ed fixes the limit; 7f8edb3e holds the eight-row test that failed it
(committed after that first run); 982fc470 changes test and spec together, after the failure. Both papers also call the motion
clockwise in words (Keppler et al. 2018, sect. 5.1; Mueller et al. 2018, sect. 3.2), so the conclusion does not rest on
the significance.
