# TC16f: the rules of `virgil.ensemble`

An audit found that the existing tests of `reference_starts`, `gp_members`, `run_group` and `combine` would pass several
plausible mistakes: they check types, sizes and that something is kept, mostly through fits. The new tests (`tests/test_ensemble_rules.py`) check
the documented rules one at a time, mostly on hand-built groups.

This file is committed before the new tests first run against virgil.

## This is not a blind test

virgil's source was read (the planted mistakes are lines of it), and virgil is expected to pass. Expected values come from
arithmetic or from the test's own code written from the docstrings, never from virgil's output, except in R4 (virgil
against virgil). R4 and the checks of documented or coded behaviour alone (A5, B1, D9, D12, D13) have the root
`self-consistency`; the rest have `mathematics`.

Sources: the docstrings of `EnsembleSpec`, `Draw`, `Ensemble`, `Member`, `reference_starts`, `run_group`, `combine`,
`gp_members`, `starting_image`, `dirty_image`, `l_curve`, `TV`, `TSV`, `MaxEntropy`, `Centroid`, `Image.from_brightness`,
`metrics.resample`, and virgil's `docs/imaging_ensemble.md`.

## Data

Own code only. Four UT stations, declination -30 deg, latitude -24.6276 deg, hour angles -2, 0, 2 h, wavelengths 2.0, 2.2,
2.4 um (54 samples), `u`, `v` from `crosscheck.array.snapshot_uv`. Model visibilities are the Fourier transform
`V = sum w exp(-2 pi i (u alpha + v delta) / lambda)` of the scene, written out in the test (closed form for Gaussians,
a direct sum for pixels, alpha East, delta North). Data are `OIData` from a dictionary: V² and, for A1-A5, absolute phases.

## A. `reference_starts`

Scenes (noise sigma_V2 = 0.002, sigma_phase = 0.01 rad):

- **centred**: a star plus a circular Gaussian at the star, sigma = 1.2 mas, flux 0.6 of the star.
- **offset**: a star plus an elongated Gaussian (sigma 1.4 x 0.8 mas, major axis at PA 40 deg, flux 0.8) at 1.2 mas East,
  0.8 mas South.
- **lone**: an elongated Gaussian alone (1.0 x 0.6 mas, PA 40 deg) at the same offset, for `star=False`.

**What "moments" is.** The docstrings say "a star plus a Gaussian envelope" / "a circular Gaussian envelope", and
`"moments"` is that Gaussian. So it is round; no position is documented for it, and it is read here as an envelope about the
star (about the origin without one). It therefore cannot carry the offset source's centroid or elongation: for the centred
scene its size and flux must be the truth's; for the other two they must be those of the test's own least-squares fit of
the documented model (circular Gaussian at the origin, with or without a star) to V². The model's phase is 0 whatever its
size and flux, so the phases cannot move that fit.

| | What | Expected |
|---|---|---|
| A1 | centred scene, `"moments"` | centroid 0; equal second moments East and North; second-moment width (pixels above 1e-3 of the peak) that of a sampled Gaussian of the true sigma; `flux` the true 0.6; pixel scale lambda_min/B_max / 2 (Nyquist) / 4 (`starting_image`'s default oversampling) |
| A2 | offset (`star=True`) and lone (`star=False`) scenes, `"moments"` | an `Image` whose pixels are the test's Gaussian, sigma from its own fit, sampled on virgil's grid and raised to 1e-6 of the peak (`Image.from_brightness`'s default floor); `flux` the fitted ratio (1 without a star) |
| A3 | the same, `"flat"`, asked with and without `"moments"` | every pixel 1/n², the grid and `flux` of A2 |
| A4 | the same, `"dirty"` | proportional to the positive part of the test's own dirty image: `I(x) = mean Re[V exp(+2 pi i u.x)]`, V = sqrt(V²) exp(i phase), with the best-fitting point source at the origin (mean of Re V) subtracted first when `star=True`; `flux` that of A2; differs from uniform |
| A5 | an unknown name; `aperture_mas=6` | `ValueError` naming it; every start's field at most 6 mas plus one pixel (without the ceiling the field is wider) |

The scale of the dirty image is not fixed by the docstrings (unit sum, and a floor on dark pixels that is not documented),
so A4 compares shapes: on pixels above 1 % of the peak the ratio to the test's image is constant; elsewhere the start is
below that ratio times 1 % of the peak.

Limits. Pixel scale: 1e-9. A1: 5 sigma_stat, from the Jacobian of the test's model at the truth and the quoted errors;
centroid and roundness 1e-9 mas (mas²). A2: sigma and flux against the test's fit, 1e-3 relative (same data, same model
and same weighted squares, so only the solver's tolerance and the log-uniform priors' shift of order sigma_stat²/theta
separate them); pixels within 5e-3 of the peak (a 1e-3 error in sigma changes a pixel by less than 1e-3 of the peak).
A3: 1e-12. A4: ratio constant to 1e-8 (rounding).

## B. `gp_members`

`virgil.ensemble.evidence_grid` is replaced (monkeypatch) by a stand-in that returns an `EvidenceGrid` of `GPFit`s with
chosen log evidences and records its arguments. Two variants, shuffled insertion order, best log evidence -250 in the
anisotropic variant; others below the best by 0.3, 1.1, 1.9, exactly 2.0, 2.1, 3.5, 4.9, 5.1 and 20 nats; and fits with
NaN, +inf and -inf evidence.

| | What | Expected |
|---|---|---|
| B1 | `spec=None` (documented window 2 nats), 5 nats and 0.5 nats, through `gp_members` and `run_group` | `gp` is exactly the finite fits within the window of the best (the edge included), best first; `grid` is the stand-in's; `curve` is None; `draw` kept; data, `star`, `starts`, `spec` and fit options reach `evidence_grid` |

Exact: sets and order.

## C. `run_group`

`virgil.ensemble.l_curve` is replaced by a stand-in that records its arguments. References are three hand-made images of
different shapes on a 16-pixel, 0.75 mas grid; the draw is 12 pixels of 0.9 mas.

| | What | Expected |
|---|---|---|
| R1 | each family, `star` True and False | the regularizer is the documented class (TV, TSV, MaxEntropy, StarletL1), path `env` with a star, none without; for TV, TSV and MaxEntropy its value per unit weight on a test image (a 4 x 4 block of 1/16) is the documented formula: TV `(14 + sqrt 2)/16` within 2 % (its epsilon adds at most 1 %), TSV `1/16`, MaxEntropy `ln 9`, to 1e-6. TV and TSV take beam = pixel scale |
| R2 | the same calls | `others` is empty with a star; without, one `Centroid` whose value on a single pixel at (+3.5, -3.5) pixels is 12.25 (one pixel wide) and on a centred block 0 |
| R3 | the same calls | the scene is `System(star=PointSource(), env=Image)` or the `Image`, on the draw's grid, its pixels the chosen start resampled conservingly (the test's own overlap integrals; dark pixels' floor not documented, so compared as in A4), its `flux` the reference's; a free `env.flux` with a star and none without; weights and fit options passed on; the returned `Group` holds the draw and the curve |
| R4 | `starts=None`, real data | the pixels and flux are those of `reference_starts` for this `star` and `spec.aperture_mas`, resampled (virgil against virgil) |

"beam = pixel scale" is stated in a comment of `run_group` (the weights of `weight_ranges` were set with it), not in a
docstring; `TSV`'s docstring says `B = p` is the unnormalized weight.

## D. `combine`

Hand-built groups: `FitResult`s with chosen `chi2` and `ndata`, known images. `mean_rtol` is huge and `mad_cut` huge unless
the case is about them, so each case drops for one reason only.

| | What | Expected |
|---|---|---|
| D1 | two L-curve groups (11 weights, half a decade apart, the corner at different weights) and one GP group; `window_dex` 0.5, 1 and 2 | kept: the weights from the corner down `window_dex` decades, each group by its own corner, and every GP member; the rest `"window"`. A member outside the window with a quarter of the chi² does not set the best |
| D2 | one NaN and one inf chi² on one dataset | both `"diverged"`, the others kept |
| D3 | two datasets (100 and 10 points); one member 2.1 times the best on the second only (its total is fine), one at 1.99, one at 2.01 | ratio 2: the 2.1 and 2.01 are `"chi2"`; ratio 3: all kept |
| D4 | total chi² per point 0.75, 1.01, 1.02, 1.03, 1.04, 1.17, 1.19, each made of two datasets of 100 and 50 points with chi² per point `(t - d/2, t + d)`, whose pooled value `(100 (t - d/2) + 50 (t + d)) / 150` is `t`; `d` is -0.7 for `t` = 1.19, +0.7 for 1.01, 0 otherwise; and three members at 30 on both, which the chi² cut refuses. `chi2_ratio` 4 keeps the tilted members (the smallest per dataset are 0.66 and 0.49; the largest tilted values, 1.54 and 1.71, are under 4 times those) | median 1.03 and 1.4826 x MAD = 0.029652 over the members the chi² cut left; `mad_cut` 5 drops 1.19 only (`"outlier"`, limit 1.1783), 3 drops 1.17 and 1.19 (limit 1.1190); the low one stays (one-sided). With the three 30s in the median the limit would be 1.74 and nothing would be an outlier; a plain mean of the two datasets (`t + d/4`) would give 1.015 and 1.185 for the tilted pair. The first `trace` entry is the chi² of the lowest-total member (the 0.75), not of the lowest on the first dataset (0.66) |
| D5 | D2-D4's survivors | `mean.brightness` is the sum over kept of `f_i b_i`, normalized; `mean.flux` is `F/(1-F)`, `F` the mean of `f_i = flux/(1+flux)`; `std` is the standard deviation of `f_i b_i` over kept, divided by `F`; the `model`'s visibilities are the mean of the kept members' normalized visibilities; `chi2_red` is the test's chi² of that model |
| D6 | members on grids 9 x 1.9 (field 17.1 mas), 8 x 1.5, 6 x 1.5 mas, and a chi²-rejected one on 40 x 0.5 mas | the common grid is 12 x 1.5 mas: the finest pixels, and the smallest whole number of them that covers 17.1 mas (17.1/1.5 = 11.4; 11 pixels would crop); `mean` and `std` as D5 after the test's own conservative resampling |
| D7 | running mean: truth, two perturbations calibrated so that the mean of the first two is 0.6 rtol above the best and of the first three 1.4 rtol, a second copy of the truth, a gross outlier; `mean_rtol` default sqrt(2/N), 2 sqrt(2/N) and 0 | the documented greedy rule, run by the test with its own chi²: in order of chi², kept only if the mean stays within `(1 + rtol)` of the **best** member's (the third is refused at the default, though it is within rtol of the running mean; the one after it is still tried); `trace` and `reason` `"mean"` |
| D8 | two datasets: 540 insensitive points and 18 sensitive; a second member that takes the mean of the two 0.6, or 1.5, times the second dataset's own `sqrt(2/18)` above the best on that dataset (a fraction 0.2, or 0.5) | 0.6: kept (it is above `sqrt(2/540)` and `sqrt(2/558)`, so a tolerance from another N would refuse it). 1.5: `"mean"`, although the pooled chi² is within `sqrt(2/558)`: every dataset is judged, each with its own N |
| D9 | `min_kept` | a `UserWarning` when fewer are kept, none otherwise |
| D10 | `star=False`, one GP group; data with V² and absolute phases, so that no 180° ambiguity is considered; `max_shift_mas` 5: unit-sum Gaussians of sigma 1.0, 1.3, 0.8 mas on 25 pixels of 1 mas at (East, North) = (0, 0), (1, -1), (-1, 2) mas; the second has the lowest chi² and is not first in the list | all kept; `mean.brightness` and `std` (population) are those of the three Gaussians sampled at the **best** member's position (1, -1), and the `model`'s visibilities are the mean of theirs (`docs/imaging_ensemble.md` step 3: recentre each on the best member) |
| D11 | the members of D1-D4 | `Member.chi2_red` is its `FitResult`'s `chi2/ndata`, dataset by dataset; `Member.gp` is the `GPFit` holding its result for a GP member and None for an L-curve member (both from the `Member` docstring) |
| D12 | two datasets, chi² per point (1.0, 1.0), (0.45, 1.9), (0.85, 1.95), 100 points each, `chi2_ratio` 2 | the minima are 0.45 and 1.0, so the limits are 0.9 and 2.0: the first is `"chi2"` although its total is the best. With the best member's values, (2, 2), all three would be kept. The reading as coded: root `self-consistency` |
| D13 | a 9 x 1 mas member and one of 24 x 0.5 mas that the running mean refuses (`mean_rtol` 0.1) | the grid is 24 x 0.5 mas, from both (`combine`'s docstring: "resample the survivors to a common grid"); `mean` is the first member's. Root `self-consistency` |

Limits: rounding (1e-9 relative to the peak for images and `std`, 1e-10 for visibilities, 1e-8 relative for chi²);
`mean.brightness` 3e-6 of the peak, set when the expected mean did not yet have `Image.from_brightness`'s floor (pixels
below 1e-6 of the peak are raised to it); it now has, and the limit is unchanged. D10: the
shifts are whole pixels and the tails outside the grid are below 1e-13, so its images and `std` are held to 1e-9 of the
peak, with the floor applied to the expected mean.

Readings: "standard deviation" is the population one (NumPy's default; no document says); with members of different flux
the member's quantity is its pixel flux in the whole normalized sky (`imaging_ensemble.md`: "the image's pixels the mean
of their fluxes").

## Readings to check

- `chi2_ratio` is "times the best's" (the page: "times the best member's"). `combine` takes each dataset's own minimum; the
  words also allow the values of the best member. D12 pins the reading as coded.
- "`mad_cut` robust deviations above the median total" comes after the chi² cut ("Drop ..., then those ..."), so the median
  and MAD are those of the members still in (D4).
- "In order of χ²" is read as the total χ² per point, the one single χ² a member has (`Member.total_chi2_red`).
- "The finest pixels and the largest field" is read as the smallest whole number of finest pixels that covers the field.
- Without a star, "the mean scene" (`model`) is the mean of the members as recentred (D10).

## Planted mistakes

Each alone in a private copy of virgil; each must fail the named check.

| | Mistake | Check |
|---|---|---|
| 1 | `"dirty"` returns the uniform image | A4 |
| 2 | `"flat"` returns the moments image | A3 |
| 3 | `gp_members` offers only the best fit | B1 |
| 4 | the GP window is a quarter as wide | B1 |
| 5 | `combine`'s mean and std are over all members, rejected ones included | D5 |
| 6 | `run_group` adds no `Centroid` with `star=False` | R2 |
| 7 | TV used where the draw asks for TSV | R1 |

The reviewer's ten, which all 36 of the first cases passed:

| | Mistake | Check |
|---|---|---|
| r01 | `Member.chi2_red` not divided by N | D11 |
| r02 | total chi² is the plain mean over datasets, not pooled | D4 |
| r03 | members ordered by the first dataset's chi² | D4 |
| r04 | default tolerance `sqrt(2/N)` from the pooled N | D8 |
| r05 | `Member.gp` never set | D11 |
| r06 | `star=False`: the `model`'s images are not moved | D10 |
| r07 | `star=False`: unflipped members are not recentred | D10 |
| r08 | the outlier median and MAD include members the chi² cut refused | D4 |
| r14 | the common grid rounds pixels down, cropping the largest field | D6 |
| r17 | `star=False`: `mean` is the best member, not the mean | D10 |

## Found while running

**`Ensemble.mean` says the common grid comes from the kept members; it comes from the survivors of the selection cuts.** The
`Ensemble` docstring has `mean` on "the finest pixels and the largest field of the kept members". `combine` takes them from
the members that pass the window, diverged, chi² and outlier cuts, before the running mean, so a member that the running
mean then rejects still sets the grid. `combine`'s own docstring ("resample the survivors to a common grid") and
`docs/imaging_ensemble.md` (step 3) describe what the code does, so this reads as an error in the `Ensemble` docstring. D13 pins
what the code does. The strict-xfail test of the docstring and the ledger entry change frozen files, so they wait for `vr1-results`; this PR is
not to be merged without them.

```python
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from virgil import ensemble as ve
from virgil.fitting import FitResult
from virgil.models import Image, PointSource, System
from virgil.oidata import OIData


def scene(pixels, scale):
    env = Image.from_brightness(pixels, scale, flux=0.6)
    return System(star=PointSource(), env=env)


def group(index, pixels, scale, chi2):
    result = FitResult(model=scene(pixels, scale), values={}, info={"chi2": [chi2], "ndata": [6]})
    fit = ve.GPFit("iso", 1.0, 1.0, 0.0, result)
    return ve.Group(ve.Draw(index, "gp", pixels.shape[0], scale, "flat", ()), None, (fit,))


x = 4.0 - np.arange(9)
good = np.exp(-0.5 * (x[None, :] ** 2 + x[:, None] ** 2) / 1.5**2)
wrong = np.zeros((40, 40))
wrong[0, 0] = 1.0

u = np.array([20.0, 60.0, -40.0, 100.0, 10.0, -90.0])
v = np.array([50.0, -30.0, 70.0, 20.0, -110.0, -60.0])
wavel = np.full(6, 2.2e-6)
v2 = np.abs(np.asarray(scene(good, 1.0).model(u, v, wavel))) ** 2
data = OIData({"u": u, "v": v, "wavel": wavel, "vis": v2, "d_vis": np.full(6, 0.01), "vis_mode": "v2"})

ens = ve.combine(data, [group(0, good, 1.0, 6.0), group(1, wrong, 0.5, 6.6)], spec=ve.EnsembleSpec(min_kept=1))
print([(m.draw.npix, m.draw.pixel_scale_mas, m.kept, m.reason) for m in ens.members])
print("mean grid:", ens.mean.brightness.shape, ens.mean.pixel_scale_mas, "mas; kept members' grid: (9, 9) 1.0 mas")
```

Output, identical at c24a2026 and 1ef68e71:

```
[(9, 1.0, True, None), (40, 0.5, False, 'mean')]
mean grid: (40, 40) 0.5 mas; kept members' grid: (9, 9) 1.0 mas
```

## Observed

38 cases pass at c24a2026 (9.2 s) and at 1ef68e71 (8.5 s); `virgil/ensemble.py` is the same file at both. With noise seeds
1, 2 and 3 in place of the file's, all 38 pass at each commit. (The 36 cases before the review did too.)

The seven mistakes of the brief and the reviewer's ten, each alone, gave the same result at both commits, all on
assertions:

| | Cases failing | First assertion |
|---|---|---|
| 1 | A4, 2 | the start's std/mean is 0, not above 0.3 |
| 2 | A3, 2 | a pixel differs from 1/n² by 9.9 times 1/n² (limit 1e-12) |
| 3 | B1, 3 | the offered length scales are `[1.0]`, not `[1.0, 2.0, 3.0, 4.0, 5.0]` |
| 4 | B1, 3 | they are `[1.0, 2.0]` |
| 5 | D1-D4, D6-D8 and D10, 13 | `mean.brightness` is 0.34 of the peak from the kept members' (limit 3e-6) |
| 6 | C1 (`star=False`), 4 | `others` is empty |
| 7 | C1 (TSV), 2 | the regularizer's class is `TV` |
| r01 | D1-D4, 8 | a member's chi² per point is 6400, not 64 |
| r02 | D4, 2 | the reasons differ |
| r03 | D4, 2 | the first `trace` entry is not the lowest-total member's chi² |
| r04 | D8 (0.6), 1 | the reasons are `[None, "mean"]`, not `[None, None]` |
| r05 | D1-D4, 8 | a GP member's `gp` is not its `GPFit` |
| r06 | D10, 1 | the `model`'s visibilities are 0.74 from the expected (limit 1e-10) |
| r07 | D10, 1 | `mean.brightness` is 0.70 of the peak off (limit 1e-9) |
| r08 | D4, 2 | the reasons differ |
| r14 | D6, 1 | the grid is (11, 11), not (12, 12) |
| r17 | D10, 1 | `mean.brightness` is 0.44 of the peak off (limit 1e-9) |

Twenty-four further mistakes of the author's, written after the first checks, and one more for D10 (recentring on the last
member instead of the best) each failed at least one of the 38 cases on an assertion, at c24a2026: rejected members in the
mean; flux 1 for `"flat"`; `"dirty"` without the aperture; a strict GP window; GP fits worst first; the chi² ratio on the
total; MAD without 1.4826; a two-sided outlier cut; a tolerance against the running mean; stopping at the first refusal;
judging the first dataset only; members not in order of chi²; the L-curve window taken as a factor, or absent; the coarsest
pixels; the star's flux dropped; std with `ddof=1`; `<=` for `min_kept`; a wider `Centroid`; no flux prior; the wrong start;
a beam of two pixels; `run_group` making its own start with `star=True` always, or without the aperture. No check was
changed for them.

## Not covered

`draw_groups`, `evidence_grid`, `ensemble` and `Ensemble.summary`. Without a star: flipping by 180° (no docstring or page
of `combine` documents it), the default `max_shift_mas`, and shifts of part of a pixel. Rotated members. A star with a flux
other than 1 (`run_group` makes only 1). The form of the `env.flux` prior (log-uniform: only a code comment says so).
An L-curve with no corner: `combine` keeps every member, which no docstring or page says; a gap in the documentation, not
a fault. `max_chi2_red` (deprecated). StarletL1's scales and value. The fits that `run_group` and `evidence_grid` make (the
stand-ins replace them). `"dirty"` for mixed DISCO data.

## Change log

| commit | what changed | changed after seeing a result | note |
|---|---|---|---|
| 2e1eb2a6 | the file as above | no | before any run of the tests against virgil |
| e25b13d3 | the headline metric of B1 is now `n_members` and that of C1 `scene_scatter`, recorded by every case | yes | the first run at c24a2026 gave 30 passed, 6 failed, each "headline ... is not a recorded metric"; no check, limit or expected value changed |
| 7c43421e | "Found while running" and "Observed" written; the audit attributed | yes | text only |
| 1f115dc7 | D4: two unequal datasets per member, three members refused by the chi² cut, and the first `trace` entry | yes | reason: review (a plain mean for the total, a median over refused members, and ordering by the first dataset all passed) |
| 1f115dc7 | D6: the widest member is 9 x 1.9 mas, not 9 x 2.0, so the field is not a whole number of pixels | yes | reason: review (rounding the grid down passed) |
| 1f115dc7 | D8: two cases, 0.6 and 1.5 times the dataset's own tolerance; the headline is now `max_image_error`, virgil's mean against the test's, in place of the test's own `excess_over_rtol` | yes | reason: review (a tolerance from the pooled N passed; the old headline never touched virgil) |
| 1f115dc7 | D10 added, `star=False`; the reviewer's case, with absolute phases added (so the unflipped branch is the only one) and the best member moved off the centre and off the head of the list | yes | reason: review (no recentring, a model not moved, and a mean that was the best member all passed). The author's two changes to the reviewer's case were made before it ran |
| 1f115dc7 | D11 added: `Member.chi2_red` and `Member.gp` | yes | reason: review (both mistakes passed) |
| 263507c4 | B1 records `len(group.gp)`, not the expected number | yes | reason: review |
| dc0e766b | A5 (unknown names, aperture) and D9 (`min_kept` warning) have the root `self-consistency`, not `mathematics` | no | they check documented behaviour, not a closed form |
| 1f115dc7 | "Readings to check" added; "Not covered" rewritten, and the claim that recentring is tested in `test_042_lcurve_ensemble_radio.py` withdrawn (a mistake in it survives that file) | yes | reason: review. That the mistake survives `test_042` is the reviewer's result, not rerun by the author |
| 263507c4 | D1 also checks every member's `chi2_red` and `gp` (D11 for L-curve members); "Planted mistakes" and "Observed" extended with the reviewer's ten | yes | reason: review; no limit changed |
| review of PR #418 | D12 and D13 added; B1 has the root `self-consistency`; A3 records the larger of its two errors; commits filled in above | no | reason: review |
| automatic review of PR #418 | A1 and D4 have the root `mathematics` alone, not `statistics` too: one draw within 5 sigma, and fixed numbers, test no distribution. A1 has `alpha=1.2e-6`, the chance that either of its two 5-sigma limits fails | no | no limit changed |
| automatic review of PR #418 | noise seeds are integers, not lists, and A1-A5's data are made again for each test, so that a seed sweep reaches them | yes | the noise is different; no limit or expected value changed |
| review of PR #418 | the expected `mean` of D1-D8 and D13 has the documented 1e-6 floor of `Image.from_brightness` applied, as in D10 | yes | D13 first gave 5.7e-6 against the limit 3e-6: about 250 empty border pixels raised to the floor change the unit sum. The limit is unchanged |
