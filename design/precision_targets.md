# Precision targets for the calibration campaigns

> **VR-1 note (2026-12-07).** Ported from `origin/review/integration` (506359da) by work package V08b; only the pull
> campaign part is brought here (the cold-start and SBC v2 parts belong to V08c and V08d). Ben's Q2 answer of
> 2026-12-07 replaced the addendum's margins and count: pull mean within +-0.2 sigma, pull standard deviation within
> +-20 % (sd in [0.8, 1.2]), 1250 draws per cell. The margins were chosen after pull v1's result was known (see the
> change log of `design/pull_campaign_precision.yml`). Sections marked "original" are the addendum as registered on
> 2026-10-12 at the 0.1 margin; the VR-1 numbers are in "VR-1 margins".

## The problem (original)

A campaign that fails to reject "calibrated" has not shown calibration. Pull v1 (N = 1250 per
cell) could see a 14% error in the error bars at 90% power; the cold-start campaign as
registered passed a cell with 12 failures in 1000 against a 1% bound (its upper limit is 2.4%);
SBC v2 at 1024 replicates could not see a posterior 10% too narrow. Detection v3 (design/detection_v3.yml)
fixed this for the detection tail by registering an equivalence margin and its power. Here the same.

## Design

For each campaign the smallest miscalibration it must rule out is registered as a margin, and the
claim "calibrated to the margin" is an equivalence test: two one-sided tests (Schuirmann 1987), or
equivalently the 1 - 2 alpha interval lies inside the margin. The claim is a conjunction (every
parameter of every cell, or every regime and quantity), so the tests form an intersection-union test
(Berger 1982): each at the family alpha, no correction, and the claim is made when all reject. The
power of the claim is then the product of the tests' powers; counts are raised until it is at least 0.8
(and each test's at least 0.8). The old Holm tests of miscalibration are unchanged.

## VR-1 margins (Ben, 2026-12-07)

Margins: sd in [0.8, 1.2], |mean| < 0.2, alpha 0.05 per side, 40 tests (20 parameters). Power per test at the
true sd 1, mean 0 (`python scripts/precision_power.py power`): N = 1000: mean 1.000, sd 1.000, all 40 at once 0.9999;
N = 1250: mean 1.000, sd 1.000, all 40 at once 1.000. At these margins the 90 % interval on a mean is about
+-0.05 sigma and on a standard deviation about +-3 %, so the registered 1250 draws are ample and the increase to
1875 is not needed. Post hoc on v1's committed summary, every parameter's mean interval lies inside +-0.105 and
every sd interval inside [0.91, 1.09], so v1 would have been equivalent at these margins. That is a statement about
a result seen before the margins were set; the honesty condition is that the record prints every parameter's bias
and width with intervals, so a real but small bias is visible whatever the verdict.

## Pull campaign: the original 0.1 margin (v1 complete)

Margins: sd in [0.9, 1.1], |mean| < 0.1, alpha 0.05 per side, 40 tests (20 parameters). Per-test
power at the true sd 1, mean 0, and all 40 at once:

| N per cell | sd | mean | all 40 |
| --- | --- | --- | --- |
| 1000 | 0.995 | 0.871 | 0.06 |
| 1250 (v1) | 0.999 | 0.941 | 0.29 |
| 1500 | 1.000 | 0.974 | 0.59 |
| 1750 | 1.000 | 0.989 | 0.80 |
| 1875 (original rerun plan) | 1.000 | 0.993 | 0.86 |

### Precision v1 achieved (post hoc, N = 1250, 90% intervals)

SD: all 20 inside [0.9, 1.1]; the widest, star_rim_fit rim.flux, is [1.019, 1.090]. Mean: 19 of 20 inside
+-0.1; star_rim_fit rim.inc is [+0.009, +0.104]. So v1 certifies the error bars to 9% and the bias to 0.105 sigma
in every parameter; the claim at exactly 0.1 narrowly fails on one parameter, and at 0.11 holds. v1's own criteria
were met as registered, and this does not change that.

```
binary_fit                  dra            n=1250 mean +0.012 [-0.034,+0.057] in0.1=True  sd 0.979 [0.946,1.011] in=True
binary_fit                  ddec           n=1250 mean -0.043 [-0.089,+0.003] in0.1=True  sd 0.993 [0.961,1.025] in=True
binary_fit                  flux           n=1250 mean -0.038 [-0.085,+0.008] in0.1=True  sd 0.997 [0.965,1.029] in=True
binary_grid_flux            flux           n=1250 mean +0.002 [-0.044,+0.049] in0.1=True  sd 0.999 [0.967,1.031] in=True
resolved_star_companion_fit star.diam      n=1250 mean -0.009 [-0.055,+0.037] in0.1=True  sd 0.990 [0.958,1.023] in=True
resolved_star_companion_fit comp.dra       n=1250 mean -0.036 [-0.082,+0.010] in0.1=True  sd 0.995 [0.964,1.027] in=True
resolved_star_companion_fit comp.ddec      n=1250 mean +0.013 [-0.035,+0.060] in0.1=True  sd 1.021 [0.988,1.054] in=True
resolved_star_companion_fit comp.flux      n=1250 mean +0.034 [-0.013,+0.080] in0.1=True  sd 1.002 [0.968,1.035] in=True
star_envelope_fit           env.fwhm       n=1250 mean -0.033 [-0.079,+0.014] in0.1=True  sd 0.997 [0.965,1.028] in=True
star_envelope_fit           env.ratio      n=1250 mean +0.004 [-0.041,+0.049] in0.1=True  sd 0.969 [0.936,1.002] in=True
star_envelope_fit           env.pa         n=1250 mean -0.008 [-0.054,+0.038] in0.1=True  sd 0.985 [0.951,1.020] in=True
star_envelope_fit           env.flux       n=1250 mean +0.029 [-0.017,+0.075] in0.1=True  sd 0.990 [0.959,1.021] in=True
star_rim_fit                rim.diam       n=1250 mean +0.018 [-0.029,+0.066] in0.1=True  sd 1.015 [0.983,1.048] in=True
star_rim_fit                rim.fwhm       n=1250 mean +0.006 [-0.040,+0.052] in0.1=True  sd 0.994 [0.960,1.027] in=True
star_rim_fit                rim.inc        n=1250 mean +0.056 [+0.009,+0.104] in0.1=False  sd 1.015 [0.983,1.046] in=True
star_rim_fit                rim.pa         n=1250 mean +0.005 [-0.040,+0.049] in0.1=True  sd 0.960 [0.927,0.994] in=True
star_rim_fit                rim.az_amps    n=1250 mean +0.018 [-0.027,+0.063] in0.1=True  sd 0.975 [0.943,1.007] in=True
star_rim_fit                rim.az_pas     n=1250 mean +0.030 [-0.017,+0.078] in0.1=True  sd 1.024 [0.993,1.056] in=True
star_rim_fit                rim.flux       n=1250 mean +0.018 [-0.031,+0.067] in0.1=True  sd 1.054 [1.019,1.090] in=True
uniform_disk_v2_fit         diam           n=1250 mean -0.020 [-0.068,+0.027] in0.1=True  sd 1.021 [0.988,1.055] in=True
{'smallest_mean_margin_certified': 0.10355611302560719, 'smallest_sd_margin_certified': 0.08959491174718437} mean inside: 19/20 sd inside: 20/20
```
