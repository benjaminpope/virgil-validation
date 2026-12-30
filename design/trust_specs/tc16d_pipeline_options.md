# TC16d: options of `OrbitPipeline`, `DiskPipeline` and `position_leg` that no test set

Six planted mistakes passed the existing tests of these three nodes, because the option that carries each was never given a
value that matters. The new tests (`tests/test_pipeline_options.py`) set those options, through virgil's public API only,
and mostly need no fit.

This file is committed before the new tests first run against virgil.

## This is not a blind test

virgil's source was read (the planted mistakes are lines of it). virgil is expected to pass. Expected values come from
arithmetic or from the test's own simulation (`crosscheck`), never from virgil's output, except where two virgil runs are
compared with each other (C1, C3) and in C3b, whose expected share is arithmetic on the modes virgil found.

Sources: the docstrings of `OrbitPipeline`, `OrbitPipeline.from_oifits`, `DiskPipeline`, `position_leg`, `Epochs`,
`OIData.split_by_epoch` and `OIData.with_error_floor`; virgil's `docs/pipeline.md` and `docs/orbit_methods.md` (the same
text for `pipeline.md` at `1ef68e71` and `c24a2026`); `design/orbit_alias_cycles.md` for the prior of the outlier rate.

## A. `OrbitPipeline.from_oifits`

Nights are read from the report of the `load` stage (`run(through="load")`, "groups the data into nights as given and
records the nights"). Each file holds a different number of frames, so its number of V² points says which file a row is.
Times are compared to 1e-7 d (float64 spacing at MJD 60000 is 7e-12 d; the limit is 9 ms, far below any gap used).

| | What | Expected |
|---|---|---|
| A1 | Files at T, T + 1.2 and T + 10 d, and one file holding two blocks 1.2 d apart (at T + 20 and T + 21.2) | `gap_days` default (0.5): 5 nights, each one dataset at its own mean time. `gap_days=2.0`: 3 nights: the first two files are one night of two datasets (each keeps its time), the third file is one, and the two-block file is one dataset at the mean of its frames |
| A2 | Files at T, T + 3, T + 6; `metadata` gives the second `mjd = T + 20` | 3 nights at T, T + 6, T + 20 in that order, the T + 20 night being the second file; the others keep their own times. Without `metadata`: T, T + 3, T + 6 |
| A3 | `epoch`, keys by name or path; `exclude` by file name, night and dataset name | Two files given one `epoch` label are one night of that label, whatever their gap, each keeping its own time. By file name, night and dataset name, `exclude` removes exactly the datasets named; the file excluded by name holds two nights (blocks 1.5 d apart), and both go. `run.json` holds `{key: reason}` as given |
| A4 | `period_range` not set; `run(through="search")` | `p_range` in the search stage's `aliases.json` follows the documented window (below) |

**Order of nights.** `from_oifits` and `pipeline.md` state no order. `OIData.split_by_epoch` documents "in time order", and
A2 asserts time order for the nights: the reading that a documented order means.

**A4, the documented rule** (`orbit_methods.md`, "Period window", which `pipeline.md` refers to): `p_max` is four times the
span; `p_min = 2 pi field night / (0.5 res)`, at least the night's length and 0.2 d, with `field` the median separation of the
unflagged night positions, `night` the longest run of frames with no gap above half a day, and `res` the finest fringe
spacing lambda / B_max.

Simulation: four nights at T, T + 3.1, T + 7.4, T + 10 d; four UTs; frames at -2, 0, +2 h, except the second night at
-3, 0, +3 h; channels 1.9 to 2.3 um; a point companion of flux ratio 0.2 that moves along its
orbit from frame to frame (P 13 d, periastron 1 d, e 0.15, i 50 deg, omega 30, Omega 20, a 7.5 mas); Gaussian noise,
sigma_V2 = 0.005, sigma_CP = 0.3 deg. The separations at the night centres are 6.52, 4.71, 8.05 and 5.20 mas (median 5.86,
largest 8.05), and the night lengths 1/6, 1/4, 1/6, 1/6 d (longest 0.25, typical
0.167). `res` is the smallest of lambda / |B| over the simulated samples. The expected window is
`crosscheck.orbit_cells_ref.period_window_bounds` with the night times, the median separation and the longest night:
about (6.11, 40) d.

**The search.** It must finish: status `partial` (the posterior stage is not run), `report.json` written, and the best band's
period within 1 % of 13 d. No `ValueError` is caught.

Limits: `p_max` to 1e-9 relative (rounding only). `p_min` to 2 %: it is proportional to the fitted separation. A night is fitted
with one position while the companion moves 0.4 to 1 mas during it, which displaces the fit: an independent least-squares fit of a
still companion to these files (no virgil) gives a median separation 0.9879 of the true one, and virgil's `p_min` is 0.9880 of the
rule. **Controls:** `p_min` must be more than 2 % from the rule with the largest separation
(about 8.39 d, 28 % away) and from the rule with the typical night (about 4.07 d, 48 % away).

**What A4 can and cannot see.** It holds `p_max` (four times the span) and `p_min`'s separation (median, not largest), night
(longest, not typical) and resolution. It assumes that all four nights' positions are used: with one night flagged the
median of the other three is 5.20 or 6.52 mas, 11 % from 5.86 mas, so A4 would fail. virgil's documents differ on the separation:
`orbit_methods.md` says the median, the docstring of `period_window` says the largest.

## B. `DiskPipeline`

| | What | Expected |
|---|---|---|
| B1 | `DiskPipeline(data)`; an unknown name | model `"gp"` (documented default), `error_mode` `"rescale"` (`"auto"` is rescale for `"gp"`, quoted for `"rings"`); `ValueError` for `"disk"`, `"GP"`, `""` |
| B2 | `error_scale="rescale"` on errors quoted at half the true noise, `run(through="profile")` | `processed` keeps the channels in `wavel_range` only; its errors, V² and closure phase, are the floored quoted ones times one factor s with `\|s / 2 - 1\| <= 5 / sqrt(2 N)`. With `error_scale="quoted"` they are the floored quoted ones |
| B3 | `wavel_range` and `error_floor`, `error_scale="quoted"` | `processed` keeps the channels inside [min, max] and no other, with their values; each sample, found in the file by its baseline coordinates and wavelength, has its own value and error max(quoted, floor), phases in radians (1e-6 relative: FITS storage) |

**B2 data.** Central point star and an inclined ring (radius 5 mas, Gaussian width 1.2 mas, flux 0.8 of the star,
inclination 42 deg, position angle 68 deg); four UTs, 10 hour angles from -4 to 4 h, 7 channels from 1.9 to 2.3 um, of which
`wavel_range` drops the last. True noise sigma_V2 = 0.01, sigma_CP = 1 deg (phase noise per baseline), written as 0.005 and
0.5 deg, except that one kept channel is quoted at sigma_V2 = 0.001; `error_floor={"vis": 0.005}` puts it back. N = 360 V² +
180 independent closure phases = 540 are left.

**B2 limit.** The documented scale is s² = chi² / (N - gamma), with gamma the number of parameters the data measure. For a
model that holds the truth chi² at the quoted errors is 4 chi²_nu with nu = N - gamma degrees of freedom, so s / 2 =
sqrt(chi²_nu / nu), whose standard deviation is 1 / sqrt(2 nu). The limit is 5 / sqrt(2 N) = 0.152 (s in [1.70, 2.30]):
five standard deviations if gamma is small beside N, and 4.7 if gamma were N / 10 (gamma is not read by the test). The
inverse factor, 0.5, is far outside. A model that did not hold the truth would raise s. **Changed after review:** the first
limit was 5 / sqrt(N) = 0.215; the reviewer pointed out that the spread is about 1 / sqrt(2 N). The observed value,
s / 2 = 1.0557 at both commits, was already known when the limit was tightened.

**B3 data.** Three UTs, 3 hour angles, 5 channels (1.9 to 2.3 um), quoted errors by channel V² (0.005, 0.01, 0.03, 0.04,
0.05) and closure phase (0.5, 1, 2, 3, 4) deg; `wavel_range=[1.95e-6, 2.25e-6]`, `error_floor={"vis": 0.02, "phi": 0.03}`.

## C. `virgil.orbit_cells.position_leg`

Nights are `NightSummary` objects made by the test: positions, velocities and flux from `crosscheck.orbit_cells_ref.sky_state`
with no noise, one frame a night, errors 0.1 mas, 0.3 mas/d and 0.05 in ln f, one error block with n = chi² = 20, peak
log-likelihood 100, b_k = -20. Truth: P 12 d, periastron 1.4 d, e 0.3, i 46 deg, omega 38, Omega 115, a 8.8 mas, flux 0.2.
Nights at 0, 2.3, 7.1, 12.4, 20 d, rounded to multiples of 2^-30 d; `t_anchor` the third night; cell P from 8 to 40/3 d.

| | What | Expected |
|---|---|---|
| C1 | The same fit with `t_anchor`, `t_nights` and the nights' `t_ref` all shifted by 60000 d, same key | period, semimajor axis, inclination (best mode) and ln Z unchanged; the best mode's `zeta`, squared as a complex number, is e exp(2 pi i (t_anchor - t_peri) / P), to 0.02 |
| C2 | Five nights without peaks, b_k distinct | ln Z = sum of b_k + ln B(1 + K, 9) - ln B(1, 9), K = 5, the outlier rate's Beta(1, 9) prior integrated; to 1e-9 |
| C3 | A fit whose search finds nothing, given the full fit's modes as `shared` | ln Z of the full fit |
| C3b | The full fit again, same key, given as `shared` a mode the search did not find (below) | importance samples near that mode in the number its mixture weight gives; almost none without `shared`; ln Z unchanged |

**C1 limit, from float64.** Multiples of 2^-30 below 2^16 d have at most 46 significant bits, so `t + 60000` is exact and
`(t + 60000) - (t_anchor + 60000)` is bit for bit `t - t_anchor`. A fit that uses times only relative to the anchor sees
the same numbers, so with the same key it gives the same results: limits 1e-8 relative (P, a), 1e-6 deg (i) and 1e-6 nats
(ln Z), which allow only for reduction order. (The same times are not exact in float32, where MJD 60000 is spaced by
0.004 d.) The unshifted fit must also not fail, must have `log_z_error` below 0.1, and its best mode must be the
truth to 1 % (P), 3 % (a) and 3 deg (i, not 180 - i: the retrograde orbit fails), so that "unchanged" is not two equal failures. Neither fit draws a
posterior (`posterior_draws=False`).

**C1, the anchor.** The relation between `zeta` and the anchor is stated only in the docstring of virgil's
`_orbit_coordinates.py` (`k + ih = e exp(i M_a) = zeta**2`, `M_a` the mean anomaly at the anchor), not in `position_leg`'s
("the anchor time"). Here e = 0.3 and t_anchor - t_peri = 7.1 - 1.4 = 5.7 d of P = 12 d. The limit 0.02 is about the
statistical width of e and M_a (0.1 mas errors on an 8.8 mas orbit); the data have no noise. Another night taken as the
anchor moves the point by at least 0.14 (the night at 20 d, nearly one period on), the first night by 0.58.

**C2** repeats no TC10 check: TC10 compared `oracle_evidence` with this form; here it is `position_leg`'s own `log_z`.

**C3, how the search is made to miss.** `position_leg` takes its minimal sets from the `plan` argument. The plan of a fit of
nights without peaks holds no sets, so a fit given that plan finds no mode (`modes == []`, asserted): public arguments only.
This compares virgil with itself (an agreement check of two importance estimates, different keys), not with an
independent ln Z. `|difference| <= 5 sqrt(e1² + e2²)`, and both fits must have `log_z_error` below 0.1; the same two limits hold for C3b.
The root is `self-consistency`. **Control:** the same
missed fit without `shared` must be at least 10 nats below (it samples the prior alone, against a mode five nights deep).

**C3b, a mode the search did not find.** A copy of the full fit's first mode (`dataclasses.replace`, public fields `x`,
`log_target`, `cov`, `n_inliers`) with its mean moved 20 of its own widths: x + 20 L (1, ..., 1) / sqrt(d), L L^T = cov,
d the chart dimension. The search has no mode there and the target is negligible there. The mixture is documented as
q = alpha prior + (1 - alpha) sum_m w_m t_DF(g x_m, g cov_m g^T), with w_m proportional to the Laplace evidence
ln Z_m = log_target + d/2 ln 2 pi + 1/2 ln |cov|, split over the images g: alpha = 0.1 and DF = 5 (`mode_search.ALPHA`,
`DF`) and 16 images (a group of order 16, identity included: docstring of `_symmetry_images`). A draw of a t_5 lies within
squared Mahalanobis distance d F_0.9 of its mean with probability 0.9, F_0.9 the 0.9 quantile of F(d, 5). So each of n
draws falls in that ball round the moved mean with probability p = 0.9 (0.9 w / 16), w the moved mode's share of the
Laplace evidences of the found modes and itself (1/3 here, two found modes and a copy of one). The count is binomial:
|count - n p| <= 5 sqrt(n p (1 - p)). With n = 20000 (`n_is`, both fits of this pair), n p is about 340 and the limit
about 90: a factor two in the weight fails, and so does a mixture without the component. **Control:** the same fit without
`shared` has at most n p / 20 draws in the ball, which also bounds what the prior and the other components put there.
ln Z of the two must agree as in C3.

## Planted mistakes

Each alone in a private copy of virgil; each must fail the named check.

| | Mistake | Check |
|---|---|---|
| 1 | `from_oifits` reads with the default `gap_days`, whatever was passed | A1 |
| 2 | `Epochs(mapping, times=keep or None)` -> `Epochs(mapping)` | A2 |
| 3 | `with_error_scale(factor)` -> `with_error_scale(1.0 / factor)` in `DiskPipeline.processed` | B2 |
| 4 | `DiskPipeline._default_model` returns `"rings"` | B1 |
| 5 | `position_leg` does not subtract `t_anchor` from `t_nights` | C1 |
| 6 | `position_leg` leaves `shared` out of the mixture | C3 |

Added after an independent review of the first tests, which planted mistakes they missed:

| | Mistake | Check |
|---|---|---|
| 7 | the period window takes the largest separation, not the median | A4 |
| 8 | `processed` rescales `self.data` instead of the floored, cut data | B2 |
| 9 | `exclude` by file name removes only the file's first dataset | A3 |
| 10 | `position_leg` subtracts the first night's time instead of `t_anchor` | C1 |
| 11 | `shared` is used only when the search finds no mode | C3b |
| 12 | V² and its errors in reverse order against the baselines | B3 (missed by the checks before the tenth commit) |
| 13 | cos i with the wrong sign | C1 (missed by the checks before the tenth commit) |

## Observed

The same at `c24a2026` and `1ef68e71`, with the checks of the tenth commit (A4, B3, C1) and the eighth (B2, C3b).

| Check | Observed | Limit |
|---|---|---|
| A4 | `p_range` = (6.0366, 40.0) d: `p_min` 1.2 % from the rule; 28 % from the largest-separation value, 48 % from the typical-night value; best period 13.0027 d, no flags | 2 %; both controls more than 2 %; period 1 % |
| B2 | s / 2 = 1.0557 | \|s / 2 - 1\| <= 0.152 |
| C3b | 373 of 20000 draws near the moved mean, 0 without `shared`; ln Z differs by 0.0013 | 337.5 +/- 91; at most 16.9 |

B2's s / 2 at the test's seed is 1.8 standard deviations (1 / sqrt(2 N) = 0.030) from 1. With its noise seed replaced by 1, 2 and 3
(copies of the test file, `c24a2026` only), s / 2 = 1.008, 1.008 and 0.998. B2 is one noise draw, not an ensemble, so its root is
`mathematics` only.

## Not covered

Errors for unknown `metadata` or `exclude` keys (no docstring states them). `gap_days` for an `Epochs` or dict input (not
used there). A `period_range` window cut by `n_bands_max`; a `period_range` that is set. Relative error floors; floors with
four telescopes (floored before whitening). The `geometry`, `compare` and `posterior` stages of the disk pipeline, and
`error_scale="fit"`. The orbit search's result on the A4 scene, beyond its best period. Which nights the period window leaves out as flagged (A4). A `metadata` `mjd` in the orbit likelihood (below). `position_leg` with a marginalized jitter, or a partial miss (a search that finds some modes).

## Change log

| commit | what changed | changed after seeing a result | note |
|---|---|---|---|
| first | the file as above | no | before any run of the tests against virgil |
| second | A4: the companion follows a circular 13 d orbit (it was at four unrelated position angles); search effort raised (`n_candidates` 4 to 8, `n_refine` 1 to 2, `max_steps` 5 to 60, `n_is` 20 to 100). No limit or expected value changed | yes | the first run stopped with a `ValueError` inside virgil before reaching the check. The `ValueError` also occurs at default effort (below) |
| second | B2 is tier A and not `slow` (it takes under 30 s) | yes | so that every PR runs it |
| third | A3: the file excluded by name holds two nights. A4: unequal separations, one longer night, one wrong stamp corrected through `metadata`, default search effort. B2: a `wavel_range` and a floor on the rescaled run (7 channels, 6 kept, so N and the limit are unchanged). C1: best mode only, no posterior draws (time), and the anchor check. C3: root `self-consistency`, ln Z asserted before its error, and C3b | yes (independent review) | committed before these checks first ran; no limit loosened |
| fourth | A4: back to the earlier scene and search effort with the narrowed claim, keeping the wrong stamp | yes | the unequal scene raised the `ValueError`, and was wrongly taken to be the cause |
| fifth | A4: the unequal scene and default effort of the third commit again, without the wrong stamp; no limit changed | yes | the earlier scene raised too with the wrong stamp and completed without it: the unequal scene had not yet been tried without one |
| sixth | A4: back to the equal scene without a wrong stamp (the scene of the second commit), claim narrowed | yes | the unequal scene raised the `ValueError` without the stamp too |
| seventh | C1: the sentence on how far a wrong anchor moves the point was wrong; no check or limit changed | no (arithmetic) | |
| eighth | A4: the unequal scene and one longer night replace the equal scene, `p_range` read from `aliases.json`, compared through `period_window_bounds`, two controls. C3b: a mode the search did not find, counted against its weight (it was: the samples differ). B2: 5 / sqrt(N) to 5 / sqrt(2 N), a tighter limit. C1: headline metric `zeta2_error` (was `log_z_shift`). The `metadata` `mjd` finding reworded from measurements | yes (second review) | known before this commit: A4's `p_min` on this scene, B2's observed value, and C3b's counts from one trial script at n = 2000 (37 to 39 near the moved mean, expected 34, none without `shared`) |
| ninth | observed values added; no check or limit changed | yes | |
| tenth | A4: the companion moves within a night, on an orbit of e = 0.15 (it was circular and still within a night, which no orbit gives), the search must finish and find the period, and no `ValueError` is caught; limits unchanged. B3: samples matched by coordinates, not by sorted values. C1: no `180 - i`. Roots: B2 `mathematics` only; A2 and A3 `self-consistency` | yes (Carbon review) | with motion but e = 0 the search still found no valid mode at this effort; it did with `n_candidates` 32, `n_refine` 6, `max_steps` 200, `n_is` 500. With e = 0.15 it does at the effort already set |
| fourth | B1 (default model, refused names) has the root `self-consistency`, not `mathematics` | no | documented behaviour, not a calculation; no check, value or limit changed |

## Found while running

**The orbit `search` stage can raise from its own plot.** When no period band has a finite evidence (flags
`hessian-not-positive-definite`, `no-valid-mode`), it writes `aliases.json` and then raises `ValueError: zero-size array to
reduction operation minimum` at `ax.set_ylim(max(delta.min(), -200.0), 5.0)` in `pipeline/orbit.py`, where one would expect
a "no orbit" verdict. Seen at `c24a2026` in the first run (A4's first scene, `max_steps=5`, `n_is=20`), and then, with a
separate script, at both `c24a2026` and `1ef68e71` at virgil's default search effort: four unrelated position angles (20,
75, 310, 160 deg, 6 mas), with `max_grid=41`, `primary_diam=None`, quicklook off and every other setting at its default. It
is therefore not only a matter of too little effort. With A4's narrower settings (`a_range=(3, 9)`, `ecc_max=0.3`,
`n_peaks=2`, `vis_amp` and `flip_flux` off) the same files completed, one band of three with a finite evidence, flagged
`poor-fit`. A4's scene before the tenth commit raised it at both commits (one band, `no-valid-mode`). The tests do not
assert this behaviour.

**A `metadata` `mjd` does not reach the per-sample likelihood.** `from_oifits` documents `mjd` as "the night's time, when
the file's stamp is wrong or absent". The night's time and the period window use it, and so does `Epochs.loglike`, but
`data.mjd` keeps the file's stamp (`Epochs(times=...)` does not change it; checked with a script at both commits), and
`model_loglike(scene, data)` evaluates an orbit at each sample's `data.mjd`. Measured at `c24a2026` only, by the coordinating
session's script and re-run for this spec: four nights with a companion that moves on a known circular 13 d orbit, also
within a night, and the true orbit as the scene. The sum of `model_loglike` over the nights:

| stamps of the third night | sum of `model_loglike` |
|---|---|
| right | 1657.3 |
| 0.05 d late, corrected through `times` | 993.2 |
| 0.5 d late, corrected through `times` | -58190.7 |
| 0.5 d late, not corrected | -58190.7 |

What this does to the result of the orbit search is not established here. The tests assert none of it, and A2 reads the
given `mjd` from the `load` report only.

**The period window's separation.** `docs/orbit_methods.md` says the median separation of the unflagged night positions;
the docstring of `period_window` (`aliases.py`) says the largest.

`DiskPipeline.processed` says it is the data after the floor and, once the `profile` stage has estimated it, the error scale.
With the default options (rescale) and before any run, reading it raises `RuntimeError` instead of returning the unscaled
data (checked with a script; not asserted by the tests).
