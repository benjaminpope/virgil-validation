# TC16d: options of `OrbitPipeline`, `DiskPipeline` and `position_leg` that no test set

Six planted mistakes passed the existing tests of these three nodes, because the option that carries each was never given a
value that matters. The new tests (`tests/test_pipeline_options.py`) set those options, through virgil's public API only,
and mostly need no fit.

This file is committed before the new tests first run against virgil.

## This is not a blind test

virgil's source was read (the planted mistakes are lines of it). virgil is expected to pass. Expected values come from
arithmetic or from the test's own simulation (`crosscheck`), never from virgil's output, except where a row says that two
virgil runs are compared with each other (C1, C3).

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
| A4 | `period_range` not set; `run(through="search")` | `summary` of the search stage, `p_range`, follows the documented window (below) |

**Order of nights.** `from_oifits` and `pipeline.md` state no order. `OIData.split_by_epoch` documents "in time order", and
A2 asserts time order for the nights: the reading that a documented order means.

**A4, the documented rule** (`orbit_methods.md`, "Period window", which `pipeline.md` refers to): `p_max` is four times the
span; `p_min = 2 pi field night / (0.5 res)`, at least the night's length and 0.2 d, with `field` the median separation of the
unflagged night positions, `night` the longest run of frames with no gap above half a day, and `res` the finest fringe
spacing lambda / B_max.

Simulation: four nights at T, T + 3.1, T + 7.4, T + 10 d; four UTs; frames at -2, 0, +2 h (so `night` = 1/6 d); channels
1.9 to 2.3 um; a point companion of flux ratio 0.2, at rest within a night, on a face-on circular orbit of radius 6 mas and
period 13 d (so the median separation is 6 mas whichever nights are flagged); Gaussian noise, sigma_V2 = 0.005,
sigma_CP = 0.3 deg. `res` is the smallest of lambda / |B| over the simulated samples. p_min is about 4 d, p_max 40 d.

Limits: `p_max` to 1e-9 relative (rounding only). `p_min` to 2 %: it is proportional to the fitted separation, whose noise
is of order 0.02 mas (0.3 %) here.

**What A4 can and cannot see.** It holds `p_max` (four times the span) and the scale of `p_min` with separation, night
length and resolution together (lambda's mean for its smallest is 10 % away; the night length left out, a factor 6). With
equal separations and equal nights it **cannot** tell the median separation from the largest, or the longest night from a
typical one. virgil's documents differ on the first: `orbit_methods.md` says the median, the docstring of `period_window`
says the largest.

**The unequal scene that would tell them apart is not used.** An orbit inclined 50 deg, radius 7.5 mas (separations 7.24,
5.07, 6.31, 5.48 mas) with one night of 6 h, at virgil's default search effort and A4's other settings, raised the
`ValueError` below at both commits: no period band had a finite evidence, so the test never reached its assertions. The
`aliases.json` written before the error held `p_min` = 6.1447 d, which is 0.012 % from the documented rule with the median
and the longest night (the largest separation would give 7.55 d). Why no band fits is not known (the companion is at rest
within each night, the orbit model is not); the scene was not tuned further.

## B. `DiskPipeline`

| | What | Expected |
|---|---|---|
| B1 | `DiskPipeline(data)`; an unknown name | model `"gp"` (documented default), `error_mode` `"rescale"` (`"auto"` is rescale for `"gp"`, quoted for `"rings"`); `ValueError` for `"disk"`, `"GP"`, `""` |
| B2 | `error_scale="rescale"` on errors quoted at half the true noise, `run(through="profile")` | `processed` keeps the channels in `wavel_range` only; its errors, V² and closure phase, are the floored quoted ones times one factor s with `\|s / 2 - 1\| <= 5 / sqrt(N)`. With `error_scale="quoted"` they are the floored quoted ones |
| B3 | `wavel_range` and `error_floor`, `error_scale="quoted"` | `processed` keeps the channels inside [min, max] and no other, with their values; each error is max(quoted, floor), phases in radians (1e-6 relative: FITS storage) |

**B2 data.** Central point star and an inclined ring (radius 5 mas, Gaussian width 1.2 mas, flux 0.8 of the star,
inclination 42 deg, position angle 68 deg); four UTs, 10 hour angles from -4 to 4 h, 7 channels from 1.9 to 2.3 um, of which
`wavel_range` drops the last. True noise sigma_V2 = 0.01, sigma_CP = 1 deg (phase noise per baseline), written as 0.005 and
0.5 deg, except that one kept channel is quoted at sigma_V2 = 0.001; `error_floor={"vis": 0.005}` puts it back. N = 360 V² +
180 independent closure phases = 540 are left.

**B2 limit.** The documented scale is s² = chi² / (N - gamma), with gamma the number of parameters the data measure, so for a
model that holds the truth s has a relative standard deviation of 1 / sqrt(2 (N - gamma)), at most 1 / sqrt(N) if gamma is at
most N / 2. The limit is five of those, 0.215: s in [1.57, 2.43]. The inverse factor, 0.5, is far outside. A model that did not
hold the truth would raise s; the ring is smooth and the noise large enough for the default process to hold it.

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
| C3b | The full fit again, same key, given its first mode as `shared` | the importance samples (`x_is`) differ; ln Z of the full fit |

**C1 limit, from float64.** Multiples of 2^-30 below 2^16 d have at most 46 significant bits, so `t + 60000` is exact and
`(t + 60000) - (t_anchor + 60000)` is bit for bit `t - t_anchor`. A fit that uses times only relative to the anchor sees
the same numbers, so with the same key it gives the same results: limits 1e-8 relative (P, a), 1e-6 deg (i) and 1e-6 nats
(ln Z), which allow only for reduction order. (The same times are not exact in float32, where MJD 60000 is spaced by
0.004 d.) The unshifted fit must also not fail, must have `log_z_error` below 0.1, and its best mode must be the
truth to 1 % (P), 3 % (a) and 3 deg (i), so that "unchanged" is not two equal failures. Neither fit draws a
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
| 7 | the period window takes the largest separation, not the median | none: the unequal scene is not used |
| 8 | `processed` rescales `self.data` instead of the floored, cut data | B2 |
| 9 | `exclude` by file name removes only the file's first dataset | A3 |
| 10 | `position_leg` subtracts the first night's time instead of `t_anchor` | C1 |
| 11 | `shared` is used only when the search finds no mode | C3b |

## Not covered

Errors for unknown `metadata` or `exclude` keys (no docstring states them). `gap_days` for an `Epochs` or dict input (not
used there). A `period_range` window cut by `n_bands_max`; a `period_range` that is set. Relative error floors; floors with
four telescopes (floored before whitening). The `geometry`, `compare` and `posterior` stages of the disk pipeline, and
`error_scale="fit"`. The median separation and the longest night in the period window (A4). The search's use of a `metadata` `mjd` (below). `position_leg` with a marginalized jitter, or a partial miss (a search that finds some modes).

## Change log

| commit | what changed | changed after seeing a result | note |
|---|---|---|---|
| first | the file as above | no | before any run of the tests against virgil |
| second | A4: the companion follows a circular 13 d orbit (it was at four unrelated position angles); search effort raised (`n_candidates` 4 to 8, `n_refine` 1 to 2, `max_steps` 5 to 60, `n_is` 20 to 100). No limit or expected value changed | yes | the first run stopped with a `ValueError` inside virgil before reaching the check. The `ValueError` also occurs at default effort (below) |
| second | B2 is tier A and not `slow` (it takes under 30 s) | yes | so that every PR runs it |
| third | A3: the file excluded by name holds two nights. A4: unequal separations, one longer night, one wrong stamp corrected through `metadata`, default search effort. B2: a `wavel_range` and a floor on the rescaled run (7 channels, 6 kept, so N and the limit are unchanged). C1: best mode only, no posterior draws (time), and the anchor check. C3: root `self-consistency`, ln Z asserted before its error, and C3b | yes (independent review) | committed before these checks first ran; no limit loosened |
| fourth | A4: back to the earlier scene and search effort with the narrowed claim, keeping the wrong stamp | yes | the unequal scene raised the `ValueError`, and was wrongly taken to be the cause |
| fifth | A4: the unequal scene and default effort of the third commit again, without the wrong stamp; no limit changed | yes | the earlier scene raised too with the stamp, so the stamp was the cause (below): the unequal scene had not yet been tried |
| sixth | A4: back to the equal scene without a wrong stamp (the scene of the second commit), claim narrowed | yes | the unequal scene raised the `ValueError` without the stamp too |
| seventh | C1: the sentence on how far a wrong anchor moves the point was wrong; no check or limit changed | no (arithmetic) | |

## Found while running

**The orbit `search` stage can raise from its own plot.** When no period band has a finite evidence (flags
`hessian-not-positive-definite`, `no-valid-mode`), it writes `aliases.json` and then raises `ValueError: zero-size array to
reduction operation minimum` at `ax.set_ylim(max(delta.min(), -200.0), 5.0)` in `pipeline/orbit.py`, where one would expect
a "no orbit" verdict. Seen at `c24a2026` in the first run (A4's first scene, `max_steps=5`, `n_is=20`), and then, with a
separate script, at both `c24a2026` and `1ef68e71` at virgil's default search effort: four unrelated position angles (20,
75, 310, 160 deg, 6 mas), with `max_grid=41`, `primary_diam=None`, quicklook off and every other setting at its default. It
is therefore not only a matter of too little effort. With A4's narrower settings (`a_range=(3, 9)`, `ecc_max=0.3`,
`n_peaks=2`, `vis_amp` and `flip_flux` off) the same files completed, one band of three with a finite evidence, flagged
`poor-fit`. The tests do not assert this behaviour.

**A `metadata` `mjd` does not reach the orbit likelihood.** `from_oifits` documents `mjd` as "the night's time, when the file's
stamp is wrong or absent". The night's time and the period window use it, but `data.mjd` keeps the file's stamp
(`Epochs(times=...)` does not change it; checked with a script at both commits), and `OIData.model` evaluates an orbit at
each sample's `data.mjd` (read in the source, not measured in the likelihood). With one of four files stamped 100 d late
and corrected through `metadata`, `search` found no band with a finite evidence and raised the `ValueError` above, at both
commits with the equal-separation scene; the same equal-separation scene without the wrong stamp completed. The tests do not assert this,
and A2 reads the given `mjd` from the `load` report only.

**The period window's separation.** `docs/orbit_methods.md` says the median separation of the unflagged night positions;
the docstring of `period_window` (`aliases.py`) says the largest.

`DiskPipeline.processed` says it is the data after the floor and, once the `profile` stage has estimated it, the error scale.
With the default options (rescale) and before any run, reading it raises `RuntimeError` instead of returning the unscaled
data (checked with a script; not asserted by the tests).
