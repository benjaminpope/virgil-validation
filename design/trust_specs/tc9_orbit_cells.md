# TC9: four `virgil.orbit_cells` nodes

Written and committed before the tests first ran against virgil. Test file `tests/test_orbit_cells_summaries.py`; blind
reference `tests/_orbit_cells_reference.py` (written by an agent given only the mathematical statement of the four items).
The tests were chosen after VR-1's first look, aimed at nodes the trust graph showed as unverified.

Sources of the expected values: the docstrings of virgil at `1ef68e71` and `c24a2026` (the functions, `_labels`,
`_best_peaks`, `_peak_precision`, `_symmetry_images`, `_Space.decode_jitter`, `position_leg`) and the comment that declares
`JITTER_RANGE`. The graph gives `orbits/epochs.md` as these nodes' documentation: that is this repository's
`docs/orbits/epochs.md`, which describes other `orbit_cells` tests and does not name these four functions. virgil has no
page of that name; its `docs/api/orbit_cells.md` only lists functions, and `docs/orbit_methods.md` does not name these four.

## `jitter_draws(fits, p)`

- The weights sum to one. Cell `i` carries `p_i / Σp` over the cells that are used. Inside a cell the weights are
  proportional to `exp(log_w)`, so a constant added to one cell's `log_w` changes nothing.
- A cell with `p = 0`, without draws, or with no finite `log_w` is skipped and the others are renormalized. A non-finite
  `p` gives `None`; so does a list with no usable cell.
- The values are the decoded `σ_J` in mas, log-uniform on `[1e-3, 3]` mas (`JITTER_RANGE`) in the chart's last coordinate
  `w`. The chart's prior on `w` is standard logistic, so log-uniform means `σ_J = lo (hi/lo)^(1/(1+e^-w))`.
- Expected weights: the blind reference's group normalization. Stand-in objects carry `x_is`, `log_w` and
  `space.decode_jitter`; one real `CellFit` from `position_leg` checks the decoding by hand.

## `jitter_quantile(draws, q)`

virgil's documentation says only "weighted quantile". The definition used here is the standard inverse of the weighted
distribution function, taken from the package brief and not from virgil: the smallest value whose cumulative weight, in
increasing order of value, reaches `q`. The documentation states nothing about an exact tie between `q` and a cumulative
weight, so `q` is tested only away from ties (`q = 0` and `q = 1`, where all conventions of this definition give the
smallest and largest value, included; all weights positive). Cases: unsorted values, tied values, unequal weights, one draw.

## `fit_chi2(fit, mode)`

A catalogue of nights is built about a known orbit: the true `(p, v)` of each night from `crosscheck` (independent Kepler
solution and its analytic derivative) plus a chosen offset, with a full 5×5 covariance with strong correlations.

The `(p, v)` of a multi-frame night is not the instantaneous state: the docstring of `_Space.night_states` says it is the
least-squares fit of `p + v (t - t_ref)` to the orbit's positions at the night's frame times (equal weights here), so the
test makes that fit itself. A single-frame night takes the position at its time.

- `quoted`: `Σ rᵀC⁻¹r / n` over inlier nights, `C` the quoted `(p, v)` covariance (`(p)` alone on a single-frame night).
- `total`: the same with `σ_J²` added to the two position variances only (none on `v`).
- `n` is the number of data (2 or 4 per inlier night), `n_inliers` the nights, `jitter` the decoded `σ_J` of the mode.
- Fitted error scales enter neither number ("scale 1"), so the mode is given scales different from one.
- An outlier night is one whose floor `b_k` is above its best peak's likelihood (`_labels`); it enters nothing. The
  catalogue makes the split unambiguous: the outlier is hundreds of σ away.
- A night's peak is its best one at the mode under the chosen label, not the first listed: one night lists first the
  mirror image of its peak, `-(p, v)`.
- With a fixed jitter (`position_leg`'s default, `jitter=0.0`; also tried at 0.15 mas) `σ_J` is that number.
- With two error blocks the quoted precision is the sum of the blocks' Hessians, so the expected numbers are unchanged.
- A peak that is nearer the orbit but 25 lower in log likelihood than the night's own, listed first, is not taken.
- The label sign: a catalogue with every `(p, v)` negated gives the same numbers.
- No inlier night: `quoted` and `total` are `nan`, `n = n_inliers = 0`. `mode=None` takes the mode of largest Laplace
  `ln Z` (`log_target + d/2 ln 2π + ½ ln|cov|`); with no modes, all are `nan` or 0.

Expected values: the blind reference's dense solves. The modes are written by the test at the chart vector of the true
orbit (`truth_chart` does the wiring; the expected numbers do not depend on it). A fault of `truth_chart` alone, or of
the chart's decoding alone, would show as large residuals. A fault the two share cancels: the decoded orbit is then
still the true one, so the expected numbers stand, but the chart itself is not checked here. The test also asserts that
the decoded mode carries an error scale of 2, so that "neither is rescaled" is exercised.

## `truth_distance2(space, mode, x_true)`

The squared Mahalanobis distance under `mode.cov`, minimized over the identity and the images of the target's symmetries,
with the radius of `y_z` of the truth set to the mode's. Chart: `x = (w_P, y_z[4], w_a, y_ζ[2], w_f, w_s, w_J)`. The
symmetries, from `_symmetry_images`: `y_z[0:2]` and `y_z[2:4]` change sign independently; `y_ζ → -y_ζ`; the label swap
`y_z → (-y1, y0, -y3, y2)`; they generate a group of order 16, built in the test from these sentences. Expected values: the
blind reference's minimum over those maps. A truth equal to the mode or to any of its images, at any radius, gives 0; a
small displacement `δ` that does not change `|y_z|` gives `δᵀC⁻¹δ`. As support for the list, virgil's likelihood is
checked to be the same at all 16 images; that is virgil against itself, so it is marked a guard and is not evidence for
the node.

`truth_distance2` is checked at `d = 10` (fixed jitter), 11 (marginalized) and 12 (two error blocks).

## Tolerances

Weights and quantiles: `1e-12` (float64 sums). `χ²`: relative `1e-7`; the errors are the roundoff of the chart's logit and
its inverse, of the Kepler solutions and of dense solves with condition numbers below `1e4`, all far smaller, set against
residuals of order `σ`. Distances: relative `1e-9`; zero distances below `1e-12`.

## Wrong versions

Each is computed in the test and must differ from virgil's value by far more than the tolerance.

- Draws: weights normalized over all cells at once; `p` ignored; the undecoded coordinate returned.
- Quantile: unweighted; unsorted.
- `χ²`: not divided by `N`; `total` with `σ + σ_J` (added to the position standard deviations at the same correlations);
  outlier nights counted in `N` and the sum; correlations ignored.
- Distance: the covariance in place of its inverse; symmetries ignored; not squared. Added after review: the truth's
  radius left as it is, and the mode rescaled to the truth's radius instead.

The cases with a mirror-image rival, a fixed jitter, two error blocks and posterior draws that differ from the
importance draws were added after an independent review of the first version.

Added after a third review: the nearer but less likely peak; zero weights in `jitter_quantile`; `truth_distance2` at
`d = 10` and 12; and two wrong versions of `fit_chi2`, covariances rescaled by the mode's error scale and the jitter
added to the velocity variances too.

## Not covered

- The chart parameterization itself (`truth_chart` and the decoding of `x`).
- `rescalable=False` nights (gains or closure offsets).
- float32.
- Outlier nights near the floor: the inlier rule is tested only far from its threshold, so adding 10 nats to the floor
  goes unnoticed.
- Exact ties of cumulative weight in `jitter_quantile`.
- The definition of the quantile is the package brief's, not virgil's documentation, which says only "weighted quantile".

## Seeds

The catalogue and all cases are written out, with no random numbers. The only generator is the `jax.random.PRNGKey` given
to `position_leg`; the checks on that fit compare `jitter_draws` with the fit's own draws, so they hold at any seed.
