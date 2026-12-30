# TC16b: the orbit search's period domain, anchors, cells and night flags

Written and committed before the tests first ran against virgil. One test file, `tests/test_orbit_search_setup.py`, with a blind
reference beside it, `tests/_orbit_search_setup_reference.py` (written from the reference specification below by a session that
was given nothing else). Chosen after VR-1's first look: the audit judged the first five nodes weak, because later checks use
their numbers without asserting them. Corrected after review: `tests/test_042_orbit_cells_arcs_aliases.py` does assert anchors,
`sigma_min`, `binding` and cell masses on one example.

Nodes: `virgil.orbit_cells.period_domain`, `virgil.orbit_cells.choose_anchors`, `virgil.orbit_cells.make_cells`,
`virgil.orbit_cells.CellFit` (`failed`), `virgil.epochs.sidelobe_flags`, `virgil.arcs.NightMotion` (`take`).

`tests/test_042_orbit_cells_arcs_aliases.py` already runs these on one example each; it is not repeated. `search_plan` is out of
scope.

Night summaries are built directly, not fitted: hand-chosen times, and best-peak position covariances that are isotropic for the
checks claimed under `mathematics`. One set of nights and one anchor case have anisotropic, correlated covariances, so that
sqrt(trace/2) differs from sqrt(trace), sqrt(det), the largest eigenvalue and either axis; they are claimed under
`self-consistency` only (see "Changed after the second review"). virgil's simulator
is not used.

## Checks

### A. `period_domain` (docstring)
1. Every returned field against the reference, for unevenly spaced nights in shuffled order: `p_cut` is twice the shortest gap
   between consecutive merged nights, `p_max = 2π a_hi span / sigma_min`, `binding`, `a_hi`, `span`, `sigma_min`. The span is
   that of all times given, before merging.
2. Merging: observations closer than `gap_days` are one night at their mean time; a chain of three, each closer than `gap_days`
   to the next but not the ends, is one night. The times are chosen so that the first time, the median, the midpoint or no
   merging would each give another `p_cut`. Two non-default `gap_days` change the result as the reference says.
3. `p_floor` binds when it exceeds twice the shortest gap, and `binding` says so; default (0.2 d) and explicit.
4. `p_range` replaces both limits, sets `overridden` and `binding`, still reports `span` and `sigma_min`, and works with one night.
5. `a_range`: only the upper end matters (default 30 mas). A night without a peak counts in the times but not in `sigma_min`.
6. `n0_mass`, the prior mass of P > span: inside the domain, 0 when the domain lies below the span, 1 when it lies above it.
7. `self-consistency`: every field for nights with anisotropic, correlated errors and a chain that ends the span.
8. Refused (`ValueError`): fewer than two nights with a peak; all nights within `gap_days`; an empty domain.

### B. `choose_anchors` (docstring)
1. The best night in the first quarter of the span and the best in the last, not a better night in the middle half (including
   one between a quarter and a third); each differs from the first and last night in time and from the overall best. Input order
   shuffled.
2. A quarter with no night that has a peak falls back to the earliest (latest) night with a peak.
3. If both choices are one night, the earliest and latest nights with a peak.
4. Nights without peaks are never returned. Refused: one night with a peak; two with a peak at the same time.
5. `self-consistency`: check 1 with anisotropic, correlated errors, where sqrt(trace/2) and the determinant order the nights
   differently.

The span is that of all the nights given: with the span of the nights with a peak only, no quarter could be empty, and the
documented fallback would never act.

### C. `make_cells` (docstrings of `make_cells`, `alias_bands`, `Cell`)
1. Default edges against the reference: labels N, both limits of every cell, order by N, for a domain that starts and ends inside
   a cell, and for one whose longest period is below 2T (no N = 0 cell).
2. Each `log_mass` against the reference, cell by cell.
3. `p_edges` given: the limits are those edges and the masses follow. Refused: wrong number of edges, edges out of order, an edge
   outside the domain.

Exchanging `t_a` and `t_b` is not documented; what happens is reported, not asserted.

### D. `sidelobe_flags` (docstrings of `sidelobe_flags`, `NightFlag`, `marginal_loglike`)
Data are simulated with the reference's visibility and Gaussian noise of known size. One call with four nights and default
thresholds: (i) best peak at the prediction: `None`; (ii) far away and the surface there close to the peak: flagged; (iii) far
away and the surface much worse: `None`; (iv) predicted flux above 1, whose reflected position (−x, −y, 1/f) is close to the
peak: `None`, while without the reflection it would be flagged.
2. The flag's `code` is `orbit-prefers-secondary` and `blocking` is False. A `NightFlag` made without `blocking` blocks.
3. Moving `k_sigma` across the reference distance, `delta_nats` across the reference gap, and `dof` so that the gap crosses
   `delta_nats`, each turns the flag on and off.
4. The distance uses the full covariance: a case where ignoring the correlation changes the outcome.
5. Closure phases: a night predicted at (−x, −y, f), with closure phases to 0.005 rad. Squared visibilities tie there, closure
   phases change sign, so it is not flagged; with the closure phases left out the reference flags it (asserted as a premise).

### The surface in D

Taken from documentation, stated here before the reference was written.

- `marginal_loglike` (docstring) and docs/orbit_methods.md, "Scale-marginalized scoring": up to a constant,
  `m = −Σ_b (ν_b/2) ln χ²_b` over the observable blocks b (here squared visibilities and closure phases), χ²_b on the quoted errors
  and ν_b the block's number of independent observables. `dof` (a fraction of ν_b) multiplies ν_b, so it scales every difference
  of m. An empty block is left out.
- docs/conventions.md: `V = (1 + f exp[−2πi (u x + v y)/λ]) / (1 + f)` for a companion at (x East, y North) with flux ratio f;
  the closure phase is φ_ab + φ_bc − φ_ac; an uncorrelated phase residual Δ enters χ² as `(2 sin(Δ/2)/σ)²`. Three telescopes
  give one triangle per frame and channel, so no closure phases are correlated.
- The same docs: fluxes are in (0, 1], since a binary with f > 1 at r is the one with 1/f at −r. So a predicted flux above 1 is
  read at the reflected position, for both the distance and the surface.
- `sidelobe_flags` (docstring): flagged when the best peak is more than `k_sigma` from the predicted position, in the metric of the
  night's position covariance, `d² = Δᵀ C⁻¹ Δ`, and the surface there is within `delta_nats` of the peak: `m(peak) − m(predicted)
  ≤ delta_nats`.

Every outcome asserted in D is one the reference decides with at least 30% margin: `d ≤ 0.7 k_sigma` or `d ≥ 1.3 k_sigma`, and the
gap `≤ 0.7 delta_nats` or `≥ 1.3 delta_nats`. The tests assert these premises on the reference before they look at virgil.

### E. Small ones
1. `CellFit.failed` (docstring) for the four combinations of `at_floor` and `nonfinite`; `unreliable` and `undersampled` alone do
   not make it fail; the optional flags default to False.
2. `NightMotion.take` with a boolean mask, and with an index list out of order: every per-night field follows, and the original is
   unchanged. (All four fields of `NightMotion` are per night.)

## Where the documentation is silent or uneven

- The position error of a night is documented as "the night's position error"; that it is sqrt(trace/2) of the best peak's 2×2
  position covariance (the rms per axis) is in no public text. A7 and B5 pin it, as current behaviour.
- That `span` is taken before merging is not stated. A7 pins it, as current behaviour.
- `gap_days`: "less than `gap_days` apart merge" (`period_domain`) and "no gap longer than `gap_days`" (`OIData.epochs`) differ at
  exact equality. No case here sits on the boundary.
- `Cell` says cell N = 0 is `P > T`; the default edges it also documents (T/P half-integers) make it `P > 2T`, while
  `PeriodDomain.n0_mass` is the mass of `P > span`. C follows the edges.
- A one-night `p_range` domain has span 0, so the documented `n0_mass` (mass of P > span) is 1. Whether virgil returns that is
  not asserted here; it is reported (it returns 0). A strict finding test and a `trust/ledger.yml` entry are queued for after the tag
  `vr1-results`: the VR-1 freeze counts a new file with an xfail as an added skip, and excludes ledger changes.

## Tolerances

All quantities of A to C are closed forms in float64. With ε = 2.2e-16 and a safety factor 4:

- merged times: a mean of k times near t costs at most k + 1 operations on t, so `p_cut = 2 (mean − mean)` over n observations is
  within `δ_cut = 4 · 2 (2n + 2) ε t_max` (days). A `p_floor` or `p_range` limit is exact.
- `span`: one subtraction, relative 4ε. `sigma_min`: sum, halving and root, relative 16ε. `p_max = 2π a span/σ`: at most 10
  operations in all, relative 40ε. `a_hi`: exact.
- `n0_mass = ln(p_max/span)/ln(p_max/p_cut)`: the two logarithms carry the relative errors of their arguments, so it is within
  `4 (2 (12ε + δ_cut/p_cut)/ln(p_max/p_cut) + 3ε)`; a clipped 0 or 1 is exact.
- cell limits `T/(N ± 1/2)`: two operations, relative 12ε; limits taken from the domain or from `p_edges` are exact.
- `log_mass = ln(w/L)`, `w = ln(p_hi/p_lo)`, `L = ln(P_max/P_cut)`: within `4 (8ε/w + 2ε/L + 2ε (1 + |log_mass|))`.
- labels, order, indices, flags and `take`: exact.

For D only the 30% margins matter. A, B, C and E have no random inputs. D's noise is random; its premises hold at any seed by
construction (the far cases are tens of sigma away and the near ones at or within one; the large gap is far above 13 nats and the
small ones near 0).

## Wrong versions each check must reject

Fixed before any test was written. Each is put into virgil inside the test file, and is also planted in a private copy of virgil.

| # | Wrong version | Check |
| - | - | - |
| 1 | position error: trace/2 becomes trace; the largest axis of the ellipse | A7 |
| 2 | `p_cut` without the factor 2 | A1 |
| 3 | first time of a merged night in place of the mean | A2 |
| 4 | merging removed | A2 |
| 5 | `p_floor` ignored | A3 |
| 6 | `a_range[0]` for a_hi | A1, A5 |
| 7 | span from merged nights | A7 |
| 8 | largest error for `sigma_min` | A1 |
| 9 | `n0_mass` uses 2 span | A6 |
| 10 | anchors: overall best night, no quarters | B1 |
| 11 | a third for a quarter | B1 |
| 12 | fallback removed or swapped | B2 |
| 13 | same-night rule removed | B3 |
| 14 | cells: `p_lo` and `p_hi` swapped | C1 |
| 15 | `log_mass` without dividing by the total | C2 |
| 16 | `p_edges` ignored | C3 |
| 17 | flags: gap test removed | D (iii) |
| 18 | reflection removed | D (iv) |
| 19 | reflection keeps the sign of the position | D (iv) |
| 20 | covariance replaced by its diagonal | D4 |
| 21 | `blocking=False` removed | D2 |
| 22 | `dof` not passed on | D3 |
| 23 | `failed` ignores `nonfinite` | E1 |
| 24 | `take` drops one field's selection | E2 |
| 25 | closure phases dropped (added after review) | D5 |
| 26 | closure phases with the wrong sign (added after review) | D5 |

## Not covered

- `search_plan`, the mode search and the evidences.
- `sidelobe_flags` with a resolved (`primary_diam`) primary, correlated closure phases, gains or extra observables.
- Anchors at one time (T = 0): virgil's `make_cells` refuses it, the reference returns one N = 0 cell. No document says which.
- Values exactly on a boundary (a gap equal to `gap_days`, a night exactly a quarter in, a distance equal to `k_sigma`).

## Reference specification (blind)

"Use NumPy, SciPy and the standard library only. Write `reference.py` with a function `_self_check()` of closed-form and
hand-computed cases. Raise `ValueError` wherever an input is to be refused.

(1) `period_limits(times, covariances, a_range=(1.0, 30.0), p_range=None, gap_days=0.5, p_floor=0.2)`. `times` are observation
times in days, in any order. `covariances` has one entry per time: a 2x2 symmetric positive-definite position covariance (mas^2),
or None if that observation has no position. The position error of an observation is sqrt((C11 + C22)/2) mas. Let `span` be the
largest time minus the smallest, over all observations given, and `sigma_min` the smallest position error (nan if none has a
position). If `p_range = (lo, hi)` is given, the period limits are lo and hi, and `binding` is "p_range". Otherwise: refuse unless
at least two observations have a position. Sort all the times; a new group starts wherever the gap from the previous time exceeds
`gap_days` (so a chain of close times is one group); each group is replaced by its mean time. Refuse if fewer than two groups
remain. Let dt be the smallest difference between consecutive group means. lo = max(2 dt, p_floor); `binding` is "2dt_min" if
2 dt >= p_floor, else "p_floor". hi = 2 pi a_range[1] span / sigma_min (only the upper end of `a_range` is used). Refuse unless
0 < lo < hi. The period prior is log-uniform on [lo, hi]; `n0_mass` is the prior mass of the periods longer than `span`
(if span is 0, every period is longer than it). Return a dict with keys `p_cut` (= lo), `p_max` (= hi), `overridden` (True if
`p_range` was given), `binding`, `a_hi` (= a_range[1]), `span`, `sigma_min`, `n0_mass`.

(2) `anchor_indices(times, covariances)`, inputs as in (1). Refuse unless at least two observations have a position and those
do not all share one time. Let t0 and t1 be the smallest and largest time over all observations, and q = (t1 - t0)/4. The first
index is that of the observation with the smallest position error among those with a position and t <= t0 + q; if there is none,
of the earliest observation with a position. The last index is the same among those with t >= t1 - q; if there is none, of the
latest observation with a position. If the two indices are equal, return the earliest and the latest observation with a position
instead. Return the pair of indices into the input order.

(3) `cells(t_a, t_b, p_cut, p_max, p_edges=None)`. T = |t_b - t_a|. For each integer N >= 0, cell N is the set of periods P with
|T/P - N| < 1/2, cut to [p_cut, p_max]; keep the cells of non-zero width. The period prior is log-uniform on [p_cut, p_max], and
a cell's `log_mass` is the natural logarithm of its prior mass. If `p_edges` is given it replaces the boundaries between
consecutive cells, without changing how many cells there are or their labels: one period per boundary, listed from the boundary
between the two lowest N upwards, so the periods must decrease along the list and lie strictly inside (p_cut, p_max); refuse a
wrong number, a wrong order or an edge outside. Return a list of dicts `{"n", "p_lo", "p_hi", "log_mass"}` ordered by increasing
N.

(4) Two point sources: a primary of flux 1 at the origin and a companion of flux f at (x East, y North) in milliarcseconds.
`visibility(x, y, f, u, v, wavelength)` = (1 + f exp(-2 pi i (u X + v Y)/wavelength)) / (1 + f), with X, Y the offsets in
radians, u, v the baseline components in metres towards East and North, and the wavelength in metres. A data set is a dict with
arrays `u`, `v`, `wavel` (one per baseline sample), `vis` and `d_vis` (squared visibilities and their standard deviations), and
optionally `phi`, `d_phi` (closure phases and standard deviations, radians) with `i_cps1`, `i_cps2`, `i_cps3`, the sample indices
of the legs ab, bc and ac; the closure phase is arg V_ab + arg V_bc - arg V_ac. `squared_and_closure(x, y, f, data)` returns the
model's squared visibilities and closure phases. `marginal_loglike(x, y, f, data, dof=1.0)`: with two blocks, squared
visibilities (chi2 = sum ((model - data)/sigma)^2) and closure phases (chi2 = sum (2 sin((model - data)/2)/sigma)^2), and nu the
number of values in a block, return -dof sum over non-empty blocks of (nu/2) ln(chi2). `distance(offset, covariance)` =
sqrt(d^T C^-1 d). `night_rule(data, peak, covariance, predicted, k_sigma=3.0, delta_nats=10.0, dof=1.0)`: `peak` and `predicted`
are (x, y, f) triples and `covariance` the 2x2 position covariance of the peak. If the predicted f exceeds 1, the prediction is
replaced by (-x, -y, 1/f), which is the same pair of stars with the labels exchanged. d is the distance from the peak position to
the predicted position; gap = marginal_loglike at the peak (flux min(f, 1)) minus marginal_loglike at the prediction. The night
is flagged when d > k_sigma and gap <= delta_nats. Return a dict `{"flagged", "distance", "gap"}`, computing both numbers in
every case."

## Changed after the PR review

The `sidelobe_flags` checks are labelled `mathematics` only. They decide thresholds on one noise draw per night
and test no distribution, so `statistics` claimed too much. No check, value or limit changed.

Change of labels, after the runs (no check, value or limit changed): the refusal tests of `period_domain`, `choose_anchors` and `make_cells`, the flag's default fields, `CellFit.failed` and `NightMotion.take` with their controls have the root `self-consistency`, not `mathematics`. They check documented behaviour and no calculation from outside enters. `CellFit` and `NightMotion` therefore have no strong root here.

## Changed after the second review

- `sqrt(trace/2)` for an anisotropic error, and the span taken before close nights merge, were read from virgil's source and given
  to the reference. Claiming them under `mathematics` was wrong. The nights of A1 to A6 and the anchor cases now have isotropic
  errors, and the first and last nights of A stand alone, so neither choice matters there. A7 and B5 hold the two choices, under
  `self-consistency`, with wrong versions 1 and 7. The merging limits asserted in A2 (5.6, 1.2 and 12.6 d) are unchanged.
- No check of D depended on the closure phases. D5 does, with wrong versions 25 and 26.
- Every `validates` marker names its objects and roots as literals, so the scripts that read markers without importing the file see
  them.
- No tolerance changed. The reference is untouched.
- Found while answering, not asserted before `vr1-results`: with two summaries at one time, `choose_anchors` can return both
  (it compares indices, as the reference does), and the separation is then 0.
