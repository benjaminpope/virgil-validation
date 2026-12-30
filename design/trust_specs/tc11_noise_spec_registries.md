# TC11: `virgil.noise_spec` and the pipeline registries

Written and committed before either test file first ran against virgil. Later changes are separate commits that say why.

Nodes: `virgil.noise_spec.{validate_noise_spec, load_noise_spec, instrument_match, apply_noise_spec}`,
`virgil.pipeline.star.{StarModel, models, LobeFit}`, `virgil.pipeline.disk.{DiskModel, models}`.

No blind reference: the expected values are contracts written in virgil's documentation and numbers worked by hand or computed
from `crosscheck` and `tests/_offsets_noise_reference.py`. Sources are virgil's `docs/conventions.md` ("Instrument noise specs",
"Likelihood normalization", "Baselines and the Fourier sign"), `docs/pipeline.md` (the `StarPipeline` and `DiskPipeline`
sections and the table under "Checks") and docstrings (read at v0.4.2). Source tables are never copied as expected values.

## `validate_noise_spec`

- A full record with every field comes back equal to the input, with exactly the keys `schema`, `instrument`, `white`, `gains`,
  `closure_offsets`, `common_mode`, `provenance`. The input is not mutated, and `provenance` is a copy.
- `ValueError` for: a missing schema, another major version (`/2`), an unknown key at top level and inside `white`, `gains`,
  `closure_offsets` and `common_mode`; `instrument` empty; a `white` scale of 0, negative, infinite or NaN; a gain width
  below 0 or above 1; a closure-offset width below 0 or above 0.3 rad; a `common_mode.visphi` below 0 or above 0.5 rad;
  `provenance` without a non-empty `run` or `date`; a `bound` other than `"lower"`, `"estimate"` or null.
- Accepted: an unknown key inside `provenance`; the end values 0 and 1, 0 and 0.3, 0 and 0.5.
- A width above 0.1 (gains), 0.02 rad (closure offsets) or 0.05 rad (visphi) warns (`UserWarning`); just below does not.
- Several problems are listed at once: each bad field's name appears in one message.

## `load_noise_spec`

A dictionary, a JSON file (as `str` and as path) and an object with `to_noise_spec()` give what `validate_noise_spec` gives for
the same record; `int`, `list` and `None` raise `TypeError`; an invalid record raises `ValueError`.

## `instrument_match`

Case-insensitive; exact or a prefix ending at a delimiter, the documented example being the underscore of `GRAVITY_SC` and
`MATISSE_LM`: `GRAVITY` matches `GRAVITY_SC`, not `GRAVITYX`; the spec name is the prefix, so data `GRAVITY` does not match a
spec of `GRAVITY_SC`. No spec instrument, or nothing recorded, gives True. `insname=` overrides the data's. A list in which
every name matches gives True, one in which none matches gives False. A mismatch warns and never raises.
Not covered, because the documentation does not say: the other delimiters, and a list in which only some names match.

## `apply_noise_spec`

1. **White scales, by hand.** On data carrying every observable (`vis`, `phi`, `flux`, `nflux`, `corrflux`, `visamp`, `t3amp`,
   `visphi`) each error is the quoted one times its own scale; a missing key leaves it; a scale for an absent observable does
   nothing; values are unchanged. Tolerance 1e-6 relative (float32 storage allowed).
2. **Gains, V² only (absolute).** Gains are on ln|V|, so V² moves by 2 V²_model per unit gain. With D = diag((s σ)²) and one
   column U per mode, C = D + U Uᵀ and ln L = −½ rᵀC⁻¹r − ½ ln det C − (n/2) ln 2π (documented Gaussian normalization).
   Modes: `telescope`, one per (frame, telescope) on the baselines holding it; `baseline`, one per (frame, baseline) over its
   channels; `chromatic`, the same shaped (λ_median/λ)². Tolerance 1e-8 absolute: float64 rounding of a small dense solve.
3. **All together, three telescopes.** White scales, gains and closure offsets at once. Differences in ln L between models are
   those of the V² Gaussian above plus the closure-phase Gaussian of the blind TC3 reference (errors s_φ σ; triangle width τ
   gives τ² within a frame, baseline width b gives 3 b², the two add). virgil's small-offset likelihood differs from the
   Gaussian at fourth order in the residuals: bound (7/24) n (max|residual|)⁴ / σ_min² for each of the two models (derivation
   in `tc3_offsets_noise.md`), plus 1e-8. Only differences are compared (documented: the normalization differs with three
   telescopes).
4. Widths that are null or 0 attach nothing; closure offsets are skipped on data with absolute phases.
5. **Refusals.** `ValueError` for data already carrying gains, closure offsets, differential-phase nuisance modes
   (`visphi` with a finite prior width) or flux nuisance modes (`with_flux_scale`), for a spec naming an instrument without
   `insname=`, and for an invalid spec. `NotImplementedError` for a positive `common_mode.visphi` on data with `visphi`.
   A mismatched instrument warns and is still applied.

The node was "partly checked" because its only evidence was virgil's own `test_apply_noise_spec_equals_manual_chain...`
(root `self-consistency`): the applied result was never compared with anything outside virgil. Checks 2 and 3 do that.

## Pipeline registries

### `star.models` and `StarModel`

- Names `uniform` and `limb_darkened`; the classes are `UniformDisk` and `QuadraticLimbDarkenedDisk`.
- `build`: visibility of a uniform disk, 2 J1(z)/z with z = π θ B/λ (1e-10); of the quadratic law by
  `crosscheck.limb.vis_hankel` with `kipping_quadratic_u(q1, q2)` (1e-9, the quadrature).
- `derived` returns u1 = 2√q1 q2 and u2 = √q1 (1 − 2 q2) (1e-12).
- Priors: diameter log-uniform, ln p = −ln θ − ln ln(hi/lo), with support [lo, hi]; q1 and q2 uniform on [0, 1], ln p = 0.
- `params` are `diam` first, then `q1`, `q2`; `start` holds the parameters other than the diameter, strictly inside (0, 1)
  (the class docstring says to start inside the square; the starting values themselves are not documented, so not pinned).
- The uniform disk is fitted by a scan (`scan`), the limb-darkened one not; its `shape` is (q1, q2) and its check names are
  `limb_darkening_gain` and `limb_darkening_constrained`; its `parent` is `uniform`, which it contains at q1 = 0 (u1 = u2 = 0).

### `LobeFit`

One synthetic three-telescope star of 1 mas, below the first null, whose V² and closure phases carry a fixed alternating
pattern of 2 and 1.5 quoted errors (no random numbers). The pipeline is run to the `fit` stage with `error_scale="fit"`, and
every `LobeFit` it builds is recorded. For each:

- `chi2` = Σ (ΔV²/σ)² + Σ (2 sin(Δφ/2)/σ_φ)² on the quoted errors at the fitted diameter (1e-6 relative);
- `chi2_fitted` the same at the errors times `scales`;
- `m2loglike` = Gaussian −2 ln L of V² plus von Mises −2 ln L of the closure phases at the scaled errors, with the exact
  normalizer 2π I0(κ) (1e-6 absolute);
- the scales lie in the documented range [0.1, 10] (`docs/pipeline.md`, `StarPipeline` settings) and are a minimum of that
  −2 ln L within it (moving either by ±2 per cent, where that stays in the range, raises it). The side lobes of this data set,
  far from 1 mas, end at the upper limit of 10, so there only the inward step applies;
- the lobe holds the fitted diameter;
- for the lobe of lowest −2 ln L only, the scales are far from 1 (so quoted and fitted differ) and the diameter is within
  0.02 mas of 1 mas (the pattern alternates in sign, so it pulls
  the diameter little; the Fisher error at the scaled errors is below 0.01 mas).

### `disk.models` and `DiskModel`

- Names `gp` and `rings`, `gp` the default (`docs/pipeline.md`); each candidate prefix is its name (saved models `rings_2`,
  `gp_ell1`).
- Each entry's checks are exactly those the "Checks" table assigns to it: both get the reduced χ², `outer_edge`, `inclination`,
  `absorbed_companion`, `at_bound`, `laplace_pd`; `rings` also `ring_count`; `gp` also `length_scale`,
  `structure_unconstrained`, `inner_edge`, `render_consistency`.
  Documentation gap, noted before running: the table calls the reduced χ² `chi2`, the `DiskPipeline` check is named
  `chi2_reduced`. The test accepts `chi2_reduced` as that row.
- `disk` mentions the documented profile class (`GaussianRing` or `RadialGP`).
- A small `rings` run on a synthetic ring saves candidates named `rings_N`, a best model holding `GaussianRing` profiles in
  number N, and reports only checks of the documented set (plus the sampler or error-scale checks the table lists for any run,
  and `stage_warnings`, which the "Warnings raised inside stages" table of `docs/pipeline.md` adds to any run).
- Left out: `label` and the `profile` and `compare` callables have no documented content beyond what the run shows; `gp` is not
  run (cost).

## Wrong versions, each shown to fail

Error scales applied to the variance; a gain width read as a V² width (half the covariance amplitude); triangle and baseline
widths exchanged; prefix match without a delimiter; `q1` and `q2` exchanged; a prior uniform in diameter; `chi2` taken at the
fitted scales; the two disk entries exchanged.

## Change after review: roots, the ring fit and the disk control

A check that compares virgil only with its own documentation has nothing independent in it, so its root is
`self-consistency`, not `mathematics` (the TC6 precedent): all the `validate_noise_spec`, `load_noise_spec` and
`instrument_match` tests and their control; the two `apply_noise_spec` tests of what is skipped and refused; the star
registry's entry test; and the disk registry's entry, default, check-name and exchanged-entries tests. So
`validate_noise_spec`, `load_noise_spec` and `instrument_match` do not become verified from TC11.

The disk `rings` run gains a check with an outside root, written here before the fitted values were looked at. The data are
a thin ring of radius 4 mas, inclination 45°, major axis at PA 60°, with 0.5 of the star's flux (`crosscheck.sky`). The
best model's one ring has: radius within 0.4 mas, flux over the star's within 0.05, inclination within 5°, PA within 5°
(modulo 180°). These are bounds on gross faults, not on precision: virgil's Gaussian ring has a width floor that the thin
ring does not, and the faults sought (a diameter taken for a radius, a mirrored PA, a wrong sense of inclination, a flux
ratio inverted) are many times larger.

The exchanged-entries control now exchanges `candidate` with `name`, so that it reaches the comparison of check sets and is
required to fail there.

## Change after the second review: faults the tests could not see

Written before these additions first ran. Expected values from the same sources; no tolerance changes.

- `validate_noise_spec`: the bounds `"estimate"` and null are accepted, and a record with no `provenance` is refused
  (`docs/conventions.md` requires its `run` and `date`).
- `load_noise_spec`: an invalid dictionary and an invalid `to_noise_spec()` object raise `ValueError`.
- `instrument_match`: `GRAVITY` does not match `GRAVITY2`. The documentation says "delimiter-bounded prefix"; a digit is read
  as not being a delimiter.
- `apply_noise_spec`: gains on amplitude data (`v2_flag` false, and `VISAMP` alone). A gain g on ln|V| moves the amplitude A by
  A g, so U has A_model in each entry of its mode, in the dense Gaussian of check 2 (1e-8).
- `LobeFit`: a limb-darkened fit is held to the same checks as the uniform one, with the visibility from `crosscheck.limb`.
- `disk.models`: a `gp` run to the `profile` stage, whose candidate holds a `RadialGP` profile and no `GaussianRing`
  (`docs/pipeline.md`; root `self-consistency`: it shows which profile the entry builds, not that the fit is right).
- The ring recovery also holds the inclination and PA that the run reports (`summary["disk"]`) within the same 5° bounds.

Not covered: gains on anything but V² and amplitude; the choice among several rings; `StarModel` labels and other descriptive
fields; `StarPipeline`'s default `model=None`; side-lobe diameters are only held inside their bounds, not shown to be minima.

After the first run of these additions: the premise that the best lobe's diameter is within 0.02 mas of 1 mas holds for the
uniform fit only. Below the first null limb darkening is degenerate with the diameter (`docs/pipeline.md`, the `resolution`
check), so the limb-darkened fit puts it elsewhere (1.066 mas at `1ef68e71`) while passing every other check on a
`LobeFit`. An omission in the spec, not a fault in virgil; no tolerance changes. `VISAMP`-alone data are written with every
`vis` sample flagged, the documented way to drop them (`docs/conventions.md`, Flags) and what the OIFITS reader does: an
empty `vis` array is accepted by `OIData` but the likelihood then fails on a shape mismatch, with or without a noise spec.

## Change after the Carbon review: the ring's angles

Written before the new angles first ran. At 45° the inclination `i` and `90° − i` coincide, so the simulated ring could not
show a convention that swaps face-on for edge-on, one of the faults sought above. The ring is now at inclination 60° and PA
25°, which keeps that swap (30°), an exchange of the two angles (35°), a mirrored PA (50°) and a PA measured from east
(40°) far outside the 5° bound. Bounds unchanged. A planted copy that models inclination `90° − i` in the ring scene must
fail. The `LobeFit` check also names its headline metric, `rel_dchi2`.
