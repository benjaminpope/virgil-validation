# TC16a: AMIGO records and the basic likelihood calls

Written and committed before the tests first ran against virgil. One test file, `tests/test_amigo_and_likelihood_inputs.py`, with a
blind reference beside it, `tests/_amigo_likelihood_reference.py` (written from the reference specification below by a session
that was given nothing else). Chosen after VR-1's first look, aimed at nodes that sit under many others.

Nodes: `virgil.amigo.mixed_disco_fields`, `virgil.amigo.validate_mixed_disco_record`, `virgil.likelihood.inflated_errors`,
`virgil.likelihood.build_model`, `virgil.likelihood.loglike`.

`tests/test_amigo_records.py` already covers `load_oi_data`, the operators on noiseless coefficients and the sign of (u, v); it is
not repeated.

## Expected values

All are closed forms in float64.

**A. AMIGO records**, made in NumPy with non-zero random coefficients, strictly increasing sigmas, random operators with 30
modes on 20 random baselines. No virgil simulator.

1. `OIData(record)`: the data vector and errors are the record's coefficients and sigmas, element by element, in order (exact).
2. `loglike` with everything on defaults, for a binary and for an offset uniform disk: the sum of Gaussian log densities of the
   coefficients about `A_logamp ln|V| + A_phase arg V` at (−u, −v) (docs/conventions.md, "Likelihood normalization"; the blind
   reference). The record's visibility channel, `to_vis`, is `A_logamp ln|V|` (the `to_vis` docstring, and the model vector in
   docs/amigo_disco.md).

   *Changed after the first run.* The `to_vis` sentence was added then: another accepted `vis_mode` (wrong version 4) changes
   neither `model` nor the likelihood of a mixed record, only `to_vis`, so a likelihood alone cannot reject it.
3. Refused, one altered field per case, the other fields valid: each of the seven required fields missing (`KeyError`); u and v of
   different length; coefficients empty or not a vector; sigma of another shape; each operator of another shape; a NaN in each of
   the six arrays; a zero and a negative sigma; sigmas out of order; a covariance of the wrong shape, not finite, not diagonal, or
   with a diagonal unlike sigma² (`ValueError`). A valid covariance is accepted.

   *Added after review:* u and v that are matching but two-dimensional; an infinite value in each array (the sigma that is
   infinite is the last, so it is positive and in order); a negative off-diagonal covariance.

virgil's documentation says only that `validate_mixed_disco_record` raises on an incomplete or inconsistent record. The exception
types and the message fragments that show which check fired are read from the messages themselves, so they pin current behaviour,
not a documented contract.

**B. `inflated_errors`** (its docstring): visibility errors `hypot(vis_scale σ, vis_error, vis_error_rel V)`, phase errors
`hypot(phi_scale σ, phi_error)`, `V` the model observable by default (`where="model"`) or the data; terms left out are not
applied; extra observables unchanged. Each of the five terms alone and all together with `where` and `combine` at their defaults;
`where` with a prediction far from the data and negative values in both; a record with `flux` and `t3amp` extras; on the projected
data of A the three added terms are refused and the two scales work (`phi_scale` then has no phases to scale, so changes nothing);
an unknown `where` is refused.

*Added after review:* `combine="max"` with a negative prediction and a relative term larger than σ, since in quadrature the sign
of the prediction cannot show; the same with all five terms, sized so that each is the largest somewhere (asserted); data with
`phi_mat` alone and with `vis_mat` alone, which are projected too; and an unknown `combine`, refused.

**C. `build_model`** (its docstring, and the 0.4 changelog for the refusal): dotted paths into a nested `System`, given in an
order unlike the tree's and not sorted, each land on their own leaf, every other leaf unchanged and the template unaltered; a
class and a template give the blind reference's binary visibilities at three parameter points; unequal numbers of names and
values raise `ValueError`.

**D. `loglike`**: on visibility-squared data alone, for two parameter vectors and with error terms as options, the Gaussian log
density with its normalization and the inflated errors; `reject_unphysical=True` gives −∞ for a negative flux and the ordinary
value for a positive one.

## Tolerances

With ε = 2.2e-16, N_V = 100 operations for one complex visibility (about 10 for the phase, 10 for the exponential and the flux
sum, at most 80 for the Bessel routine of a disk) and a safety factor 4:

- visibility: `δV = 4 N_V ε (1 + Φ)`, Φ the largest phase in radians (the rounding of a large phase passes to V).
- projected observable, n_uv baselines: `δm_i = Σ_j (|A_ij| + |P_ij|) δV/|V_j| + 8 n_uv ε Σ_j (|A_ij ln|V_j|| + |P_ij arg V_j|)`.
- squared visibility: `δm = 2|V| δV + 8 ε m`.
- log likelihood: with `r = (m − y)/s`, `Σ |r_i| (δm_i + 4 ε (|m_i| + |y_i|))/s_i + 4 (n + 20) ε (Σ r²/2 + Σ|ln s| +
  n ln(2π)/2)`. The first sum is the rounding of the residuals, the second that of the three sums, taken on the sum of absolute
  terms so that cancellation between them is allowed for; 20 covers the operations of an inflated error.
- inflated errors: relative 40 ε (at most 10 operations each, safety 4).
- stored vectors and leaves: exact.

Random inputs are bounded so that the premises hold at any seed: baselines within ±6 m at 4.3 µm; binary flux ratio 0.1 to 0.6,
so |V| ≥ 0.25 and |arg V| < 0.7; disk diameter 20 to 60 mas and offset within ±30 mas, so |V| ≥ 0.6 and |arg V| < 2.6, away
from the ±π cut; sigmas built by adding steps of at least 0.005, so strictly increasing. No check is statistical.

## Wrong versions each check must reject

Fixed before any test was written. Each is put into virgil inside the test file (a wrapper round the real function), and was also
planted in a private copy of virgil.

| # | Wrong version | Check |
| - | - | - |
| 1 | `mixed_disco_fields`: `vis` filled with zeros | A1 |
| 2 | `d_vis` squared | A1, A2 |
| 3 | coefficients reversed | A1 |
| 4 | `vis_mode` another accepted mode | A2, if it alters any result (it alters `to_vis` only) |
| 5 | validation without the finite check | A3 |
| 6 | without the ordering check | A3 |
| 7 | without the diagonal-against-σ² check | A3 |
| 8 | phase operator's shape not checked | A3 |
| 9 | `inflated_errors`: default `where` is `"data"` | B1, B2 |
| 10 | default `combine` is `"max"` | B1 |
| 11 | extras scaled with the phases | B3 |
| 12 | projected-data refusal removed | B4 |
| 13 | `build_model`: values sorted by name before pairing | C1 |
| 14 | `strict=True` dropped | C3 |
| 15 | `loglike` drops its options | D1, D2 |
| 16 | the log σ term of the normalization dropped | D1, A2 |

Mistakes the reviews found uncaught, each caught by the cases added above, planted in a private copy of virgil and with a control in
the file:

| Mistake | Check |
| - | - |
| `inflate_errors`: relative term without the absolute value of the reference | B2 |
| refusal only when both `vis_mat` and `phi_mat` are present; only with `phi_mat`; only with `vis_mat` | B4 |
| `combine="max"`: scaling applied after the largest is taken | B2 |
| off-diagonal test without the absolute value | A3 |
| two-dimensional u accepted | A3 |
| finite check replaced by a NaN check, for any one array | A3 |

## Not covered

- Phases in `loglike` (von Mises) and correlated closure phases.
- A record with a NaN, zero or negative `wavelength_m`: it passes validation. This is a finding, with no assertion here. Strict
  finding tests (also for an infinite one, one of shape (n_uv, 1) or of the wrong length, and for an unknown `where` or `combine`
  passed to `inflated_errors` without any term, which returns before reading them) and `trust/ledger.yml` entries are queued
  for after the tag `vr1-results`: the VR-1 freeze counts a new file with an xfail as an added skip, and excludes the ledger.
- `uv_grid`.
- virgil's thresholds for calling a covariance diagonal (and its diagonal equal to σ²) and sigmas ordered (undocumented): the
  cases are far from them, so a diagonal tolerance of 1e-1 relative would pass. *(This and the next three added after review.)*
- `build_model` with a plain function as the model.
- `loglike` under `jax.jit`.
- One wavelength per baseline.

## Reference specification (blind)

"Use NumPy and SciPy only. Write `reference.py` with self-checks on closed-form cases.
(1) `visibility(components, u, v, wavelength)`: complex visibility, normalized to 1 at zero baseline, of a sum of components,
each a dict with flux, east offset and north offset in milliarcseconds, and an optional uniform-disk diameter in
milliarcseconds. u and v are baseline components in metres towards east and north; the wavelength is in metres. A source offset
by (east, north) has phase -2 pi (u*east + v*north)/wavelength with offsets in radians. A uniform disk has 2 J1(x)/x,
x = pi*diameter*|B|/wavelength, finite at zero.
(2) `projected_prediction(A, P, V)`: A @ ln|V| + P @ arg(V) for real matrices A, P.
(3) `mixed_record_loglike(record, components)`: the record gives u, v, `wavelength_m`, a coefficient vector c, standard
deviations s, and two operators for ln|V| and arg V. The record's (u, v) have the opposite sign to the convention in (1), so
evaluate the source at (-u, -v). Return the sum of the log densities of independent Gaussians with mean (2) and standard
deviation s, normalization included.
(4) `inflate(sigma, reference, scale, absolute, relative, combine)`: scale sigma first; then either the root sum of squares of
the scaled sigma, the absolute term and relative*|reference|, or the largest of them; a term given as None is left out.
(5) `gaussian_loglike(y, m, s)`: the sum of independent Gaussian log densities, normalization included."

Change of labels, after the runs (no check, value or limit changed): the refusal and acceptance tests of `validate_mixed_disco_record` with their controls, and the leaf-placement and refusal tests of `build_model`, have the root `self-consistency`, not `mathematics`. They compare virgil with its own documentation and no calculation from outside enters. `validate_mixed_disco_record` therefore has no strong root here.

## Changed after the second review

- No test claims `statistics` any more. The likelihood is compared with a closed form; no distribution is sampled.
- The reference's own test names all four nodes whose expected values come from it.
- Every `validates` marker names its objects and roots as literals. The controls of `build_model` that rest on its documentation
  (wrong versions 13 and 14) are `self-consistency`, like the checks they belong to.
- Cases and controls added: see "Added after review" and the table of mistakes. No tolerance changed; the reference is untouched.
