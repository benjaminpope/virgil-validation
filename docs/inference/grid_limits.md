# Grid search and detection limits

`tests/test_grids_limits.py`: simulated 3-telescope VLTI data (one closure
phase per snapshot), with and without a companion. Our chi-squared
(`crosscheck.chi2`) reads the file with astropy and uses closed-form binary
visibilities; the significance and limits follow Absil et al. (2011) and
Ruffio et al. (2018), written with SciPy and mpmath.

| virgil | Reference | Tag | Agreement |
| --- | --- | --- | --- |
| `likelihood_grid` (9 × 9 positions) | −½ χ² from our own reading of the file | Mathematics | 5e-12 in log-likelihood |
| `optimized_likelihood_grid` (`tests/test_042_svi_cv_likelihood.py`) | 1D Brent maximization of −½ `crosscheck.chi2` + Gaussian normalization over signed companion flux on V²-only and 4-UT V² + correlated closure-phase datasets (including negative-flux noise troughs and `ValueError` on negative `grid["flux"]` seeds); control: unoptimized fixed flux falls > 25 nats short | Mathematics | 1e-5 in log-likelihood |
| `LinearFluxGrid`, `Gaussian`, `LogUniform` (`tests/test_042_svi_cv_likelihood.py`) | closed-form [Luger, Foreman-Mackey & Hogg (2017)](https://doi.org/10.3847/2515-5172/aa96b5) Gaussian and boundary-layer adaptive SciPy `quad` LogUniform `posterior_mean`, `posterior_sd`, and `log_bayes_factor` (including negative-flux mirror troughs `f_hat / σ_f < −50` and bright-clamped cells `(f_hat − f_max) / σ_f > 50`), NumPyro `Normal` / `LogUniform` coercion, and exact Occam bound-widening shift in `ln(ln(f_max / f_min))` | Mathematics | 1e-11 (`Gaussian`), 1e-7 (`LogUniform`), 1e-9 (Occam shift) |
| `nsigma` | χ² upper tail as a two-sided Gaussian significance (SciPy, in log space) | Mathematics | 2e-13 σ |
| `optimized_flux_grid`, `laplace_flux_uncertainty_grid` | our best flux (Brent) and the curvature of our χ² | Mathematics | < 1e-3 σ and 0.1 % |
| `absil_limits` (3σ, companion-free data, 12 positions) | root of nsigma(χ²(f)/χ²(0)) = 3 with the number of data points as degrees of freedom | Mathematics | 1e-4 (bisection precision since virgil#191) |
| `absil_limits` from a single start far below, far above and at saturation (virgil#191) | the same root | Mathematics | 7.0e-5 (half a bisection step) |
| `ruffio_upperlimit` (means from 20σ above to 30σ below zero) | truncated-Gaussian quantile at 50 digits (mpmath) | Mathematics | 1.5e-12 relative |
| flux at the true position over 200 noisy realisations | N(0, 1) pulls | Statistics | mean −0.13, sd 1.09 |

## Against CANDID

A second reference is CANDID, the code virgil's grid search
follows. We run it on the same files in its own environment
(`tests/test_candid.py`; conventions and problems in
[CANDID](../method/candid.md)). The files: the same three-telescope VLTI
setup, a 0.8 mas uniform-disk primary, with and without a 3 % companion at
(6, −4) mas, with V² and closure phases or V² alone. CANDID's closure-phase
residual is the plain difference and virgil's the chord (ledger D5), so
V²-only files test the shared definition exactly.

| virgil | CANDID | Tag | Agreement |
| --- | --- | --- | --- |
| χ² (`whitened_residuals`, `model_loglike`) at 21 random binaries, V² only | `_chi2Func` × number of data points | CANDID | 1.3e-7 (the file is float32) |
| the same with closure phases | CANDID equals our plain-residual χ² (8e-8); virgil equals the chord one, up to 6e-4 lower far from the data | CANDID + Mathematics | definition D5 |
| `nsigma` (eight cases, 1–27σ) | `_nSigmas` | CANDID | 1e-12 relative |
| `likelihood_grid` as χ²(binary)/χ²(star) over a 32 × 32 map, 2–12 mas | `chi2Map` at 3 % (its fitted diameter) | CANDID | 1.6e-7 (V²), 8e-4 (with closure phases, D5); same minimum, East = +x |
| `absil_limits` (3σ, six positions) | CANDID's Absil criterion solved exactly with its own χ² and nσ | CANDID | 6e-5, virgil's bisection precision since virgil#191 (2e-7 and 4e-6 before) |
| — | CANDID's public `detectionLimit` against that exact solution | Mathematics | 1.0 % low on average (interpolation error, P4) |
| `fit` and `laplace_cov` (diameter, position, flux) | `fitMap`, with its √χ²_r scaling of the errors undone | CANDID | best fits 4e-4 σ apart; errors within 1.6 % |
| `injection_limits` (3σ, six positions, V² and V² + CP) | CANDID's injection criterion (`_detectLimit`: its `_injectCompanionData`, then nσ(χ²_UD / χ²_BIN)) solved exactly, the diameter held as virgil holds it; also with no flux bounds (virgil#235) | CANDID | 1.2e-7 (V²), 5.8e-6 (with closure phases) |
| — | the same criterion with the diameter refitted to the injected data, as CANDID does | CANDID | limits 20–34 % higher (definition D8: a refitted disk absorbs part of the companion's V² signal) |

## Against fouriever

`tests/test_fouriever_limits.py`, in fouriever's own environment. Files: three
and four UTs (five snapshots, four channels) without a companion, and a
seven-hole aperture mask (35 closure phases per snapshot, 15 independent, as
for JWST NIRISS AMI) with a 1 % companion.

| virgil | fouriever | Tag | Agreement |
| --- | --- | --- | --- |
| `nsigma`, 15 cases | `util.nsigma` (Absil et al. 2011, eq. 1), with SciPy and mpmath | fouriever | 1e-12; fouriever's SciPy branch saturates near 8σ, virgil's log-space form does not |
| `absil_limits`, `injection_limits`, three UTs | its `lim_absil` and `lim_injection` criteria (with `inj_companion`) solved exactly | fouriever | 4.7e-5 and 2.3e-6 |
| the same, four UTs with correlated closure phases | the same, with fouriever's closure-phase covariance | fouriever | 6.5e-5 and 4e-10 with the same degrees of freedom; 3 % apart with fouriever's own count (definition D7) |
| `likelihood_grid` on the seven-hole mask, correlated closure phases | `chi2_bin` with its covariance, as Δχ² from the null over a 9 × 9 map | fouriever | 5e-5, same minimum |
| — | fouriever's public `detlim` | Mathematics | fails under NumPy 2 and SciPy 1.18 (problem P8, pinned) |

## False-alarm and contrast calibration (campaign)

`scripts/detection_campaign.py` (OzSTAR job `detection_mc`): 10⁴
companion-free and 10⁴ injected four-UT files from our own simulator, and
10⁴ of virgil's own null simulations. `tests/test_detection_campaign.py`
reads its summary, under criteria registered in the script:

- under the null, Δχ² at a fixed position is ½δ₀ + ½χ²₁ (Chernoff 1954), as
  `detection_statistics` documents;
- virgil's `gaussian_null` gives our simulator's distributions of `delta_chi2`,
  `log_bayes_factor` and `max_snr` (two-sample KS);
- `DetectionMC`'s false-alarm probabilities are the documented (k + 1)/(n + 1),
  with SciPy's exact binomial interval, and its thresholds are our quantiles;
- at the true position of an injected companion, Δχ² is noncentral χ²₁(λ), with
  λ our own noiseless χ² (probability integral transform).

Written and smoke-tested on the laptop (3 + 3 + 20 draws, all four checks
pass); not yet run at full size. Deterministic Tier-A checks on `DetectionMC`
and `injection_recovery` run on every pull request in
`tests/test_detection_tier_a.py` (see
[Detection statistics](detection.md#monte-carlo-detection-calibration)).

### Version 3 (`design/detection_v3.yml`)

The first campaign's tail test was too weak to settle a 20 % excess in the false-alarm rate at 1e-2 (ledger
[C4](../method/findings.md)), so version 3 replaces it: the tail is its own Holm family of four equivalence tests (a
ratio of exceedance rates within 1.3, standard error of ln ratio at most 0.09) at virgil's 1e-2 and 1e-3 thresholds,
fixed from the Gaussian reference, using the linear statistic S and, for virgil's `delta_chi2` itself, importance
sampling; simulator and device are separated, with the same keys run on CPU and GPU; the beyond-1e-3 tail (1e-4, 3σ,
5σ) is estimated by importance sampling with its weight and precision checks and reported. The second route, S
under the likelihood's own covariance, importance sampling and a generalised-Pareto cross-check, is
`crosscheck.tails` ([`src/crosscheck/tails.py`](https://github.com/benjaminpope/virgil-validation/blob/main/src/crosscheck/tails.py)),
tested in `tests/test_tails.py` and `tests/test_tails_strength.py`. The campaign's provenance (virgil tree digest,
criteria commit, seed base) is recorded in every run; `tests/test_detection_v3.py` applies the registered pass rule to
the committed summary. The version 1 text above is kept as history.

## Limit helpers

[`test_limits_coverage_helpers.py`](https://github.com/benjaminpope/virgil-validation/blob/main/tests/test_limits_coverage_helpers.py).

| virgil | Reference | Tag | Agreement |
| --- | --- | --- | --- |
| `chi2ppf`, one degree of freedom, p from 0.1 to 0.9999 | `scipy.stats.chi2.ppf` | Statistics | 2e-15 relative |
| `chi2ppf`, 2, 3 and 10 degrees of freedom | the same | Statistics | 1e-9 relative (measured 9e-16 at most; [F17](../index.md#F17), fixed in virgil#291; it needed the undeclared `tensorflow_probability` before) |
| `delta_mag_to_flux`, `contrast_to_flux` | 10^(−Δm/2.5) and 1/contrast; inverses of `flux_to_delta_mag` and `flux_to_contrast` | Mathematics | 1e-14 |
| `radial_profile` (off-centre, with a NaN) | our annuli of equal width from 0 to `r_max`: centres, counts, mean, std, median, 16th and 84th percentiles | Mathematics | exact |
