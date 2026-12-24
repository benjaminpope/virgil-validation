# CANDID: conventions and problems

[CANDID](https://github.com/amerand/CANDID) (A. Mérand and A. Gallenne;
Gallenne et al. 2015) is the binary-search code that virgil's grid search
and Absil limits follow. It is one of the external roots of trust for those
steps (see [design](index.md)). It has no PyPI release and states no
licence, so `scripts/setup_candid.sh` installs it at a pinned commit
(`c255e90`, version 1.1.0) into its own environment, and
`src/external_bridge/candid_bridge.py` runs it in a subprocess with JSON in
and out. CANDID reads our OIFITS files with its own reader.

## Conventions

Pinned by `tests/test_candid.py`.

| Quantity | CANDID | virgil |
| --- | --- | --- |
| companion position | `x` East, `y` North, mas | `dra` East, `ddec` North, mas |
| companion flux | `f`, percent of the primary | `flux`, companion/primary ratio |
| primary | uniform disk, `diam*` (mas), fitted before mapping | any model; here `UniformDisk` |
| Fourier sign | exp(−2πi(ux + vy)/λ) | the same (OIFITS) |
| observables | V², closure phase and T3 amplitude by default | V² and closure phase |
| bandwidth smearing | on, from `EFF_BAND` (`dwavel` in µm; disabled when `Nsmear <= 2`) | off by default; `OIData(..., bandwidth=True)` or `virgil.models.smeared_model` |
| smearing average | `Nsmear` = 3 (default): coherent equal-weight average $\overline{V} = \frac{1}{3}\sum_{s \in \{-1/2, 0, +1/2\}} V(\lambda_0 + s\,\Delta\lambda)$ (pinned via `candid_bridge.chi2` to $\chi^2_r = 7\times 10^{-8}$ in `test_042_spiral_and_smearing.py`), then $\|\overline{V}\|^2$ and $\arg(\overline{V}_{12}\overline{V}_{23}\overline{V}_{13}^*)$; spectral variance $\Delta\lambda^2 / 6$ | `virgil.models.smeared_model`: exact coherent uniform-wavenumber boxcar $\sin(\pi x)/(\pi x)$ (`np.sinc(x)`) with $x = \Delta\lambda\,(u\,\Delta\alpha + v\,\Delta\delta)/\lambda_0^2$ and spectral variance $\Delta\lambda^2 / 12$ (ledger [D23](findings.md#D23)) |
| resolved flux (†) | `fres`, percent of the primary, in the normalisation only: V = (V* + f V_c) / (1 + f + fres) | `virgil.models.Resolved` inside a `System`, as a flux ratio |
| χ²_r | mean of squared normalised residuals | χ² / number of data points |
| closure-phase residual | plain difference Δ | chord 2 sin(Δ/2) |
| significance | χ² tail (`chi2.sf`, then `chdtri`), two-sided Gaussian | the same (`gammaincc`, then `ndtri`); saturates instead of `inf` |
| degrees of freedom (Absil) | number of data points | the same |
| fit uncertainties | scaled by √χ²_r, χ²_r = χ²/(N − n_fit + 1) | not scaled |

(†) `fres` is read from CANDID's documentation and `c255e90` behaviour. For
bandwidth smearing ([D23](findings.md#D23)), CANDID's equal-weight 3-endpoint
stencil places $2/3$ of the weight on the channel edges $\pm\Delta\lambda/2$,
giving spectral variance $\Delta\lambda^2 / 6$—twice the $\Delta\lambda^2 / 12$
variance of a continuous uniform boxcar. Passing variance-matched
`dwavel = dlambda / sqrt(2)` aligns CANDID `Nsmear = 3` with
`virgil.models.smeared_model` to $\chi^2_r = 0.04$, whereas unscaled
`dwavel = dlambda` over-smears ($\chi^2_r > 15$). For that reason, the O1
comparison scores De Furio et al.'s CANDID flux and resolved-flux values under
the 2σ parametric rule rather than the 0.25σ per-epoch rule.

The bridge switches CANDID to V² and closure phases, zero channel width by
default (`dwavel_um=0.0`, unless `dwavel_um` and optional `n_smear` are passed
explicitly to `candid_bridge.chi2`) and one core. With those default unsmeared
settings, the only difference of definition left is the closure-phase residual
(ledger [D5](findings.md#D5)); with smearing enabled, see ledger
[D23](findings.md#D23). On unsmeared V²-only files the two codes agree to the
float32 precision of the file.

## Differences that are not errors

* **D5, closure-phase residual ([D5](findings.md#D5)).** The plain difference and the chord agree
  to O(Δ³). Near a good fit the two χ² values match to ~1e-6. Far from the
  data, where model closure phases are tens of degrees off, they differ by
  up to 1e-3.
* **D23, bandwidth smearing ([D23](findings.md#D23)).** CANDID's default
  `Nsmear = 3` averages complex visibilities coherently over three equal-weight
  endpoints ($\lambda_0 - \Delta\lambda/2, \lambda_0, \lambda_0 + \Delta\lambda/2$,
  spectral variance $\Delta\lambda^2 / 6$), whereas `virgil.models.smeared_model`
  integrates analytically over a continuous uniform wavenumber boxcar
  (variance $\Delta\lambda^2 / 12$). Matching variances (`dwavel = dlambda / sqrt(2)`)
  or using dense `Nsmear` reconciles them to leading order in $\Delta\lambda / \lambda_0$.
* **Significance at the float64 limit.** Both take the two-sided Gaussian
  equivalent of the χ² tail and agree to 1e-12 relative up to 27σ. Beyond
  ~37σ, where the tail probability underflows, CANDID returns `inf` (as
  `fitMap` reports for a strong detection) and virgil's `nsigma`
  saturates at 37.5σ.

## Problems to raise (with approval)

| # | CANDID | Problem | Evidence | Severity |
| --- | --- | --- | --- | --- |
| P4 | c255e90 | `detectionLimit` (Absil method) gives limits that sit below the exact solution of CANDID's own criterion (Brent's method on its χ² and `_nSigmas`): 1.0 % low on average and 1.3 % at most, i.e. slightly optimistic, by ~0.01 mag. We read this as an interpolation error (as we understand the algorithm, it brackets the 3σ flux by factors of 1.4 and interpolates linearly in nσ), not an error in CANDID's model; the comparison measures the size of the difference, not its cause. | `test_candid_public_limits_are_within_their_interpolation`; `test_p4_candid_public_limits_solve_its_criterion` (strict xfail) | low: precision |

## Companion-flux grids

`tests/test_flux_grid_candid.py` compares `optimized_flux_grid`,
`optimized_likelihood_grid` and `laplace_flux_uncertainty_grid` with CANDID's
χ² at the same positions. CANDID has no flux-only fit at a fixed position, so
the minimum over the flux and the curvature there are taken in the test from
CANDID's χ² alone. CANDID takes the absolute value of the flux, so negative
best-fit fluxes are not covered. `fitMap`'s own errors are joint and scaled by
√χ²ᵣ, a different quantity, and are not used.
