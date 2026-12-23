# TC10: `virgil.orbit_cells.truth_chart`, `block_variance`, `oracle_evidence` and `persist_arrays`

Sections 1 and 2 were written and committed before their tests first ran against virgil. All these checks were
chosen after VR-1's first look, aimed at nodes the trust graph showed as unverified. Neither function of sections 1 and 2
needs a fit.

Sources: the docstrings of the functions; virgil's `design/orbit_alias_cycles.md` (OAC) and `design/orbit_census_criteria.md`
(CC), identical on these points at `1ef68e71` and `c24a2026`. No page under virgil's `docs/` covers them.

## Reference

`tests/_orbit_chart_reference.py`, unchanged: written by a Sonnet subagent in an empty folder, from a mathematical specification
of the chart, the mixture and the evidence (NumPy and SciPy only). It has not seen virgil. The specification was written by
someone who had read virgil, from the sources above and, for the points below, from private docstrings, because no public text
fixes them: the order of the vector (w_P, y_z[4], w_a, y_ζ[2], w_f, w_s[G], w_J), and the direction of the logistic charts of P,
ln f, ln s and σ_J. So what is checked is that `truth_chart` composes these charts correctly, not that the charts themselves are
the only possible ones. The file also holds the evidence integral (its part R3), which sections 3 and 4 use.

## 1. `truth_chart`

The chart space is `fit.space` of a public `position_leg` on nights without peaks (no search, no likelihood). Two sets of
declared limits:

| | P (d) | a (mas) | e_max | flux floor | σ_J (mas) | error blocks G |
|---|---|---|---|---|---|---|
| narrow | 40/7 to 8 | 4 to 9 | 0.6 | 1e-3 | 1e-3 to 3 | 1 |
| wide | 40 to 400 | 0.5 to 60 | 0.95 | 1e-5 | 0.01 to 30 | 2 |

each with σ_J fixed and marginal. Orbits: circular, e = 0.3, e = 0.999 e_max, edge-on, face-on both senses, retrograde, a
non-zero `t_ref` with an anchor 1234.5 d from it, every range at 1e-3, 0.5 and 0.999 of the way through, and 12 seeded random
orbits with e uniform on [0, 0.999 e_max], i uniform on [0°, 179.999°] and each range fraction uniform on [1e-3, 0.999].

The vector is decoded by the reference and compared with the orbit:

- length 9 + G, plus 1 if marginal (docstring: jitter last if marginal);
- P, a (relative), e, cos i, ln f, ln s (absolute), σ_J (relative);
- |y_z| = √3 (docstring: y_z is at the radius R0, the mode of its χ₄ prior);
- the sky position of the secondary at 25 times over ±5 periods, in units of a, against the Thiele–Innes and Kepler formulae
  applied to the orbit's own elements. The sign is that of the orbit given: the chart encodes its Thiele–Innes constants. The
  label swap, which negates the positions, is not an accepted answer here;
- ω and Ω up to a joint 180°, only for e ≥ 0.05 and 2° ≤ i ≤ 178°.

With a marginal space and no `jitter`, σ_J is the space's reference (docstring).

Sources of the decoding: z from OAC §3.2 and §3.5 (u = z_u², V = z_v², a = |z|²/2, ln a logistic); ζ from §3.3 and §3.5 (k + ih =
ζ², ζ = √e_max y/√(1 + |y|²)); the anchor rotation from §3.4; s_max = 10 from §1.1.

**Tolerance 1e-9** for every number. It is rounding only. The largest amplification is near periastron at e = 0.999 × 0.95,
dν/dM = √(1 − e²)/(1 − e)² ≈ 120, on a phase error of at most 216 cycles × 2π × 1.1e-16 ≈ 2e-13 (the far anchor), so about
2e-11. The ranges above bound this at any seed.

**Must be rejected** (each by a test-side encoder with that one fault; the same encoder without a fault passes): the anchor mean
anomaly negated; ζ = k + ih without the square root; u and V swapped; the disc coordinate divided by e_max and not √e_max; ln f
charted from the wrong end; the anchor taken as an absolute time.

**Not checked.** Which of the equivalent preimages is returned. Out-of-range values (virgil clips them without saying so), and
what `jitter` or `ln_s` do where the space has no such coordinate: none of these is documented.

## 2. `block_variance`

No fit. A stand-in fit has two modes in dimension 11 (G = 2) with strong correlations and overlapping symmetry images, and two
"importance draws", the second with the higher weight (x*), placed off-centre. Its log target is ln q(x) + b·x, with ln q the
reference's mixture, so that ln w = b·x exactly if virgil's "full mixture" q is the documented one: a prior share of 0.1, and the
rest split between the modes by their Laplace evidence and equally over the 16 symmetry images, as multivariate t with 5 degrees
of freedom. The stand-in supplies what the function reads from a fit's chart space (`d`, `dtype`, `loglike`, `logprior`); that
interface is not documented.

The component m* is the one with the largest responsibility at x* (CC, "Block variance of ln w"), computed in the test with
`scipy.stats.multivariate_t`. The redraws of one block, given the other frozen at x*, are from the conditional of that t, whose
variance of b·x the reference gives in closed form: the z block is (y_z, w_a), the θ block is (w_P, y_ζ, w_f, w_s).

| b | `var_lnw_z` | `var_lnw_theta` |
|---|---|---|
| on the z block only | the conditional variance (scaled to 4) | 0 |
| on the θ block only | 0 | the conditional variance (scaled to 4) |
| on both | 4 | 4 |

A fit without modes, or without draws, gives `nan` for both (docstring).

**Tolerance.** Zeros: below 1e-20 (rounding of ln q, about 1e-13, squared, with margin). Other values: 10% at n = 20000. The
redraws of b·x are a Student t with at least 10 degrees of freedom, kurtosis at most 4, so the relative standard error of the
variance is at most √(3/20000) = 1.2%: 10% is 8 standard errors at any seed (two-sided false-alarm rate below 2e-15 each in the
normal approximation).

**Must be rejected** (each by a test-side version with that one fault; the version without a fault passes): ν for ν + d_c
(d_c the number of frozen coordinates); the scale factor (ν + δ)/(ν + d_c) left out; redraws from the marginal of the block; the
two blocks swapped; w_a in the θ block; the standard deviation returned; only the component m* in ln q.

**Not checked.** `shared` modes, which the function does not read. The variance over a σ_J coordinate (the docstring does not
list it in θ). The number of redraws by default.

## Added after sections 1 and 2 were committed: the two checks that need a fit

The limits below are those of the package specification, written before any run of the live fit had finished. This text is
not blind to virgil's answers: a timing script ran the fit, `oracle_evidence` and `persist_arrays` once at `c24a2026`
before it was committed. It showed a quadrature ln Z of -57.336; oracle estimates from -57.39 to -57.30 with reported errors
of 0.03 to 0.045; night labels 0, 0, 0, -1, 0 for both modes; and, on nights without peaks, one oracle estimate of -107.69
against an analytic -107.60.

### The system

Five one-frame nights at 0, 2.3, 7.1, 12.4 and 20 d. Truth: P 6.6 d, e 0.3, i 55 deg, omega 40 deg, Omega 70 deg, a 6 mas,
tau 2 d, ln f -2. Errors 0.3 mas, 0.3 mas/d, 0.1 in ln f; Gaussian noise clipped at 2 sigma. One rescalable block per night,
n = chi2 = 20. Night 4's peak is moved far off the orbit. b_k = -20. Limits: a 4 to 9 mas, e_max 0.6, flux floor 1e-3,
ln s within +-ln 10, jitter 0; the cell with P from 40/7 to 8 d.

## 3. `oracle_evidence`

**Reference.** The quadrature of the blind module (R3) on its default grid. Its grid change is the difference from a grid
of 64 x 24 x 96 (ln P, e, mean anomaly). Guards on the reference: every inlier set carrying more than 1% of Z has
n_effective of at least 50, and the bound on the sets left out is below 0.002. Both are recomputed for each seed.

**Cases.** (a) `dataclasses.replace(fit, modes=[])`, a fit that missed every mode: `oracle_basin` 0. (b) The fit as found:
`oracle_basin` at least 1. (c) The same nights without peaks, against the analytic ln Z = sum of b_k + ln B(6, 9) - ln B(1, 9):
`oracle_basin` 0.

**Each case, 16 keys of `n_is` = 16000 draws** (see the change below). With mean and scatter s of `oracle_log_z`:

- |mean - ln Z| < 6.5 s / sqrt(16) + the reference's grid change (none in (c)). 6.5 is Student's t with 15 degrees of
  freedom at a two-sided false-alarm rate of 1e-5.
- s < 0.1, so that noise cannot buy a pass. If it fails, `n_is` is raised, not the limit.
- s^2 over the mean of `oracle_log_z_error`^2 within 0.1 to 5.
- `oracle_gap` = `oracle_log_z` - `fit.log_z` and `oracle_sd` = the two errors in quadrature, to 1e-9 (docstring).
- 0 < `oracle_ess` <= `n_is`.

**Change after the first run of this section (`n_is` 4000 to 16000).** The first run failed one control: the test-side version
for "the prior share missing from q" had dropped the prior's term and kept the 0.9 on the modes, which is a different fault
and one that changes nothing (+0.0001). That was an error in the test, not in virgil; every check of virgil passed. Written
as intended it shifts ln Z by -0.105, but at 4000 draws the scatter over keys was 0.05 and the limit 0.081, too close to reject
it at every seed. As the rule above says for noise, the draws were raised and the limit formula was not changed.

**Must be rejected**, by a test-side estimator built from the blind mixture and integrand, which passes without a fault: the
optimum not added (case (a)); the 16-fold split missing from q; the prior counted in q but never drawn (below); the gap
negated. Its optimum is the mode the fit found, not one found from the truth.

**Change after the seed sweep (changed after seeing a result: yes).** The fault "the prior share missing from q" (draws from
the full mixture, q with the modes only) is withdrawn: **it is not reliably caught**. In the 20-offset sweep, at both commits,
every check of virgil passed at all 20 offsets, but this control was rejected by ln Z at 4, by the scatter limit at 14, and
**accepted at 2 (offsets 6 and 18)**. The draws from the prior have unbounded weights target / q_modes, so rare draws set the
size of the fault and no fixed limit rejects it at every seed.

It is replaced by the reverse mismatch, **the prior counted in q but never drawn**: every draw from the modes alone, q_m,
while q = 0.9 q_m + 0.1 prior. Then

    E[Z-hat] / Z = integral of q_m target / (Z q) = integral of (target / Z) q_m / (0.9 q_m + 0.1 prior).

The ratio q_m / q is at most 1/0.9, so ln of this is at most ln(1/0.9) = 0.1054, and close to it where the modes dominate the
prior over all of the target. The weights target / q are at most target / (0.9 q_m), so they are no worse than the correct
ones. Computed from the reference code at the default seeds (`c24a2026`; the mode is the one the fit found), before the test
was changed:

- expected offset +0.1054 (the posterior mean of q_m / q over 256 000 draws from the correct q);
- the faulty version itself: offset +0.104, scatter over 16 keys 0.013 (0.019 predicted from its 256 000 weights);
- the check's limit on those runs 0.022 (0.031 with the predicted scatter): the expected offset is 4.8 (3.4) times the limit.

The limit is 6.5 s / 4 with s the scatter of the runs under test, so it is the faulty version's that applies. The unfaulted
version scatters more (0.041, limit 0.067), 1.6 times smaller than the offset. Expected failure: ln Z. No limit changed.

**Not checked.** A q that omits the prior's 10% while the prior is drawn (see above). A q that drops the prior's own term but
keeps the factor 0.9 on the modes: near the modes it is the same q, and it moves ln Z by 0.0001. `oracle_laplace` (open: it
is not a Laplace ln Z of the cell; seen here -58.7 against ln Z -57.3, and on the nights without peaks -60.4 against -107.6;
not asserted). The radius within which a mode counts towards `oracle_basin`. Modes in `shared`, which the function drops.
Errors below about 0.06 nats.

## 4. `persist_arrays`

The arrays are saved with `np.savez`, loaded with `allow_pickle=False`, and then used with the known inputs only. Night 3
here has two peaks, the second one right, so the labels of the best mode should be 0, 0, 1, -1, 0.

- Shapes, with M the number of modes (also for a fit without modes, M = 0).
- ln mean exp(`is_log_w`) = `fit.log_z`; (sum w)^2 / sum w^2 = `fit.evidence.ess`; sqrt(1/ESS - 1/N) = `fit.log_z_error`
  (all to 1e-9).
- The blind integrand plus the blind chart prior, minus the blind ln q built from `mode_x`, `mode_cov` and
  `mode_log_target`, equals `is_log_w` draw by draw, to 1e-7. The covariances' condition numbers are asserted at most 1e6,
  which keeps rounding below that.
- `mode_labels` of each mode equal the blind module's best peak where its log-likelihood exceeds b_k and -1 elsewhere, with
  the label sign that fits better; `mode_inliers` is `mode_labels` >= 0.
- `position_leg` run again with the stored key gives the same `is_x`.

**Must be rejected** (each by altering the saved arrays in that one way): normalized weights saved; the covariance of another
symmetry image; labels counted from 1; inliers as labels > 0; draws and weights in different orders.

**Not checked.** That the arrays alone rebuild a cell (the period limits, prior ranges, b_k, time origin and `shared` modes are
not saved). A mode at its star-swapped image (labelled outlier on every night by the current code). `mode_log_target`, which is
the search objective and not the log target. Whether a caller passes the fit's own key.
