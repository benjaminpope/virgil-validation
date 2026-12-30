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

**Self-checks** (`kind="reference"`, no virgil), on the limits of the narrow cell and orbits of P 6.6 d, e 0.3, a 6 mas:

- its imports are the standard library, NumPy and SciPy;
- the prior in the chart is the declared one. At six vectors, the declared density of (ln P, e, M, A, B, F, G, |y|, ln f, ln s),
  times the Jacobian of `decode` by finite differences, equals the sum of `log_prior_x` over the images that decode to the same
  orbit, of which there are 8 of the 16 (the other 8 are the label swap). To 1e-6: rounding of the differences is about 1e-9;
- the two rules for the integral over A, B, F, G and ln f, with correlated errors and ln f close to its bound, agree with 400 000
  random draws, within 5 standard errors plus 0.002 for the order of the rules. The draws are Gaussian, but half of
  those of the smaller of the orbit's two circular parts are uniform in radius and angle: the prior has a pole at zero there,
  where Gaussian draws have no finite variance. At 4 deg only the polar rule is asked: near
  face-on the integrand is singular, `log_evidence` uses the polar rule there, and the Gauss-Hermite rule is 0.7 nats off;
- `log_evidence` agrees with the mean of `log_integrand` over 300 000 prior draws within 5 standard errors (at most 0.04 nats
  each), on three broad nights: diagonal errors with S = 1, correlated errors with S = 10, and correlated errors at 2 deg.

**What "blind" covers.** The constants nu = 5, a prior share of 0.1 in q, the Beta(1, 9) outlier fraction, the symmetry group of
16 and the label rule (each night's best peak where it beats b_k, else outlier) reached the reference's author through that
specification, written by someone who had read virgil. So the reference checks that virgil computes what was specified from
these constants, not the constants themselves.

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
"importance draws", the second with the higher weight (x*). Its log target is ln q(x) + b·x, with ln q the reference's mixture,
so that ln w = b·x exactly if virgil's "full mixture" q is the documented one: a prior share of 0.1, and the rest split between
the modes by their Laplace evidence and equally over the 16 symmetry images, as multivariate t with 5 degrees of freedom. The
target is split as in the docstring ("`ln target - ln q`"): `logprior` is the blind chart prior and `loglike` the rest, so that
leaving either out of the target is seen. The stand-in supplies what the function reads from a fit's chart space (`d`, `dtype`,
`loglike`, `logprior`); that interface is not documented.

**x\* and the heights are chosen so that three rules for m\* disagree** (premises, asserted): x* is g (0.5 (m_0 + m_1) + 0.5 L_0 o),
with m the mode means, L_0 the Cholesky factor of the first mode's covariance, o a fixed offset and g the fourth symmetry
image; the Laplace heights are (-3, 0). At x* the largest responsibility is the second mode's (by 1.6 nats), the smallest
Mahalanobis distance is the first mode's (16.8 against 21.0), and so is the largest t density with the weights left out (by
4.3 nats). Redrawing from the wrong one of these changes the block variances by about 45%.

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
two blocks swapped; w_a in the θ block; the standard deviation returned; only the component m* in ln q; the prior left out of
the target; m* the component at the smallest Mahalanobis distance; m* the component of largest t density with the weights left
out.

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
tau 2 d, ln f -2. Errors 0.3 mas, 0.3 mas/d, 0.1 in ln f, with every pair of the five correlated (coefficients from -0.30 to
0.50, no two pairs of a row alike; eigenvalues of the correlation matrix 0.19 to 1.86), so that a term dropped or transposed in
the 5 x 5 precision is seen. The noise has that covariance, from normal draws clipped at 2. One rescalable block per night,
n = chi2 = 20. Night 4's peak is moved far off the orbit. b_k = -20. Limits: a 4 to 9 mas, e_max 0.6, flux floor 1e-3,
ln s within +-ln 10, jitter 0; the cell with P from 40/7 to 8 d.

## 3. `oracle_evidence`

**Reference.** The quadrature of the blind module (R3) on its default grid. Its grid change is the difference from a grid
of 64 x 24 x 96 (ln P, e, mean anomaly). Guards on the reference: every inlier set carrying more than 1% of Z has
n_effective of at least 50, and the bound on the sets left out is below 0.002. Both are recomputed for each seed.

**Cases.** The *truth* is the chart vector of the true orbit; the *wrong orbit* that of P 7.6 d, tau 1.0 d, e 0.1, i 120 deg,
omega 200 deg, Omega 20 deg, a 8.5 mas, ln f -5; the *wrong mode* is a `Mode` at the wrong orbit with the best mode's covariance
and a height 1 nat below it.

| Case | the fit's modes | `x_true` | `oracle_basin` |
|---|---|---|---|
| missed mode | none | truth | 0 |
| mode found | as found | truth | the number of found modes on the planted orbit |
| no peaks | none found | truth | 0 |
| wrong mode only | the wrong mode | truth | 0 |
| wrong truth | as found | wrong orbit | 0 |
| found and wrong mode (one key, no ln Z) | as found, and the wrong mode | truth | the number of found modes on the planted orbit |

The docstring defines `oracle_basin` as "the number of found modes whose Newton run ends at the optimum". A found mode is a
converged optimum of the search, so it ends at the truth's optimum only if it is that optimum or a symmetry image of it. The
expected count is therefore the number of found modes that are images, under the blind group, of the best found mode; a premise
asserts that the best mode's blind labels are the planted ones. At the default seeds the search returns the planted orbit twice,
as two images, and nothing else, so the count is 2 for one basin. With other data it can also return a different mode of three
inliers, 17 to 19 nats lower, which must not count. The nights
without peaks have the analytic ln Z = sum of b_k + ln B(6, 9) - ln B(1, 9). "wrong mode only" and "wrong truth" must give the
same ln Z as the others: a fit's own modes and the optimum are each enough. Without the fit's modes in the mixture, "wrong
truth" has no component on the planted orbit; with `x_true` replaced by a fit mode, "wrong truth" and "wrong mode only" give
another `oracle_basin`.

**"wrong truth" failed at one seed with 16000 draws.** In the 10-offset sweep on the pin it passed at 9 offsets
and failed at offset 9 (scatter 0.146 against 0.1; the ln Z comparison before it passed). There the median `oracle_ess` over the
16 keys is 119, against 2451 at offset 10, and the Laplace ln Z of the wrong optimum (-60.45) is above that of the planted
orbit's (-64.50 given the truth), so the mixture, weighted by Laplace evidence, probably puts few draws on the planted mode. At
the default seeds the scatter is 0.049. The other offsets run from 0.013 to 0.088. A fixed 64000 draws only halved the scatter
there, to about 0.05 to 0.073, which still fails the limit of 0.1 at about 2% of seeds.

**So `n_is` is set by a precision, in every case.** Four pilot runs, with keys that are not among the 16,
report `oracle_log_z_error`; `n_is` is doubled from 16000, and the pilots run again, until the root mean square of the four is at
most 0.04, up to 512000. The error is measured at the `n_is` used, not scaled from a smaller one. A scatter of
0.04 exceeds 0.1 over 16 keys with probability P(chi2_15 > 93.75), about 2e-13; an error understated by a factor of 1.4
would leave it at 3e-5. (With one pilot key, scaled by 1/sqrt(n), "wrong truth" failed at 1 of 20 offsets: scatter 0.102 at offset
18 with 128000 draws, where one of the 16 keys reported an error of 0.067. Its ln Z comparison had passed.) The false-alarm rate of a case is then that of the two bands below, 2e-5, and `alpha` is declared as
1e-4. `alpha` is declared for the version without a fault too. The numbers above were measured with diagonal errors.

**Each case, 16 keys of `n_is` draws** (as above; 16000 for the test-side versions). With mean and scatter s of `oracle_log_z`:

- |mean - ln Z| < 6.5 s / sqrt(16) + the reference's grid change (none in (c)). 6.5 is Student's t with 15 degrees of
  freedom at a two-sided false-alarm rate of 1e-5.
- s < 0.1, so that noise cannot buy a pass. If it fails, `n_is` is raised, not the limit.
- s^2 over the mean of `oracle_log_z_error`^2 within 0.1 to 5. If the reported error is right, this ratio is about chi-squared
  with 15 degrees of freedom over 15, which lies in 0.10 to 3.49 except 1e-5 of the time. The upper side is widened to 5 because
  the error is documented as a first-order lower bound.
- `oracle_log_z_error` = sqrt(1/`oracle_ess` - 1/`n_is`), to 1e-9 (the documented delta-method error; the band above is too wide
  to see an error twice too large).
- `oracle_gap` = `oracle_log_z` - `fit.log_z` and `oracle_sd` = the two errors in quadrature, to 1e-9 (docstring).
- 0 < `oracle_ess` <= `n_is`.
- In "missed mode" and "mode found" the mixture is the one the test-side oracle builds (below), from the optimum alone or from the
  fit's modes and the optimum. So the median `oracle_ess`, as a share of the draws, is within a factor of 2 of its median. The factor was fixed before the ratio was seen; the variance band alone allows about 5 to 10.
- The fit's own modes stay in the mixture (the docstring: the optimum is "added"). In "mode found" they are the same peak as the
  optimum, so an oracle that dropped them would give the same numbers. A separate case gives the fit one mode at the wrong orbit
  with 2.5 times the covariance, which leaves few draws for the optimum. The median `oracle_ess` over 16 keys, relative to a fit
  without modes, must fall as it does in the test-side mixture of the same two modes (16 seeds; now and then one draw takes most of the weight, and a median of 4 is then too noisy), within a factor of 2; the premise
  is that it falls there below 0.2. The control drops the fit's modes. Added after the case was found missing by planting that fault; no tolerance changed.

**Change after the first run of this section (`n_is` 4000 to 16000).** The first run failed one control: the test-side version
for "the prior share missing from q" had dropped the prior's term and kept the 0.9 on the modes, which is a different fault
and one that changes nothing (+0.0001). That was an error in the test, not in virgil; every check of virgil passed. Written
as intended it shifts ln Z by -0.105, but at 4000 draws the scatter over keys was 0.05 and the limit 0.081, too close to reject
it at every seed. The rule above raises `n_is` when s >= 0.1; here s was 0.05 and what had failed was a control, so this was a
further choice, made after a result. The limit formula was not changed.

**Must be rejected**, by a test-side estimator built from the blind mixture and integrand, which passes without a fault: the
optimum not added (case (a)); the 16-fold split missing from q; the prior counted in q but never drawn (below); the gap
negated. Its optimum is the mode the fit found, not one found from the truth. The error, the basin and which modes enter the
mixture are compared directly, without a test-side version.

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
ones. The posterior mean of q_m / q over 256 000 draws from the correct q gives the expected offset, +0.1054.

At the default seeds the committed control measures offset +0.117, scatter over 16 keys 0.036 and limit 0.058, so the offset is
2.0 times the limit; the unfaulted version has scatter 0.041 and limit 0.067. Over 480 other keys (the review's run): offset
+0.1054, scatter over 16 keys 0.020, median limit 0.031, and the faulty version rejected in 30 of 30 disjoint sets of 16. The
limit is 6.5 s / 4 with s the scatter of the runs under test, so it is the faulty version's that applies. Expected failure:
ln Z. No limit changed. (Corrected after the review: the figures first written here, offset +0.104, scatter 0.013 and limit
0.022, came from a trial script with another random stream, not from the committed control.)

**Not checked.** A q that omits the prior's 10% while the prior is drawn (see above). A q that drops the prior's own term but
keeps the factor 0.9 on the modes: near the modes it is the same q, and it moves ln Z by 0.0001. That `oracle_laplace` is near ln Z
(it is not: -58.7 against -57.3, and on the nights without peaks -60.4 against -107.6, with diagonal errors). The radius within which a mode counts towards `oracle_basin`. Modes in `shared`, which the function drops.
Errors below about 0.06 nats.

**`oracle_laplace`** is documented as "the optimum's Laplace `ln Z`". What is asserted is the literal reading for one optimum: it is
finite, and where the optimum is the planted orbit it is h + (10/2) ln 2 pi + (1/2) ln |C| of the best found mode, to 1e-3 (two
Newton runs to one optimum). That is not the ln Z of the cell; that disagreement is one of the findings below.

**Findings kept for Ben's ruling** (each has a strict-xfail test and a ledger entry drafted, to be added here before this merges):
`oracle_laplace` is tens of nats from ln Z on nights without peaks; without a finite optimum the function returns two of the seven
documented columns; `persist_arrays` labels a mode at its star-swapped image as an outlier on every night.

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
- `mode_x`, `mode_cov`, `mode_log_target` and `mode_n_inliers` equal the fit's modes entry by entry, in the fit's order,
  exactly (they are copies). The ln w identity above sees `mode_log_target` only through the modes' relative weights, so equal
  heights, or all zero, pass it.
- The planted mode's `mode_n_inliers` is 4 within 0.01: four nights sit on the orbit within 2 sigma and one is far off it.

**A second, different mode.** The two modes the search returns here are images of one orbit, with equal labels and heights. So
the fit is also saved with the wrong mode of section 3 put before them, with covariance four times the best mode's, its height 1
nat below and an inlier count of 0. A premise asserts that its labels differ from the planted ones. Every entry, labels and
inliers included, must be the fit's mode's, in order. The ln w identity is not asked of these arrays: the draws were not made
from this mixture.

**Must be rejected** (each by altering the saved arrays in that one way): normalized weights saved; the covariance of another
symmetry image; labels counted from 1; inliers as labels > 0; draws and weights in different orders.

**Not checked.** That the arrays alone rebuild a cell (the period limits, prior ranges, b_k, time origin and `shared` modes are
not saved). A mode at its star-swapped image (labelled outlier on every night by the current code). That the fit's own
`log_target` and `n_inliers` are right, beyond the planted count of 4: they are compared with what was saved, and
`mode_log_target`, the search objective and not the log target, is not recomputed. Whether a caller passes the fit's own key.

## Change log

| commit | what changed | changed after seeing a result: yes/no/unknown | note |
|---|---|---|---|
| b66c5687 | sections 1 and 2, with the blind reference | no | before their tests first ran against virgil |
| 1e8ee4c9 | sections 3 and 4 | yes | after a timing run had shown virgil's numbers (quoted above) |
| e063a627 | `n_is` 4000 to 16000; the prior-share fault recoded | yes | after a control failed; scatter was 0.05, under the 0.1 that the noise rule names |
| a4c83221 | prior-share control replaced by "counted in q but never drawn" | yes | after the 20-offset seed sweep |
| ee966bfe | section 2: target split into prior and likelihood, x* and heights moved, three new faults | yes | after an independent review planted mistakes that passed; no limit changed |
| ee966bfe | section 3: three new cases, the error equation, the reason for the 0.1 to 5 band | yes | same review; its runs had shown `oracle_basin` 0 and ln Z right with a wrong mode only, and 2 with a wrong mode added; "wrong truth" had not been run; no limit changed |
| ee966bfe | section 4: entry-by-entry comparison, a second mode, the inlier count of 4 | yes | same review; virgil's count of 4.000 had been seen |
| ee966bfe | the control's figures corrected; what "blind" covers | yes | same review; wording only |
| 9f9dac38 | section 3: the premise "every found mode is an image of the best" replaced by counting the found modes that are | yes | after a 10-offset seed sweep: the premise failed at offsets 3, 6, 8, 9 and 10, where the data also give a distinct three-inlier mode; `oracle_basin` given that mode alone was 0; the expected count stays an exact integer |
| 991ce184 | section 3: records that "wrong truth" exceeds the scatter bound at seed offset 9 | yes | after the second 10-offset sweep; text only, no check or limit changed |
| 5e5d325f | `n_is` 16000 to 64000 in "wrong truth" only | yes | after its scatter failed at seed offset 9; the rule above names this remedy; no limit changed. With it the case passes at the default seeds at both commits, and at offset 9 |
| 454b0683 | section 3: `oracle_ess` against the test-side oracle, within a factor of 2; the nights are made with the blind orbit, not `KeplerOrbit` | no | review of PR #416; the factor was set before the ratio was seen |
| this commit | reference: four self-checks | yes | review of PR #416; grids and draws were chosen after trial runs of the reference |
| this commit | sections 3 and 4: correlated peak errors | no | same review; chosen before any run of virgil on them |
| this commit | section 3: `n_is` from a pilot's error in every case, `alpha` declared, "mode found" compared with the mixture of the fit's modes and the optimum, all seven columns present, `oracle_laplace` against the mode's own Gaussian integral | yes | same review; no limit changed |
| this commit | seeds are drawn outside the caches, and the caches are freed after the module | no | same review; no check changed |
| this commit | section 1: draws for the amplitude rules uniform in radius about the pole; section 3: the kept-modes ratio is compared with the test-side mixture, not with the optimum's share of the modes, over 16 keys instead of 4 | yes | after a seed sweep: at offsets 1 and 3 the draws' own error was 0.0052 and 0.0078, over its 0.005 limit, and at offsets 1 and 7 the ratio was 5.9 and 2.6 times the share. At offsets 1, 3 and 7 the sample sizes of virgil and of the test-side mixture agree key by key. Both faults were in the test. No limit changed; the premise on the share became one on the fall |
| this commit | section 3: the pilot is four keys, run again at each `n_is`, up to 512000 | yes | after "wrong truth" failed the scatter limit at seed offset 18 (0.102 against 0.1; ln Z had passed): one key's error, scaled, was too small. The rule above names this remedy; no limit changed |
