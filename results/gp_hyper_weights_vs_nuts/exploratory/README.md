# Exploratory follow-up: why do the evidence weights and NUTS disagree?

**Exploratory. Outside the pre-registered design; no pass/fail gate; nothing here changes the
registered primary result (failed on all six quantiles).** Run after that result was seen, on
the same model, priors, box and virgil commit (`89628a43c1fb327af444f189fe480c26fb4cc112`).
Each test was written into `design/gp_hyper_weights_vs_nuts.yml` (addenda 1 to 3, with the change
log) before it ran. Driver: `scripts/gp_weights_diagnosis.py`. Raw chains stay on the Pro.

Points: **A** = dense-grid point with the largest weight (sigma 4.141, ell 16.40 mas, the lowest
row, weight 0.212); **B** = the point nearest the NUTS median (sigma 7.727, ell 220.6 mas, weight
0.00087); **C** = largest weight on rows with ell < 1 pixel and |ln sigma - ln sigma_A| >= 0.5
(sigma 6.96, ell 16.40); **T** = the point nearest sigma 4, ell 131.17 mas (the beam's minor axis;
sigma 4.141, ell 131.17).

## Test 1 and 1b: is the Laplace Gaussian a good approximation of the posterior of the latents?

Test 1 (20000 Laplace draws, Gaussian over latents and flux, same factorization as `log_evidence`;
the stored `log_z` is reproduced to 1.5e-11 between A and B). Log-weight = true log posterior minus
its value at the MAP minus the Gaussian's quadratic prediction (0 for a perfect Gaussian):

| | median | 5% | 95% | PSIS k-hat | importance ESS |
|---|---|---|---|---|---|
| A | -30501 | -113932 | -11898 | inf | 1.0 |
| B | -88441 | -269500 | -243 | 25.4 | 1.03 |

k-hat is far above 0.7 at both: **no importance-sampling evidence correction can be quoted**. The
shortfall is entirely in the likelihood remainder (prior and stationarity terms about 1e-4).
The coordinating session predicted A far more negative than B: **that prediction failed** (B is
worse by median).

Test 1b (flux held at its MAP, 2000 draws; median log-weight at the MAP plus s times the Gaussian
draw):

| s | 0.001 | 0.01 | 0.1 | 0.3 | 1 |
|---|---|---|---|---|---|
| A | -3.8e-5 | -4.0e-3 | -2.6 | -215 | -3.0e4 |
| B | -1.5e-5 | -8.1e-4 | -0.091 | -2.3 | -7.7e4 |

The log-weight goes to 0 as s^2 for small s (the Gauss-Newton Hessian omits the r d2r term; the
addendum's s^3 to s^4 was wrong), so the code is consistent, and the Gaussian is only valid for
steps of about 0.1 (A) to 0.3 (B) of a posterior standard deviation. At s = 1, splitting each draw
into directions the data constrain (rank of J_z: 413 at A, 308 at B, of 3844) and the rest:

| median log-weight | data-constrained only | prior-only | both |
|---|---|---|---|
| A | -7.8e3 | -1.6e4 | -3.0e4 |
| B | -7.5e4 | -13 | -7.7e4 |

At A (sub-pixel length) most of the shortfall sits in the prior-dominated directions, the mechanism
named in the hypothesis H-Laplace; at B it sits almost entirely in the data-constrained
directions, where the Gauss-Newton Gaussian is itself far from the posterior. H-Laplace as stated
is therefore at best part of the story.

## Test 1c: do Laplace draws fit the data?

chi-squared per datum on the quoted errors (N = 588 whitened residuals, raw, not rescaled), median
[5%, 95%] over 2000 draws; the MAP in brackets. "virgil" = `laplace_samples`, latents only with the
flux at its MAP.

| | MAP | joint draws (flux included) | my draws, flux at MAP | virgil `laplace_samples` |
|---|---|---|---|---|
| A | 0.930 | 104 [42, 387] | 104 [42, 387] | 107 [41, 382] |
| B | 0.949 | 282 [1.8, 904] | 282 [1.8, 902] | 316 [1.9, 907] |
| T | 0.955 | 5.68 [1.45, 555] | 5.68 [1.45, 555] | 6.24 [1.45, 624] |

Individual Laplace draws do not fit the data at any of these hyperparameters (median 6 times the
MAP's chi-squared even at T). The flux does not matter (no non-positive flux draws). `laplace_samples`
and the Gaussian built here agree to 3 to 12% in the median; whether the 10% gaps are real was not
tested.

## Test 2: does joint NUTS find a low-length mode if started there?

Four chains, same joint model and settings as the main run (1000 warm-up, 2000 draws, target
accept 0.95, max tree depth 10): chains 0 and 1 started at the stored fit at A, chain 2 at C, chain
3 is the main run's chain 3 rerun through the same path (reproduces it exactly: max |d ln ell| = 0).
A sits exactly on the box's lower ell edge, where the log-uniform density is out of support and
NUTS cannot start, so the A chains start 0.1% (in log) inside the box.

| chain | start | draws below 1 pixel | leaves in | returns after leaving | -PE (5/50/95%) in sampling | divergences |
|---|---|---|---|---|---|---|
| 0 | A | 33 | warm-up, draw 30 | yes (during warm-up) | -2680 / -2607 / -2537 | 0 |
| 1 | A | 101 | warm-up, draw 101 | no | -2674 / -2605 / -2535 | 0 |
| 2 | C | 99 | warm-up, draw 99 | no | -2678 / -2607 / -2533 | 0 |
| 3 | main | 0 | n/a | n/a | -2679 / -2606 / -2537 | 0 |

All four chains: R-hat(ln ell) 1.008, ESS 590; every iteration hits the maximum tree depth.
The chains from A and C start at a joint log density of -684 and -672, relax to the main chains'
range (about -2600) within about 80 warm-up draws, and leave ell < 1 pixel in that same transient
(`test2.png`). None re-enters in the 2000 sampling draws. The exit happens during warm-up, while
the step size is still adapting, so this does not exclude a narrow mode that NUTS could not stay
in from a different start; it shows that there is no stable low-length region at the density of
the main chains reachable from the weights' own favourite point. **H-mode (NUTS missed a real
low-length mode) is not supported.**

## Test 3: gradient of the evidence, NUTS against finite differences

NUTS with sigma and ell fixed (2 chains, 3000 draws each, no divergences, every step at maximum
tree depth), estimating d log Z / d theta = E_post[d log L / d theta] for theta = (ln sigma, ln
ell), against finite differences of the stored Laplace log Z on the dense grid. The Monte Carlo
error is large: the per-draw gradient has a spread much larger than its mean.

| | quantity | NUTS (MCSE) | Laplace finite difference |
|---|---|---|---|
| A | d/d ln ell | +1.9 (3.4) | forward (only side): -19.7, -17.0, -22.4 (step 1, 2, second order) |
| A | d/d ln sigma | -6.0 (1.4) | central: +0.15 (step 1), +3.5 (step 2); second-order one-sided +1.5 |
| B | d/d ln ell | +0.43 (2.7) | central: -1.25 (step 1), -1.34 (step 2); one-sided -1.26 |
| B | d/d ln sigma | +0.17 (1.1) | central: -0.40 (step 1), -0.14 (step 2); one-sided -0.74 |

At B the two agree within the NUTS error, which is too large to be informative. At A the NUTS
gradient in ln ell (+1.9 +- 3.4) is 5 to 6 error bars from the Laplace gradient (about -20), and in
ln sigma about 4 error bars; the Laplace finite differences at A are also unstable between steps
and sides (jagged evidence). This points the way H-Laplace predicts (the Laplace evidence rises
toward low ell faster than the true evidence does) but the NUTS error is large, only two chains
were run, and per-chain means differ by about their error (-1.1 and +4.8 in ln ell at A), so this
is suggestive, not established.

## Post hoc: restrict both arms to long length scales (stored outputs only)

Both arms restricted to rows at or above the cut and renormalized; weights minus NUTS (MCSE):

| cut | weights mass kept | NUTS fraction kept | TV | ln sigma q16/50/84 | ln ell q16/50/84 |
|---|---|---|---|---|---|
| 41.8 mas (2 pixels) | 0.114 | 1.000 | 0.49 | -0.43 / -0.61 / -0.53 | -0.75 / -0.77 / -0.64 |
| 131.17 mas (beam minor) | 0.040 | 0.834 | 0.22 | -0.12 / -0.21 / -0.16 | -0.13 / -0.24 / -0.23 |

Even where both arms have support, the weights sit 0.1 to 0.8 nat low.

## What this does and does not show

- Not supported: NUTS missing a real low-length mode (test 2).
- Supported, not established: the Laplace evidence at sub-pixel length is biased high, with the
  Gaussian failing most in the prior-dominated directions there (test 1b at A, test 3 at A).
- Not explained: the Gaussian is also far from the posterior at B, in the data-constrained
  directions, and Laplace draws fit the data poorly at every point tried (test 1b, 1c).
- No claim is made about which package is right, beyond that NUTS itself looks self-consistent
  (R-hat 1.008, control reproduces the main chain, chains from the weights' favourite point join the
  main distribution).
