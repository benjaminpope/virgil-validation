# TC10: `virgil.orbit_cells.truth_chart` and `block_variance`

Written and committed before the test first ran against virgil. These checks were chosen after VR-1's first look, aimed at nodes
the trust graph showed as unverified. Neither function needs a fit.

Sources: the docstrings of both functions; virgil's `design/orbit_alias_cycles.md` (OAC) and `design/orbit_census_criteria.md`
(CC), identical on these points at `1ef68e71` and `c24a2026`. No page under virgil's `docs/` covers them.

## Reference

`tests/_orbit_chart_reference.py`, unchanged: written by a Sonnet subagent in an empty folder, from a mathematical specification
of the chart, the mixture and the evidence (NumPy and SciPy only). It has not seen virgil. The specification was written by
someone who had read virgil, from the sources above and, for the points below, from private docstrings, because no public text
fixes them: the order of the vector (w_P, y_z[4], w_a, y_ζ[2], w_f, w_s[G], w_J), and the direction of the logistic charts of P,
ln f, ln s and σ_J. So what is checked is that `truth_chart` composes these charts correctly, not that the charts themselves are
the only possible ones. The file also holds the evidence integral (its part R3), which these two checks do not use.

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
