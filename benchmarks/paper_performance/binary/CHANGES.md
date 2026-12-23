# CHANGES: binary comparison

Entries after the first measured run only: date, what changed, why (never because of a timing).

- 2026-11-18: initial predeclaration (cases.yml).
- 2026-11-19: no change to `cases.yml` after the measured run. WP-R restarted the executor once (see the top-level README, "Run log").
- 2026-12-04: T3 `native` now chooses both codes' search grids from the data (run r4). R = 206.265 / max(B / lambda) (mas, lambda in um, B in m;
  CANDID's rule, the maximum taken per unflagged V2 / T3 sample, so a flagged longest baseline does not set R). PMOIRED: `gridFit` step <= R (count rounded up) over the same +-20 mas box
  (its CANDID default, one fringe resolution); virgil: `likelihood_grid` step R / 2, odd count, 30 log-flux values, then the T2
  fit and `laplace_cov`. Replaces virgil's 81 x 81 (0.5 mas, a tutorial's point count) and PMOIRED's 2.0 mas, which r1 to r3
  used and which were not comparable (R is about 2.4 mas in every case). Why: one resolution-based rule instead of two
  arbitrary choices. `matched` and `matched-coarse` unchanged.

- 2026-12-23: task T4 (MCMC) added for B-sim-6, B-sim-60, B-sim-600 and B-real-pionier, virgil against fouriever
  (commit 0aaffe09), because the paper's binary row is to compare posterior sampling. Its sampler settings, effective-sample-size
  estimator, time definitions and agreement criterion are in `cases.yml` and were committed before any measured T4
  run. A pilot on a loaded laptop (not published, other settings) had been run before this entry.
- 2026-12-23: T4, before any measured run: fouriever's corner plot is replaced by a no-op as well as its chain plot (at
  the pinned commit `mcmc` draws both), so that neither is timed.

- 2026-12-23: T4, before any measured run, after review: (1) each fouriever run also records `ess_min_ensemble`, an
  effective sample size that does not take walkers to be independent, and `compare.py` prints the ratio with it beside
  the headline one; the headline estimator is unchanged. (2) The width criterion on the simulated cases is tightened
  from [0.8, 1.25] to [1.0, 1.2] for virgil sd / fouriever sd, the direction and size being known from the T2 rows.
