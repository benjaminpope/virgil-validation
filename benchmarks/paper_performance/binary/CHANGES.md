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

- 2026-12-23: T4, **after the first measured run**: the fouriever runner now gives fouriever only the samples the neutral
  scorer keeps (44 V2 and 48 closure phases on B-real-pionier), and a run whose chi2 at the start is not finite, or whose
  sampler accepts no proposal, fails. Why: the three fouriever rows on B-real-pionier were invalid, not slow or fast. At
  the pinned commit fouriever never reads the OIFITS FLAG column, and 28 flagged V2 samples have a zero error, so its chi2
  was infinite and it accepted nothing, with row status `ok`. A rejected sample keeps its place in fouriever's arrays with
  value 0 and error infinity, which adds 0 to chi2; its likelihood, sampler and settings, the predeclared settings and the
  agreement limits are unchanged, and this happens outside every timed region. The simulated files have no rejected
  samples, so their inputs are unchanged. With the mask, chi2 at the reference is 88.9920 against the neutral 88.9990:
  V2 agrees, and the closure phases differ by -0.0071 because fouriever forms them from the OI_VIS2 baseline coordinates,
  which differ from the OI_T3 ones by up to 2.8 cm in one file (no residual needs wrapping). The rows of this case keep the
  flag `likelihood_mismatch`. Both codes are rerun on B-real-pionier on the CPU, in one job; the first run's CPU rows of
  this case are kept as superseded.

- 2026-12-30: T4, **after the measured runs**, after review; no measured number changes. A run now fails if a parameter's
  chains are constant or have a non-finite summary, or if fouriever's local fit gives a zero or non-finite error.
  `compare.py` leaves out rows with a populated compile cache and prints each code's R-hat, divergences, unconverged
  fits and flags. No estimator, sampler setting or agreement limit is changed.
