# Held-out test of virgil's image-fit certificate

The pass rules are virgil's `design/imaging_convergence_criteria.md` (binding; nothing here
changes them). This folder holds the independent check (`check/`), the case table and the runner.
Results stay in this repository.

## `check/`: the independent check

NumPy and SciPy only, with no virgil import (a guard in the test file). Tested against closed
forms, finite differences and brute force in `tests/test_imaging_convergence_check.py`, never
against virgil's output.

| Module | What |
|---|---|
| `data.py` | the two dataset kinds, the direct Fourier transform, whitened residuals and their derivatives |
| `simulate.py` | layouts, closed-form true skies and noise from `SeedSequence(entropy, spawn_key=(data, morphology, sampling, seed, npix))` |
| `penalties.py` | MEM, TSV and TV with dense Hessians |
| `certificate.py` | J, `z`, `z_max`, the verdict rules, agreement to 1e-6 |
| `decrement.py` | the exact decrement in the pixel box, with a primal and a dual bound |
| `reference.py` | b* and its marginal widths on convex cells |
| `morozov.py` | w_D |
| `trials.py` | the H2 perturbations, eligibility and the draw |
| `report.py` | H1a on one fit; kappa_s and the distance to b* for H1b and H1c |

## Readings of the criteria

Where the file leaves a choice, the check does this.

- **Guard firing.** It is correct only if the checker's own feasible point reaches the reported
  lower bound to 1e-6; the dual upper bound does not count.
- **Floor.** Derivatives of softmax and sqrt images are at `b + 1e-12 max b`, in the certificate,
  the decrement and the marginal widths.
- **Level 2 upper bound.** A `decrement_upper` below a feasible point that itself exceeds 0.005 nats fails:
  the bound that certified is false. A lower bound above the checker's dual bound is only flagged.
- **Path 3.** A Hutchinson `z_max` is not reproduced (the criteria ask it of paths 1 and 2); the fit is
  marked unchecked and listed.
- **Off the face of b\*** there is no marginal width; any change there makes the distance infinite.
- **MEM's Hessian.** The entropy has none of the certificate's `1e-12 max b` floor, so b\*'s σ (H1b, H1c) and
  κ_s use `w / (F0 b)`; the floored values are recorded beside them, not gated. The exact decrement behind the
  gate uses the floored Hessian, as virgil's guard does; the unfloored one is recorded too, and any MEM fit
  where they differ by more than 1e-6 relative, or lead to another conclusion, is sent to Ben before run 1 is
  scored.
- **Softest mode, MEM.** "H at b*" is the Hessian at b* itself, `w/(F0 b)`, not floored: the floor
  would give faint pixels components that take them to their bound at once, and no optimum would be
  eligible.
- **`cal.flux`** is scored in `ln F`, where its LogUniform prior is flat.
- **chi^2** includes the closure-phase wrap-penalty rows; N counts V^2 and independent closure phases.
- **w_D** is found with a unit-flux image (and a free total flux in radio data) for every dataset,
  including the 32x32 datasets of the H2 trials, always from the fixed starting image.

## The case table and the runner

`cases.toml` holds the frozen inputs, each with its reason; `cases.py` reads it. Only
`src/virgil_bridge/imaging_convergence.py` calls virgil. Stages, each skipping what is already written:

| Command (`python -m imaging_convergence.run ...`) | Where | What |
|---|---|---|
| `manifest --out D (--held-out --virgil-repo R \| --pilot 101) --virgil-commit A --baseline-commit B` | at submission | the criteria commit, seeds and case table, or a refusal |
| `prepare --out D [--shard i/N]` | NumPy | every dataset once, and its w_D |
| `fit --out D --arms main,oversampling,flat [--shard i/N]` | new virgil | one process per fit, with its `kkt_report` |
| `fit --out D --arms baseline [--shard i/N]` | virgil 0.4.2 | the H4 baselines |
| `rereport --out D [--shard i/N]` | new virgil | the new report on the 0.4.2 fits, and both objectives |
| `h2 --out D` | new virgil | b*, the trials and their reports |
| `score --out D --run 1` | NumPy | H1-H4; refused while a record is missing |

The virgil commit is not set here: the job passes it, and it must contain PR 878 (the certificate,
with `kkt_report` of a softmax image fitted through a function) and packages K1, K3 and K2.

A fit is rerun by running `fit` again: its record is written whole or not at all. A fit that passes the
case table's time limit twice, or is killed for memory, is recorded as uncertified.

The polish arm refuses to run until `newton_polish` exists. It needs, from virgil package I6:

- a call that takes a fit's result with the arguments it was fitted with (the model or function, priors,
  data, regularizer and likelihood terms) and returns a `FitResult` whose `values`, `info["converged"]`,
  `info["stop"]`, `info["steps"]` and `info["certificate"]` describe the polished point, in float64,
  without changing the input;
- for a lone `MaxEntropy` on a `LinearImage(parametrization="sqrt")` with free flux, on OI data and on
  radio data with `CalibrationNuisance(fit_flux=False)`;
- a Level 2 report of the polished point from `kkt_report` (`level=2`, `decrement_upper` in nats, with
  `certified` meaning Level 2), beside the Level 1 report;
- an explicit, deterministic result when it cannot bound the decrement (`certified=False`, never an
  exception or `None`).

The runner will then write `fits/<name>.before.npz` (the L-BFGS-B pixels, for H1c) and the record's
`report_level2`, which `score --run 2` reads.
