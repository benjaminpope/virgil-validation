# Held-out test of virgil's image-fit certificate

The pass rules are virgil's `design/imaging_convergence_criteria.md` (binding; nothing here
changes them). This folder holds the independent check (`check/`), the case table and the runner.
Results stay in this repository.

**Draft, 2026-12-24.** This follows the criteria's edit in virgil PR 895, which no held-out run may precede.
The weight of a cell that cannot reach chi^2/N = 1 is the coordinating session's recommendation, for Ben to
confirm there.

## `check/`: the independent check

NumPy and SciPy only, with no virgil import (a guard in the test file). Tested against closed
forms, finite differences and brute force in `tests/test_imaging_convergence_check.py`, never
against virgil's output.

| Module | What |
|---|---|
| `data.py` | the two dataset kinds, the direct Fourier transform, whitened residuals and their derivatives |
| `simulate.py` | layouts, closed-form true skies and noise from `SeedSequence(entropy, spawn_key=(data, morphology, sampling, seed, npix))` |
| `penalties.py` | MEM, TSV and TV with dense Hessians |
| `certificate.py` | J, `z`, `z_max`, the verdict rules (with the closure-phase null of Level 1 (c)), agreement to 1e-6 |
| `decrement.py` | the exact decrement in the pixel box, with a primal and a dual bound; none where H is numerically singular |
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
  the bound that certified is false. For MEM, Level 2 bounds the Newton decrement without the pixel bounds,
  which can exceed every feasible point's, so a bound below that decrement fails too where it exceeds
  0.005 nats. A lower bound above the checker's dual bound is only flagged.
- **Path 3.** A Hutchinson `z_max` is not reproduced (the criteria ask it of paths 1 and 2); the fit is
  marked unchecked and listed.
- **Off the face of b\*** there is no marginal width; any change there makes the distance infinite. The face
  is that of the multipliers: a pixel is off it where it is zero and the gradient pushes it down. b\* for
  TSV and TV ends on an exact active-set solve, so no faint false positive pixel widens the face.
  TV's steps use the primal-dual Hessian of Chan, Golub and Mulet (1999), as plain Newton overshoots it;
  widths and bounds use the exact Hessian.
- **Failed solves.** w_D is solved from every fixed start. A solve has converged only if SciPy reports success
  and its largest gradient in `x` (`p = x^2 / n`) is below 1; otherwise it is restarted, and if the lowest
  objective stays a failed one the weight is an error. A failed solve above the best one is only counted.
  b\* raises unless the dual bound leaves at most
  1e-6 nats. A decrement bracket too wide to say which side of a threshold it is on is an error too.
- **A report** must carry every key; the checker decides from the coordinate and row counts whether path 3
  was allowed.
- **Where both refuse** (Ben, 2026-12-23, narrowed to what has been seen), the numbers need not match only where
  the checker itself finds a closure null or a J that the pixel floor moves; there differences in `z_max`, the
  guard and the decrement bounds are listed. Where the floor moves J by more than half a nat virgil reports only
  its refusal, without numbers, which is accepted only where the checker's own floor moves J that far. No raised
  `kkt_report` is a refusal, in any arm. A 0.4.2 fit's `converged` is not judged. The score gives the number of
  fits excused this way in each arm and stratum, beside H1a's verdict.
- **H1b** gates `J(b) - J(b*) <= 0.01` nats and the distance with each pixel's larger width, at b* or at the
  fitted image; a pixel off the fitted image's face has the width at b*. The distances with either width alone
  are recorded beside them.
- **Softest mode, MEM.** "H at b*" is read as the Hessian at b* itself, `w/(F0 b)`, not floored. The review
  found the mode and its eligibility the same with and without the floor in 12 radio MEM cells. It decides only
  which H2 trials are eligible, never a verdict on a fit: the decrement along the mode is floored.
- **`cal.flux`** is scored in `ln F`, where its LogUniform prior is flat, with no box, as the criteria say for
  virgil's `lm`, `lbfgs` and `adam`, which fit it as `z = logit(u)`, `u` the CDF position of F in that prior (virgil
  `_flat._FlatBijection`; [machinery](../docs/imaging/machinery.md#kkt-optimality-certificates)). The prior is left
  out of J in both, and `d / sqrt(H)` does not depend on the coordinate. `lbfgsb` would fit F itself; virgil refuses
  it for a LogUniform prior, and so does scoring.
- `image="normalized"` (optical TSV and TV): pixels >= 0 and the penalty on b / sum(b). J does not depend on the
  total, so mu = 0 and z does not depend on the total. virgil's guard leaves the total free (with Gauss-Newton data
  curvature H is then indefinite), so a firing is confirmed at any feasible point with the total free
  (`decrement.free_total`). The check's own exact decrement, which is listed and not gated, is at fixed total: with
  the total free the quadratic model has no lower limit. The penalty's Hessian is taken at b / sum(b) over sum(b)^2.
  There is no reference optimum: optical cells are not convex.
- **Pixel floor** (Level 1 (d), virgil 0dbc62ff): `floor_moves_j` compares J at b and at b + 1e-12 max b for softmax and
  sqrt images (a linear or normalized image has no floor, as in virgil); an image
  where they differ by more than 1e-6 max(1, |J|) is not certified.
- **`cal.flux` at a bound** (within 0.1% of 1e-4 or 100 Jy) is listed for Ben, not failed.
- **A prior's curvature** (`prior_terms`) is coded and tested but no run uses it: the only nuisance fitted is
  `cal.flux`, and scoring refuses any other fitted parameter.
- **chi^2** includes the closure-phase wrap-penalty rows; N counts V^2 and independent closure phases.
- **w_D** is found with a unit-flux image (and a free total flux in radio data) for every dataset,
  including the 32x32 datasets of the H2 trials, from the same fixed starting images at every weight.
  A weight whose chi^2/N misses the tolerance is flagged.

- **Fallback weight.** An optical cell whose w_D solve raises takes the w_D of complex visibilities of the same
  true sky on the same baselines (`cases.stand_in`, noise `sigma_V2 / (2 max(|V|, sqrt(sigma_V2)))` in Re and Im,
  `V` the true visibility, spawn key with a 1 after the dataset's). A bare shape shares its starred twin's key and
  noise draw, but is saved under its own name. The record keeps why; the score lists the cell and every fit that
  uses it.
- **Bracketing past the iteration limit** (`morozov.morozov_weight`). A weight that would raise still shows its
  side of the target if every start agrees and misses by more than the tolerance, and every unconverged one stopped
  only because each of its restarts reached `max_iter`, with its gradient below `MAX_GRADIENT`. The weight
  returned always has a converged solve. Only weights that raised before are read this way.
- **Failed bracketing steps** (`morozov.morozov_weight`). Where the weight a bracketing step reaches still raises,
  nothing is read from it: the step from the last solved weight is halved, and stays halved, down to 1/16 of a
  decade, where a failure raises. The first weight and a weight Brent's method tries have no shorter step. A search
  in which no step fails tries the same weights as before.
- **Stand-in target** (`cases.stand_in_target`). The stand-in is solved for chi^2/N = `max(1, c0 + 0.5)`; `c0`,
  the lowest non-negative pixels of unit sum reach, is solved exactly (`morozov.lowest_chi2_red`).
- **Weak cells** (`cases.weak_cell`). Those whose stand-in target is above 1, or whose weight otherwise sits at
  the bracket's low end. Both kinds stay counted in H3, and the score shows each stratum with and without their fits. A pilot
  counts no certification in them: not in H3, H4's pairs, the H1a list of certified fits above half a nat, or
  the start-width report. The score names every cell with no root, and the fits that use it, for Ben.

## The case table and the runner

`cases.toml` holds the frozen inputs, each with its reason; `cases.py` reads it. Only
`src/virgil_bridge/imaging_convergence.py` calls virgil. Stages, each skipping what is already written:

| Command (`python -m imaging_convergence.run ...`) | Where | What |
|---|---|---|
| `manifest --out D (--held-out --virgil-repo R \| --pilot 101) --virgil-commit A --baseline-commit B` | at submission | the criteria commit, seeds and case table, or a refusal |
| `prepare --out D [--shard i/N]` | NumPy | every dataset once, and its w_D |
| `fit --out D --arms main,oversampling,flat,bare [--shard i/N]` | new virgil | one process per fit, with its `kkt_report` |
| `fit --out D --arms baseline [--shard i/N]` | virgil 0.4.2 | the H4 baselines |
| `rereport --out D [--shard i/N]` | new virgil | the new report on the 0.4.2 fits, and both objectives |
| `h2 --out D` | new virgil | b*, the trials and their reports |
| `check --out D [--shard i/N]` | NumPy | H1a on each fit, saved for `score`; the slow part of scoring |
| `score --out D --run 1` | NumPy | H1-H4; refused while a record is missing; also lists each w_D's flag and failed solves |
| `starts --out D [--shard i/N]` | new virgil | pilot only: each main-arm fit from start widths 1.5 and 2, and the check's best objective |
| `starts-report --out D [D ...]` | NumPy | pilot only: certified, stalled and chi^2/N by width, beside that best |

**Pixels and starts.** MEM fits are the softmax `Image`. TSV and TV fits are non-negative pixels with
`lbfgsb`: a `LinearImage`, with `regularize_unit_sum=True` in optical data. 0.4.2 has no such option, so the optical TSV and TV baselines are softmax; their
pixels are read as the unit-sum image when the new virgil and the check take both objectives. Every scored optical
fit, baselines and start-width pilots included, is two calls (the bare cells are one): V^2 alone, then all the data from that model.
The time recorded is that of both; the report and `converged` are those of the second.

**Bare cells** (`[bare]` in the table): the optical ring, field disc and gapped disc without their star.
Each must be refused and report `converged=False`. One that does not fails if the checker's own (c) or (d)
fires on it, or if it raised, crashed or cannot be checked; otherwise it is listed for Ben, and H1a still judges
it. They are fitted in one call, so that no V^2 step steers them
off the nulls they test. They are in no H3 stratum and no H4 pair. The verdict read is the fit's own `certified`
and `converged`: a `kkt_report` that raises on the image fails H1a, not this rule, while an
exception from the fit does.

Each stage refuses a virgil whose installed commit is not the manifest's full sha, or has uncommitted
changes; a held-out run also refuses one with no commit to read, and any stage of it run from other or
edited checker code, and its manifest is made only from a virgil-validation commit that is on `origin/main`.
H4 gates on virgil's J, as the criteria say; pairs where the check's J orders old and new differently are
listed beside it. A 0.4.2 fit that itself failed gives no pair; the score counts and lists those.

The virgil commit is not set here: the job passes it, and it must contain PR 878 (the certificate,
with `kkt_report` of a softmax image fitted through a function) and packages K1, K3 and K2. Both runs also
need the pixel-floor fix (07cacd88): where the floor moves J by more than half a nat, `kkt_report` returns a
refusal without numbers. Without it `kkt_report` raises there, and a raised report fails H1a.

A fit is rerun by running `fit` again: its record is written whole or not at all. A fit that passes the
case table's time limit twice is recorded as uncertified, and so, the first time, is one ended by any signal
but SIGTERM (out of memory, a compiler abort, a segmentation fault); the score lists each. SIGTERM is the
cluster stopping its task, and the fit is run again.

The polish arm (run 2) needs a virgil with `newton_polish` and `kkt_report(level=2)`, and refuses to run
without it. Each fit is the square-root MEM fit by L-BFGS-B (`method="lbfgsb"`; a record of any
other is refused), then `newton_polish` with the case table's `max_steps` on the same terms. The record holds the polished point's `info`, its Level 1 `report` and its
`report_level2`, the steps of the fit before it (`before`), and its pixels in `fits/<name>.before.npz` (H1c).
Run it with `prepare`, `fit --arms polish`, `h2` (which also reports Level 2 on the MEM trials) and
`check --run 2`, then `score --run 2`: H1a on both reports, H1b and H1c on the radio cells, H2 at Level 2
and H3 of the polish arm. At Level 2 the softest and ln b trials also need Level 2's own bound over 0.005
nats (an infinite one counts). The score lists the trials away from b* whose bound was not over it: the one
pixel and zeroed ones are not gated on it, as they can be worth less than the limit.
