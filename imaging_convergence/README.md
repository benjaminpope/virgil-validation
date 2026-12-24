# Held-out test of virgil's image-fit certificate

The pass rules are virgil's `design/imaging_convergence_criteria.md` (binding; nothing here
changes them). This folder holds the independent check, and will hold the case table and the
runner. Results stay in this repository.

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
  the bound that certified is false. A lower bound above the checker's dual bound is only flagged.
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
- **sigma at the fitted image** is recorded beside H1b's distance, not gated: whether H1b should use it is
  Ben's decision.
- **Softest mode, MEM.** "H at b*" is read as the Hessian at b* itself, `w/(F0 b)`, not floored. The review
  found the mode and its eligibility the same with and without the floor in 12 radio MEM cells. It decides only
  which H2 trials are eligible, never a verdict on a fit: the decrement along the mode is floored.
- **`cal.flux`** is scored in `ln F`, where its LogUniform prior is flat.
- **chi^2** includes the closure-phase wrap-penalty rows; N counts V^2 and independent closure phases.
- **w_D** is found with a unit-flux image (and a free total flux in radio data) for every dataset,
  including the 32x32 datasets of the H2 trials, from the same fixed starting images at every weight.
  A weight whose chi^2/N misses the tolerance is flagged.
