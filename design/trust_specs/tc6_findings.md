# F39: a block with no data is listed by `unscalable_nuisances`

Written and committed before `tests/test_unscalable_empty_block.py` first ran. It is not a blind prediction: the fault was
found by the review of the TC6 pull request and had already been reproduced, with and without nuisance modes, at virgil
`1ef68e71` and `c24a2026`.

**Expected value** (virgil's docstring and mathematics). The list is "empty if the errors can be rescaled". A visphi block
whose line window (2.40 to 2.50 um, beyond the data) holds no channel adds no residual, so multiplying every error by s still
divides chi-squared by s^2, and the list should be empty, with a finite `prior_width` (0.05) or with nuisance modes.

**Finding** (`kind="finding"`, strict xfail on `AssertionError`), one case each. The premises are required first and raise
`RuntimeError` if they fail, so that they cannot pass as the expected failure: the block has 0 samples, and chi-squared times
s^2 at s = 0.5 and 3 equals chi-squared at s = 1 to 1e-9 (roundoff). Only the last assertion, that the list is empty, may fail.

**Check** beside it: with channels in the window (2.10 to 2.30 um) the same block holds data, is listed, and the scaling fails
by more than 1 %.

## Change after the first run: the data of the check with data

The finding xfailed as expected. The check with data failed for the modes: the data carried only a slope in the differential
phases, and the modes are a curvature, so there was little for them to absorb. The data now carry both residuals, each several
times the errors, as in TC6. Expected values and thresholds are unchanged.
