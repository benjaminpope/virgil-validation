# F37: two instrument tables must not share closure-phase noise

Written and committed before `tests/test_oifits_two_tables.py` first ran against virgil.

**These failures are not blind predictions.** The trust-graph coordinator had already reproduced the bug, with its own script, on
virgil v0.3.0, v0.4.2 and main, after VR-1's first look (it was found by the review of vv#386). The test pins that result.

## Node

`virgil.oifits.read_oifits`: the reader, which gives each closure-phase leg a baseline sample. What comes out wrong is the
correlation of the closure phases in `OIData.cp_noise`.

## Expected value and where it comes from

Two instrument tables (`INSNAME`s) of one array, at the same times and identical wavelengths, with independent errors, hold no
measurement in common. So the correlation between any closure phase of one table and any closure phase of the other is **0**.
virgil's `docs/oifits_files.md` also says that the two polarizations of the science channel "are independent and may be read
together".

The same page says that a triangle leg with no visibility row of its own `INSNAME` may be matched to another `INSNAME` of the
array with identical wavelengths. That rule places a leg at a (u, v). It does not make two independent closure phases
correlated, and the expected value here is 0 whichever row supplies the (u, v).

## Data

Three telescopes, so one triangle per frame and channel, and closure phases of one table are independent of each other too.
`crosscheck.simulate.observe` (used, not edited) writes one noise-free file of two frames and three channels; no random numbers.
`astropy.io.fits` then adds a second copy of its wavelength, V² and closure-phase tables, with the two `INSNAME`s
`GRAVITY_SC_P1` and `GRAVITY_SC_P2`. The closure-phase errors are 1° in the first table and 2° in the second, so that the table a
closure phase came from is read from its error. The file is read with `virgil.oidata.OIData`.

## Cases

| case | change to the file | expected correlation between tables | known virgil 0.4.2 |
|---|---|---|---|
| control | none: every V² row present and forward | 0 | 0 |
| finding 1 | first table stores V² baseline (1, 3) as (3, 1), u and v negated | 0 | 1/3 |
| finding 2 | second table has no V² row for (1, 3) | 0 | 1/3 |

`cp_noise is None` means virgil holds no correlated structure, which is a correlation of 0.

Only the assertion on the correlation between tables may fail as the finding. The premises (the file reads; 12 closure phases, 6
from each table) raise `RuntimeError`, so that a different failure cannot pass as this one.

## Tolerance

1e-12 on the largest absolute correlation. Independent phases share no sample, so the value is zero by construction and only
rounding could move it; the known wrong value is 1/3.

## Wrong version

The bug itself: virgil 0.4.2 fails both findings. A reader in which only a table with no V² rows of its own may borrow is
expected to pass all three cases (checked by a patch in memory, not committed).

## Changes after review of the pull request

Committed before the test change it describes first ran.

**The reader must still build a noise model.** With three telescopes no two closure phases share a baseline, even within one
table, so a virgil that stopped building `cp_noise` (or returned the identity) would pass all three cases. Each case therefore
also reads a second file as a premise: the same two tables, unchanged, from four telescopes. There two triangles of one table
share a baseline, so the largest |correlation| within each table is **1/3** (equal errors, independent noise on each
baseline). If it is not, the test raises `RuntimeError`, so a lost noise model fails and is not taken for the finding being
fixed. Tolerance 1e-12, as above.

**The premise applies the same change** (second read of the version above, which rejected it). A virgil that dropped the noise
model only where a baseline is reversed or missing would pass a premise read from an unchanged file. So the four-telescope file
gets the same change as the case it guards, and the premise is on every pair: within one table, two closure phases of the same
frame and channel share exactly one baseline and have |correlation| 1/3, and all others have 0. The 1/3 follows from
independent noise of equal size on each of the three baselines of a triangle, as `crosscheck.simulate` draws it.

**The passing case is a `check`**, not a `control` as first written: AGENTS.md keeps `control` for a wrong mapping that must
fail, and this is a positive case. It adds no verified part, since `read_oifits` has the open F37.

**What these tests do not cover** (found by review, then measured by a probe at v0.4.2 and the CI pin; no test).

- The same change in both tables (both store (1, 3) reversed, or neither has it) also gives 1/3 between the tables.
- A second table with `OI_T3` and no `OI_VIS2` at all takes every leg from the first, and the correlation between tables is 1.
  The patch named under "Wrong version" leaves it at 1.
- A borrowed leg also puts the two tables in one `OIData.frame` (2 frames instead of 4). The findings assert the correlation
  only.

In all of these the expected values are the same as above: no correlation between tables, and no shared frame. So the three
tests passing would not show that the whole bug is gone. Recorded in ledger F37.
