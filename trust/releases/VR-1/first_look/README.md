# VR-1 V00 first look

Two `workflow_dispatch` runs of `tests.yml` on vv main `0c4ce1d6d8bf537655aa4b9037e2aa5d41aedd9b`.
Diagnosis is package V01; this folder only lists.

| | TAG | PIN |
|---|---|---|
| run | [47889085500](https://github.com/benjaminpope/virgil-validation/actions/runs/47889085500) | [47889107394](https://github.com/benjaminpope/virgil-validation/actions/runs/47889107394) |
| virgil_ref | `1ef68e715b90675cc8018523470a8a81d8d89115` (v0.4.2) | `c24a2026f599aca860de0c486256e3bf1a4774f7` (vv's pin) |
| folder | `tag/` | `pin/` |
| summary | `43 failed, 2472 passed, 36 skipped, 20 xfailed, 1162 warnings in 8754.85s (2:25:54)` | `3 failed, 2512 passed, 36 skipped, 20 xfailed in 11228.99s` (line shortened: warnings count omitted) |

Per folder: `failed.txt`, `errored.txt` (empty at both refs; junit `errors="0"`, `collection_errors.txt` empty),
`skipped.tsv` (id, reason), `xfailed.tsv` (id, reason), `durations.csv` (test id, seconds, phase; descending),
`needs_newton_cg.tsv` (id, junit tag, one-line error; TAG only, empty at PIN).

## Findings
- No test fails collection at TAG: the missing `virgil.newton_cg` module raises inside tests (imported lazily), not at collection.
- 40 of TAG's 43 failures need it (`ModuleNotFoundError: No module named 'virgil.newton_cg'`, or for `test_trust_graph.py` the graph source path `src/virgil/newton_cg.py` not existing in virgil):
  18 `test_alma_cg_device.py`, 18 `test_alma_optim_certify.py`, 3 `test_dsharp_fit.py`, 1 `test_trust_graph.py`. All 40 pass at PIN, so the `test_alma_cg_device.py` failures are that reason.
- The other 3 TAG failures (`test_alma_chi2_toeplitz.py`, an `engine` auto/direct assertion) also fail at PIN: not a TAG-only problem.
- `durations.csv` is not every test x phase: `--durations=0` without `-vv` omits rows under 0.005 s (1895 rows at TAG, 1976 at PIN). A test missing from it was not necessarily not run.
- Durations were taken from the `--durations=0` block of `pytest.log` (setup/call/teardown rows).

## How made
```
gh run download 47889085500 -R benjaminpope/virgil-validation -D <scratch>/tag
gh run download 47889107394 -R benjaminpope/virgil-validation -D <scratch>/pin
# per run (D = <scratch>/{tag,pin}/ref-evidence-workflow_dispatch-<id>):
python3 scripts/vr1_first_look.py $D/junit.xml $D/pytest.log trust/releases/VR-1/first_look/{tag,pin}
```
