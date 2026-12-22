# R2: CI timing and failures (vv tests.yml, virgil CI). Read-only, 2026-12-07

Data: `gh run list` (limit 150, vv) covers only 2026-11-28 05:07Z to 2026-12-07 03:34Z (9 days, not 5 weeks; the 150 cap bit because of run churn). virgil: 200 runs, 2026-11-26 to 2026-12-07. Raw JSON and logs are in `/private/tmp/claude-501/s/927405356091/scratchpad/r2/` (vv.json, vg.json, f<runid>.log, classify.txt, dur_main.txt, dur_weekly.txt).
Duration = updatedAt minus startedAt of the run (single job `validate`, so run = job).

## 1. vv tests.yml: counts by event (9-day window)

| event | n | success | failure | cancelled | success median / max (min) |
|---|---|---|---|---|---|
| pull_request | 116 | 22 (19%) | 64 | 30 | 73 / 103 |
| push to main | 32 | 3 (9%) | 20 | 9 | 82 / 93 |
| schedule | 2 | 0 | 2 | 0 | n/a (134, 159 min failing) |
| workflow_dispatch | 0 | | | | |

- All 39 cancelled runs (30 PR + 9 push) ran 90.3 to 105 min: they are the job `timeout-minutes: 90` ("The job has exceeded the maximum execution time of 1h30m0s", checked on run 47626355551). The cap was raised to 150 for PR/push only on 2026-12-06 (commit 166641f3). Since 2026-12-03 04:00Z: PR 41 runs (21 ok, 18 timed out, 2 failed); push 11 (3 ok, 7 timed out, 1 failed).
- Fast tier needs 64 to 102 min (median about 73 on successful PRs; 79 to 93 on successful main pushes), right at the old 90 min cap.
- Runner time spent by the 116 PR runs: about 9,075 min (151 h) in 9 days. No `concurrency:` group in tests.yml, so superseded pushes are not cancelled (several branches ran 3-4 full 90 min jobs in a row, e.g. claude/evidence-042-rc, 47224699157 to 47628361233).

Last 6 scheduled runs: only 2 exist in the window (both red)
- 47740060562 2026-12-07 03:06Z failure 134 min (3 failed, 2368 passed, 34 skipped, 20 xfailed, 7894 s in pytest)
- 46344998958 2026-11-30 03:06Z failure 159 min (13 failed, 2166 passed, 28 skipped, 18 xfailed, 9437 s)
(Not determined: schedules before 2026-11-28; the cron started or `gh` limit hid them.)

Last 10 pushes to main (id, UTC start, outcome, minutes):
47727194520 12-07 01:10 success 93 | 47647814455 12-06 12:11 success 82 | 47626355551 12-06 08:08 cancelled(timeout) 90 | 47607001639 12-06 04:11 cancelled 90 | 47590697220 12-06 00:59 success 79 | 47520079949 12-05 12:31 cancelled 90 | 47484910869 12-05 05:39 failure 68 | 47480323851 12-05 04:45 cancelled 90 | 47301018744 12-04 08:50 cancelled 90 | 47033484716 12-03 04:12 cancelled 90.
URLs: https://github.com/benjaminpope/virgil-validation/actions/runs/<id>.

## 2. Failure causes (all 86 `failure` runs' `--log-failed` parsed for `FAILED tests/...` lines; 39 cancellations = timeout)

| class | runs | detail |
|---|---|---|
| vv test bug / missing data (not in CI) | 80 of 86 | 3 tests read `~/data/postagb_pionier/literature/.../*_image.fits`, absent on runner: `test_postagb_imaging::test_hole_scale_scales_the_hole_and_the_default_is_unchanged`, `test_postagb_rerun_cli::test_binary_none_builds_the_scene_without_a_secondary`, `::test_field_mas_sets_the_support_and_is_tagged` (FileNotFoundError). Every run (60 PR, 19 push, 1 schedule) from 2026-11-28 05:34Z to 2026-12-03 03:07Z. Fixed by PR #325 (`claude/ci-postagb-no-data`, merged 2026-12-03 15:12 AEDT). Each such run burnt 51-90 min before failing, because the data-less tests sit late in the order (69-74% mark). |
| budget/numeric assertion, flaky or hardware dependent | 5 | `test_alma_optim_certify::test_the_joint_slices_return_to_the_nuisance_step_and_end_inside_the_budget[fista]` (3.0055 vs 3.0 limit): push 47484910869 (main, 12-05), PR 47608436253; also seen in 3 earlier multi-failure runs. Recurring, small-margin. |
| virgil main behaviour change vs vv test (weekly uses virgil main, not VIRGIL_REF) | weekly 12-07 (3 tests) and weekly 11-30 | `test_alma_chi2_toeplitz.py` (3 tests: engine `'auto'` vs expected `'direct'`), failing 11-30 and 12-07 (plausibly a virgil main change to engine selection; vv test or virgil needs reconciling; not diagnosed to source). 11-30 weekly also: `test_042_orbit_cells_arcs_aliases::test_fit_jitter_type_ii_ml...` (AttributeError `virgil.orbit_cells` has no attr `fi...`: API drift on virgil main), `test_042_scenes_starlet_kkt` x2 (one `assert False is True`, one XPASS(strict) of F30), `test_detection_tier_a` x3 (one XPASS(strict) F32, one NaN max_snr ValueError, one grid-search mismatch), `test_alma_optim_certify::test_tier_b_reference...` ("reference methods disagree at weight multiplier(s)", also in 12 PR/push runs on 11-30). These are virgil-main-vs-vv drift (XPASS(strict) means virgil fixed a known gap and vv's xfail is stale). |
| docs/ledger test | 1 | `test_docs_links::test_findings_page_is_the_ledger`, PR 47038316109 |
| tier-B reference disagree (virgil API/numerics) | 12 | `test_alma_optim_certify::test_tier_b_reference_run...` on 2026-11-30 (8 PR, 4 push, 1 weekly) |
| infrastructure | 1 (not a test failure) | weekly 11-30: `$GITHUB_STEP_SUMMARY upload aborted ... 1024k, got 1671k` (trust page summary too big; step error after the 13 test failures). Runner-lost: none seen. Network/data download failures: none seen. |
| environment/dependency | 0 seen | |
| timeout | 39 cancelled | the 90 min cap |

Recurrence: the postagb data-missing trio (80 runs) is the one dominant recurring failure and is fixed. Recurring now: joint-slices budget (5), toeplitz engine (weekly x2), tier_b reference (13). No real regression in virgil per se was proven by me; the toeplitz and F30/F32 XPASS items need an owner decision.
Sample of PR failures reviewed: 8 (via classify.txt over all 64 PR failures; all postagb-data unless listed above).

## 3. Pytest summary and durations

- Main push 47727194520 (fast tier, `-m "not slow"`): `2002 passed, 29 skipped, 381 deselected, 13 xfailed, 497 warnings in 5467.35s (1:31:07)`; collected 2425, 2044 selected. Peak python RSS 6,819 MB, min available 8,479 MB on a 15,982 MB runner (public repo ubuntu-latest, 4 vCPU/16 GB; nproc not printed).
- Weekly 47740060562 (all tests): `3 failed, 2368 passed, 34 skipped, 20 xfailed, 1163 warnings in 7894.65s (2:11:34)`; 2425 collected. So slow tier adds only about 381 tests but about 40 min.
- `--durations=60` is printed in both (saved at `.../r2/dur_main.txt` and `dur_weekly.txt`; full table in the log). Top of the weekly table (seconds, call unless noted): 396 test_042_orbit_cells_arcs_aliases::test_position_cells_permuted_epochs_control; 316 ::test_position_cells_blind_eccentric_recovery_bounds_and_bound...; 275 test_alma_track_a::test_replica_workflow_runs_end_to_end...; 247 (setup) test_ehtim_reconstruction::test_ehtim_minimum_is_stationary...[1]; 220 test_dsharp_fit::test_a_split_s3_run_combined_equals_the_serial_run_and_resumes; 204 test_042_smc_modes_tempering::test_tempered_smc_conjugate_gaussian_evidence...; 203 and 172 more position_cells jitter tests; 183 test_oidb_fits::test_orbit_from_marginal_start_recovers_elements; 126 test_042_pipelines::...ess_fail_control; 117 test_oidb_fits::test_orbit_search_is_blind...; 101 each (setup) test_nrm_injection[binary] and test_nrm_calibrated[binary]; then 87, 85, 71, 70, 69, 69, 69, 68, 66, 63, 61, 54, 53, 51, ... down to about 31 s at rank 40. Only 60 rows are listed (rank 60 is about 25 s), so the table sums to roughly 80 min of the 131; the rest is the long tail.
- Per-file wall time, derived from -v timestamps (PYTHONUNBUFFERED is set; serial, so delta between consecutive result lines approximates test time, setup is attributed to the following test; approximate). Main fast run (175 files, 85 min total):
  orbit_cells_arcs_aliases 11.8; alma_optim_certify 6.6; dsharp_fit 6.6; 042_pipelines 6.0; ehtim_reconstruction 5.4; alma_lambda_rule 4.7; 042_lcurve_ensemble_radio 3.6; trust_rules 3.0; pull_campaign 2.3; dsharp_gp 1.9; trust_graph 1.7; postagb_parametric_fit 1.6; oidb_fits 1.4; candid 1.3; alma_gp_fit 1.1; detection_tier_a 1.1; 042_spiral_and_smearing 1.0; 042_svi_cv_likelihood 0.9; postagb_simulate 0.8; contest_informed 0.8 (min).
  Weekly (180 files, 127 min): orbit_cells_arcs_aliases 23.8; 042_pipelines 8.6; alma_track_a 7.1; oidb_fits 6.8; alma_optim_certify 6.1; dsharp_fit 5.4; 042_smc_modes_tempering 4.7; ehtim_reconstruction 4.5; alma_lambda_rule 4.0; 042_lcurve_ensemble_radio 3.5; nrm_injection 2.1; alma_maxent 2.0; trust_rules 1.8; pull_campaign 1.7; nrm_calibrated 1.7; priors_angles 1.7; alma_maxent_run 1.5; 042_svi_cv_likelihood 1.5; vlti 1.5; dsharp_gp 1.5.
  The top 10 files are about 60% of runtime. test_trust_rules and test_trust_graph take 2-3 and 1.7 min of mostly import/graph work (single tests 70-98 s).
- How the suite is split: one process, no xdist (pytest plugins in the log: virgil-validation, jaxtyping, platformdirs only; no `-n`), no matrix, no shards. Step "fast tests" `pytest -m "not slow" -v --durations=60 --evidence evidence.jsonl` on PR/push; step "all tests" `pytest -v ...` on schedule/dispatch. Markers: slow, campaign (skipped unless VALIDATION_CAMPAIGNS=1), external, x64, float32. Campaign tests are never run in CI.

## 4. Non-test steps (run 47727194520, main)

checkout 0.1, setup-uv 0.1, environment (apt, uv venv, install virgil at VIRGIL_REF + virgil-vlti + `[external,polar-disk]` + casatools reinstall) 0.3 min, contest data (cache hit) 0.0, CANDID 0.0, eht-imaging/MPoL/fouriever/orbitize/CASA envs 0.4, casatools verify 0.0, orbit page 0.1, benchmark harness 0.7. Total non-test about 2 min; fast tests 91.3 min of 93. In the weekly: environment 0.4, externals 0.5, tests 131.8, trust page/ingest 0.1; trust page then also runs after failure (`if: always()`). Weekly installs virgil main plus virgil-vlti main (the weekly also has a separate `report` job of about 5 min in run 47740060562, not in the origin/main snapshot I read).
Caches: only `actions/cache` for `~/data/imaging_contests` keyed on contests/manifest.yml (hit). No uv cache beyond setup-uv default, no JAX persistent compilation cache (virgil uses one, keyed per job/JAX/shard/week, restored in PRs). Docs build is a separate workflow (docs.yml); not in tests.yml.

## 5. virgil's own CI

Workflows (origin/main): tests.yml, lint.yml (no JAX), lock-upgrade.yml, claude-review.yml, copilot-setup-steps.yml, ozstar-sync.yml, publish.yml, zensical-pages.yml. tests.yml tiers (from `.github/scripts/ci_matrix.py`):
- PR gate: py3.12 float32 + float64, 3 shards each, `-m "not slow"` plus slow tests of touched files; xdist `-n auto --dist loadgroup`, per-test budget 30 s when a warm JAX cache matches; PR timeout 30 min per shard. paths-ignore notebooks/design/*.md. Concurrency cancel-in-progress for PRs.
- main push: gate plus slow tests except `full_only`. Observed 6 jobs, 18-31 min each (run 47606986032: 29/31/25/29/19/18 min).
- `full-ci` label / dispatch: main plus `full_only` in 9 f32 + 6 x64 shards, macOS py3.11 (4 shards, fast tier), py3.13 and the lowest-direct floors (fast, 6 shards each in the nightly).
- nightly (03:00 UTC): 31 jobs, about 800 runner-min; run 47739492611 wall under about 47 min with jobs of 14-46 min, 90 min job cap.
Pass rate (virgil tests.yml, window 11-26 to 12-07): push to main 26 success, 3 failure, 11 cancelled of the last 40 pushes since 11-09 (cancelled = superseded); pushes of 12-06 failed on py3.12 shards (47622105585, 47620653205, 47590693537). Schedule: 12 of 12 failed (11-26 to 12-07). Last nightly 47739492611: only py3.13 5/6 red (`tests/test_ensemble.py:351` assert `low*10**window_dex <= corner`). PRs: 34 success, 11 failure, 63 cancelled, 22 skipped of 137 (cancelled mostly superseded).
Recovery review (design/ci_recovery_2026-12/00_executive_summary.local.md, 2026-12-01): pushes to main had not failed since 22 Nov, PRs about 88% green; nightly red 35 in a row (none green in November), full run needed for release none green since 23 Oct. Causes: macOS py3.11 hang (JAX 0.10.x LAPACK thread-pool deadlock, worked around with PJRT_NPROC=1); nightly is about 16,000 test executions in 28 jobs including 23 seeded statistical studies of several minutes each; `test_a_twin_is_labels_free` flaked in 12 of 36 nightlies; lock file tests jax 0.12.0.1 vs users' 0.12.1, upgrade run failing daily since 19 Nov on 3-4 tests; no memory limit per test. Plan: tests into unit/integration/acceptance tiers by purpose, statistical studies as a separate nightly, measure compile time and memory per test before budgets, release gate on the tested release-branch commit; "nothing loosens a test or tolerance".
Trim review (design/ci_trim_review_2026-11.md, 2026-11-09): lock-upgrade dispatch ran the full tier (11 heavy jobs) on lock-change days, now `tier=main`; nightly canary duplicated lock PR; macOS job was float32 fast tier (cannot catch x64); trivial bad-input tests cost under 1% of CI time (about 120-150 of 2550 tests); float64 jobs skip 31 dtype-independent files so cost 0.57x not 2x; per-test 30 s budget and `over_budget.txt` (rule: only shortens) kept. 0.4.1 test review (2026-10-22): PR gate 13.5 min, main 39 min, nightly 90 min timeout; the budget was silently off on 4 of 5 PRs because the pack hash changed; stale `tests/test_durations.json` (33 of 107 files missing) caused shard imbalance 8-12 min on PRs and 9-39 min on main; macOS nightly never finished.
Evidence to vv: yes. Job `x64-evidence` (needs build, runs on refs/heads/main for push and nightly) downloads artifacts `junit-ubuntu-latest-py3.12-x641-shard*`, joins them with `join_junit.py` and uploads artifact `virgil-evidence-ubuntu-latest-py3.12-x641` (`junit-evidence.xml`). JUnit uses xunit1 so `validates` markers (tests/conftest.py) survive. vv's weekly/dispatch step "virgil's own evidence" does `gh run list -R benjaminpope/virgil -w tests.yml -b main -s success -L 1`, `gh run download` that artifact, then `scripts/ingest_virgil_evidence.py ... --commit <sha> --run-url ...` into `virgil-evidence.jsonl`, which feeds `scripts/trust.py --evidence evidence.jsonl --evidence virgil-evidence.jsonl`. (continue-on-error.) The release-gate `trust/evidence/virgil.jsonl` at a release-branch commit is ingested by hand with the same script (workflow comment). Caveat: "latest success on main" can be a different sha from the virgil main that the weekly just installed.

## 6. Actions limits and structure

- Runner: ubuntu-latest, public repos: 4 vCPU, 16 GB RAM (log: 15,982 MB total), 14 GB SSD; vv peaks 6.8 GB python RSS. XLA_PYTHON_CLIENT_PREALLOCATE=false is set. vv runs the suite on one core of a 4-core box (no xdist), so 3 cores are probably idle, subject to JAX threads (not measured).
- Job cap: GitHub 6 h (360 min hosted limit). vv: weekly/dispatch 360, PR/push 150 (was 90). Weekly needed 134-159 min on this runner, so 360 gives room; a batch bigger than about 5 h would exceed it unless sharded.
- Concurrency: public-repo limits are 20 concurrent jobs for the free plan (plan not checked); matrix of up to 256 jobs per run. vv: no `concurrency` in tests.yml (only docs/claude-review/review-response-label workflows have one); no matrix anywhere in vv. virgil: matrix with `--shard k/n` and xdist, `fail-fast: false`, dynamic matrix from ci_matrix.py, JAX cache, per-tier timeouts (30/45/90). So sharding exists in virgil and is the proven pattern to copy (`conftest._shard_files` packing by tests/test_durations*.json).

## Opportunities (without weakening a comparison)

1. Shard vv into a matrix (3 to 6 jobs) packed by the durations above: the weekly drops from about 132 to about 30-40 min and the PR fast tier from about 75-90 to about 20-30 min; same tests and tolerances. Needs a `--shard` plugin like virgil's (or `pytest-split`); evidence JSONL per shard must be merged before `trust.py` (virgil's `join_junit` shows the pattern).
2. Add `concurrency: cancel-in-progress` for pull_request: removes the duplicated 90 min runs (about 9,000 runner-min in 9 days; cancelled branches ran up to 4 stacked jobs).
3. Persistent JAX compilation cache (virgil's keying scheme): setup and compile dominate in the slow orbit/ALMA tests; expected gain unmeasured.
4. xdist inside each shard (`-n 2/3`, `--dist loadgroup`): RAM is not binding (6.8 GB peak of 16 GB, but shared per-worker; measure first). Risk: JAX threading, memory.
5. Run the 10 heaviest files (about 60% of time) as their own shards; move `test_trust_rules`/`test_trust_graph` single 70-98 s tests (import/graph work) to a cheaper path (they are not statistical).
6. Fail fast on environment-known missing data (the postagb trio cost 80 runs x 51-90 min); put a collection-time skip/xfail with `VV_REQUIRE_*` instead.
7. Reconcile the weekly's moving target: weekly uses virgil main, so each virgil change can break it (toeplitz, F30/F32 XPASS(strict), tier_b). For a one-off rigorous batch pin VIRGIL_REF and VLTI_REF at the batch sha and ingest virgil's evidence at that sha with `ingest_virgil_evidence.py --commit`.
8. Cap the `$GITHUB_STEP_SUMMARY` size (trust.md exceeded 1,024 KiB on 11-30: use the artifact and a truncated summary).

## Could not determine
- Runs before 2026-11-28 in vv (150-run cap; would need `--limit 400+` or `--created`).
- Failure causes of the 39 timed-out runs beyond the cap (their logs were cancelled; the tests had not finished, so which tests failed after 90 min is unknown; some of those runs would also have hit the postagb failure).
- Whether the toeplitz engine failure is a virgil regression or a stale vv test (not traced into virgil source).
- Exact per-test times for tests outside the top 60 (derived from timestamps, approximate; setup time shifts to the following test).
- Cores actually used by JAX in the serial run; what share of the 40 min slow-tier delta is a few tests.
- Whether the free-plan concurrency (20 jobs) applies to this account; nproc line not printed in the vv log.
- virgil per-failure causes for its 3 failed main pushes (12-06 py3.12 shards 1/3, 3/3) were not extracted; its nightly's red cause was sampled only for the latest run.
