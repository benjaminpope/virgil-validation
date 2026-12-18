# S6: inventory of origin/review/integration and origin/review2/*, and whether to port it

Read-only research, 2026-12-07. Refs: main = origin/main 35179e7, branch = origin/review/integration 506359da.
Branch files were read with `git show origin/review/integration:<path>` (copied to the session scratchpad
`/private/tmp/claude-501/s/927405356091/scratchpad/ri/` for reading). Nothing was run.

## 1. Inventory

- Merge base: `54ad38c3` (2026-10-10 13:14 +1100, "Merge pull request #95 from benjaminpope/fix-orbit-reanalysis").
  `git merge-base origin/main origin/review/integration`.
- The branch has 27 commits main lacks (`git rev-list --count origin/main..origin/review/integration`, 2026-10-12 14:54 to 17:31);
  main has 1037 the branch lacks. 93 files, +12917 / -228 (`git diff --stat origin/main...origin/review/integration`).
- The only `origin/review2/*` branch is `review2/precision` (6f80565e). It is an ancestor of review/integration
  (`git log origin/review/integration..origin/review2/precision` is empty; merged at aff8e04b). `review2/mutation-trust`
  (872ae31e) is also merged (92b3ae91) but has no remote ref. Nothing to inventory beyond the integration branch.
  (Unrelated review-named refs: claude-pr-review, claude-review-fix, review-response-label, stage3-review, fix/review-309-310, mem-precond-review.)
- Branch-only or changed files by area (from the 3-dot stat):
  - design/: detection_v3.{yml,md}; pull_campaign_precision.yml; coldstart_pull.{yml,md}; coldstart_pull_precision.yml;
    sbc_v2_addendum.{yml,md}; sbc_v2_precision.yml; precision_targets.md; realdata_parity.{yml,md,sha256}; mutation.yml;
    probes/ (5 JSON); (also detection_v3.md is 126 lines).
  - scripts/: coldstart_pull.py (529), mutation.py (519), mutation_order.py, mutation_trust.py (282), precision_power.py (149),
    sbc_geometry_probe.py, check_evidence_pin.py, diagnose_stall.py, trackb_fit.py (+4/-4); changed detection_campaign.py (553 lines),
    sbc_v2.py (137), trust.py (70). pull_campaign.py is UNCHANGED on the branch (0 lines 3-dot).
  - src/crosscheck/: precision.py (90), tails.py (196).
  - trust/: signoffs.yml (28 in diff), ledger.yml (+49: C3, F20, F21), graph.yml (+1), not_covered.md (+7),
    mutation/ (baseline, report.md, results.json, results/ 7 files, targeted/ 18 files).
    There is NO trust/campaigns/ addition: no campaign summary for any v3/cold-start/precision design.
  - mutants/mutants.yml (1324 lines, 116 mutants, not in the filtered list), AGENTS.md (+24), docs/method/index.md (+61/-?),
    docs/method/findings.md, docs/inference/grid_limits.md, pyproject.toml (`virgil-astro[orbits]`), README.md, docs/assets/trust.js.
  - tests/ (new): test_api_argument_order, test_closure_whitening_factor, test_coldstart_pull, test_evidence_pin (also now on main, different),
    test_frames_from_time, test_mem_null_discontinuity (371), test_mutants_apply, test_mutation_trust, test_position_angle_convention,
    test_precision (172), test_realdata_design, test_tails (232); changed: test_detection_campaign, test_sbc_v2, test_l_curve, test_oidb_fits,
    test_orbits_more, test_trust_graph.
  - Branch also carries four "tier A stale against virgil 0.4" test fixes (ac5b001c).

## 2. The campaign designs

All registered 2026-10-12 (14:54 to 17:21), the first six "before any run"; every pin is virgil `0c1be69c` (0.4.0, main after PR #323).
The git-history order is in `git log origin/main..origin/review/integration`.

**Detection v3** (`design/detection_v3.yml:1-70`, `.md`; commit 099b4184 "Register ... before any rerun", then 82e6e43e script).
Tests the false-alarm tail of virgil.detection. Motivated by v2 (`trust/campaigns/detection_mc_v2.json` on main; virgil 0726734a): v2 passed
its criteria, but ours-vs-virgil exceedance of virgil's empirical 1e-2 threshold was 288 vs 240 expected (ratio 1.20, CI [1.05, 1.37], Fisher p=0.006),
absorbed in a Holm family of 11. Diagnosis in detection_v3.md: both simulators draw the same noise, the statistic is a linear score S, and the v2 sample
was a +3 sigma fluctuation (twelve other 24000-blocks give 245 +/- 16 of 13.82). Pass rule: primary family of four tests, Holm at 0.05, each an
equivalence (two one-sided tests, Schuirmann) that the exceedance-rate ratio ours/virgil is within [1/1.3, 1.3]: `noise_tail_1e-2` and `1e-3`
(statistic S, 1e6 draws per simulator, thresholds 13.93 and 19.03 fixed from the Gaussian reference), `e2e_tail_1e-2` (virgil's delta_chi2, 24000 ours
vs 120000 virgil, CPU) and `e2e_tail_1e-3` (importance sampling, mixture of companions at all 288 positions, 5000 draws, ESS >= 400); precision target:
s.e. of ln(ratio) <= 0.09 each. Secondary (Holm 0.01): v2's Chernoff, k-sample Anderson-Darling, boundary PIT/mean. Must-hold: bookkeeping,
statistic identity (delta_chi2 = S within 0.05), CPU-vs-GPU same-key agreement (99.9% within 0.05, exceedance counts within 3 or 3%), mean IS weight
1 within 4 s.e., IS rel. s.e. <= 0.05. Reported only: far tail 1e-4, 3 and 5 sigma, GPD cross-check, completeness. Counts: 24000 null, 24000 injected,
120000 virgil CPU + same on GPU, 1e6 proxy per simulator, 2000 check draws per device. Never run: ledger C3 on the branch is `status: open`;
no summary in the branch's `trust/campaigns/`; `/Users/benpope/code/ozstar_scripts/results/detection_v3/` holds only `.last_submit` (job 18467928,
2026-10-12) with no output; the README says "Measured on OzSTAR: not yet run". The job scripts exist
(`ozstar_scripts/scripts/detection_v3/`, VERSION `45b879f`, 172 array tasks: 145 CPU + 27 GPU; CPU sbatch 2 h/2 cores/8 GB, GPU 2 h/1 GPU/4 cores/16 GB
`--array=0-26%8`, aggregate 30 min/2 GB; modified 2026-11-11). Estimate in its README: about 8 laptop CPU-h, 25-40 CPU-h on OzSTAR (50-80 core-hours billed)
plus 27 GPU tasks; GPU time unmeasured. The test `tests/test_detection_campaign.py` and the analysis tests (`tests/test_tails.py`) pin the diagnosis numbers.
Verdict: none (the diagnosis part, run on the laptop on 2026-10-12, supports "no simulator difference").

**Pull precision addendum** (`design/pull_campaign_precision.yml`, 57 lines; registered AFTER pull v1 and its summary were read, and says so).
Does not re-rule v1. Rule for a rerun: 40 TOST equivalence tests (20 parameters x mean and sd), alpha 0.05 per side no correction (intersection-union),
pull sd in [0.9, 1.1] and |mean| < 0.1; design power 0.8 for the conjunction; counts 125 draws x 15 tasks = 1875 per cell, 11250 in all (minimum 1850 per cell);
rerun-on-fresh-seeds rule, seed base 30261008. Post hoc on v1 (N=1250, 90% intervals): all 20 sds inside [0.9, 1.1] (widest rim.flux [1.019, 1.090]);
19 of 20 means inside +-0.1, rim.inc [+0.009, +0.104]; so "calibrated to 0.1 sigma" narrowly fails, "to 0.11 sigma" holds. Requires extending
`scripts/pull_campaign.py` (unchanged on the branch). Not run. Motivated by v1 passing as "no test rejected" (no precision).

**Cold-start pull** (`design/coldstart_pull.yml` 162 lines incl. amendment 1; `.md`; registered 14:54, amendment 1 at 15:03 before any campaign draw;
original SHA-256 5c0229024d9d at commit 2ca9c5a; `coldstart_pull_precision.yml` 73 lines at 17:21).
Tests the pipeline a user runs with no truth in it: simulate, `likelihood_grid` over a registered grid, `best_grid_point`, `virgil.fitting.fit`, `laplace_cov`;
truth enters only scoring (a reference fit started at the truth). A draw FAILS if the cold fit raised, was non-finite, or chi2_cold - chi2_ref > 1.0.
Six cells and bounds: bright 1%, resolved_companion 2%, envelope 2%, faint 5%, wide 5%, sparse 5%. Registered test: exact one-sided binomial H0 rate <= bound,
Holm over 6 at 1%, 125 draws x 8 tasks = 1000 per cell (48 tasks), min 900 finite reference fits. Addendum: each cell must also show its upper
one-sided exact Clopper-Pearson limit (alpha 0.01) <= `rule_out` (2.5%, 7.5%, 4%); counts raised to 13 tasks = 1625 per cell (9750 draws, 78 tasks, min 1510)
so the six-cell claim has power 0.81 at the minimum and 0.875 at the plan; reported (not pass/fail) same-mode pull equivalence (|mean| < 0.15,
sd [0.9, 1.1]); fresh-seed rerun base 30261012. Motivated by review finding that every campaign starts at the truth (Gl 229, NACO 9 Sgr, delta Vel
failures on real data; `plan_eso_binaries.md`). Not run (no output exists; only 25-draw smoke runs; `design/precision_targets.md` "not run").
OzSTAR job exists only on `ozstar_scripts` branch `origin/coldstart-pull` (commit 25aedda: 78 tasks, 1 CPU, 2.5 h, 4 GB each; 14-27 core-hours); it is not on ozstar_scripts main.
Must run before SBC v2.

**SBC v2 addendum** (`design/sbc_v2_addendum.yml` 50 lines, `.md` 97; commit ac56d87e, "after probing v1's divergences", before any v2 replicate of the new design).
Replaces only the low-signal regime of `design/sbc_v2.yml` (registered 2026-10-06): the registered low regime (flux 1e-3 to 2e-2, position unknown) is multimodal
and NUTS does not mix between lobes (5 of 8 probe replicates unhealthy, split R-hat 4 to 27, ESS 2). The new `low_astrometric` regime adds a 0.5 mas
Gaussian measurement of the companion position (24 of 24 probe replicates healthy), 128 tasks x 8; chains start at the measured offset; grid over
(diam, flux) with 60 diameter values; jitter 0.1 mas. Rest as registered (Holm 1% over 60 = 2 regimes x 6 quantities x 5 tests, health gate). The .md also
gives the cause of v1's divergences (978 of 1000 replicates; AngleVector ring width 0.25 with a diagonal mass matrix, a funnel; gradient checked to 2e-7)
and probe tables (`design/probes/*.json`, 6-32 replicates, diagnostics). Not run.

**SBC v2 precision** (`design/sbc_v2_precision.yml` 67 lines). 36 equivalence tests (2 regimes x 6 quantities x {coverage_68 +-0.06, coverage_95 +-0.03
(nominal 0.94 of 100 ranks), mean_rank +-0.04}), alpha 0.05 per side, Clopper-Pearson / normal, power 0.8 of the conjunction; 160 tasks x 8 = 1280 replicates per
regime (min 1270; claim power 0.86; 0.56 at registered 1024); three outcomes pass / fail / inconclusive (a signal, rerun on fresh seeds, base 40261007).
Must-hold: cold-start campaign first; the Trust page's `not_covered.md` states SBC v2 says nothing about multimodal posteriors. Cost 2560 replicates,
about 7-18 core-hours (`precision_targets.md`). Not run on this design. History: SBC v2 (registered design, 256 tasks, virgil 0726734a, OzSTAR 2026-10-06)
DID run and the summary `~/data/virgil_validation/sbc_v2/invalid_start/sbc_v2_summary.json` has `pass: False`, 60 tests; its start used the pre-0.4 `likelihood_grid`
argument order (directory name `invalid_start`) so it is not valid evidence. Neither it nor a repaired rerun is in main's `trust/campaigns/`.

**Real-data parity and null test** (`design/realdata_parity.yml` 534 lines, `.md` 303, `.sha256` 14a3423e...; commit eb32b4fd "before any run").
Part A: identical frozen OIFITS "parity files" fitted by virgil, PMOIRED 26.10.1, CANDID c255e90 and fouriever 0.4.3; 12 targets, 36 planned fits (GRAVITY, PIONIER,
MIRC/MIRC-X, AMBER, NACO SAM). Pass: A1 best-fit within 0.25 sigma of the external code in >= 90% of comparisons (none above 1 sigma unless explained
by a mode restart); A2 chi2 at the same parameters within 1e-3 (5e-3 if chi2/N > 10), every epoch, and equal N; A3 error-bar ratio in [0.90, 1.10] for >= 90%
(hard [0.75, 1.33]; 4T+ files [0.85, 1.15]); A4 literature rules reused unchanged from `scripts/oidb_compare.CRITERIA`; A5 scale limit; INCONCLUSIVE if < 80% of fits complete.
Part B: a real-data null test, how often virgil's detection fires on files with no companion (S_clean >= 30, all_null >= 60, 4 instrument families; exact binomial count tests,
Holm at 0.01 over six p-values; at N=60 the 0.01 count is nearly blind, power 0.03 to 0.35). Part C: scope only. Motivated by: only 4 `literature`-root evidence records, ESO verdicts provisional,
GRAVITY raw chi2/N 3-606 absorbed by a free phi_scale, simulated noise tautological. Nothing run (the .md says so; no data downloaded, no external package run). Uses the SHA-256 scheme main has retired.

**Mutation** (`design/mutation.yml` 51 lines incl. amendment 1; harness `scripts/mutation.py`; mutants `mutants/mutants.yml`, 116 mutants M01-M116, pin virgil 0c1be69c;
registered 15:00 (37dd804), amendment 1 at 17:11 before running the regression mutants).
Question: would tier A notice a plausible slip in virgil? Descriptive kill rate (killed / (killed + survived + timeout)); no pass/fail EXCEPT amendment 1: every mutant carrying
`finding:` (M89, M101-M116, tied to ledger entries with ruling virgil and status fixed) MUST be killed, else the suite fails; `equivalent:` mutants (M64) are excluded;
the Trust page demotes a part with a surviving mutant to "partly". It WAS run: on OzSTAR (`ozstar_scripts/scripts/mutation_v1`, array 0-19, 4 cores, 16 GB, 4 h per task, `--tmp=5G`;
est. 80 core-hours) with results in `~/data/virgil_validation/mutation_v1/out/` and, copied untracked, `/Users/benpope/code/virgil-validation/trust/mutation/` (report mtime 2026-10-18 18:09,
virgil 0c1be69c61, baseline 3 failed 751 passed, 21 min). Result: 116 of 116 run, 99 killed, 15 survived, 1 errored (M75), kill rate 87%. The branch's committed
`trust/mutation/report.md` is the earlier 7-mutant smoke (4 killed, 3 timed out). Regression mutants: 14 of 17 killed; survivors M108 and M109 (F10, oifits INSNAME fallback and reversed closure-phase leg)
and M111 (F12, imaging.clean). Other survivors include M10 (VLTI closure-phase errors in radians), M72 and M73 (V2/amplitude error propagation). Verdict: amendment-1 criterion FAILED (3 regression survivors), never
fixed; main's `trust_review_2026-11.md` B8 asks to rerun at VIRGIL_REF first because the data is stale.

## 3. Why the branches never merged

- No PR was ever opened for them: `gh pr list --repo benjaminpope/virgil-validation --state all --head review/integration` and `--head review2/precision` both return `[]`; the broad search finds no
  review PR either. The branch tip was last pushed 2026-10-12; main then moved 1037 commits (WP-2 git criteria scheme #213, release gate #181, 0.4.1/0.4.2 pins, trust page rewrite).
- Pieces ported to main in other forms:
  - F20 (closure-phase null singularity): main's F22 (`trust/ledger.yml:496-508`), ruled `definition`, documented, "originally recorded on review/integration as F20; tests/test_mem_null_discontinuity.py is intentionally not added" (Ben, 2026-11-15). The test file is NOT on main. Main's own F20 is a different finding (Harmonics array paths).
  - One virgil commit per release: main has `scripts/check_evidence_pin.py` and `tests/test_evidence_pin.py` (PR #181, merged 2026-10-23); the branch's version is a different earlier text.
  - "Reviews are checked like findings" is on main (`docs/method/index.md:55`).
  - Four stale tier-A test fixes and F21 (likelihood_grid arg order): main has F-ids up to F36 with no F21; main's virgil made `likelihood_grid` keyword-only (virgil c24a2026: `likelihood_grid(model, *, data, grid)`). No `test_api_argument_order.py` on main.
- Dropped deliberately: "mutation testing dropped from the release gate" (main commit 2624a80, Ben, 2026-10-23, `docs/method/index.md`); sign-offs removed (main c608a5e, 2026-10-31: `trust/signoffs.yml`, `allowed_signers`, sign-off code deleted; `docs/method/index.md:269` "There are no sign-offs"; `trust_review_2026-11.md:224` flags principle 7 as Ben's question).
- NOT ported, no equivalent on main: detection v3 (main's `scripts/detection_campaign.py` has `criteria_commit` lines but no v3, no `tails`, no importance sampling; only `design/detection_v2.yml`); `crosscheck.tails` and `crosscheck.precision` (main `src/crosscheck/` has neither; `git grep` for `crosscheck.tails`, `precision_targets` and `detection_v3` on main is empty); the precision-target and fresh-seed principles (not in main's AGENTS.md or method page); the cold-start, SBC v2 addendum/precision, real-data parity designs; `scripts/mutation*.py`, `mutants/`; ledger C3 (main's C3 is a different finding, CLEAN beam fit), F21.
- `trust_review_strategy.md` and `trust_review_2026-11.md` (scratchpad snapshot of main) do not mention review/integration, review2, detection v3 or cold-start; they do mention mutation (B8: rerun at VIRGIL_REF on OzSTAR, "about 21 minutes per baseline", node cards deferred) and sign-offs. `coordination-handoff.md` memory: 2026-11-09 Ben deferred orbitize-posterior ("stays not run"); no entry about these branches. No memory file covers review/integration.

## 4. Port cost at main 35179e7 and virgil c24a2026

Common issues:
- Hash scheme: every branch design and script records SHA-256 (`criteria_hash`, `design_hash`, `.sha256`, "hashed" addenda). Main replaced this with `prereg.criteria_commit(CRITERIA_FILE)` and a change log in each criteria header (`design/pull_campaign.yml:1-14` on main). A port must add change-log tables, drop hash checks in tests (`test_realdata_design.py`, `test_detection_campaign.py`, `test_sbc_v2.py`, `test_coldstart_pull.py`) and stamp `criteria_commit` + `virgil_dirty`. Addenda that "override counts" (cold-start, SBC v2) need either merged files or a defined multi-file `criteria_commit` rule (the branch hashes concatenated bytes).
- Re-pin: pins are virgil 0c1be69 (v0.4.0). Main's virgil pin is now later; c24a2026 is 2210 commits past 0c1be69 and `src/virgil/detection.py` and `grid_fit.py` were rewritten (669/940 lines of diff). `detection_statistics`, `gaussian_null`, `injection_recovery`, `likelihood_grid(model, *, data, grid)` still exist; the branch calls use keywords but all e2e tests need re-checking, and `check_evidence_pin` requires campaign summaries at the release commit.
- Script conflicts: `git diff origin/main origin/review/integration -- scripts/detection_campaign.py scripts/pull_campaign.py scripts/sbc_v2.py | wc -l` = 1216 (two-dot, includes main's own changes). Branch-only (3-dot) changes: detection_campaign 727 lines, sbc_v2 236, pull_campaign 0. Main-side changes since merge base: detection_campaign 117, sbc_v2 104, pull_campaign 141. `scripts/trust.py` is the worst: branch-only 169, main-since-base 1354, and main deleted `load_signoffs`, so the mutation hunk (and `status: pending` handling) must be rewritten, not merged.
- Tests: all branch tests listed in section 1; `tests/test_evidence_pin.py`, `test_l_curve.py`, `test_orbits_more.py`, `test_sbc_v2.py`, `test_detection_campaign.py`, `test_trust_graph.py` exist on main and differ.

Per design:
- Detection v3: bring `design/detection_v3.{yml,md}`, `src/crosscheck/tails.py`, `scripts/detection_campaign.py` (v3 parts: proxy, IS, check, device split), `tests/test_tails.py`, `tests/test_detection_campaign.py`; convert hash to criteria_commit; re-pin virgil. Job scripts already exist and need only a new `VERSION`/pin (`ozstar_scripts/scripts/detection_v3/`, 172 tasks, est. 50-80 core-hours + 27 GPU tasks, GPU time unmeasured). Plus ledger C3 renumbered (main's C3 is taken). Cost: medium to large (largest script conflict).
- Pull precision: extend unchanged `scripts/pull_campaign.py` to apply the equivalence test (main's version has changed 141 lines since base) and `crosscheck.precision`, `scripts/precision_power.py`, `tests/test_precision.py`; rerun 90 tasks (6 cells x 15 x 125 = 11250 draws; v1 was 60 tasks / 7500). No pull OzSTAR job script at ozstar_scripts HEAD (history only, be51c35). Cost: small to medium; rerun cost not stated in the design (scale from v1 by 1.5x).
- Cold-start: bring `scripts/coldstart_pull.py` (529, new, no conflict), yml/md/addendum, test; job script on `ozstar_scripts` branch `origin/coldstart-pull` only (78 tasks, 2.5 h, 1 CPU, 4 GB, estimate 14-27 core-hours). Cost: small to medium; must be re-smoke-tested against c24a2026 (JAX/fit API, `best_grid_point`).
- SBC v2 addendum + precision: merge into main's `scripts/sbc_v2.py` (branch-only 236 lines vs main-side 104), rerun after cold-start; est. 7-18 core-hours (2560 replicates). No SBC v2 job script at ozstar_scripts HEAD. Note the Oct 6 v2 run was invalid (start argument order) and main's `design/sbc_v2.yml` still registers the multimodal low regime that cannot pass the health gate.
- Real-data parity: no script exists, only the design; requires data downloads, PMOIRED/CANDID/fouriever installs and a frozen-file cutter. Cost: large (new implementation); compute small.
- Mutation: bring `scripts/mutation*.py`, `mutants/`, `design/mutation.yml`, results; job scripts exist (`ozstar_scripts/scripts/mutation_v1`, 20 tasks x 4 h x 4 cores, ~80 core-hours); mutants are textual patches against 0c1be69 so they must be re-pinned/rebased on c24a2026 (many virgil files rewritten) and the 116 patches re-validated (`tests/test_mutants_apply.py`). Main dropped it from the gate, so porting needs Ben's decision. Cost: large.

## 5. `trust/signoffs.yml` (branch, 56 lines)

Header: conventions confirmed outside virgil (citation, or `by`/`date`/`commit` by Ben). Entries: (1) `virgil.orbits.PositionData.calibration`: signed by Benjamin Pope, 2026-10-06, virgil
96631b92, north_angle semantics, evidence `tests/test_orbits_more.py::test_north_angle_adds_to_the_measured_position_angle`. (2) and (3) `virgil.models.BinaryModelCartesian` and
`virgil.orbits.KeplerOrbit` `position_angle_origin`: `status: pending`, `signed: false`, mutant M11, "UNSIGNED, for Ben", `mutants_now: M11: killed`. In the branch's `scripts/trust.py`, `load_signoffs`
ignores `status: pending` entries (confirm nothing); `load_mutation` reads `trust/mutation/results.json` through `scripts/mutation_trust.py` (`page_data`); `build()` demotes a verified part
to "partly" if a non-equivalent mutant of it survived, shows "mutants not run" when no report, adds a mutation summary line to the page headline, and lists the survivors in the node reasons. `scripts/mutation_trust.py checklist --write` regenerates the pending entries from the report.
On main this is all gone: c608a5e removed sign-offs (the one signed entry no longer counts, PositionData.calibration stays UNCONFIRMED) and no mutation code reads results.

## 6. Contradictions and weaknesses on main that a port must resolve

1. Hash scheme vs git criteria commit (section 4): the branch's registrations are "hashed"; main refuses hashes. Every addendum's "stays as hashed" rule must be rewritten.
2. Ledger IDs collide: branch C3 (detection tail), F20 (closure-phase null), F21 (arg order) vs main's C3 (CLEAN beam), F20 (Harmonics), F22 (the same null issue, ruled definition and documented, Ben 2026-11-15). Branch F20 would reopen what main ruled `definition`; do not port `test_mem_null_discontinuity.py` without Ben (his ruling says not a trust node).
3. Sign-offs: branch principle 7 and `signoffs.yml` pending list vs main's removal (no signing, "no sign-offs").
4. Mutation: branch makes regression-mutant survival a suite failure and demotes Trust-page parts; main (2624a80) dropped mutation from the release gate; the unfixed 3 survivors (M108, M109, M111) and main's B8 "rerun first" conflict with the branch's committed 7-mutant report.
5. Release checklist: branch lists "mutation kill rate reported" (item 4); main removed it.
6. Detection verdict: main's `trust/campaigns/detection_mc_v2.json` is an accepted pass; branch C3 reopens it as "campaign design could not tell" (status open). A v3 run supersedes v2 only if it passes the 1.3 equivalence margin; v2's 1.20 ratio would not be certified.
7. Pull v1: main's `design/pull_campaign.yml` and its summary are "met as registered"; the branch's addendum adds a stricter margin that v1 narrowly fails at 0.1 (rim.inc +0.104), so a port changes how the Trust page can word the claim (certified to 0.105 sigma, not 0.1).
8. SBC v2: main's `design/sbc_v2.yml` still carries the multimodal low regime; the branch replaces it with a position-measurement regime and states SBC says nothing about multimodal posteriors (`trust/not_covered.md` +7 lines). Main's `not_covered.md` has no such statement. SBC v2 has no valid run anywhere.
9. `pyproject.toml`: branch needs `virgil-astro[orbits]` (jaxoplanet); check against main's pyproject.
10. The campaign registrations are pinned to virgil 0.4.0 / 0c1be69; main's gate pins a later virgil. Any "registered before results" claim for a ported design needs a change-log row noting the re-pin was done after seeing nothing (true for detection v3, cold-start, SBC v2, precision: none was run), and for pull/mutation that results exist.

## Recommendation (for the plan)

Supersede nothing on main wholesale. For a final batch the highest-value, lowest-conflict items are: cold-start (new script, no main conflict, job script on a branch), then
detection v3 (diagnosis done, job scripts ready, needs a script port), then the pull and SBC v2 precision addenda (need script edits). Real-data parity and mutation are large ports; mutation
needs Ben's decision because main dropped it. Port as new files under git-commit registration, re-pinned and smoke-tested at c24a2026, with ledger IDs reassigned.
