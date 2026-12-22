# VR-1 work packages

Companion to `PLAN.md` (version 3). The coordinator writes each brief from the specification here, adds the
worker rules at the end of this file, and changes nothing a specification fixes (interfaces, file lists,
acceptance). Where a specification leaves a choice open it says "worker's choice, stated in the PR".

Sizes: S under 2 h of agent work, M 2–6 h, L over 6 h. Model is Sonnet unless stated. "Review" is what
the PR gets beyond the automatic review: *second reader* means a Sonnet session that did not write the
code; *Carbon deep* means `carbon-review <PR> virgil-validation` with the DEEP note, used only where
marked and only if `agy usage` shows quota.

Constants: `BASE = 35179e7facb5cf572ab0ba08581a30687738457a` (vv main when the plan was written),
`TAG = 1ef68e715b90675cc8018523470a8a81d8d89115` (`v0.4.2`), `PIN = c24a2026f599aca860de0c486256e3bf1a4774f7`.

## Summary

| ID | Package | Track | Model, effort | Size | Review | Needs |
|---|---|---|---|---|---|---|
| V00 | First look: dispatch input, cancel-in-progress, full runs at `TAG` and `PIN` | today | Sonnet, medium | S | second reader | — |
| V01 | Known reds: diagnose and rule | core | Sonnet, high | M | second reader, N15 | V00 |
| V02 | Change-freeze classifier and list | core | Sonnet, high | M | Carbon deep | — |
| V03 | Sharding and `validation-release.yml` | core | Sonnet, high | L | second reader | V00 |
| V04 | Evidence record fields; skip allow-list | core | Sonnet, high | M | Carbon deep | — |
| V05 | Seed sweep | core | Sonnet, high | M | Carbon deep | V03 for `pyproject.toml` |
| V06 | Line coverage of each node by its own checks | core | Sonnet, high | M | second reader | V03 |
| V07 | Tests for the 15 survivors of the October mutation run | core | Sonnet, high | M | second reader | — |
| V08a | Detection v3 port | core | Sonnet, high | L | second reader | Q2 |
| V08b | Pull campaign with precision addendum | core | Sonnet, high | M | second reader | Q2 |
| V08c | SBC v2 with addendum and precision | core | Sonnet, high | M | second reader | Q2 |
| V08d | Cold-start pull | core | Sonnet, high | M | second reader | Q2 |
| V08e | orbitize! criteria file | core | Sonnet, medium | S | second reader | Q5 |
| V09 | Cluster package and image definition | core | Sonnet, high | M | second reader | V08, Q8 |
| V10 | Completeness: public API, excluded names, edges | core | Sonnet, high | M | Carbon deep | — |
| V11 | The readout and the record | core | Sonnet, high | L | Opus schema read (Q7), Carbon deep | V04–V08 formats |
| V12 | Lock file and wheel check | core | Sonnet, medium | S | second reader | V03 |
| V13 | Ledger decisions for F28, F31, F33 | core | Sonnet, low | S | — | Ben's sheet |
| V20 | Sort the single-root nodes by kind | core | Sonnet, high | S | Carbon deep | — |
| V21 | Fairness audit of external comparisons (report) | extended | Sonnet, high | M | 20 % re-audit by another family | — |
| V22 | External equivalents for textbook formulas | core (visibility models), extended (the rest) | Sonnet, high | L, two workers | second reader | V20 |
| V25 | Fourier-identity harness over every component | core | Sonnet, high | M | second reader | V20 |
| V23 | Platform jobs: macOS, float32 (report only) | extended | Sonnet, medium | S | — | V03 |
| V24 | Drift report since the 0.4.2 evidence gate | extended | Sonnet, medium | S | — | V02 |
| RH | Rehearsal | — | coordinator, Haiku waiter | — | — | core merged |
| FZ | Freeze | — | coordinator, Fable or Opus reader, Carbon audit | — | — | RH |
| RO | Readout | — | Haiku runs it | — | — | batch |
| TR | Triage | — | Sonnet, high, one per red cluster | — | N15 | RO |
| PB | Publish | — | Sonnet, medium | M | second reader | TR |

Nothing in VR-1 needs Antigravity. Never Antigravity in any case: V01, V08, V22, V25 (science), V11
(the integrity core), V13.

## Core packages

### V00. First look

Goal: learn what is red at `TAG` and at `PIN` before anything is designed around a guess.

- Files: `.github/workflows/tests.yml` only.
- Change: a `workflow_dispatch` input `virgil_ref` (default: today's behaviour); `concurrency` with
  `cancel-in-progress` for pull requests; `--continue-on-collection-errors` on dispatch runs; upload the
  junit file and the `--durations=0` table as an artifact; the step summary truncated to stay under 1 MiB.
- Then Ben dispatches twice (the coordinator gives the two blocks). A Haiku agent waits on the two runs
  with one background wait each, no polling.
- Output, committed under `trust/releases/VR-1/first_look/`: for each commit the failed, errored and
  skipped test ids; the durations table; the tests that cannot be collected at `TAG` because they need
  `virgil.newton_cg`.
- Done when: both runs have a pytest summary line and the three lists exist.

### V01. Known reds

Goal: every red from V00 has a reproduced cause and a ruling before the freeze.

- Expected candidates: the three `auto` against `direct` Toeplitz tests (slow tier, red on the weekly;
  Carbon's unconfirmed reading is that vv commit d1d3b1b6 switched `virgil_bridge.alma` from `direct` to
  `auto` without updating the test, which would make it a `crosscheck` ruling under N15); the `fista` wall-time budget assertion (3.0055 against 3.0);
  `test_tier_b_reference` "reference methods disagree"; tests that need `newton_cg` at `TAG`.
- Files: `trust/ledger.yml` (append), the affected tests only through rows in `prefreeze_changes.yml`.
- Rules: no tolerance moves. A timing assertion replaced by a count is a criterion change after a
  failure: the old assertion's result stays in the record and the change is an N3 row. Tests that need
  `newton_cg` get a guard with skip category `not-in-TAG`, also an N3 row. A `virgil` ruling becomes an
  issue handed to the 0.4.3 coordinator.
- Done when: each red is fixed in virgil's favour or vv's by a ruled entry (N15), or stays red with a
  ledger entry.

### V02. Change-freeze classifier and list

Goal: N3 as a mechanism.

- Files (new): `scripts/freeze_diff.py`, `tests/test_freeze_diff.py`,
  `trust/releases/VR-1/prefreeze_changes.yml`; one step in `tests.yml`.
- Interface: `freeze_diff.py BASE HEAD [--list FILE]` prints one row per hunk on the protected surface
  and exits non-zero if any row of a listed class is missing from the list.
- Protected surface: `tests/**` (existing files), `src/crosscheck/**`, `src/external_bridge/**`,
  `src/virgil_bridge/**`, `trust/golden.yml`, `trust/graph.yml`, `trust/expected_skips.yml`, `design/*.yml`,
  `pyproject.toml` pytest options.
- Free classes, decided by the script: file added; test function added (no existing function's AST
  changes); hunk whose AST is identical after stripping docstrings and comments; graph node added; a
  `depends:` entry added.
- Listed classes: everything else, including a deleted or renamed test, a changed `parametrize` list, a
  changed `validates` target, any removed graph line, any change to `roots:`, `convention:`,
  `properties:`, a new skip or xfail, a criteria value.
- A list row: `{commit, file, hunk_header, class, reason, second_reader, ledger}`. The second reader is
  not the author.
- Done when: twelve synthetic repositories in the test (one per class, plus a rename and a
  delete-and-re-add under a new name) classify as specified, and `freeze_diff.py BASE origin/main` runs
  on the real history with its rows either free or listed.

### V03. Sharding and the release workflow

Goal: the suite in parallel jobs with evidence identical to a serial run, and the batch's GitHub leg.

- Files: `src/evidence/shard.py` (new pytest plugin), `scripts/merge_evidence.py` and its test,
  `trust/shards.yml` (durations from V00), `.github/workflows/tests.yml`,
  `.github/workflows/validation-release.yml` (new), `pyproject.toml` (plugin registration).
- Interface: `--shard k/n` assigns whole test files to shards by a greedy pack of `trust/shards.yml`;
  a file missing from it goes to the last shard. `merge_evidence.py OUT IN...` refuses a duplicated test
  id, differing virgil or vv shas, and a merged id set that differs from a `--collect-only` manifest
  made in the same workflow.
- `validation-release.yml`: `workflow_dispatch` with inputs `stage` (`batch`, `rehearsal`, `tierc`) and
  `seed_source` (filled by the workflow: the sha of the dispatched ref for `batch`, the string
  `rehearsal` otherwise). Jobs as in `PLAN.md` section 5; the sweep and coverage jobs are added by V05 and V06
  as reusable steps. Everything is uploaded as artifacts; nothing large is printed.
- Fast lane in `tests.yml`: a pull request whose changed files are all new and outside the protected
  surface runs its own tests and the trust tests, not the suite.
- Optional, measured first: a JAX compilation cache. Keep it only if a shard gets faster and evidence is
  unchanged.
- Done when: fast tier ≤ 30 min and everything ≤ 45 min per shard; merged evidence equals the serial
  manifest; controls for a missing shard, a duplicate and a mixed header fail the merge.

### V04. Evidence record fields and the skip allow-list

Goal: N9 and N10, and the data VR-2 needs, without touching how verdicts are computed.

- Files: `src/evidence/plugin.py` (record fields only), `scripts/check_skips.py`, `trust/expected_skips.yml`,
  tests. Supersedes #280; close it with a pointer.
- New header fields per run: `virgil_tree_digest` (SHA-256 over the sorted relative paths and bytes of
  every `.py` file under the imported `virgil` package), `vlti_sha`, `lock_hash`, `deselected` (count).
  `evidence.meta` stops trusting `PIN_COMMIT`.
- New fields per record: `skip_reason` (for skips at setup and call, not only at collection); `roots_seen` (distributions among the registered root packages
  present in `sys.modules` after the call, plus the basename of every worker started, by patching
  `subprocess.run` and `subprocess.Popen` for the test's duration); `virgil_files` (virgil source files
  imported by the end of the test); `seed_offset`; `shard`.
- `expected_skips.yml` rows: `{test, category, reason}` with category one of `not-in-TAG`,
  `package-unavailable-on-runner`, `campaign-summary-absent`, `needs-gpu`, `retired`. SBC v1's tier C
  test is `retired`.
- `check_skips.py EVIDENCE` fails on a skip outside the list and prints every node for which a skipped
  check is the only check of one of its required roots.
- Not in scope: `roots_of`, `via`, or any verdict logic.
- Done when: a control test that declares PMOIRED and never loads it shows the root declared and unseen;
  a skip outside the list fails the check; `scripts/trust.py` output on the committed evidence is
  byte-identical before and after.

### V05. Seed sweep

- Files: `src/evidence/seedsweep.py` (new plugin), `scripts/seed_sweep.py`, `design/seed_sweep.yml`,
  tests, `pyproject.toml` (plugin and the `alpha` marker keyword), sweep jobs in `validation-release.yml`.
- Hook: with `VV_SEED_SOURCE` set, integer seeds passed from code in `tests/` or `src/crosscheck` to
  `numpy.random.default_rng`, `numpy.random.SeedSequence`, `jax.random.PRNGKey`, `jax.random.key`, and
  integer `seed=` keyword arguments of calls made from `tests/`, are replaced by
  `seed XOR int(sha256(source + ':sweep:' + k)[:8], 16)`. Seeds inside virgil and other packages are
  untouched.
- Classification, by script: *locked* if the test reads `trust/golden.yml` or a recorded reference file;
  *statistical(α)* if its `validates` marker has `alpha=`; otherwise *deterministic*. Adding `alpha=` to
  an existing test is an N3 row.
- Rules: `PLAN.md` section 6. The second stage (40 more offsets) is decided by the workflow, not a person.
- Done when: a control that passes only at its committed seed is flagged; a correctly banded control
  with `alpha=0.01` is not; the collected id set is identical at offsets 0, 1 and 2.

### V06. Line coverage of each node by its own checks

Goal: show, per node, the code no check of that node executes. This replaces the mutation campaign.

- Files (new): `scripts/node_coverage.py`, its test, the `coverage` job in `validation-release.yml`.
- Method: run the suite at `TAG` under `coverage.py` with dynamic contexts (one per test). For each
  virgil node, take the lines of its source span (the `def` or `class` named by the node id; 342 of 362
  resolve, the rest are listed) and report the fraction executed by tests that are `kind="check"`,
  validate that node, and passed; list the unexecuted line ranges.
- Caveat to print with the numbers: under JAX tracing both branches of a `cond` count as executed.
- No threshold and no verdict. The record prints the fraction and the ranges.
- Done when: a control node with an untested keyword branch shows that branch as unexecuted.

### V07. Tests for the 15 survivors of the October mutation run

Goal: close the gaps that run found, without rerunning it.

- Source: `trust/mutation/report.md` and `results.json` (untracked in the main checkout; the coordinator
  attaches them). Survivors by node: `read_oifits` 5, `OIData` 5, and one each for `cp_noise`, `Image`,
  `mask_transfer`, `KeplerOrbit`, `imaging.clean`, `vlti_oidata`; three are the must-kill regression
  mutants M108, M109, M111.
- For each survivor: state the behaviour it showed to be unchecked (a flag ignored, a missing square
  root, a sign on one path), and write a new test of that behaviour against a root. New tests are free
  under N3. A survivor whose target code no longer exists at `TAG` is listed as gone.
- Not in scope: running any mutant.
- Done when: 15 rows, each "test added", "already covered by <test> since October" or "gone".

### V08. Campaigns: port the registered designs

Common to a–e. Source designs are on `origin/review/integration` (R6 has the inventory). Each is brought
to main's scheme: the SHA-256 sentences become the `criteria_commit` rule; the change log gets a row
"ported from review/integration 506359da, re-pinned from virgil 0c1be69 to `TAG`", with "changed after
seeing a result" answered truthfully (no for detection v3, cold-start and SBC v2, none of which has a
valid run; yes for the pull addendum, which was registered after v1 and says so). No margin, level,
count or test changes in the port; if virgil's API forces a change, it is listed in the PR and in the
change log. Each script records the content
digests of N1 (the imported virgil tree, the criteria file bytes) and stops trusting the `PIN_COMMIT`
and `CRITERIA_COMMIT` environment variables; `sbc_v2.py` gains the `virgil_dirty` field it lacks. Each
script takes `--seed-base` and records it; `submit_all.sh` supplies
`int(sha256(freeze_sha + ':campaign:' + name)[:8], 16)`. Each has a tier C test that reads the committed
summary, asserts `criteria_commit` and the seed base, and applies the registered pass rule. Each has a
laptop smoke through `pyquick` whose values are not quoted in the PR. Ledger ids on the branch (C3, F20,
F21) collide with main's and are renumbered; branch F20 is not ported (main's F22 rules it `definition`,
Ben, 2026-11-15).

- **V08a, detection v3.** Brings `src/crosscheck/tails.py` and its second-route tests,
  `design/detection_v3.yml` and `.md`, the v3 parts of `scripts/detection_campaign.py` (727 changed lines
  against a virgil whose `detection.py` and `grid_fit.py` were rewritten since). Detection v2's summary
  and test are marked `retired` in the skip list, with the reason from the v3 header.
- **V08b, pull with precision.** Brings `src/crosscheck/precision.py`, `scripts/precision_power.py`,
  `design/pull_campaign_precision.yml`, `design/precision_targets.md`; extends `scripts/pull_campaign.py`
  to apply the addendum's equivalence-test form and record both criteria commits. Margins and count are
  Ben's Q2 answer (2026-12-07, "Accept all"), not the addendum's: pull mean within ±0.2 σ, pull standard
  deviation within ±20 %, 1250 draws per cell (no increase to 1875). The change log row says these
  margins were chosen after v1's result was known (PLAN.md section 6); every parameter's bias and width
  is published with its interval whatever the verdict.
- **V08c, SBC v2.** Brings `design/sbc_v2_addendum.yml`, `design/sbc_v2_precision.yml` and the script
  changes (236 lines); confirms with a smoke replicate that the `likelihood_grid` keyword call, which
  invalidated the only run, is fixed on main (`tests/test_sbc_v2.py:250-266`); adds the
  branch's multimodality statement to `trust/not_covered.md`.
- **V08d, cold-start pull.** Brings `design/coldstart_pull*.yml`, its script and the job script from the
  `ozstar_scripts` branch `origin/coldstart-pull`.
- **V08e, orbitize!** (if Q5). Moves the acceptance numbers of `tests/test_orbitize.py` into
  `design/orbitize_posterior.yml` under the commit rule (an N3 row), states the Monte Carlo error of the
  0.15 sd bound on its 18 quantiles, and confirms `ozstar_scripts/scripts/orbitize_posterior` still runs.
- Done when, each: the smoke summary carries `criteria_commit`, `virgil_dirty: false`, the seed base and
  the lock hash, and the tier C test passes on a synthetic passing summary and fails on a synthetic
  failing one.

### V09. Cluster package

The worker loads the `ozstar` and `ozstar-personal` skills. Repository: `ozstar_scripts`, directory
`scripts/validation_release/` only, plus a new image definition `scripts/virgil_sif/virgil-vr1.def`.

- First, a question for Ben: run under project `oz453` (9 % of its inode quota used) instead of
  `oz440` (93 %)?
- `virgil-vr1.def`: virgil at `TAG` (the existing image imports virgil from a `PYTHONPATH` snapshot;
  either way the run-time tree digest of N1 is what the readout checks), vv's dependencies from the
  lock file of V12, nothing else. The live
  `virgil.sif` and its definition are not touched; the uncommitted edit to `virgil.def` is Ben's.
- `upload.sh` ships `git archive vr1-freeze` of vv. `submit_all.sh [--smoke] [--dry-run]` computes the
  seed bases from the tag's sha, submits the arrays of `PLAN.md` section 5 with the resources in each
  design's own job script, and a `collect` job with `afterany`. Reruns follow N5 and are appended to
  `reruns.tsv`. `progress.sh` reads only local status files. `download.sh` brings back one tar per
  campaign (inode quota) and the summaries.
- The existing job scripts are reused where they exist (`detection_v3`, `orbitize_posterior`, the
  `coldstart-pull` and `trust-repair-7-jobs` branches); the branches themselves are not merged.
- Done when: `submit_all.sh --dry-run` prints every `sbatch` line; `--smoke` finishes in under 15 minutes
  of wall time in the rehearsal; time limits are three times the measured smoke scaling.

### V10. Completeness

- Files: `scripts/graph_completeness.py`, `trust/excluded.yml` (new), `trust/graph.yml` (additions only),
  `tests/test_trust_graph.py` (new tests only). Takes over the edge additions of #279 (A5); the rest of
  #279 that edits existing tests is closed into V21's report.
- Public API: every callable or class defined in a public module of virgil at `TAG` whose name has no
  leading underscore (today 402, of which 72 are not node ids). Each is a node or a row in
  `excluded.yml`: `{name, reason}` with reason one of `plotting`, `cli`, `legacy-shim`,
  `constant-or-exception`, `re-export-of <node>`. Names, never patterns.
- Converse: every virgil node resolves at `TAG` or `PIN`; one that resolves at neither is reported
  (today: `virgil.metrics.ring_features`).
- Edges: imports are followed through private modules (`src/virgil/_*.py`, `pipeline/_*.py`) and
  through the bridges named in `via` (today `virgil_bridge.alma_optim` runs on `virgil.newton_cg` with
  no edge to it). For node pairs where A's source file imports B's with no path from A to B in `depends`, add
  the edge or list the pair in the PR with why not. File granularity over-reports; the PR says how many
  were added and how many verdicts moved on the committed evidence.
- Done when: the two guards pass, and the PR states N public callables, M nodes, K excluded.

### V11. The readout and the record

The one package that must be right the first time. The schema below is read by an independent session
(Opus if Q7) before any code is written.

- Files (new): `scripts/validation_release.py`, `tests/test_validation_release.py`, `docs/release/`.
- Commands: `manifest` (writes `trust/releases/VR-1/freeze.yml` at the freeze: tag sha, `TAG`, `PIN`,
  lock hash, criteria commits per campaign, the seed table); `collect DIR...` (gathers artefacts,
  checks N1, N2, N6); `readout` (writes `record.json`, `docs/release/vr1.md`, `trust_numbers.tex`).
- Verdicts come from `scripts/trust.py`'s `build` on the merged `suite-tag` evidence plus the tier C
  evidence made at `vr1-results`; the readout maps them with the table of `PLAN.md` section 2 and adds
  rows from `suite-pin` only for nodes with no code at `TAG`. It re-implements no pass rule.
- Kind of evidence as in `PLAN.md` section 2, from `trust/node_kinds.json`, the external-equivalents
  table and the `Source:` lines of the reference functions named by each check's `via`.
- Per-test carry-over table for VR-2 from `virgil_files`.
- Refusals are listed, never silent: a virgil tree digest or criteria digest that does not match
  `git ls-tree`, a shard file whose hash is not in the workflow's manifest, a non-zero deselected
  count, mixed shas, a wrong lock hash, a seed that does not recompute, a
  missing shard or task, an unlisted skip, a results tag whose diff strays.
- Tests: a synthetic artefact set with one of each defect gives the expected refusals; the mapping is
  total over the verdict strings found in `scripts/trust.py`; the same inputs give a byte-identical
  record.

**Record schema** (`record.json`, version 1):

```
meta:      {record: "VR-1", freeze_sha, results_sha, tag_sha, pin_sha, lock_hash, vlti_sha,
            virgil_tree_digest: {tag, pin}, shard_hashes: [...], gates_carried: [{name, commit, date}],
            virgil_ci: {tag: {run, conclusion}, pin: {run, conclusion}},
            wheel: {version, identical_to_tag: bool, differing_files: [...]},
            platform: "linux-x86_64, CPU, Python 3.12, float64"}
counts:    {public_callables, nodes, excluded, by_state: {...}, by_grade: {...}}
honesty:   {prefreeze_changes: [...rows...], reruns: [...], posthoc: [...],
            non_virgil_rulings: [...], refused_artefacts: [...], audit_debts: {vv_328_open: n}}
nodes:     [{id, layer, state, grade, roots_declared, roots_seen, skipped_checks, reasons,
             kind, coverage: {lines, executed_by_own_checks, unexecuted_ranges},
             sweep: {tests, locked, flagged, worst_pass_fraction, ci},
             power: {checks, smoke},
             evidence_commit: "TAG" | "PIN"}]
pipelines: [{id, state, gate_commit, reason}]
campaigns: [{name, criteria_commits, seed_base, tests: [{id, outcome: "equivalent" | "different" |
             "inconclusive" | "pass" | "fail", statistic, interval}]}]
kinds:     {structure, formula: {matched, cited, neither}, transform: {driven, listed}, procedure}
survivors: [{mutant, node, outcome: "test added" | "already covered" | "gone"}]
```

**Page 1 sentences** (fixed text, numbers filled by the script): "This record describes virgil 0.4.2
(`<tag_sha>`). virgil's own test suite was `<conclusion>` at that commit. Every check ran in float64 on
Linux, on CPUs, under Python 3.12, with the dependency versions in lock `<hash>`; virgil's default
precision is float32. Of `<N>` public callables, `<M>` are in the graph and `<K>` are excluded by name.
No real-data pipeline is validated in this record. `<n>` existing comparisons were changed between
`<BASE>` and the freeze, listed below. `<n>` jobs were rerun. `<n>` rulings turned a red result into
something else, each listed with its second reader. `<n>` audit findings remain open."

**Amendments (Ben, 2026-12-08: "Yes, amend").** The schema read in `review_schema_opus.md` is
adopted in full. Its items override the text above where they conflict; read that file for the
reasoning and file:line references. Each item below is binding on V11, and the item ids are its own.

- B1: map `trust.VERDICTS` keys and the closed set of pipeline outcomes, not `own_status` internals.
  `passes` → "passes, steps unverified (named)"; any hand-written graph `state` → "not run (declared:
  <state>)". Precedence: failing > bug > not run > the rest. The totality test imports `VERDICTS` and
  enumerates the pipeline branches.
- B2: one digest recipe, `evidence.fields.tree_digest`, recomputed from `git cat-file` blobs of
  `ls-tree -r TAG src/virgil`. Replace `lock_hash` with `lock: {file_sha256, env: {stage: hash}}`; the
  expected env hash per stage is frozen in `freeze.yml` from the rehearsal.
- B3: N2 as amended in `PLAN.md`. Every input is read via `git show vr1-freeze:<path>`, and
  `meta.inputs: {path: blob_sha}` is recorded.
- B4: `manifest` freezes the collected test-id set (count, sha) and the release `argv`. `collect`
  refuses a differing `argv`. `meta.tests: {expected, seen, missing}` is recorded, and a node with a
  missing check is "not run".
- B5: `freeze.yml` lists the registered campaigns, and at stage `tierc` the skip category
  `campaign-summary-absent` is refused for their tests. Add `campaigns[].state: run | not run | refused`,
  one row per registered campaign.
- B6: `meta.runs: [{stage, gh_run_id, run_attempt, head_sha, workflow_path, manifest_sha256}]`, fetched
  with `gh api`; `head_sha` must equal the freeze or results sha, and any attempt above 1 is a `reruns`
  row. For OzSTAR: `{job_id, sacct_state, archive_commit}`, with `archive_commit` equal to `freeze_sha`.
  Add `campaigns[].{vv_commit, design_hash}`. `vv_dirty` fails closed.
- B7: `record.json` is a function of `vr1-results` alone. TR writes `triage.json`: append-only, keyed by
  node id, with ledger id and second reader. The ruling count and the `posthoc` rows come from there.
- B8: `grade` and `by_grade` are deleted.
- S1–S10 and the Notes of the review are adopted:
  - `xfailed_checks` is recorded, and xfails are tested against the allow-list.
  - External roots count only if they are in `roots_seen` (a `list | null`).
  - `node_kinds.json` and `excluded.yml` go on the freeze surface, and the readout checks them against
    V20's script output.
  - Add header `seed_source`; seeds are recomputed unconditionally.
  - `campaigns[].tier_c: {test, outcome}` comes from evidence, with three-way labels recomputed and
    refused on mismatch.
  - Merge rules as in S6, and each record carries `source_file`.
  - The CI-run rule, the #328 ids and the gate list are frozen in `freeze.yml`; `freeze_diff --strict`
    is rerun.
  - The N10 counts of S8 are added.
  - `meta.readout: {commit, script_sha256}`, with no timestamps.
  - PIN rows are computed, as in S10.
  - Add `nodes[].changed`.
  - `reasons` come from templates.
- From the V03 review (#359): consider a `shard` header field. It is optional, because the manifest
  check already catches a missing shard.

### V12. Lock file and wheel check

- Files: `uv.lock` or `requirements-vr1.txt` (worker's choice, stated; resolved once from what CI
  installs today, so no version moves), the install step of `validation-release.yml`, the `wheel` job.
- `wheel` job: install `virgil-astro==0.4.2` from PyPI into a clean environment; compare every file of
  the installed package with `git archive v0.4.2 src/virgil`; upload the list of differences.
- `pyproject.toml` carries stale virgil pins in its `orbit-aliases` and `postagb` extras. The release
  workflow installs none of them, and N1's tree digest would catch a leak; do not edit the extras in
  VR-1 (other sessions use them).
- Done when: the release workflow and `virgil-vr1.def` install from the same lock and both record its hash.

### V13. Ledger decisions

After Ben's sheet: `decision` fields for F28, F31 (with today's ledger text: `kind: bug`, "certifying
converged = True") and F33. No `blocks: false`, no engine change.

## Extended track (non-blocking)

### V20. Sort the single-root nodes by kind (core)

- Files (new): `scripts/node_kinds.py`, `design/node_kinds.yml` (the rules, committed before the script
  is run on the graph), `trust/node_kinds.json` (output), a test.
- Rules: `PLAN.md` section 6. Input is virgil's source at `TAG` read as text and parsed with `ast`
  (reading it to classify is not learning how to compute anything; the script lives in `scripts/`).
- Output per verified node whose only strong root is mathematics: `kind` in `structure`, `formula`,
  `transform`, `procedure`; the rule that fired; `borderline: true` where two rules fire.
- Done when: the output covers all such nodes (227 on the deployed data) and the borderline list is in
  the PR.

### V21. Fairness audit of external comparisons

A report, `trust/audit/external_fairness.md`: one row per test that declares a root written by other
people. Columns: does the assertion compare against the package's output (not merely call it); same
data; same start; matched priors or objective; the package's documented settings; a wrong-mapping
control for each convention; a stated basis for the tolerance; version in the lock. A fifth of the rows,
drawn by `sha256('VR-1 fairness:' + BASE + ':' + test_id)`, is re-audited by another model family.
Findings are debts on page 1; fixes wait for VR-1.1 or go through N3.

### V22. External equivalents for textbook formulas

Goal: turn "one agent's transcription of a textbook formula" into "agrees with code other people wrote".

- Files (new): `design/external_equivalents.yml` (the table), `scripts/match_external.py`,
  `tests/test_external_equivalents.py`, bridges under `src/external_bridge/` where a package needs one.
- Step 1, mechanical: for each `formula` node from V20, match its name and the first line of its
  documentation against the public callables of the installed packages with a committed table of
  regular expressions, for example `uniform.?disk|\bUD\b` to oimodeler's `oimUD`, PMOIRED's `ud`,
  eht-imaging's `disk`; `limb.?dark` to oimodeler's limb-darkened disks; `ring` to eht-imaging's `ring`,
  `thick_ring`, `mring`; `black.?body` to `astropy.modeling.models.BlackBody`; `lorentz` to
  `Lorentz1D`; `logmeanexp` to `scipy.special.logsumexp`; `fold` to scikit-learn's `KFold`; `ncc` to
  scikit-image. The output is a candidate table with every match and every node left unmatched.
- Step 2, per match: pin the package's conventions from its documentation on a page under `docs/`,
  compare numerically over a grid of inputs, add a wrong-mapping control. The author reads virgil's
  documentation and the package; never virgil's source.
- Unmatched nodes get a `Source:` line in the reference's docstring if an outside source exists
  (docstring-only hunks are free under N3); a second reader opens a tenth of the citations.
- Core: the visibility models and spectra. Extended: inference, imaging and metrics helpers.
- Done when: every `formula` node is matched and tested, cited, or listed as neither.

### V25. Fourier-identity harness

Goal: check every brightness model without a second formula.

- Files (new): `tests/test_fourier_identities.py`, `src/crosscheck/identities.py`.
- One parametrised harness over every component and visibility function of kind `transform` or
  `formula`, with parameter draws fixed in the file. Checks: V(0) equals the total flux; V(−u, −v) is
  the conjugate of V(u, v); a shift by (Δα, Δδ) multiplies V by the phase the OIFITS standard gives;
  scaling the size by s maps V(u, v) to V(su, sv); rotating by θ rotates the uv plane by θ, North
  through East; and for models with a documented brightness, direct two-dimensional quadrature of that
  brightness with SciPy agrees with V. Roots: mathematics and standards.
- The harness holds nothing about how any model computes its visibility. A model the harness cannot
  drive (no documented brightness, parameters it cannot construct) is listed, not skipped silently.
- Done when: every such node is exercised or listed, and three controls (a flipped shift sign, a
  swapped u and v, degrees for radians) each fail the harness.

### V23. Platform jobs

Report-only jobs in `validation-release.yml`: tier A on `macos-latest`; tier A with float32 if a switch
can be added without editing existing tests (otherwise the record says float32 was not run).

### V24. Drift report

`freeze_diff.py e6bca5b8 BASE` (the 0.4.2 evidence gate to the plan's base): a report of listed-class
hunks with the ledger or `definition_changes.md` entry that explains each, and the unexplained ones as
debts. Not a gate.

## Rehearsal, freeze, readout, triage, publish

- **RH.** Dispatch `validation-release.yml` with `stage=rehearsal` on main (seed offsets from the
  string `rehearsal`); `submit_all.sh --smoke` on OzSTAR; `collect` and `readout`
  on the rehearsal artefacts into `trust/releases/VR-0-rehearsal/` (not published). Only schemas, exit
  codes and timings are reported. Workers may add tests in response; they may not change existing ones
  outside N3.
- **FZ.** One freeze PR: `freeze.yml` from `manifest`, the final `prefreeze_changes.yml`, the time
  limits. Reviews, each answered point by point in the PR: `carbon-review --audit virgil-validation` if
  quota allows; a Fable or Opus session reads `freeze_diff.py BASE HEAD` with one question, "does any
  listed or free hunk weaken a comparison?". Ben merges and pushes the tag `vr1-freeze` on that merge
  commit (it must be on main: `scripts/trust.py` refuses evidence from outside the branch's history),
  and the same tag name on `ozstar_scripts`.
- **RO.** After the batch: a worker opens the results PR (summaries only); Ben merges, pushes
  `vr1-results`, dispatches `stage=tierc`; a Haiku agent runs `collect` and `readout` and relays the
  first page.
- **TR.** One Sonnet (high) triager per red item or cluster: reproduce, then rule, with a ledger entry
  and a pinning test. N15 applies to every ruling other than `virgil`. Changes to vv go to VR-1.1.
- **PB.** `docs/release/vr1.md` on the site; numbers and figure inputs to the paper coordinator through
  the `overleaf-paper` skill's pending-edits queue (no prose); a table for the paper coordinator of
  which nodes' virgil files differ between `TAG` and the commits its runs used (`87fe8b1`, `2539491`);
  a paragraph for virgil's release notes; issues for `virgil` rulings.

## Worker rules (paste into every brief)

- Work in a fresh worktree from `origin/main`; own your PR end to end (`pr-worker` skill).
- Python only through `~/.claude/bin/pyquick` (under 2 min, 1.5 GB) or `~/.claude/bin/pyslot`; no
  `pytest -n`; no full suite locally; JAX threads ≤ 2. Never ssh to the cluster. Never poll CI.
- `src/crosscheck`, `src/crosscheck2` and `src/external_bridge` never import or paraphrase virgil. Read
  virgil's documentation, not its source, to learn what it computes.
- Change freeze: do not edit an existing test, fixture, helper, reference, bridge, criteria file or
  graph requirement. If your package needs to, stop and tell the coordinator; the change needs a row in
  `prefreeze_changes.yml` and a second reader.
- Never loosen a tolerance, widen a band, change a seed, add a skip or xfail, lower `roots:`, remove an
  edge or delete a test to make something pass.
- Every new test carries a `validates` marker (collection fails without it); register any new marker
  in `pyproject.toml`.
- A disagreement is a finding: a pinned test of what virgil does, a strict xfail of what it should do,
  a ledger entry.
- Do not quote the values of smoke or rehearsal runs in a PR; report schemas, exit codes and timings.
- Report what you could not do. Do not report a check as passing unless you ran it.
