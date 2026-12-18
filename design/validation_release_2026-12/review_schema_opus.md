# V11 record schema: adversarial read (Opus, 2026-12-07)

Against origin/main `fcf017f`. P = `PLAN.md`, K = `PACKAGES.md`.

## Blockers

**B1. The state mapping is keyed to the wrong strings, and pipelines are open-ended.** P:73-82 maps `ok` and `ok-via`, which are `own_status` internals. `build()` emits the `VERDICTS` keys (trust.py:54-63): `verified`, `relies`, `relies-unverified`, `bug`, `partly`, `convention`, `failing`, `unchecked`. Neither `verified` nor `relies` (rests on a *bug*) has a row. Pipelines emit `failing`, `validated`, `passes`, `not run`, or else pass the hand-written graph `state` through unchanged (trust.py:979). On main that state is `planned` or `running`, and none of these values is among P:84's four states. Precedence is also unstated: if an unlisted skip turns a `failing` node into "not run", red has become grey.
*Change:* key the table on `trust.VERDICTS` and the closed pipeline set. Map `passes` to "passes, steps unverified (named)" and any graph `state` to "not run (declared: <state>)". Fix the precedence: failing > bug > not run > the rest. The totality test should import `VERDICTS` and enumerate the pipeline branches, not grep for strings.

**B2. Two digest recipes and three "lock hashes".** `fields.tree_digest` hashes `path\0len\0bytes`. `detection_campaign.py:98-108` and `pull_campaign.py:72-84` hash `path\0bytes\0`, so the single `meta.virgil_tree_digest {tag, pin}` (K:303) cannot match both. `fields.lock_hash` hashes the installed environment. The campaigns hash the lock *file* bytes (`lock_hash`; `lock_file` + `lock_sha256`), and both are None until V12. A file hash is a declaration. Page 1's "lock `<hash>`" and the "wrong lock hash" refusal (K:293) are both undefined.
*Change:* use one recipe, `fields.tree_digest`, imported by the campaigns. The readout recomputes it from `git cat-file` blobs of `ls-tree -r TAG src/virgil`. Schema: `lock: {file_sha256, env: {stage: hash}}`, with the expected env hash per stage frozen in `freeze.yml` from the rehearsal. The env hash contains virgil-astro's own record, so tag and pin legitimately differ.

**B3. N2 lets the reference files move.** P:141 allows `trust/releases/VR-1/**` between the tags, and that path holds `freeze.yml` and `prefreeze_changes.yml`, the files the readout checks against.
*Change:* read every input through `git show vr1-freeze:<path>` (freeze.yml, prefreeze list, graph, ledger, expected_skips, node_kinds, excluded). Restrict N2 to *added* summary files named in `freeze.yml`. Add `meta.inputs: {path: blob_sha}`.

**B4. The test set is never proved complete.** `deselected` counts only `pytest_deselected` (plugin.py:3688, 3705). Path arguments, `--ignore`, `collect_ignore`, `-x`/`--maxfail` and collection errors (no records at all, because `pytest_collectreport` handles only skips) all drop tests with `deselected: 0`.
*Change:* `manifest` freezes the collected test-id set (count and sha) and the release `argv`. `collect` refuses headers whose `invocation.argv` differs, and puts the missing ids in a new `meta.tests: {expected, seen, missing}`. A missing check makes its node "not run".

**B5. Leaving out a campaign summary is an allowed skip.** `campaign-summary-absent` is in the closed set (check_skips.py:26), and SBC v2, detection and pull have rows for it. A summary the results-PR author never commits skips legally and gets no `campaigns[]` row.
*Change:* `freeze.yml` lists the registered campaigns. At stage `tierc` that category is refused for their tests. Add `campaigns[].state: run | not run | refused`, with one row per registered campaign.

**B6. Artefact provenance is circular.** `collect DIR...` checks shard hashes against a manifest from the same directory (K:284, 293). Nothing records GitHub `run_attempt`, so the page-1 rerun count cannot be computed. Campaign snapshots record `vv_commit: None` and `vv_dirty: None`, and the summary's `vv_dirty` is `any(... is True)`, which comes out False (pull_campaign.py:468): it fails open.
*Change:* add `meta.runs: [{stage, gh_run_id, run_attempt, head_sha, workflow_path, manifest_sha256}]`, fetched with `gh api`, with `head_sha` equal to the freeze or results sha. Any attempt above 1 becomes a `reruns` row. For OzSTAR record `{job_id, sacct_state, archive_commit}`, where `archive_commit` comes from `git get-tar-commit-id` (V09) and must equal `freeze_sha`. Add `campaigns[].{vv_commit, design_hash}`.

**B7. Triage would rewrite the record.** The page-1 count of red-to-not-red rulings (K:328) and `honesty.non_virgil_rulings` only exist after TR. But the `bug`/decision states come from the ledger, so rerunning the readout after TR changes rows. That breaks "VR-1's rows are never overwritten" (P:317).
*Change:* make `record.json` a function of `vr1-results` alone. TR writes `triage.json`, append-only and keyed by node id, with ledger id and second reader. The ruling count and every `posthoc` row live there.

**B8. `grade` and `by_grade` (K:308, 311) are defined nowhere,** so the writer would choose them. *Change:* delete both, or define `grade` as the evidence kind of P:87.

## Should

**S1. xfail is a silent skip.** `GOOD` contains `xfailed` (trust.py:44), and `check_skips` reads only `skipped`. An xfailed check neither counts nor fails. *Change:* add `nodes[].xfailed_checks`, and test xfailed records of kind `check` against the allow-list.

**S2. "Corroborated" can rest on a root that never ran.** It is computed from declared roots, so a test that declares PMOIRED and never loads it still counts as corroboration. *Change:* external roots count only if they appear in `roots_seen`. Type `roots_seen` as `list | null`, with null meaning unknown.

**S3. `kind` is read from a committed file.** `trust/node_kinds.json` (K:289) is not on freeze_diff's surface, and V20 is extended work. `trust/excluded.yml` (N12) is not on the surface either. *Change:* the readout runs V20's script at `vr1-freeze`, or refuses if the file differs from its output. If V20 is absent, `kind: unsorted`. Add both files to the surface.

**S4. Seeds are declared.** `fields.seed_offset` reads `VV_SEED_OFFSET` without a source. The pull tier C test checks the seed base only if `VR1_FREEZE_SHA` is set (test_pull_precision.py:40). *Change:* add a header field `seed_source` and the derived XOR value. The readout recomputes the sweep and campaign seeds from `freeze_sha` unconditionally.

**S5. Where campaign outcomes come from.** N14 says outcomes come from evidence records, but `equivalent | different | inconclusive`, `statistic` and `interval` (K:317) exist only in summaries. An inconclusive pull fails its tier C test, which makes the node `failing`. *Change:* add `campaigns[].tier_c: {test, outcome}` from the evidence. Recompute the three-way labels with the frozen script's `interval_verdict` from the stored moments, and refuse on mismatch. The node row reads "failing (equivalence inconclusive)".

**S6. Merge rules are unstated.** *Change:* tier C records at `vr1-results` supersede suite-tag records with the same id. Sweep (V05) and coverage evidence never enter `build`. Each record carries `source_file`.

**S7. Page-1 numbers with no artefact behind them:** `virgil_ci` (which run?), `audit_debts` (the #328 issue state), `gates_carried` (a hand-made list), and "existing comparisons changed" (rows, hunks or tests?). *Change:* freeze the #328 finding ids, the gate list, and the CI run-selection rule (the latest completed push run of `tests.yml` at the tag sha, with all attempts listed) into `freeze.yml`. The readout reruns `freeze_diff.py BASE vr1-freeze --strict`, records its exit code, and counts hunks.

**S8. N10's page-1 items have no slot.** *Change:* add `counts.verified_with_skips`, `counts.only_skipped_roots: [...]`, and not-applicable counts for each measurement (P:92).

**S9.** Add `meta.readout: {commit, script_sha256}`, with no timestamps anywhere, so that N14's byte-identity is testable.

**S10. PIN rows are chosen, not computed.** *Change:* `evidence_commit: "PIN"` only when the node's source span is absent from `ls-tree TAG`. PIN rows are excluded from `by_state` and its `verified` count.

## Notes

- The tree digest covers `.py` only. That is fine at v0.4.2, which ships only `.py` files, but a sourceless `.pyc` would be unhashed.
- Every node needs `changed == []`, otherwise the record is stale (P:63). Add it to `nodes[]`.
- `reasons` should come from templates, and `pipelines[].gate_commit` from the frozen gate list.
