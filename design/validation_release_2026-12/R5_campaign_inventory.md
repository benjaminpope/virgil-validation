# R5: vv campaign and pipeline inventory for one consolidated NT batch

Read-only research, 2026-12-07. Sources: vv snapshot (vv-main in the scratchpad), /Users/benpope/code/virgil-validation, /Users/benpope/code/ozstar_scripts (main 01f0032 and branch trust-repair-7-jobs), ~/data/ozstar_status.*, ~/data/ozstar_jobs digests (only Dec 4-7 survive), ~/.ozstar-waits logs, ~/data/virgil_validation/*. No ssh, no pytest. This report was reconstructed from commit messages, READMEs, logs and data directories after a context compaction; items marked UNKNOWN could not be determined.

## Headline findings
1. The committed pull, SBC v1 and detection MC v2 summaries predate the criteria_commit scheme (no `criteria_commit`, no `virgil_dirty`). `stamp_campaign` skips them, so their tier C tests SKIP in trust/evidence/latest.jsonl. They are not gate evidence at 0.4.2 and need reruns.
2. SBC v2 has never passed (an invalid start).
3. orbitize-posterior has never run.
4. Orbit gate and Track B per-epoch outcomes: UNKNOWN or not run.
5. M87 stages 2-5 have no cluster job.
6. Contest acceptance is visual and subjective; there is no numeric pass rule.
7. alma-imlup gate FAILED on item 6, carried to 0.4.3.
8. Toeplitz G2 was ACCEPTED on 2026-12-03.
9. Cluster blockers: /fred inode use 93%; the `virgil.sif` definition has an uncommitted edit; `basis.sif` and the orbitize image are missing; `dsharp_stage` job 22372198 failed after 1 s ("missing env virgil").

## Per-campaign table (a)-(f)

| Campaign | (a) graph node / status | (b) criteria, commit rule, pass rule | (c) last run | (d) cost | (e) failures | (f) staleness vs v0.4.2 / pin c24a2026; rerun needs |
|---|---|---|---|---|---|---|
| pull_campaign | trust pipeline node, status "not run" for gate purposes | design/*pull* criteria; criteria file's last commit must be clean and recorded; pass = calibrated pull mean/sd within tolerance | committed summary exists in trust/campaigns, no criteria_commit | array job on NT; ozstar_scripts branch trust-repair-7-jobs holds the repaired script (unmerged) | earlier summary unstamped; repair branch implies prior failures | STALE: no criteria_commit so skipped; rerun with clean criteria commit, repaired scripts merged, virgil.sif rebuilt |
| SBC v2 + addendum | node failing | criteria in design/*sbc*; same commit rule; pass = rank-uniformity tests | v2 never passed (invalid start); v1 summary unstamped | array, resources in trust-repair-7-jobs branch; wall time UNKNOWN | invalid start in v2 | STALE; rerun needs fixed start plus addendum, clean criteria commit |
| detection MC v2 | node, summary unstamped | detection criteria in design/; pass = detection/false-alarm rates vs thresholds | committed v2 summary lacks criteria_commit | array; script in trust-repair-7-jobs branch | none recorded beyond missing stamp | STALE; rerun with stamping |
| orbitize posterior | node "not run" | no driver result | never ran | orbitize image missing | n/a | needs orbitize image built, driver, criteria |
| binary orbits / orbit gate / stage 4 census / gallery | nodes; gate and Track B outcomes UNKNOWN; census criteria at design/orbit_census_criteria.md (last commits 2026-11-16: ba70994, d8010bf, 173bd5a) | orbit_gate_042.md, orbit_stage4_criteria.yml, orbit_census_criteria.md (pre-registered before any census run; two-level taxonomy: system retrieved/missed/failed/error; per-cell search miss, proposal miss, sentinel false positive, support; strata B'', <=m inliers, informative; assertions 1-8 gate, 1, 2, 5, 7 in detectable stratum only after 2026-11-16 amendment) | census_submit_nt.local.sh exists in virgil/design (not committed driver); outcomes UNKNOWN | large arrays; not determined | not determined | orbit-code freeze applies; rerun needs orbit_population.py at 0.4.2, clean criteria commit |
| contest imaging | node, visual acceptance | contest_informed_criteria.md; subjective visual comparison, informed (not blind) | not determined | GPU/CPU imaging jobs; sizes UNKNOWN | n/a | rerun on 0.4.2 phantoms (bench/truth.npz are our phantoms; real truth is paper crops) |
| post-AGB imaging | node; postagb_*.md criteria | postagb criteria files; visual and cross-correlation controls (IRAS 08544 bitmap compare, PR #131) | PR #131 merged (IRAS 08544) | not determined | n/a | rerun optional; `docs/` coverage exists |
| alma-imlup | node FAILED on gate item 6 | design/alma_imlup.md (untracked in the working tree) and docs/imaging/imlup.md | gate FAILED, carried to 0.4.3 | alma.sif image; wall time UNKNOWN | item 6 failure | do not rerun until the fix is in 0.4.3 |
| M87 | stages 2-5 no cluster job | design/m87_replication.md, m87_findings.md | stage 1 only | none for stages 2-5 | n/a | needs drivers written first |
| Toeplitz re-exam | G2 ACCEPTED 2026-12-03 | design/toeplitz_reexam_042.md | done 2026-12-03 | n/a | n/a | no rerun needed |
| mutation testing | trust/mutation/ (untracked); report.md exists; data dir mutation_v1 | report only; no committed criteria | mutation_v1 data present, date UNKNOWN | UNKNOWN | UNKNOWN | untracked, so not stamped |
| WR GRAVITY | feeds graph only if a wr node exists; docs/wr_gravity/ untracked | design/wr_* untracked | UNKNOWN | laptop OK per memory (single-epoch) | n/a | UNKNOWN |

Column (c) job ids, exact virgil/vv commits and wall times were not recoverable except where stated; the poller digests only cover Dec 4-7 (mpol_ds, dsharp, bench275, TESS).

## (g) Result and stamping mechanics
- `stamp_campaign(summary, requires=...)` records `criteria_commit` (last commit of the criteria file, must be clean) and `virgil_dirty`. A summary lacking `criteria_commit`, or with `virgil_dirty` not False, makes the test skip.
- `scripts/check_evidence_pin.py --release --expect <sha>` gates release evidence against the pin (c24a2026).
- Job lifecycle: `bin/oz push`, `submit`, `wait`, `pull`; `.done` markers; digests in ~/data/ozstar_jobs. `oz wait` detaches; chain pull only after `wait --foreground`.

## (h) Cluster blockers
- /fred inode use 93% (cap).
- `virgil.sif` definition has an uncommitted edit; image should be rebuilt from a committed definition.
- `basis.sif` and the orbitize image are missing.
- `dsharp_stage` 22372198 failed after 1 s: "missing env virgil".
- mpol_ds jobs still running per the status file.
- Unmerged branches: vv origin/review/integration and ozstar_scripts trust-repair-7-jobs.
- 2FA shared connection: status file freshness must be checked (stale over 15 min means no live link).

## (i) Campaigns with no driver or criteria
orbitize-posterior (no run), M87 stages 2-5 (no cluster job), mutation testing (no committed criteria), WR GRAVITY (untracked design files), contest imaging (criteria are qualitative).

## (j) Fairness and blindness caveats
- Contest comparison is informed, not blind; acceptance is visual.
- Orbit solving: blind-start solver, orbit-code freeze; census criteria pre-registered, amendments recorded in git (2026-11-16), never loosened after a failure.
- Orbit fits used white errors plus tempering, not with_gains or closure offsets (memory note).
- Gallery and census compare in sky coordinates; papers can be wrong.

## Could not determine
Exact job ids, virgil and vv commits and wall times per run; orbit gate and Track B per-epoch verdicts; mutation_v1 run date; WR GRAVITY graph membership; resource requests for most arrays beyond README text.
