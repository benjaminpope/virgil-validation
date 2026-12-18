# Adversarial review of PLAN.md (VR-1), 2026-12-07

Reviewer: Fable, read-only. Nothing implemented, no pytest, no ssh. Paths: `vv-main/` is the snapshot of vv
origin/main 35179e7 at `/private/tmp/claude-501/s/927405356091/scratchpad/vv-main/`; `virgil` is
`/Users/benpope/code/virgil`; `oz` is `/Users/benpope/code/ozstar_scripts`. Scratch scripts and their output
are in `/private/tmp/claude-501/s/927405356091/scratchpad/rev/`.

The plan's skeleton (one target, one freeze tag, a mechanical readout, failures published) is right. It is
not yet safe to hand over: four findings would let the batch either run the wrong experiments or be unable
to produce its own evidence, and several of the "objective" measurements can be adapted to before the freeze.

## Findings, ranked

### BLOCKER

**B1. The evidence base missed `origin/review/integration`: stronger, already registered campaign designs
exist, and the plan reruns the ones they superseded.** (sections 1, 5, 6: C1–C3, H9, H12, G5)
- Checked: `git ls-tree origin/review/integration` against origin/main. Only on that branch (tip 506359da,
  2026-10-12, 1037 commits behind main): `design/detection_v3.yml` and `.md`, `design/pull_campaign_precision.yml`,
  `design/sbc_v2_addendum.yml` and `.md`, `design/sbc_v2_precision.yml`, `design/precision_targets.md`,
  `design/coldstart_pull.yml`, `design/realdata_parity.yml`, `scripts/precision_power.py`,
  `src/crosscheck/precision.py`, `src/crosscheck/tails.py`, `trust/signoffs.yml`, `design/probes/sbc_*.json`.
  R1 and R5 found only the mutation harness there.
- `detection_v3.yml` header: v2 "passed its criteria but its tail test ... gave 288 against 240 expected (rate
  ratio 1.20, 95% CI [1.05, 1.37], Fisher p = 0.006) and was absorbed by a Holm family of eleven"; v3 makes the
  tail primary with an equivalence margin. `oz/scripts/detection_v3/README.md` says v3 "replaces `detection_mc`
  (v2)". The plan's `detmc` leg and C2 run v2 (`design/detection_v2.yml`). Rerunning the weaker design when a
  stronger one was registered because of a marginal result is the kind of choice the owner's "no cheating" rules out.
- `pull_campaign_precision.yml` header: "A rerun (a new cell, a new virgil, a signal to confirm) must meet this
  file" (TOST: pull sd in [0.9, 1.1], mean within ±0.1, counts raised until power ≥ 0.8). The plan's `pull`
  leg is a rerun under the old file only.
- `sbc_v2_addendum.yml`: registered before any v2 replicate; the low regime is multimodal (5 of 8 probes unhealthy,
  R-hat 4 to 27) and is replaced. This is the diagnosis C3 is asked to rediscover, and it is the only "SBC v2
  addendum" that exists: on main `design/sbc_addendum.yml` belongs to SBC v1 (`scripts/sbc_numpyro.py`, tasks 50–99).
  The plan's "SBC v2 with its addendum" therefore names a file that is not on main.
- `precision_targets.md` already does what H9 and G5 attempt ("A campaign that fails to reject 'calibrated' has
  not shown calibration"), with code and a test.
- Change: add a research step R6 before G0 (one Sonnet agent, about 2 h): inventory `origin/review/integration`
  and `origin/review2/precision`, state why they never merged, and list each design's status. Add decision
  **G6** for Ben: "VR-1 runs detection v3, pull with its precision addendum, SBC v2 with `sbc_v2_addendum.yml`;
  each is ported to the git criteria-commit scheme with a change-log row; v2 detection is not rerun."
  Replace C1–C3 by one package "port the registered designs", and delete H9's own thresholds and G5 where the
  addenda already cover them.

**B2. The batch cannot produce campaign evidence under N2 as written.** (sections 3 N2, 5, 6 C1–C4, C7)
- Checked: `vv-main/AGENTS.md:69-71` ("There is no committed campaign evidence: a campaign test (tier C) reads
  its summary in `trust/campaigns/` and CI records it"); `vv-main/tests/test_pull_campaign.py:23-34`,
  `test_detection_campaign.py:28-50`, `test_sbc_v2.py:26-58`: each tier C test reads a committed JSON at a fixed
  path and asserts `criteria_commit == criteria_commit(CRITERIA_FILE)`.
- The summaries are made by the batch, so they are not in `vr1-freeze`. Committing them makes a vv sha that
  N2's check ("every artefact's vv sha equals it") refuses; running the tests on a tree with uncommitted
  summaries is refused by `provenance_problem` (`scripts/trust.py:80-96`, `validation_dirty`). The only other
  route is for `validation_release.py` to re-implement each campaign's pass rule, which is an unreviewed second
  engine and a laundering point (N15).
- The `tierc` leg has nothing to run: tier C is 4 summary readers, 3 M87 readers (stale summary, G1), 2
  `test_score_2004` tests that already run on GitHub, and the orbitize test (its own leg).
- Change: N2 becomes "Two tags. `vr1-freeze` is everything that decides a result. `vr1-results` is a
  descendant on main whose diff from `vr1-freeze` touches only `trust/campaigns/*.json` and
  `trust/releases/VR-1/**`; the readout checks this with `git diff --name-only vr1-freeze vr1-results` and
  refuses otherwise." Replace the `tierc` OzSTAR leg by a GitHub dispatch at `vr1-results` that runs only
  `-m` tier C summary readers. The readout takes campaign verdicts from those evidence records and from
  nowhere else.

**B3. Everything "nobody chose" can be known and run before the freeze.** (sections 3 N6, N7, N10; 5; 6 H5, H6, H7, R1)
- Checked: N6 says mutants are "seeded by node id and `T`" (both known today); H5 has the worker commit "the 20
  offsets"; H7's sample is "seeded" with no seed source; section 3's last paragraph explicitly allows full runs
  at `T` before the freeze; only tests added after the freeze are excluded. A worker can generate the real
  mutant list, run it, add tests for survivors, mark fragile tests `seed_locked`, and freeze the adapted state.
- Checked: `vv-main/scripts/pull_campaign.py:318` `--seed-base` default 20261008, and the same pattern in
  `detection_campaign.py:173` and `sbc_v2.py:279`. The seed base is a submit-time argument outside the criteria
  file. Left alone, the batch replays the seeds of the earlier runs whose summaries say `pass: true`.
- Change: one rule, N7': "All batch randomness derives from the commit sha of `vr1-freeze`:
  `seed(x) = int(sha256(freeze_sha + ':' + x)[:8], 16)` with x = `mutants:<node>`, `sweep:<k>`,
  `campaign:<name>:block1`, `campaign:<name>:confirm`. The mutant list is generated by the workflow at run time
  from the generator in the tag, not committed. Rehearsal R1 uses the literal string `rehearsal` in place of
  the sha. The clean-room sample, which must be drawn before the work, uses `sha256('VR-1 cleanroom:' +
  35179e7...)` and is published in the plan before any reference is written." The readout recomputes every
  seed and refuses a mismatch.

**B4. The definition of done does not cover the engine's verdicts, so the readout's author decides them.**
(section 2, C7)
- Checked: `vv-main/scripts/trust.py:583-623` emits failing, bug, ok, ok-via (relies), partly, convention,
  unchecked, plus relies-unverified; the deployed page has 30 relies, 8 partly, 12 unchecked, 1 failing, 1
  relies-unverified (`trust.json` counts, confirmed). Section 2 has six states and says every node is in
  "exactly one". None of them holds a failing node, a node that relies on a bug, a partly node, a node N9 calls
  "not run", or N6's "unproven check".
- Checked: `virgil.metrics.ring_features` is a graph node with no code at `T` (`git grep ring_features c24a2026
  -- src` is empty). No state fits it.
- Section 2 also files the orbit census (FAIL on every arm, R3 Q1) and IM Lup (FAIL item 6) under "not
  validated". A failed pre-registered gate is not the same thing as a missing driver.
- Change: put a total mapping table in section 2 and make C7 implement only that table:
  failing → **failing**; bug with decision → known bug; bug without decision → **known bug, undecided**;
  relies, relies-unverified → **rests on an unverified or buggy part** (named); partly → **partly**;
  unchecked → **unchecked**; convention → convention, unsigned; no code at `T` → **not in T**. Pipelines:
  validated, **failed gate at <commit> (not rerun)**, no driver, not run. Add a test that the mapping is total
  over `trust.py`'s verdict strings.

### MAJOR

**M1. G0's case for `T = c24a2026` rests on claims that are wrong or untested.** (sections 1, 2, 4 G0, P2)
- virgil's own CI failed at `T`: `gh run list -R benjaminpope/virgil -w tests.yml -c c24a2026...` returns one
  push run, 47620653205, conclusion failure. At the tag the full tier was green (run 47026886340, R3 T7). P2's
  "ingest virgil's evidence only if made at `T`" will therefore ingest nothing, and the record validates a
  commit whose own suite was red. The plan does not say so.
- "The paper's final ALMA runs already use it" is contradicted by R4 line 42 (final ladders pinned virgil
  2539491) and line 84 (all benchmark macros at 87fe8b1); only a 7 Dec smoke ran at c24a2026 (line 47).
  `git diff --stat 2539491 v0.4.2 -- src`: 18 files differ.
- The slow tier has never run at `T`. The three Toeplitz tests are `slow` (`tests/test_alma_chi2_toeplitz.py:51,96`)
  and failed on the weekly, which installs virgil main (558e958c). "Known reds at `T`" (K1) is an inference.
- The transfer rule is unsound. A node's evidence can come from a test that executes `virgil.newton_cg` through
  `virgil_bridge.alma_optim` (`src/virgil_bridge/alma_optim.py:32,312,474`) while `newton_cg` is not in the node's
  declared cone. Cone identity then transfers to the tag a check that cannot run at the tag.
- The released artefact is the PyPI wheel. `evidence.meta.virgil_source()` (`src/evidence/meta.py:78-100`)
  reads the commit from `direct_url.json`, so a wheel install has no commit and nothing compares wheel to tag.
- Change: (a) first action K0, before G0 is answered: a one-line `virgil_ref` input on the existing workflow
  and one dispatch of everything at `T`; it yields the real red list and the durations file P1 needs.
  (b) Dispatch the GitHub leg twice at the freeze, `virgil_sha=T` and `virgil_sha=1ef68e71`; the tag run is
  direct evidence for 0.4.2, and its only permitted extra failures are a frozen list of tests that need
  `newton_cg`. (c) Transfer for the OzSTAR legs is per test, on the virgil files that test imported (from
  `sys.modules` at teardown), not per cone. (d) One job installs `virgil-astro==0.4.2` from PyPI and diffs the
  installed package against `git archive v0.4.2 src/virgil`. (e) The record's first page states virgil's own CI
  result at `T` and at the tag. (f) Run `source_identity.py --to 2539491` and `--to 87fe8b1` for the paper
  coordinator, or ask them to re-pin.

**M2. The OzSTAR leg cannot run the suite: the image has none of the external environments.** (section 5; P5)
- Checked: `oz/scripts/virgil_sif/virgil.def:37` adds pytest, dLux and pmoired for the tests; the image has no CANDID,
  eht-imaging, MPoL, fouriever, orbitize! or CASA environments, which `tests.yml` builds per run. The legacy
  mutation baseline had 79 skips (R1 §5). On OzSTAR every external-root test would skip, so mutants of nodes
  checked by other people's code "survive" and the seed sweep omits them; under N9 those nodes become "not run".
- Checked: inode use is 93 % (R4 line 101, R5), the existing rule is "< 90 % before submitting", the plan says
  "under 85 %", and no package frees inodes. As written the OzSTAR leg never becomes submittable.
- Change: move `mutation`, `seedsweep` and `cleanroom` to GitHub as matrix jobs of `validation-release.yml`
  (public repository, same environment as the suite, one dispatch, no upload, no queue shared with the paper's
  chains). At 20 concurrent jobs, 96 four-hour mutation jobs take about a day. OzSTAR then carries only the
  campaigns (about 400 core-hours and the GPU tasks). Set the quota condition to the existing 90 % rule and
  state the batch's file count (tar per-task outputs).

**M3. Mutation as specified is under-costed and its per-node number says little.** (N6; H6a–c; section 5)
- Cost. `oz/scripts/mutation_v1/mutation.sbatch:12`: 5 mutants per 4 h task when tier A took 3–5 min; R1 §5:
  kills took 5–874 s against a 21 min baseline. The fast tier is now 91 min and everything 132 min (R2 §3).
  The plan budgets about 10 min per mutant including survivors, which run every selected test. Each legacy
  task also reran the unmutated baseline. Machine-generated mutants survive far more often than hand-written
  ones. Expect two to four times 700 core-hours unless selection is cut.
- Strictness went down. `design/mutation.yml` on review/integration (amendment 1): "a part is shown 'verified'
  only if no non-equivalent mutant targeting it survived (a survivor demotes it to 'partly')". N6 flags only a
  node with no kill at all. With 5 mutants, P(0 of 5 killed) is 3 % at a true kill rate of 0.5 and 17 % at 0.3;
  5 of 5 has a Wilson interval of [0.57, 1].
- Kill definition. The legacy harness counts a kill by any test, and a crash is a failure. Transposed axes and
  swapped arguments mostly crash. That measures nothing about the check that carries the node's root.
- Equivalents. "Declared in a reviewed file" does not say when. Before the run nobody can read 1900 mutants;
  after it, it is a way to delete survivors.
- Scope. 20 of 362 virgil nodes do not resolve to a `def` from the node id (my scan at `T`: 14 re-exports or
  attributes, 3 modules, 3 assignments); 28 nodes span 10 lines or fewer; reference nodes are whole modules
  (35 `crosscheck`, 34 bridges) and 12 are packages that cannot be mutated, so "about 250" is about 207 and 3
  per module is thin. The handover's C6 asked for weight on mathematics-only nodes; the plan dropped it.
- Port. The legacy harness changes `scripts/trust.py` (`load_mutation`, `load_signoffs`, `build` signature) and
  writes `trust/signoffs.yml`; H6a (M) will collide with H2, H3, H8 and H12.
- Change: (1) run the unmutated baseline once, share it; select only tests that `validates` the mutant's node
  or a direct dependent; cap per-mutant time. (2) Report three kill classes: by an assertion in a test that
  validates the node, by an assertion elsewhere, by a crash; only the first counts for "the node's check can
  fail". (3) K = 8 for the 227 mathematics-only verified nodes, 3 for corroborated nodes, 0 for nodes that are
  not verified. (4) Node labels fixed now: no own-check kill → "unproven"; any survivor → listed, and the
  node is "verified, with surviving mutants (n)". Headline rates per layer and root class with Wilson
  intervals. (5) Equivalence only by machine: mutant and original agree to 1e-12 on the registered grid;
  human claims are reported as "survived (claimed equivalent)" and stay in the denominator. (6) H6a ports the
  runner only; no `trust.py` change in VR-1; the readout reads the results file.

**M4. N5 watches the wrong surface, and H10 is a mass edit of tests just before the freeze.** (N5; H4a, H4b, H10, K1)
- H4a sees numeric literals inside assertions in `tests/`. It does not see: a change to `src/crosscheck` (the
  reference bent to agree with virgil, the worst case), bridges and adapters, `trust/golden.yml`, `roots:`,
  `convention:`, `properties:` or `depends:` in `trust/graph.yml`, a node moved to `excluded.yml`, a ledger
  ruling changed from `virgil` to `definition`, criteria files, module constants (`TOL = ...`), helper defaults
  (`def close(a, b, rtol=...)`), an easier scene, a dropped `parametrize` case, a changed `validates` target,
  or delete-and-re-add under a new name.
- The `Ledger:` trailer is satisfied by an entry the same worker writes.
- H4b over "all of `tests/` since the first commit" is 842 commits touching `tests/` (`git rev-list --count
  origin/main -- tests`), with files split and renamed; the unmapped list goes to rulings "before the freeze".
  That is unbounded and lands on Ben.
- H10 has three medium-effort workers editing existing tests across directories in the same week, colliding
  with H2, H5, H8 and H9, which all add markers to the same files.
- Change: replace drift detection in the window by a change freeze: "From 35179e7 to `vr1-freeze`, no existing
  test function, fixture, helper, `src/crosscheck`, `src/external_bridge`, `src/virgil_bridge`,
  `trust/golden.yml`, criteria file, or `roots:`/`convention:`/`properties:`/`depends:` line may change except
  hunks listed in `trust/releases/VR-1/prefreeze_changes.yml` (hunk, reason, second reader, Ben's initials).
  New files and new tests are free. The readout prints the list on page 1." H4a becomes a 30-line diff
  classifier, on Sonnet. H4b is limited to changes since e6bca5b8 (the 0.4.2 evidence gate) and is a report,
  not a freeze gate. H10 is deferred to VR-1.1 except strictness of xfails; open #328 items are listed in the
  record as debts.

**M5. The seed sweep can be gamed and its flag rule is weak.** (N7; H5)
- `seed_locked` is decided by the worker who builds the sweep and will have run it.
- The rule "fails in more than 2 of 20" lets a check that fails 10 % of seeds through with probability 0.68,
  15 % with 0.41, 20 % with 0.21; it reaches 95 % detection only at a 28 % failure rate (computed, `rev/stats.py`).
  It also treats a deterministic comparison (which should never fail on another scene) like a statistical
  band (which should fail at its α).
- Coverage: 438 call sites match the plan's "about 430" (357 `default_rng`, 59 `PRNGKey`, 22 `random.key`),
  but 219 `seed=` keyword arguments in `tests/`, RNGs in `scripts/` drivers and bridges, and `SeedSequence`
  constructions are not shifted. Parametrised values drawn from an RNG at import would change test ids
  between offsets.
- Change: `seed_locked` is allowed only for a test with a `golden:` root or one that reads a recorded
  reference file, decided by a script, not by hand; anything else needs a row in `prefreeze_changes.yml`.
  Each swept test is classed `deterministic` (flag on any failure) or `statistical(alpha)` (flag when the
  exact binomial tail P(X ≥ x | 20, α) < 0.01); a test with 1 or 2 failures gets 40 more offsets in the same
  batch (0 further failures in 60 bounds the rate below 5 %). The record prints the pass fraction with its
  Clopper–Pearson interval and the count of locked tests. The hook also shifts integer `seed=` keywords in
  calls made from `tests/`, and H5's control asserts the id set is identical across offsets.

**M6. G5 is not a registered rule yet, and it breaks the single batch.** (G5; section 8; C3)
- "Cell" is undefined for detection (one Holm family, no cells) and for SBC (regime × quantity × test).
  "Combined p-value" has no method. "Family threshold" under Holm depends on rank. The first clause is
  redundant: with p1 at a Holm threshold of 2.5e-4, Fisher's combination rejects for any p2 ≤ 0.085. A sampler
  health failure is not a p-value. A confirmation run means a second submission by Ben after seeing a result.
- Adding it now is a criteria change after earlier results, and C3's start or mass changes to SBC v2 change
  the design after a failed run. Both need "changed after seeing a result: yes"; C3 says only "a change-log row".
- Change (exact): "Every campaign runs two seed blocks of equal size in the one batch (`block1`, `confirm`).
  The verdict of each test is from block 1 at the registered Holm level. For a test that block 1 rejects, the
  same statistic is recomputed on the pooled draws of both blocks and compared with the Holm threshold at which
  block 1 rejected it; the test fails if the pooled p is at or below it. Must-hold items and sampler-health
  gates have no confirmation. Both blocks are published for every test." Type I error is at most the
  registered 1 % per family (about 3 to 4 % across the campaign families; say so); cost is twice the campaign
  core-hours and no second submission. If B1 is accepted the equivalence addenda replace most of this.

**M7. H9's threshold has no power level, and the flagship campaign fails it.** (N14; H9)
- Checked: `vv-main/design/pull_campaign.yml` sizing comment: at N = 1250 the mean tests detect a bias of
  0.14 σ at 90 % power; a 0.1 σ bias "needs N = 1830" at 3 σ, and about 2500 at the Holm z of 3.66 (computed).
  Under "0.1 σ on a bias" the pull campaign would be relabelled a smoke test, or the worker picks a power
  level that saves it.
- Relabels are hand edits of markers by a worker who can see which checks are red. (A failing guard still
  makes the node failing, `trust.py:584`, so this cannot hide a red; it can drop a root.)
- Change: `design/power.yml` states "minimum detectable effect at 90 % power at the test's own registered α;
  thresholds 10 % on an sd and 0.1 σ on a mean". Adopt the precision addenda from B1 and raise pull to the
  count they require. Relabels are applied by a script from the table, in one commit, listed in the record.

**M8. Three routes from red to not-red skip the second reader and a current signature.** (H3, N16, N17, section 8)
- H3 applies `blocks: false` to F31 "with Ben's signature of 2026-11-16". On that date F31 was described as a
  docstring discrepancy (handover §1.3 item 3). `vv-main/trust/ledger.yml:207-217` now has `kind: bug` ("certifying
  converged = True") with a decision of 2026-12-02 "Accepted for 0.4.2, not fixed". Using the old signature
  would turn `kkt_report` from bug to not-bug and release `fit_staged_nuisances` and `StagedFit` from "relies".
- Section 8 requires a second family and Ben only for rulings `crosscheck` and infrastructure. `definition`
  and `external:<package>` also turn red into not-red, and `definition` is the route the handover flagged
  (§1.3 item 2, D24–D27).
- N17 lets Ben's signature change a convention's state. `vv-main/trust/graph.yml:14-18` says a convention stays
  "until a check from another code or published result confirms each one (a sign-off does not count)".
- Change: H3 applies `blocks: false` to F28 only; F31 goes on Ben's sheet with today's ledger text. Section 8:
  "every ruling other than `virgil` needs a reproduction, a second reader from another family or an
  independent Opus session, and Ben's signature". Add the state "convention, signed by Ben (date)", shown
  apart and never counted as verified.

**M9. N8 measures less than it claims, and H8a's premise is wrong.** (N8; H8; section 2)
- Checked: `vv-main/src/external_bridge/_subprocess.py:76-91` has no hook. It is not a choke point: direct
  `subprocess` calls exist in `candid_bridge.py` (4), `basis_bridge.py` (6), `orbitize_bridge.py` (1),
  `mpol_target.py` (1), `virgil_bridge/m87_fit.py` (2) and several tests; 17 files use roots in process
  (pmoired, dLux, oimodeler, frank, frap, vis_r, casatools, jaxoplanet).
- "Imported and called" is met by any call to the package, whatever the assertion compares.
- For the 227 verified virgil nodes whose only strong root is mathematics (268 with no external, literature
  or standards root; from `trust.json`) there is no package to observe. Section 2's "each verified node also
  carries three objective measurements" is false for most nodes: root-exercised is not applicable to about
  80 %, and the seed sweep is vacuous for deterministic checks.
- H8a changes `roots_of` in `trust.py` and adds a run-time recorder to `plugin.py`, which is half of #277
  (+926 −4454 on `plugin.py`), the PR the plan defers because "the engine should not change meaning during a
  validation".
- Change: H8a records only: per test, the external distributions present in `sys.modules` after the call and
  every worker launched (patch `subprocess.run` and `Popen` in the plugin, not `_subprocess.run`), written as
  `roots_seen`. The readout lists declared-but-unseen roots; verdicts do not change in VR-1. Section 2 says
  "up to three measurements; the record prints not-applicable counts".

**M10. Nothing objective separates "single" from "specification", and the clean room cannot find a shared
misconception.** (N10; H2, H7; section 10)
- The grade is self-declared with a floor of seven pinned checks. N10 says it is "guarded by N6", but a
  restated recipe kills mutants as well as an independent derivation does.
- H7 writes the second reference "from the node's documentation page". If that page carries the recipe that
  `crosscheck` restated, the third copy tests transcription only.
- The plan does not say what three-way agreement does to a node's state.
- A token-similarity gate rewards obfuscation and says nothing about independence. Antigravity runs on Ben's
  Mac with `~/code/virgil` readable; a sparse worktree is not isolation. Adapters written by the Sonnet
  preparer, who sees both sides, can absorb a sign or unit difference.
- 15 % of 227 is 34 nodes: zero disagreements leaves up to 17 bad nodes (7.5 %) at 95 % confidence (computed).
- Change: (1) grade defaults to `specification` unless the reference cites a source outside virgil's
  documentation (paper and equation, or standard and section), checked by a script; workers upgrade by
  citing, never by declaring. (2) Clean-room briefs give the cited source, units and signature only.
  (3) "Agreement of `crosscheck2` never changes a state or a grade; a disagreement is a finding." (4) Adapters
  are the identity; anything else is a row in the record. (5) Sample 49 nodes (bounds the rate below 5 %), or
  keep 34 and print "up to 7.5 %" in section 10 and on page 1. (6) Similarity is reported, not gated; the
  independence test also forbids `crosscheck2` importing `crosscheck`.

**M11. The plan depends on Gemini capacity that the reports do not support.** (sections 0, 4 G2, 6, 7)
- Twelve packages ask for "Review deep" by Carbon, R2 adds a Carbon audit, H7 is five Carbon packages, H4a
  and H6b are Neon xhigh L. "41 % of the weekly quota" is in no report.
- Checked: `virgil/design/release_tag_0.4.2.local.md:116-117` (2026-12-03: no Gemini credits, merges not gated
  on carbon-review, Ben: "I don't care about Carbon so long as it is reviewed adequately by claude");
  `coordinator_plan_0.4.3.local.md:89` (Neon "available from about 2026-12-10"), `:90` (Carbon: "one audit at
  the cut", not "gating a merge"), `:339` (open question: "whether Gemini credits have returned"). The 0.4.3
  coordinator draws on the same quota.
- Change: a quota table per package; default review is the automatic one plus a Sonnet reviewer that did not
  write the code; Carbon deep review only for C7, H5, H6b and the freeze audit; a stated fallback (independent
  Opus session, which needs Ben's yes in G3) for red-to-not-red reads; H4a and H6b on Sonnet if Neon is not
  available on the day.

**M12. The order is built on a stale picture of CI, and the file lists collide.** (sections 1, 6, 7)
- Checked R2 §1–2: the 19 % green rate is dominated by two causes already fixed (the three laptop-path tests,
  #325 on 12-03; the 90 min cap, raised to 150 on 12-06). CI finishes now, in about 91 min. P1 is a speed-up,
  not a precondition; holding 24 packages behind an L package with deep review costs one to two days.
- After P1, CI is the limit, contrary to section 7: 8 shards per push against a 20-job cap, shared with the
  paper coordinator's vv PRs and with a push run per merge.
- "Disjoint files" is not true: `src/evidence/plugin.py` (P3, H2, H8, and #277 waiting); `scripts/trust.py`
  (H2, H3, H8, the H6a port, C7's page, and coordinator 2's #278, #321, #323); `trust/ledger.yml` (K1, H3,
  H11, H4b mappings); `trust/graph.yml` (A5, H1); markers across `tests/` (H2, H5, H8, H9, H10);
  `trust/signoffs.yml` (H6a port, H12); `scripts/mutation_order.py` and `mutation_trust.py` (H6a, H6c);
  `tests/conftest.py` (P1, H5); `pyproject.toml` (H5 needs to register `seed_locked` under
  `--strict-markers`, line 35; not in its file list).
- Change: order is K0 (today), then a one-hour P0 (`concurrency: cancel-in-progress`, `virgil_ref` input),
  then everything whose files are new starts at once; P1 lands when ready. Add to P1 a fast lane: a PR that
  adds only new scripts and their tests runs those tests and the trust tests, not the suite (the suite runs
  at rehearsal and in the batch). Add a file-owner table to section 7 and run the packages that share a file
  in a stated order.

**M13. Ownership of vv and `ozstar_scripts` is already assigned elsewhere.** (section 0, P5, H10)
- Checked `coordinator_plan_0.4.3.local.md:67` (D4: the paper coordinator "keeps vv, `ozstar_scripts`, paper
  work and the IM Lup lane") and `:72` (D9: "vv#328 split by area, Opus drafts the 73 rulings ... owned by the
  vv coordinator"). H10 has Sonnet draft them. P5 merges a branch and rebuilds `virgil.sif` in a repository
  whose image the paper's live jobs use (R4 line 42: canary failed on "missing env virgil").
- Checked `oz`: `trust-repair-7-jobs` is two commits from 2026-10-06, 455 behind main, and predates
  `scripts/detection_v3`; the uncommitted `virgil.def` edit adds `pyarrow` and `tqdm` for an unrelated private
  project. "Commit the `virgil.sif` definition" is not a worker's call.
- Change: a gate before start: Ben names the VR-1 coordinator as the vv coordinator and tells the paper
  coordinator; VR-1 builds its own image tag (`virgil-vr1.sif`) and does not touch the live one; the
  `virgil.def` edit is Ben's to commit or stash.

**M14. An Opus medium coordinator cannot run this from the file alone.** (whole plan)
- No briefs exist. H4a and H6b require "twelve synthetic before/after pairs" and "ten sample functions [with]
  the listed mutants" that somebody must write at code level; H7 needs a threshold "fixed in the brief"; C7
  needs a schema. That is design work pushed onto a coordinator told to stay thin.
- Names collide: R1–R5 are the reports and R1, R2 are rehearsal and freeze (section 5 cites "(R1)" and "(R5)"
  in both senses); C1–C4, C7 here against C2–C6 of the handover, both cited in section 1; N3 points at
  "C1–C5" (no C5); gates G0–G5 here, G1a–G6 in the handover, "G2a" in H3; `T` and T1–T4. Section 7 says 24
  packages; the tables hold 26.
- Undefined: cell, cone, "stochastic check" (which tests enter the sweep), "specification-grade node" before
  H2 exists, "kinds of root", `label`. N1 asks every artefact for "the same criteria commit and container
  digest": there are several criteria files and the GitHub leg has no container.
- "Run once" (T1) cannot be enforced, and the first run on real artefacts is the likeliest to crash. No rule
  covers a readout fix after results exist.
- Ben's four hours do not include G0–G6, signatures on each red-to-not-red ruling, the unmapped H4b list, or
  resubmissions. Eight to twelve is more likely unless M4 and M6 are adopted.
- The worker rules omit two things CI enforces: every new test needs a `validates` marker
  (`pyproject.toml:35`, `--require-validates`) and new markers must be registered.
- Change: before hand-over, one planning pass writes `design/validation_release_2026-12/briefs/<ID>.md` for
  every package and the C7 schema; rename reports to S1–S5 or packages to RH, FZ; prefix this plan's packages
  `V-`; N1 becomes "each artefact names virgil sha, vv sha, the criteria commits listed in `freeze.yml`, and
  its environment lock hash"; add "a readout fix after the batch is a commit on top of `vr1-freeze` touching
  only `scripts/validation_release.py`, read by a second family, listed on page 1; the record must be
  byte-identical for unaffected rows".

**M15. What a referee would still ask.** (sections 2, 10)
- Precision: `vv-main/tests/conftest.py:12` forces float64; two tests are float32 (R1 §6). virgil runs in the
  ambient precision (`fitting.py:1052`, `inference.py:309`), which is float32 unless the user changes it.
- Platform: Linux x86-64, CPU, Python 3.12 only. The 0.4.2 evidence was made on macOS arm64. GPU only in
  detection and the old Toeplitz job.
- Dependencies: installed unlocked (`tests.yml` environment step); the GitHub and OzSTAR legs can differ.
- Options and branches: a class or function node is "verified" by any check of any path. F26 was a
  non-default option. The guard H1(a) cannot see this; 188 public-named helpers sit in private modules.
- Size of the claim: 402 public top-level callables in public modules at `T`, 72 not node ids (16 plotting, 6
  legacy, the rest mostly `pipeline` re-exports, `harmonics` 10, `orbit_cells` 8, `newton_cg` 5, `noise_spec`
  4; `rev/pub.py`). H1's `excluded.yml` "patterns" can swallow these.
- Documentation and tutorials: 28 of 34 pages ran clean at the release candidate (R3 T12); not rerun.
- Real data: with G1, no real-data pipeline is validated except perhaps `orbitize-posterior`.
- Change: add these to section 10 and to page 1 of the record as fixed sentences. One uv lock file in the
  freeze tag, used by the workflow and the image. `excluded.yml` holds names, not patterns, each with one of
  five reasons from `not_covered.md`; page 1 prints "N public callables, M nodes, K excluded". Optional and
  cheap: tier A once on `macos-latest` and once with float32 as report-only jobs. G1 is defensible if the
  failed gates are labelled as failures (B4) and `source_identity.py` shows whether the failing code is
  unchanged at `T`.

### MINOR

1. N4 and section 8: TIMEOUT and OUT_OF_MEMORY can be caused by the code under test (a stalled sampler).
   Rule: "automatic rerun only for NODE_FAIL, BOOT_FAIL, PREEMPTED; TIMEOUT and OOM are results, rerun once
   with the same seed and doubled limit, both logged". For GitHub: "a shard with a pytest summary line is final".
2. N9: the allow-list will be written from today's skips. Require a category from a closed list, and print
   every node for which a skipped check is the only check of a root.
3. N13 says no real-data pipeline is rerun; G1b reruns one (`orbitize-posterior` is `data: real` in the graph).
4. H1: add the converse check (every virgil node exists at `T`); review depth should be deep, since it sets
   the denominator.
5. C4: the orbitize test is one process (`tests/test_orbitize.py:693`), not "4 CPU tasks"; its 0.15 sd bound on
   18 quantiles has no stated Monte Carlo error; `oz/scripts/orbitize_posterior` already exists.
6. Unsupported citations: "a failed task once left a collect job stuck forever, R5" is not in R5; the 41 %
   quota is in no report; "about 285" mathematics-only nodes is the handover's count, today it is 227 verified
   virgil nodes.
7. The freeze tag must be a commit on main: `provenance_problem` refuses evidence from a commit outside the
   building branch's history (`trust.py:91-96`).
8. H6b "output in the legacy format": that format is exact text with an occurrence count
   (`scripts/mutation.py` `apply_mutant`); a one-token AST change needs line context to be unique.
9. `test_sbc_numpyro.py` (SBC v1, tier C) will still skip; say whether v1 is retired or allow-listed.
10. The live Trust page keeps mixing commits (weekly at virgil main). Say that the paper cites
    `docs/release/vr1.md`, and tell coordinator 2.
11. Weekly step summary overflowed 1 MiB on 11-30 (R2 §2); `validation-release.yml` should upload, not print.
12. K1's fake-clock replacement of the `fista` budget assertion is a criterion change after a failure: keep
    the old assertion's result in the record and list the change in `prefreeze_changes.yml`.

## N1–N17: how each mechanism can be satisfied while the intent fails

| Rule | Residual path | Smallest fix |
|---|---|---|
| N1 | "Same criteria commit, same container digest" cannot hold; the readout special-cases it | M14 wording; lock hash per leg |
| N2 | Campaign summaries arrive after the tag (B2); a readout fix after results | two tags; readout-fix rule |
| N3 | The change-log "yes/no" is written by the editor; C3 and G5 edits after seen results | any criteria edit in the window is "yes" unless the campaign has never produced output |
| N4 | Timeouts and OOM called infrastructure; GitHub "re-run failed jobs" | Minor 1 |
| N5 | Weaken through `crosscheck`, graph, golden, helpers, scenes; self-written ledger entry | M4 change freeze |
| N6 | Pre-run the known list; operator choice; crash kills; equivalents; zero-kill threshold | B3, M3 |
| N7 | Worker picks offsets and `seed_locked`; campaign seed base replays passing seeds | B3, M5 |
| N8 | Import and call the package without comparing against it; vacuous for mathematics | M9; H8b audit reads the assertion |
| N9 | Allow-list blesses today's skips; a test moved behind an env gate | Minor 2; skips are a change-freeze surface |
| N10 | Self-declared basis; third copy of the same recipe; adapters | M10 |
| N11 | `excluded.yml` patterns; node removal; ghost nodes | M15, Minor 4 |
| N12 | Audit by the family that wrote the comparisons; fixes before the freeze change comparisons | audit by another family on a sample; fixes go through `prefreeze_changes.yml` |
| N13 | Failed gates filed as "not validated"; contradiction with G1b | B4, Minor 3 |
| N14 | Power level unstated; hand relabels | M7 |
| N15 | The readout invents the state mapping; campaign pass rules re-implemented; fixes after results | B4, B2, M14 |
| N16 | `definition` and `external` rulings exempt; stale signature (F31) | M8 |
| N17 | Signature upgrades a convention against `graph.yml`'s own rule | M8 |

## Efficiency and scale

- Cut or defer with no loss of rigour: H4b full history (report since e6bca5b8); H10 bulk (after VR-1); H12
  (unsigned is an honest state; reuse `trust/signoffs.yml` from review/integration later); H8a verdict changes
  (record only); C3's diagnosis and H9's thresholds (already registered, B1); the `tierc` leg (empty); P5's
  mutation, sweep and clean-room scripts (move to GitHub, M2); H6b's custom format work.
- Merge: C1, C2, C3 and the confirm block into one "campaign port"; H11 into H3; P2 into C7 (one script owns
  provenance); H6a and H6c (same files).
- Under-sized: H6a (M, but it carries a `trust.py` fork 1037 commits old); H1 (M with standard review, yet it
  defines the claim); P5 if it must build a full test image; C7 (L, and the only package that must be right
  the first time on real data).
- Over-sized or mis-assigned: H4a as Neon xhigh L (a diff classifier); the coordinator as author of code-level
  fixtures; Sonnet drafting the #328 rulings against D9.
- A week by about 30 sessions is proportionate only if the record is meant to be the paper's. For the batch
  in three days: day 1, K0, P0, R6 and G0/G6; port the registered campaign designs with freeze-derived seeds;
  rebase #280 with skip reasons; shard by a file list and concatenate evidence (`check_evidence_pin` and
  `trust.py` already accept several run headers); port the legacy runner and a small generator limited to
  sign, factor, degree/radian and conjugate on mathematics-only nodes; the seed hook. Day 2, rehearsal on a
  branch and `--smoke` on OzSTAR, the change-freeze diff read by a second family, freeze. Day 3, the batch:
  GitHub (suite at `T` and at the tag, mutation matrix, sweep matrix) and OzSTAR (campaigns, two blocks);
  readout is `trust.py` on the merged evidence, the pin check and three tables. Deferred to VR-1.1: grades,
  completeness beyond a report, clean room, roots-seen, fairness audit, sign-offs.
- Likely to go wrong first, in order: a Gemini quota stop mid-week; P1 stuck in review while everything
  waits; the mutation leg overrunning its limits; SBC v2 failing its health gate again; the readout crashing
  on the first real artefacts; inode quota at submission.

## What I checked and found correct

- Commits: `v0.4.2` = 1ef68e71; `git diff --stat v0.4.2 c24a2026 -- src` is one new file, `newton_cg.py`
  (+676); c24a2026..origin/main touches `_grid.py`, `epochs.py`, `grid_fit.py` only; `VIRGIL_REF` in
  `tests.yml:15` is c24a2026.
- Graph and page: 443 nodes, 362 virgil, 81 reference, 9 pipelines; deployed counts 378/30/12/9/8/4/1/1; three
  virgil commits in `trust.json` `runs`.
- No verified virgil node depends on virgil's own CI evidence: 23 nodes carry such checks, none needs them
  for its required roots (`rev/tj2.py`).
- `check_evidence_pin.py` has `--release` and `--expect` and already reads several run headers per file.
- Evidence records store no skip reason (`plugin.py:3632-3644`); `stamp_campaign` skips summaries without
  `criteria_commit` (`plugin.py:63-91`); the three committed summaries lack it.
- A sharded run can reproduce a serial run's evidence: records are keyed by node id, `via` is static per item,
  `conftest.py` already clears JAX caches per module, and the largest file is 24 min.
- About 430 RNG call sites: 438 by grep.
- 342 of 362 virgil nodes resolve to a `def` or `class` at `T` from the node id; every virgil node has `source:`.
- A relabel to `kind="guard"` cannot hide a failure: any bad outcome makes the node failing (`trust.py:584`).
- The legacy mutation harness, its design file and 116 mutants are on `origin/review/integration`, with a
  `--shard` option; `oz/scripts/mutation_v1` holds the cluster job.
- R2's CI numbers (91 and 132 min, 22 of 116 PR runs green, 39 timeouts, 80 runs lost to three tests) match its
  tables; the top ten files hold about 60 % of the time.
- Seven specification checks are named in the handover §1.3 item 1; G2a was answered "Accept all" on 2026-11-16.
- Core-hour arithmetic in section 5 sums to 1374.

## Verdict

1. Do not hand this to a coordinator yet: B1–B4 change what the batch runs and what its record can say.
2. The protocol's weakest point is time, not mechanism: almost every measurement can be rehearsed on the real draws before the freeze (B3, M4).
3. `T` should be decided after one full run at `T` and with the tag run added; today's case for it contains two wrong facts (M1).
4. Moving mutation, sweep and clean room to GitHub, adopting the registered designs, and replacing drift detection by a change freeze removes about a third of the packages and most of Ben's sheet.
5. With those changes and written briefs, an Opus medium session can coordinate it; a three-day minimum version is feasible and listed above.
