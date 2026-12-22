# VR-1: one frozen batch that settles virgil's validation state

Version 3, 2026-12-07. Written by a Fable planning session for an Opus (medium effort) coordinating session.
Version 2 followed two adversarial reviews (`review_fable.md`, and `review_carbon.md` by Gemini Carbon at
High, the highest effort Antigravity offers for that model); section 11 lists what they changed and what
was not accepted. Version 3 follows Ben's first replies (2026-12-07): the target is the `v0.4.2` tag (Q1,
answered); margins are set by what matters scientifically, not as tight as possible (Q2, section 6); the
single-root nodes are handled by kind, not as one population (section 2a); and the mutation campaign is
dropped (Q3, answered the same day). Later on 2026-12-07 Ben accepted every remaining recommendation
("Accept all"): Q2 at the margins of section 6 (1250 draws, no 1875 increase), Q4, Q5 (orbitize
included), Q6 (blind rewrites deferred), Q7 (Opus for the schema read and as fallback second reader), Q8.

Files here: `PLAN.md` (this), `PACKAGES.md` (the work-package specifications and the record schema),
`R1`–`R6` (research reports; R5 is coarse, R6 covers the unmerged branch `origin/review/integration`),
the two reviews.

Naming: reports are `R1`–`R6`; rules are `N1`–`N15`; questions for Ben are `Q1`–`Q8`; packages are
`V00`–`V24`; the two commits under test are `TAG` and `PIN`. Handover-era names (A5, B2, C2, G2a) are used
only when citing `design/trust_graph_handover_2026-11-16.md`.

## 0. Standing rules for the coordinator

- You coordinate. You write briefs from `PACKAGES.md`, read diffs and decide. You do not implement, open
  PRs, push, or watch CI.
- Anything that ends in a PR goes to a Sonnet `pr-worker` session in its own worktree from `origin/main`.
  Never pass `model: opus` to a subagent or session without asking Ben. Waits on jobs and files go to a
  background Haiku agent. Antigravity is used only where `PACKAGES.md` marks it.
- No polling of PRs or CI (`~/.claude/bin/pr-status`, once). Laptop Python through `pyquick` or `pyslot`.
  No local full suites. Agents never ssh to OzSTAR; Ben submits; status is in `~/data/ozstar_status.txt`.
- The main checkout `~/code/virgil-validation` is on a stale branch with other sessions' untracked work.
  Do not clean it or switch its branch.
- `AGENTS.md` binds every worker. Every brief carries the worker rules at the end of `PACKAGES.md`.
- Ben merges. A merge by Ben is the only sign-off this plan uses (main has no sign-off machinery, by his
  decision, commit c608a5e).
- Ownership is not yours until Ben says so (Q8). The 0.4.3 plan currently gives vv and `ozstar_scripts`
  to the paper coordinator (`virgil/design/coordinator_plan_0.4.3.local.md:67`).

## 1. Where things stand

| Fact | Value | Source |
|---|---|---|
| `TAG` | `v0.4.2` = `1ef68e71`, what PyPI ships; virgil's own full tier was green there | R3 |
| `PIN` | `c24a2026`, vv's CI pin: `TAG` plus one new file, `newton_cg.py`; virgil's own CI was red there (run 47620653205) | R3, review M1 |
| virgil main | `558e958c`: `PIN` plus #806 (GPU-only budgets) | R3 |
| Trust graph | 443 nodes (362 virgil, 81 reference), 9 pipelines | R1 |
| Deployed verdicts | 378 verified, 30 relies, 12 unchecked, 9 bug, 8 partly, 4 convention, 1 failing, 1 relies-unverified; the page mixes three virgil commits | R1 |
| Committed evidence | tier A at `TAG`, plus 10 tier B and 6 tier C rows, spliced from three vv commits on two machines under one header; the slow tier as a whole has never run at `TAG` or `PIN`; skip reasons are stored only for skips at collection | R1, both reviews |
| Campaign evidence | none: the pull, SBC v1 and detection v2 summaries have no `criteria_commit`, so their tests skip; SBC v2's only run is invalid (old argument order, since fixed on main) and its low regime is multimodal; orbitize! never ran | R1, R5, R6 |
| Registered but never run | on `origin/review/integration` (27 commits, never a PR): detection v3, the pull and SBC v2 precision addenda, the SBC v2 addendum, cold-start pull, real-data parity. Detection v3 exists because v2's tail test gave 288 against 240 expected (p = 0.006) inside a Holm family of eleven | R6 |
| Real-data pipelines | orbit census FAIL on every arm (2026-11-09), fix moved to 0.4.3; IM Lup gate FAIL on item 6, moved to 0.4.3; M87 stages 2–5 have no driver; contests are judged by eye | R3, R5 |
| CI | one serial job; fast tier 91 min, everything 132 min. The 19 % green rate of the last nine days was mostly two causes now fixed (three tests reading a laptop path; a 90 min cap). The weekly run installs virgil main and is red: three Toeplitz tests (Carbon's reading, to be confirmed in `V01`: vv switched its bridge from `direct` to `auto` without updating its own slow test, so they fail at `PIN` too) and API drift | R2, both reviews |
| Mutation testing | run once (2026-10-18, pre-0.4.1): 116 hand-written mutants, 87 % killed, three must-kill regression mutants survived and were never fixed; Ben then dropped it from the release gate (2624a80); the harness is not on main; none of the ~200 nodes added since was mutated | R1, R6 |
| Mathematics-only nodes | 227 verified virgil nodes rest on mathematics alone, through a reference an agent wrote. They are four different things (section 2a): about 55 records and plumbing with no arithmetic; about 65 textbook formulas; about 25 transforms of a brightness distribution; about 85 procedures that exist only in virgil. 49 of the 227 are records and stages of the orbit pipeline, whose end-to-end gate failed | `classify227.py` on the deployed data, section 2a |
| Open debts | vv#328 (398 audit findings, 73 need a decision), virgil#800, F28 and F33 without a decision, handover packages C2–C6 never done, #277/#279/#280 open and red | R1, R3 |
| Paper | needs counts at one commit with its CI run; today it carries three inconsistent sets. Its own runs used virgil `87fe8b1` and `2539491`, not `PIN` | R4 |

In one sentence: the graph's logic is sound and mostly green, but the green is not pinned to one commit, the
expensive evidence does not exist for 0.4.2, stronger campaign designs sit unrun on a forgotten branch, and
nothing objective says whether a green check could have failed.

## 2. What "fully validated" will mean

The batch produces a **validation release record** (`trust/releases/VR-1/`, drawn as `docs/release/vr1.md`)
for the released version, `TAG`. "Fully validated" is a statement about the record, not about the colour:
nothing in it is unknown, stale, mixed-commit, or decided by whoever wrote the readout. It may report
failures. A plan that promised all-green before the run would be the first cheat.

**States.** The record uses the engine's verdicts and nothing else. The mapping is total, and a test in
`V11` checks it against every verdict string `scripts/trust.py` can emit.

| Engine verdict (`trust.py`) | State in the record |
|---|---|
| ok | verified, with its kind of evidence (below) |
| ok-via, relies-unverified | rests on an unverified or buggy part (named) |
| partly | partly |
| bug, entry has a `decision` | known bug |
| bug, no `decision` | known bug, undecided |
| failing | failing |
| convention | convention from virgil's documentation, unconfirmed |
| unchecked | unchecked |
| node has no code at `TAG` | not in 0.4.2 (its row comes from the `PIN` run and says so) |
| any check skipped outside the allow-list | not run |

Pipelines: validated; **failed gate at `<commit>`, not rerun**; no driver; not run. A failed pre-registered
gate is recorded as a failure, never as "not validated".

**Kind of evidence of a verified node**, computed by the readout from the rules of section 2a, never
declared in a marker: *corroborated* (other people's code, or two or more kinds of root); *from the
definition* (quadrature of the documented brightness, or Fourier identities; nothing shared with virgil's
formula); *cited formula* (the reference cites a paper and equation, or a standard and section);
*procedure* (it does what its documentation says, and nothing outside virgil says the procedure is
right); *structure* (a record or dispatcher with no arithmetic, checked for its fields and round trips).

**Measurements** printed beside each verified node, where they apply (the record prints the
not-applicable counts): the fraction of the node's lines its own checks execute; pass fraction over seeds nobody chose;
roots declared against roots seen running.

**Page 1 of the record carries fixed sentences** (text in `PACKAGES.md`): the commits and the result of
virgil's own CI at each; float64 only; Linux x86-64, CPU, Python 3.12; the lock file hash; N public
callables, M nodes, K excluded by name; that no real-data pipeline is validated; the count of pre-freeze
changes to existing comparisons, of reruns, of post-hoc labels and of red-to-not-red rulings; the open
audit debts (#328) as a number.

## 2a. The 227 single-root nodes, by kind

Agent-written NumPy and SciPy is a sound reference when its author cannot see virgil's implementation.
That condition matters for some of these nodes and is beside the point for most. The list (from the
deployed data; the median node is 44 lines, 27 are ten lines or fewer) sorts into four kinds, and each
gets the cheapest treatment that gives real evidence. The sort is done by a script (`V20`), not by
opinion; the counts below are from a first reading and will move.

| Kind | About | Examples | What is wrong with "verified against mathematics" | Treatment |
|---|---|---|---|---|
| Structure | 55 | `AliasBand`, `NightFlag`, `FitResult`, `Beam`, `joint_data`, `save_record`, `is_tied` | Nothing mathematical is claimed. | Reclassify: the script finds no arithmetic in the node's source. Shape and round-trip checks stand. Out of the single-root count. |
| Textbook formula | 65 | `cvis_uniform_disk`, `LimbDarkenedDisk`, `GaussianRing`, `BlackBody`, `LorentzianLine`, `logmeanexp`, `flux_to_delta_mag`, `fold_masks`, `ncc`, `convolve_beam`, `hessian_matrix` | Low risk, but one agent's transcription. | Match to a human-written implementation (`V22`): a table of regular expressions over node names and docstrings against the callables of installed packages (SciPy, Astropy `modeling` and `convolution`, PMOIRED, oimodeler, eht-imaging's analytic models, scikit-image, scikit-learn). Each match becomes a comparison with the conventions pinned from that package's documentation and a wrong-mapping control: the node is then corroborated by other people's code. No match: a `Source:` citation. |
| Transform of a brightness distribution | 25 | `Cone`, `FlaredDisk`, `TruncatedCone`, `VonMises`, `Gap`, `RadialPowerLaw`, `multipole_disk_cvis`, `Image.model_on_grid` | The visibility formula can be mis-derived in the same way twice. | No second formula at all. One harness (`V25`) runs every component through identities any correct visibility obeys: zero spacing equals total flux, Hermitian symmetry, the shift, similarity and rotation theorems, and agreement with direct quadrature of the documented brightness (vv already does the last for polar disks). Nothing in the harness is specific to an implementation, so there is nothing to copy. |
| Procedure that exists only in virgil | 85 | `search_cell`, `unwrap_cycles`, `epoch_positions`, `linear_flux_grid`, `detection_statistics`, `gain_modes`, `clean`, `l_curve`, `ensemble.combine` | A second implementation can only restate the recipe. It shows the code does what the documentation says, not that the recipe is right. The orbit pipeline is the warning: 49 of its records and stages are in the 227 (38 of them checked from one test file), every one verified, and the pipeline failed its census. | Say so: these are *procedure* nodes. Their real evidence is recovery of a planted truth (the campaigns) and the pipeline gates. A blind rewrite is worth doing only where a node feeds a paper claim, and only under the conditions below. |

**"Cannot see the implementation", as a mechanism.** A rule in a brief is not one. Two that are:

- *Where the author runs.* A reference is written in a session whose machine does not hold virgil's
  source: a cloud session on a small repository of briefs and documentation excerpts, with no network
  route to virgil's repository or wheel. This needs a cloud environment from Ben.
- *A transcript audit.* Every tool call of a worker is logged. A script reads the worker's transcript
  and fails the reference if any call read a path under a virgil checkout or an installed `virgil`
  package, or fetched virgil's repository. The reference then carries `blind: <transcript id>`.
  This works locally, today, for any new reference.

Neither can be applied backwards: most existing references were written by sessions whose transcripts are
gone (the Gemini swarm). That is why the first three kinds are treated in ways that do not depend on
blindness. virgil is also public, so a model may have met an older version in training; the record says so.

## 3. The no-cheating protocol

Each rule has a mechanism. The weakest point of any such protocol is time: whatever can be rehearsed on the
real draws before the freeze can be adapted to. N2 and N6 are the answer to that.

| # | Rule | Mechanism | Package |
|---|---|---|---|
| N1 | One provenance, by content and not by declaration. Each run computes a SHA-256 over the `.py` files of the virgil package it actually imported, and each campaign one over the bytes of the criteria file it loaded; each artefact also names the vv sha, the virgil-vlti sha and its lock hash. No environment variable is trusted for a commit (today `PIN_COMMIT` and `CRITERIA_COMMIT` are). | The readout compares the digests with `git ls-tree` of `TAG` and of `vr1-freeze`, checks each shard file's hash against the workflow's manifest, and lists what it refuses. | V04, V08, V11 |
| N2 | Two tags on main. `vr1-freeze` holds everything that decides a result. `vr1-results` is a descendant whose diff from it only *adds* the summary files named in `freeze.yml` (under `trust/campaigns/*.json` and `trust/releases/VR-1/results/**`); no file present at `vr1-freeze` changes. (Amended 2026-12-08, Ben, from review_schema_opus.md B3: the old `trust/releases/VR-1/**` let `freeze.yml` and `prefreeze_changes.yml` move.) | `git diff --name-status vr1-freeze vr1-results`, checked by the readout (only `A` rows, each named in `freeze.yml`). The readout reads every reference input through `git show vr1-freeze:<path>` and records `meta.inputs: {path: blob_sha}`. Campaign verdicts come only from the tier C tests run at `vr1-results`. | FZ, V11 |
| N3 | A change freeze on existing comparisons. From `35179e7f` to `vr1-freeze`, no existing test, fixture, helper, `src/crosscheck`, bridge, `trust/golden.yml`, criteria file, or `roots:`/`convention:`/`properties:`/`depends:` line changes, whoever makes the change, except hunks listed in `trust/releases/VR-1/prefreeze_changes.yml` with a reason and a second reader. New files, new tests, added nodes and edges, and docstring-only hunks are free. | `scripts/freeze_diff.py` classifies every hunk; a PR check fails on an unlisted one; the list is on page 1; Ben accepts it by merging the freeze PR. | V02 |
| N4 | Criteria are registered before results. | The existing `criteria_commit` scheme. Every criteria edit in the window gets a change-log row, and the row says "changed after seeing a result: yes" unless that campaign has never produced output. | V08 |
| N5 | No rerun because of a value. | Automatic rerun only for `NODE_FAIL`, `BOOT_FAIL`, `PREEMPTED`. A timeout or out-of-memory is a result; it is rerun once with the same seed and a doubled limit, and both are logged. A GitHub shard that printed a pytest summary is final. | V09, V03 |
| N6 | Nothing random is chosen by anyone. Every seed in the batch is `int(sha256(freeze_sha + ':' + x)[:8], 16)`, with x one of `sweep:<k>`, `campaign:<name>`. The freeze sha does not exist until Ben pushes the tag. | The rehearsal uses the literal string `rehearsal` in place of the sha. The readout recomputes every seed. | V05, V07, V08 |
| N7 | A check must be able to fail. | By construction where possible: comparisons against external code, quadrature and identities are numerical, at a stated tolerance, over a grid of inputs. Measured where not: the power column for statistical checks, and for every node the lines of its source that its own checks never execute (untested options are how F26 got through). The 15 survivors of the October mutation run are turned into tests. No mutation campaign (Q3). | V06, V07, V11 |
| N8 | Seeds were not picked. | Every stochastic check reruns under 20 freeze-derived offsets. Rules in section 6. | V05 |
| N9 | A root is claimed only if it ran. | Record only in VR-1: per test, the external packages loaded and the workers launched. The record lists declared-but-unseen roots; verdicts do not change. | V04 |
| N10 | A skip is not a pass. | Skip reasons are stored. A skip outside a frozen allow-list, whose entries carry one of a closed set of categories, makes the node "not run". Release runs must report zero deselected tests. Each node row shows how many of its checks were skipped; page 1 counts the verified nodes that have one, and lists every node for which a skipped check is the only check of a root. | V04, V11 |
| N11 | A restatement is not an independent check. | The kind of evidence of section 2, sorted by script; a procedure node is called a procedure node. | V20, V11 |
| N12 | The graph cannot hide a part. | Every public callable of virgil at `TAG` is a node or is named, one by one, in `trust/excluded.yml` with one of five reasons; every node exists at `TAG` or `PIN`; an import-based report of missing edges. New nodes arrive unchecked. | V10 |
| N13 | Real data is not re-scored. | No real-data pipeline is rerun in VR-1 except `orbitize-posterior` if Ben agrees (Q5). Failed gates are shown as failed. | — |
| N14 | The readout is mechanical and cannot launder. | It implements the mapping of section 2 and nothing else; it takes campaign verdicts from evidence records, not from its own reading of summaries. A fix to it after results exist is a commit touching only `scripts/validation_release.py`, read by a second family, listed on page 1; rows it does not affect must come out byte-identical. | V11 |
| N15 | Every ruling other than `virgil` needs a reproduction, a second reader, and Ben. | That includes `definition`, `external:<package>`, `crosscheck` and infrastructure. The second reader is another model family, or an independent Opus session (Q7). Ben accepts by merging the ledger PR. The record counts these rulings on page 1. | TR |

What the protocol deliberately allows: running everything at `TAG` before the freeze, and adding tests.
Neither can adapt to the batch, because the batch's seed offsets and campaign seeds do not exist yet.

## 4. Questions for Ben

Recommendations first. Q1 and Q3 are answered. Q2 (the margin values) and Q8 block the start; the rest
can follow within a few days.

- **Q1. What is validated: answered, yes.** The record is for `TAG` (`v0.4.2`). Campaigns and the seed
  sweep run at `TAG`. The suite runs at `TAG` and at `PIN`; the `PIN` run supplies only the rows for
  `virgil.newton_cg`, labelled "not in 0.4.2". One job installs `virgil-astro==0.4.2` from PyPI and diffs
  it against the tag.
- **Q2. Adopt the registered designs, with margins Ben sets.** Recommend: VR-1 runs detection v3, the
  pull campaign and SBC v2 as equivalence tests, and cold-start pull, each ported to main's
  criteria-commit scheme. The form matters more than the tightness: a pass must mean "shown calibrated
  to within a stated margin", not "we failed to notice a problem". The margins themselves need not be
  tight (section 6 proposes ±0.2 σ on a bias and ±20 % on an uncertainty); every parameter's estimate is
  published with its interval whatever the verdict. Detection v2 is not rerun. Real-data parity waits
  for VR-2.
- **Q3. Mutation testing: answered, dropped (Ben, 2026-12-07).** No mutant is generated or run in VR-1,
  including the 116 from October. Section 12 gives the reasons. In its place: line coverage of each node
  by its own checks (`V06`), and the 15 survivors of the October run turned into tests (`V07`).
- **Q4. Real-data pipelines.** Recommend the record shows `binary-orbits` and `alma-imlup` as failed gates
  not rerun, `m87-closure-invariants` as no driver, `contest-imaging` as no numeric rule, and reruns none.
- **Q5. `orbitize-posterior`.** It tests `KeplerOrbit` and `PositionData` against orbitize! with matched
  priors, in one process for some hours; you deferred it on 2026-11-09 because of the alias pipeline, which
  it does not use. Recommend including it.
- **Q6. Blind rewrites.** Only for procedure nodes that feed a paper claim, and only with one of the
  two mechanisms of section 2a. Recommend deferring them to VR-1.1 and asking Ben then whether to set up
  a cloud environment. Nothing in VR-1 needs Antigravity; it remains available for large mechanical
  packages if Sonnet capacity runs short.
- **Q7. Opus.** Recommend Opus (high) for two things: reading the record schema before `V11` is built, and
  as second reader of rulings when Gemini quota is out.
- **Q8. Ownership.** Recommend you tell the paper coordinator that this coordinator owns the vv trust and
  validation work and one new directory in `ozstar_scripts` (`scripts/validation_release/`) until VR-1 is
  published; that N3 applies to its vv PRs too; and that VR-1 builds its own image tag and does not touch
  the live `virgil.sif`.

Your time, honestly: about 6 to 9 hours over the two weeks. Answers here (30 min); two dispatches today
(5 min); a decision sheet for F28, F31 and F33 (30 min); about twenty merges, given as blocks (1 h);
image build, upload and smoke submit (30 min); reading the freeze PR (1 h); the batch (30 min); results PR,
tag and dispatch (15 min); rulings after the readout (1 to 3 h, depending on what is red).

## 5. The batch

One freeze, one dispatch on GitHub, one submission on OzSTAR, then a small second dispatch for the
campaign verdicts. Costs marked ~ are estimates; the rehearsal replaces them with measurements.

**GitHub** (`validation-release.yml`, dispatched at `vr1-freeze`; public repository, standard runners):

| Job | What | Shape | Cost ~ |
|---|---|---|---|
| `suite-tag` | every test of tiers A and B, slow and external included, virgil at `TAG` | 8 shards, ≤ 45 min | 5 runner-h |
| `suite-pin` | the same at `PIN` | 8 shards | 5 runner-h |
| `wheel` | PyPI `virgil-astro==0.4.2` against `git archive v0.4.2` | 1 job | minutes |
| `coverage` | the suite once more at `TAG` under line coverage with one context per test | 8 shards | 8 runner-h |
| `sweep` | the stochastic checks under 20 offsets; a second stage gives 40 more offsets to any test with 1 or 2 failures | 20 jobs, then ≤ 10 | 30 runner-h |
| `identities` | the Fourier-identity harness over every component (part of the suite once merged) | in `suite-tag` | — |
| `platform` (extended, report only) | tier A on `macos-latest`; tier A in float32 | 2 jobs | 3 runner-h |
| `merge` | merge evidence, pin, skip and collection-manifest checks; upload (never print) | 1 job | minutes |

About 50 runner-hours, and a few hours of wall time at 20 concurrent jobs.

**OzSTAR** (`scripts/validation_release/submit_all.sh` at the tag, image `virgil-vr1.sif` built from
`TAG` and the lock file; seeds from the freeze sha):

| Job | What | Shape (from the registered designs and job scripts) | Cost ~ |
|---|---|---|---|
| `pull` | calibration of Laplace uncertainties, 6 cells, 1250 draws per cell, equivalence tests at Ben's margins | 60 CPU tasks | 60 core-h |
| `detection` | detection v3: tail equivalence, CPU against GPU | 172 tasks, 27 of them GPU | 80 core-h, 30 GPU-h |
| `sbc` | SBC v2 with addendum, 1280 replicates per regime | array | 20 core-h |
| `coldstart` | cold-start pull, 1625 per cell | 78 tasks | 30 core-h |
| `orbitize` (Q5) | beta Pic b posterior against orbitize! | 1 process | 10 core-h |
| `collect` | stamped summaries, tarred outputs | 1 task, `afterany` | — |

About 200 core-hours and 30 GPU-hours. Outputs come back as one tar per campaign. Submit only when
inode use is under the existing 90 % rule (project `oz440` is at 93 %; `oz453` is at 9 %, and whether
to run there is the first thing `V09` asks Ben) and the paper's chains are not waiting on GPUs.

**Then:** a worker opens the results PR (summaries only), Ben merges it and pushes `vr1-results`, one
small dispatch runs the tier C summary readers there, and `validation_release.py readout` writes the
record on the laptop.

Not in the batch: benchmarks, DSHARP, MPoL (the paper coordinator's), and every real-data pipeline but Q5.

## 6. Statistics, fixed here

- **Campaigns** are equivalence tests with three published outcomes: equivalent, different,
  inconclusive. There is no confirmation run and no second submission.
- **Margins.** Statistics has plenty of variability, and a margin tighter than anything that would change
  a scientific conclusion buys false alarms, not rigour. Proposed for Ben to set, once, before any VR-1
  draw: a pull mean within ±0.2 σ and a pull standard deviation within ±20 %; detection tail-rate ratios
  within the registered factor 1.3; SBC as registered. A bias of 0.2 σ adds 2 % to a parameter's
  root-mean-square error. At these margins the existing 1250 draws per cell are ample (the 90 % interval
  on a mean is ±0.05 σ, on a standard deviation ±3 %), so the addendum's increase to 1875 is not needed.
  Two honesty conditions: the change log of the pull criteria says these margins were chosen after v1's
  result was known (its one marginal parameter, `rim.inc`, has a post hoc bias interval of +0.01 to
  +0.10 σ); and the record prints every parameter's estimated bias and width with intervals, so a real
  but small bias is visible even when it is inside the margin.
- **Seed sweep.** A test enters the sweep if it constructs a random generator. It is *locked* only if a
  script finds that it reads a recorded reference value (`trust/golden.yml` or a recorded file); anything
  else locked needs a row under N3. A swept test is *statistical(α)* if its marker declares `alpha=`,
  otherwise *deterministic*. Flag rule: deterministic, any failure in 20; statistical, exact binomial tail
  P(X ≥ x | 20, α) < 0.01. A test with 1 or 2 failures gets 40 more offsets in the same run; no further
  failure in 60 bounds its rate below 5 %. The record prints each pass fraction with its Clopper–Pearson
  interval and the number of locked tests. The set of test ids must be identical across offsets.
- **Power.** A script computes, for each statistics-root check, the minimum effect it detects at 90 %
  power at its own registered α, and marks as *smoke* any check that cannot see 10 % on a standard
  deviation or 0.1 σ on a mean. In VR-1 this is a column in the record, not a relabel.
- **Sorting the single-root nodes** (`V20`). Structure: the node's source span has no arithmetic
  operator and no call into a numerical library. Textbook formula: a match in the external-equivalents
  table, or a `Source:` citation. Transform: a subclass of virgil's component base class, or a function
  returning complex visibilities of one. Procedure: everything else. The rules are committed before
  the script is run on the graph, and the borderline cases are listed, not argued.
- **Multiplicity.** Each campaign family keeps its registered level. The record states the number of
  families and makes no batch-wide significance claim.

## 7. Order, owners and scale

1. **Today, before any answer:** `V00` (a one-hour PR, then Ben dispatches the existing suite at `TAG` and
   at `PIN`). It yields the real red list, the durations file and the list of tests that need
   `newton_cg`.
2. **On Ben's answers to Q2 and Q8 (Q1 and Q3 are answered):** everything whose files are new starts at once. Sharding (`V03`)
   is a speed-up, not a precondition; CI finishes today in about 91 minutes.
3. **Core** (must be merged before the freeze): `V01`–`V13`. **Extended** (joins the batch only if merged
   by the freeze, otherwise VR-1.1): `V20`–`V24`. The freeze does not wait for the extended track.
4. Rehearsal `RH`, freeze `FZ`, the batch, readout `RO`, triage `TR`, publish `PB`.

At most five PR workers at a time. Files with one owner each in VR-1:

| File | Owner | Note |
|---|---|---|
| `scripts/trust.py` | nobody in VR-1 | coordinator 2's display PRs only; #277 and the handover's C4/C5 wait until after VR-1, because the engine must not change meaning during a validation |
| `src/evidence/plugin.py` | V04 | record fields only |
| `trust/graph.yml` | V10 | takes over the edge additions of #279 |
| `trust/ledger.yml` | append-only: V13, then V01, then V08 | rebase on conflict; V08 reassigns the branch's colliding ids |
| `tests/conftest.py`, `pyproject.toml` | V03, then V05 | new plugins live in new modules |
| existing tests, `src/crosscheck`, bridges | nobody without an N3 row | includes the paper coordinator's PRs |
| `ozstar_scripts/scripts/validation_release/` | V09 | nothing else in that repository |

Scale: 15 core packages (about 19 worker sessions, since V08 is five), 3 extended packages, 2 Haiku
waiters, 1 Opus read if Q7. Core preparation is about five working days with five workers in flight;
the batch under a day; triage two or three. If Ben wants the batch sooner, cut in this order: the
extended track, `V10`'s edge report (keep the public-API count), `V22`'s matches beyond the visibility
models, and sharding (dispatch the serial job instead).

Likely to go wrong first: SBC v2 failing its sampler-health gate again; the
readout crashing on its first real artefacts (hence `RH`); inode quota on submission day; a Gemini quota
stop (nothing in the core depends on Gemini).

Messages: to the paper coordinator when Q8 is answered and at `PB`; to the 0.4.3 coordinator when `V01`
or `TR` produces a `virgil` ruling; to coordinator 2 at `PB` (the paper cites `docs/release/vr1.md`, not
the live Trust page, which keeps mixing commits).

## 8. Reading the result

- The record is the result. Run the readout on the rehearsal artefacts first; on the real ones, a crash
  is fixed under N14.
- A red check is a finding until ruled otherwise under N15.
- Survivors, flagged seeds, unseen roots, smoke-powered checks and inconclusive equivalence tests are
  published as they are. Tests written afterwards count in the next record, against new seeds.
- Fixes to vv after the batch go in an addendum, VR-1.1, with every row labelled post-hoc. VR-1's rows
  are never overwritten.

## 9. The 0.4.3 delta (VR-2)

The same two-tag structure with a new target. Evidence carries over per test, not per node: `V04` records
which virgil files each test imported, and a test's result carries over only if all of them are
byte-identical at the new commit. Everything else reruns with new freeze-derived seeds. Real-data
pipelines and real-data parity enter when their 0.4.3 gates exist.

## 10. What VR-1 will not establish

- No real-data pipeline is validated (one, if Q5).
- float64, Linux, CPU, Python 3.12 only; virgil's default precision is float32 unless the user changes it.
- A node is verified by checks of some of its paths; non-default options may be untested (F26 was one).
- A misconception shared by virgil and vv's reference survives unless an outside package, a definition
  or an identity pins it. Procedure nodes have none of the three.
- Line coverage shows code that was never run, not assertions that are too weak. Documentation and tutorials were not rerun (28 of 34 pages ran clean at
  the release candidate).
- virgil-vlti is required by CI and feeds the calibrated fits, but has no nodes: it is outside the record.
- GPU code paths are exercised only by detection v3's CPU-against-GPU check.
- Gates accepted earlier are listed with their commits and are not rerun (Toeplitz G2, 2026-12-03).
- Performance claims belong to the paper coordinator's benchmark protocol.

## 11. What the reviews changed

From the Fable review (`review_fable.md`), all accepted in version 2 (items about mutants and the clean
room describe that version; version 3 withdrew both, see the end of this section):

- B1: the registered designs on `origin/review/integration` are adopted (Q2, `V08`); a sixth report, R6,
  inventories that branch.
- B2: two tags, and campaign verdicts only from tier C tests at the second (N2).
- B3: every seed derives from the freeze sha; mutants are generated at run time (N6).
- B4: a total mapping from engine verdicts to record states; failed gates are failures (section 2).
- M1: the record is for `TAG`; the suite also runs at `PIN`; a wheel check; transfer is per test.
- M2: mutation, sweep and clean room move to GitHub; OzSTAR carries only campaigns, in its own image.
- M3: kill classes, weighted mutant counts, no equivalence declarations, no `trust.py` change.
- M4: a change freeze replaces drift detection; the #328 bulk and the history audit leave the core.
- M5, M6, M7: the seed rule is replaced; the confirmation rule is withdrawn; power is a computed column.
- M8: no `blocks: false` in VR-1; F31 goes to Ben with today's ledger text; every non-`virgil` ruling
  needs a second reader; no sign-off upgrades a convention.
- M9, M10: roots-seen is record-only; grade defaults to specification; clean-room agreement changes nothing.
- M11, M12, M13, M14, M15: no core package depends on Gemini; sharding no longer gates; ownership is a
  question for Ben; names no longer collide and specifications are in `PACKAGES.md`; the limits of the
  claim are on page 1.

From the Carbon review (`review_carbon.md`). It reached B1, B4, M3, M5–M8 and M15 above independently,
which is the main reason to trust them. Accepted in addition:

- Provenance by content digest, not by declared commit; environment variables are not trusted; shard
  files are hashed (N1). Carbon found that the cluster image runs virgil from a `PYTHONPATH` snapshot, so
  the declared commit would have been empty, and that `sbc_v2.py` never writes `virgil_dirty`.
- Only independent `check` tests can score a mutant kill, slow tests are selected, and the generator
  skips sites inside `raise` statements and messages (N7, `V06`, `V07`).
- Release runs report zero deselected tests; skipped checks are counted per node (N10).
- Corrections of fact in section 1 (the committed evidence, SBC v2, the Toeplitz cause) and to the cost
  table; `virgil_bridge.alma_optim` lacks its edge to `virgil.newton_cg` (`V10`).
- virgil-vlti and GPU paths are named as outside the record; the stale virgil pins in `pyproject.toml`
  extras cannot leak in, because the digest of the imported package is what is checked (`V12`).
- Each clean-room brief carries closed-form limit checks, so a reference can be judged when it is
  written and not days later (`V20`).

Not accepted, with reasons:

- "`gemini-4-neon-xhigh` does not exist": `agy models` lists it (checked 2026-12-07).
- A GPU and float32 run of the suite as a core job: kept as report-only (`V23`); the record states the
  limit instead of half-testing it.
- Clean-room references for every specification-grade node in VR-1: under the default grade that is
  all 227; the registered sample and its escalation stand.
- Cherry-picking the old branch's commits: R6 shows the scripts under them were rewritten since; the
  designs are ported, the code is not merged.

Claims from either review that nobody has reproduced are marked "unconfirmed" where they appear; the
package that touches each one confirms it first (a review is a list of claims, `docs/method/index.md`
principle 6).

Version 3, after Ben's first replies: Q1 is answered (the tag). Section 2a replaces the clean-room random
sample: the 227 single-root nodes are sorted by kind and each kind gets its own treatment. Margins are
Ben's to set and are proposed wider (section 6). The mutation campaign and the generator are withdrawn
(Q3, section 12), which removes the largest cost in the batch.

## 12. Mutation testing: why it was proposed, and why not now

Why it was in version 2: it was the one measurement nobody could declare for themselves. A marker can say
`roots=["mathematics"]`; only breaking virgil and watching the check fail shows the check has teeth. Both
reviewers leaned on it for the 227.

What the record shows of October (this session did not see the iteration itself): 116 hand-written
mutants; any survivor demoted its node on the Trust page; survivors needed either a new test or an
equivalence argument with a sign-off; every new test meant another run against a 21-minute baseline;
three "must-kill" mutants never were killed; the gate was dropped eleven days after it was registered.
The loop is built into mutation testing whenever a survivor obliges someone to act.

Version 2 tried to cut the loop (generated once at run time, no equivalence rulings, report only, later
tests do not count). On reflection that moves the mess instead of removing it:

- Machine-made mutants survive often for reasons that are not gaps (equivalent code, untested but
  unreachable branches). The record would carry a long survivor list that reads as failure, invites the
  same iteration after publication, and gives a referee a number without a meaning.
- Eight mutants per node says little about any one node, and it was the largest cost in the batch
  (250–600 runner-hours, two large packages).
- The question it answered is answered more directly by section 2a. A comparison against PMOIRED or a
  quadrature at 1e-8 over a grid of inputs plainly fails under a sign or factor error. For statistical
  checks the power column says what they can detect. What remains is code no check executes, and line
  coverage shows that deterministically, in one run, with nothing to argue about.

What is kept from October: its 15 survivors are real, specific gaps, mostly in OIFITS reading, `OIData`
unit and square-root handling, and image orientation, which everything else stands on. `V07` turns each
into a test before the freeze.
