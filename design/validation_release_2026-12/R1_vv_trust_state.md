# R1: virgil-validation trust-graph state (read-only research, 2026-12-07)

Sources: vv origin/main 35179e7 snapshot (`vv-main/`), deployed `assets/trust.json` (downloaded to
`/private/tmp/claude-501/s/927405356091/scratchpad/trust.json`, 2.27 MB, site last-modified 2026-12-07 05:21 GMT), `gh pr list`,
`pr-status`, `git log origin/main`, `git ls-remote` on virgil tags, and read-only `git` in `~/code/virgil` for commit distances.
Nothing edited, no pytest run.

## 0. Headline facts

- virgil v0.4.2 tag = `1ef68e715b90` (`refs/tags/v0.4.2^{}`; annotated tag object 5df1f1e5). That is the "frozen RC".
- Committed evidence (`trust/evidence/latest.jsonl`, `virgil.jsonl`) is pinned to 1ef68e71 (= v0.4.2), dated 2026-12-03, per `trust/evidence/NOTES.md`.
- The CI pin `VIRGIL_REF` is now `c24a2026` (virgil main, merge of virgil#813, 2026-12-06): 19 commits past v0.4.2, and `git diff --stat 1ef68e71 c24a2026 -- src` is ONE file, a new `src/virgil/newton_cg.py` (+676 lines). So src differs from v0.4.2 only by an added module.
- The deployed Trust page (35179e7 build) mixes three virgil commits (see section 1): push run at c24a2026, weekly run at main 558e958c (25 commits past v0.4.2; src diff = newton_cg.py + small edits to `_grid.py`, `epochs.py`, `grid_fit.py`), and virgil's own CI at 6495179a (11 commits past; src diff = newton_cg.py only).
- The latest weekly run (run 47740060562, 2026-12-07 03:06Z, vv 35179e7, virgil main 558e958c) concluded FAILURE: 3 Toeplitz tests in `tests/test_alma_chi2_toeplitz.py` fail (node `virgil_bridge.alma` = "failing"). The push run on main at c24a2026 succeeded.

## 1. The graph

Deployed trust.json (built 2026-12-07; `docs.yml` writes `docs/assets/trust.json` via `scripts/trust.py --strict-provenance`; evidence from CI only):

| Run in the page | date | runner | virgil commit |
|---|---|---|---|
| newest push on main (run 47727194520) | 2026-12-07 01:11Z | github-actions | c24a2026f599 |
| newest weekly (run 47740060562) | 2026-12-07 03:08Z | github-actions | 558e958cf451 (virgil main) |
| virgil's own CI (virgil run 47606986032) | 2026-12-07 05:19Z (ingest) | virgil-ci | 6495179a0172 |

Nodes: 443 in `trust/graph.yml` and in trust.json. 362 are `virgil.*` nodes; 81 are reference/bridge/external nodes (layer `references`: crosscheck.*, virgil_bridge.*, external_bridge.*, and the packages mpol, basis, pmoired, orbitize, candid, fouriever, ehtim, frank, visr, frap, oimodeler, evidence).

Layers (all nodes): references 81, inference 79, models 73, imaging 65, orbits 65, likelihood 43, data 22, priors 15.

Verdict counts (deployed): verified 378, relies 30, unchecked 12, partly 8, bug 9, convention 4, failing 1, relies-unverified 1. Total 443. No "stale" verdict; 3 nodes flagged `changed` (code changed since evidence): `virgil.pipeline.BinaryPipeline`, `virgil.detection.detection_statistics`, `virgil.detection.injection_recovery`. No grades exist (grep "grade" in `scripts/trust.py`: none; handover C2 not done).

Verdict by layer (non-verified only): imaging relies 12 / unchecked 2; references unchecked 10 / partly 8 / relies 7 / failing 1 / relies-unverified 1; likelihood relies 7 / bug 2; orbits bug 4 / relies 2; inference relies 2 / bug 2; models convention 4; data bug 1. Verified: inference 75, models 69, orbits 59, references 54, imaging 51, likelihood 34, data 21, priors 15.

`roots:` requirement (graph.yml): 431 nodes need 1 strong root (default), 12 need 2: read_oifits, ModulatedGaussianRim, BinaryModelCartesian, ArchimedeanSpiral, smeared_model, OIData.cp_noise, grid_fit.likelihood_grid, models.Harmonics, limits.nsigma, limits.absil_limits, orbits.KeplerOrbit, orbits.RVData.

`convention:` (graph.yml, 8 entries; 4 nodes currently show verdict "convention"): ModulatedGaussianRim [modulation_sense], GaussianArc [orientation], Rotated [rotation_sense], GravityDarkenedStar [pole_pa], FlaredDisk{Gaussian,HG,PowerLaw} [near_side], ArchimedeanSpiral [winding_sense]. The deployed verdict "convention" nodes are the three FlaredDisk nodes (near_side, ledger D24) and ArchimedeanSpiral (winding_sense, D26).

`properties:` (13 nodes): ModulatedGaussianRim {profile 2, modulation_sense 1}; ArchimedeanSpiral {blur_projection 2, plume_geometry 1, render_fourier 1}; radio.ComplexVisData.read_ms {conjugation 1}; OIData.cp_noise {correlation 2, calibration 1}; tempering.estimate_factors {variance_ratio 1, fallback_rules 1}; mode_search.distinct_modes {two_sided_dedup 1}; mode_search.importance_evidence {is_estimator 1, ess_floor 1}; detection.injection_recovery {statistics_only_path 1}; scenes.spiral {arm_cross_section 1}; imaging.image_field {field_clipping 1}; orbits.KeplerOrbit {sky_position 2}; orbits.PositionData {likelihood 1, calibration 1}; orbits.RVData {rv_curve 2}.

Pipelines (9; steps from graph.yml/trust.json; status deployed):

| pipeline | data | status | steps |
|---|---|---|---|
| synthetic-vlti-fit | sim | validated (5 checks) | read_oifits, OIData, models.System, likelihood.whitened_residuals, fitting.fit, inference.laplace_cov |
| dlux-masking-fit | sim | validated (4) | read_oifits, OIData, System, fitting.fit, laplace_cov |
| pmoired-identical-fits | sim | validated (6) | read_oifits, OIData, BinaryModelCartesian, fit, laplace_cov |
| rml-imaging | sim | validated (2) | OIData, models.Image, imaging.TSV, fit |
| contest-imaging | real | running (0 checks) | read_oifits, OIData, Image, imaging.TSV, imaging.MaxEntropy, imaging.l_curve, fit |
| binary-orbits | real | running (0 checks) | read_oifits, OIData, BinaryModelCartesian, grid_fit.likelihood_grid, fit, laplace_cov, limits.absil_limits, epochs.epoch_positions, epochs.rank_orbits, models.OrbitalBinary |
| orbitize-posterior | real | not run (1 check, tier C, skipped) | orbits.PositionData, orbits.KeplerOrbit |
| alma-imlup | real | failing; unverified steps: radio.ComplexVisData.read_ms/.model/.term, radio.primary_beam, radio.dartboard_folds | read_ms, ComplexVisData.model, .term, primary_beam, dartboard_folds, Image, fit |
| m87-closure-invariants | real | running; unverified step: metrics.ring_features | metrics.ring_features |

Note: "running" for contest-imaging and binary-orbits means state declared `running` with zero checks; i.e. these two real-data pipelines have no evidence on the page.

### Every NOT verified node (65 of 443), grouped by reason

A. Bug finding open (9): 
- F28 (docstring omits night_length floor): `virgil.aliases.period_window`, `virgil.aliases.period_cut`.
- F27 (Laplace error at clip boundary): `virgil.orbit_cells.outlier_log_density`.
- F36 (position_cells jitter=None NaN): `virgil.orbit_cells.position_cells` (also blocked via F27).
- F26 (ClosureOffsets scale_penalty): `virgil.gains.closure_offsets`, `virgil.gains.ClosureOffsets`.
- F31 (kkt_report sqrt deadband): `virgil.fitting.kkt_report`.
- F33 (read_ms refuses Stokes-I MS): `virgil.radio.ComplexVisData.read_ms` (3 skipped checks too).
- F34 (log_evidence on ComplexVisData): `virgil.imaging.log_evidence`.

That is exactly the 9 "bug" verdict nodes: period_window, period_cut, outlier_log_density, position_cells, closure_offsets, ClosureOffsets, kkt_report, read_ms, log_evidence.

B. Relies on a bug node (10 nodes): `virgil.aliases.fit_orbit_aliases`, `virgil.pipeline.OrbitPipeline` (on F28); `virgil.radio.fit_staged_nuisances`, `virgil.radio.StagedFit` (on F31 kkt_report and virgil_bridge.alma failing); `virgil.ensemble.GPFit`, `EvidenceGrid`, `evidence_grid`, `gp_members`, `run_group`, `ensemble` (6, on F34 log_evidence).

C. Relies on `virgil_bridge.alma` which is "failing" (3 Toeplitz tests failed on the weekly at virgil main 558e958c; 14 virgil nodes + 8 bridge nodes): `radio_clean.fit_beam`, `.restore`, `.clean`, `.RadioCleanResult`; `radio.CalibrationNuisance`; `_antenna_gains.marginal`; `radio.ComplexVisData.model`, `.term`, `.chi2_by_ddid`; `radio.primary_beam`; `radio.dartboard_folds`; `fitting.gauss_newton_diag`; `radio_toeplitz.ToeplitzVisData`; plus references `virgil_bridge.alma` (failing), `alma_start`, `alma_gp`, `alma_synth`, `alma_replica`, `alma_lambda`, `alma_lambda_report`, `crosscheck.alma_clean` (relies), `alma_gp_fit`, `alma_optim`, `alma_certify`, `virgil_bridge.m87_fit` (unchecked).

D. Unchecked (no evidence; 12): `virgil.newton_cg` (new module, no test marker; changed=None), `virgil.metrics.ring_features` (4 skipped: not in v0.4.2 and campaign stale), references `external_bridge.m87_worker`, `virgil_bridge.m87`, `virgil_bridge.m87_fit`, `external_bridge.basis_worker`, `external_bridge.basis_bridge`, `external_bridge.m87_casa_worker`, `virgil_bridge.alma_gp_fit`, `virgil_bridge.alma_optim`, `virgil_bridge.alma_certify`, `basis`; plus `crosscheck.ring_extraction` = relies-unverified (on unchecked virgil_bridge.m87).

E. Convention not confirmed by other people's code (4): `FlaredDiskGaussian`, `FlaredDiskHG`, `FlaredDiskPowerLaw` (near_side, D24), `ArchimedeanSpiral` (winding_sense, D26).

F. Upstream/package "partly" (8; reference packages with open to-raise upstream findings): `pmoired` (P1,P2,P3), `orbitize` (P7), `candid` (P4), `fouriever` (P5,P8), `ehtim` (P6), `visr` (P10), `oimodeler` (P9,P13,P14), `mpol` (P11). (`basis` P15 is unchecked.)

G. Staleness: no node is "stale"; 3 are "changed" (but still verified): BinaryPipeline, detection_statistics, injection_recovery.

## 2. Ledger (`trust/ledger.yml`, 79 entries, no duplicate ids)

Status counts: fixed 27, documented 27 (closed = 54), open 11, to-raise 13, raised 1. Rulings among all 79: see below.

OPEN (11) and whether they block (blocking = node verdict becomes `bug`/`convention` on the page; release criterion 3 requires a `decision` for open `kind: bug` virgil findings):

| id | ruling | node(s) | gist | decision | blocks node? |
|---|---|---|---|---|---|
| F26 | virgil, kind bug | gains.ClosureOffsets, closure_offsets | scale_penalty=True scales periodic wrap-penalty rows by unprojected hypot, 4-telescope left-null mode shifts loglike +0.025 nats | accepted (definitional) for 0.4.2, Ben 2026-12-02; revisit 0.4.3 (virgil#795/#796) | yes (bug) |
| F27 | virgil, numerics | orbit_cells.outlier_log_density | Laplace approximation error +3..+6 nats at clipped boundary | wording confirmed 2026-11-16, change undecided | yes (bug) |
| F28 | virgil, documentation | aliases.period_window, period_cut | docstrings omit night_length floor | NONE | yes (bug); also makes fit_orbit_aliases/OrbitPipeline "relies" |
| F31 | virgil, kind bug | fitting.kkt_report | sqrt dark-pixel deadband scaled by sqrt(f_peak/f_i)>1000, certifies converged | accepted for 0.4.2, not fixed, moves to 0.4.3 | yes (bug); staged-fit nodes relies |
| F33 | virgil, missing feature | radio.ComplexVisData.read_ms | refuses Stokes-I-only MS | NONE | yes (bug); alma-imlup pipeline unverified |
| F34 | virgil, missing feature | imaging.log_evidence | crashes on ComplexVisData (AttributeError n_residuals) | found in vv#315; Ben final call at merge | yes (bug); 6 ensemble nodes relies |
| F36 | virgil, kind bug | orbit_cells.position_cells | jitter=None on zero-scatter circular scene flags every cell, NaN jitter | accepted for 0.4.2 with known-issue note, Ben 2026-12-02; fix 0.4.3 | yes (bug) |
| D13 | definition | mpol | CORRECTED_DATA vs DATA column choice | none | no |
| D15 | definition | epochs.rank_orbits | Gl 229 night 2024-12-19 left out of orbit fits (post-result exclusion; agreement conditional on it) | none | no (no evidence tests) |
| D24 | definition | FlaredDisk x3 | near_side convention, awaits other-people check | Ben 2026-11-16 G1a | yes (convention) |
| D26 | definition | ArchimedeanSpiral | winding sense on sky awaits other-people check | split, Ben 2026-11-16 G1c | yes (convention) |

TO-RAISE (13, upstream, not blocking virgil): P1-P4, P6-P11, P13-P15 (PMOIRED P1-3, CANDID P4, eht-imaging P6, orbitize P7, fouriever P8, oimodeler P9/P13/P14, vis-r P10, MPoL P11, BASIS P15). RAISED (1): P5 fouriever.

Strict xfail tests in `tests/` (static AST count): 20 functions: 7 `finding` (F26, F27, F28, F31, F33, F34, F36) and 13 `upstream` (P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P13, P14, P15). In the deployed evidence: 7 `finding` xfailed + 14 `upstream` xfailed (some parametrised, P3 x2).

Release criterion 3 (docs/method/index.md:368-383): no ledger `virgil` finding with kind beginning "bug" open without a recorded decision. Open `bug`-kind entries: F26, F31, F36 (all have decisions); F33, F34, F27, F28 have other kinds. F28 and F33 have no decision (not `bug`-kind so not gated by criterion 3 as written, but criterion 5 requires "no node with a known bug" or release notes say which remain).

## 3. not_covered, campaigns, evidence

### `trust/not_covered.md` gist (22 lines)
Outside the graph: (1) harmonix's maps (only the virgil wrapper checked); (2) AMIGO DISCO mode bases (no text, bare bullet); (3) coarse-to-fine uv cut (innovation register B4), experimental in virgil, nothing to validate; its published parts are checked (multi-scale CLEAN cold start; three-stage staged fit incl. F29 fixed in virgil#793); (4) non-scientific, CLI, plotting, legacy: virgil.plotting.*, STYLE, virgil.pipeline.cli, deprecated `legacy.oifits_implaneia.*`, static constants/registries (GAIN_GROUPS, OFFSET_GROUPS, KINDS, KKT_TOL, BAND_TOL, ..., NIRISS_AMI_HOLES, VLTI_UTS, SCHEMA, CHECKS), exception classes. Invites an Issue for anything else.

### `trust/campaigns/*`
| file | campaign | stamped virgil commit | criteria_commit | verdict | feeds | test status in evidence |
|---|---|---|---|---|---|---|
| `detection_mc_v2.json` | detection MC v2: 24000 null + 24000 inject + 120000 virgil | 0726734a (version 2) | none (criteria_hash only) | pass: true | detection_statistics, injection_recovery, DetectionMC, gaussian_null (`test_detection_campaign.py`, tier C) | skipped (no criteria_commit, "not gate evidence") |
| `pull_campaign.json` | 60 tasks, 40 tests of pull N(0,1) | 0726734a | none | pass: true | `inference.laplace_cov` (`test_pull_campaign.py`) | skipped |
| `sbc_numpyro_model.json` | SBC, 1000 replicates, 100 tasks, virgil v0.4.0 | 8c51dc56 (v0.4.0, 2026-10-22, job 18989188) | none | pass: true | `likelihood.numpyro_model` (`test_sbc_numpyro.py`, `test_sbc_v2.py`) | skipped; Ben waived rerun for 0.4.1 (docs/method/index.md:391) |
| `m87_stage1.json` | M87* stage 1 REX three ways | 96631b92 (virgil_version 0.2.0, virgil_dirty false) | e6e4039d | n/a (reference rows) | pipeline m87-closure-invariants, `metrics.ring_features` (`test_m87_rings.py`) | ring_features tests skip: installed virgil lacks the feature (`requires=`); vv 03aa78d4 2026-11-13 |
| `orbits/*.json` (16: 4 collection-id files + 12 `trackb-*`) | gallery orbit-fit summaries; Track B verdicts: SAME-SKY-ORBIT 6 (HD188088, HD210763, HD41255, HD70937, NN Del, o Leo), DIFFERENT 6 (AK For, HD224974, HD9312, kappa Vel, LL Aqr, V963 Cen) | trackb: e3e1f2d3 (vv 461723bf, 2026-10-20); 647a22a9 (iota Peg/sigma Ori CHARA): c5f2e4f0 (vv ee73d7c9) | none | gallery only, not scored tests | feeds the binary-orbits page/gallery, not a test; the pipeline `binary-orbits` has 0 checks | not evidence |

Git dates (origin/main, `git log -- trust/campaigns`): pull/detection v2 passes 2026-10-06 (cbfb712c); SBC 2026-10-22 (c64f07ae); orbits 2026-10-12..10-20; m87 2026-11-13.
Only ONE `campaign`-marked test exists: `tests/test_orbitize.py::test_beta_pic_posterior_matches_orbitize` (needs `VALIDATION_CAMPAIGNS=1`, orbitize! package + hours CPU, "written but not yet run"). All other tier C tests merely read committed summaries.

Net: no campaign summary on main is gate evidence for 0.4.2 (three lack criteria_commit; M87 is a virgil 0.2.0 run).

### `trust/evidence/NOTES.md` (43 lines) gist
Both files pinned to 1ef68e71 (frozen 0.4.2 RC, virgil#557), `check_evidence_pin.py --release --expect 1ef68e71` passes. `virgil.jsonl`: virgil run 47026886340 (full tier, green on attempt 2; attempt-1 failure was a time-limit trip on x64=0 py3.12 shard 6/9); six x641 shards joined locally; 144 records all passed. `latest.jsonl`: header is the M1 Max "Pro" tier A run (`-m "not slow"`, vv e6bca5b8, 1933 rows), rows replaced per test by MacBook Air runs (4 data-dependent tests; a tier B subset F30/F35/F32(a)/F36 xfail/two jitter tests; docs-link test at 0d3c41f9; F29 tests flipped; m87_rings and campaign_stamp 19 rows at b7079323). Not in evidence: full slow tier (tier B), OzSTAR/campaign tiers (Toeplitz G2 verdict from OzSTAR job 22215780 at virgil 4ac766ed recorded in docs/alma_conventions.md and design/toeplitz_reexam_042.md); M87 stage 1 is main-only (ring_features absent in 0.4.2).

### Headers
`latest.jsonl` header: date 2026-12-03T04:57:18Z, virgil-astro 0.4.2 commit 1ef68e71 (dirty false), virgil-vlti 0.1.0 caf2d480, validation_commit e6bca5b8 (clean), jax 0.12.1, numpy 2.5.5, scipy 1.18.1, dLux 0.15.1, pmoired 26.10.1, astropy 8.0.3, python 3.12.4, arm64 Darwin, CPU backend; external ehtim 1.3.2, mpol 0.3.1, fouriever 0.4.3, orbitize 3.4.0, candid 1.1.0 (c255e908).
`virgil.jsonl` header: date 2026-12-03T04:52:40Z, virgil commit 1ef68e71 (version null), runner virgil-ci, run_url virgil run 47026886340.

Record counts, latest.jsonl (1985 test rows): passed 1950 (check 610, guard 986, reference 223, control 111, regression 10, definition 4); skipped 21 (check A5/B5/C5, control B2, guard A7/B1, reference C1, upstream B1); xfailed 14 (finding 7: 6A+1B; upstream 7A). Zero failures. `virgil.jsonl`: 144 passed, all tier A check.
Skip reasons are NOT stored in the evidence rows (no reason field). Inferred from test code: tier C summary-reading tests (no criteria_commit), data-absent tests (postagb_vlti x5 on this machine, Track B/Zenodo FITS), M87 ring_features (requires), CASA tests (radio_trust_casa x6, alma_radio stride test), P15 BASIS, SBC x2, pull/detection campaigns, test_no_private_ids, test_gate_criteria undefined-names, test_evidence_pin (needs VALIDATION_RELEASE=1), `[companion]` limit tests.

Deployed-page outcomes (2399 unique test ids across nodes): passed 2342, skipped 34, xfailed 20, failed 3 (the three alma Toeplitz tests); source: ours 2268, virgil-ci 131.

## 4. Handover work packages (design/trust_graph_handover_2026-11-16.md section 5)

| WP | status | PR / date |
|---|---|---|
| A1 land #256 (+#252-255) | MERGED | #252,#253,#254,#255 (11-17), #256 (11-17) |
| A2 reference-fixed-point engine fix | MERGED | #266 (11-18; also #267 fix red main) |
| A3 wave 2b (#257-#261) | MERGED | #257,#258,#259,#260,#261 (all 11-18) |
| A4 | unused | |
| A5 swarm tidy | OPEN | #279 "Trust: swarm tidy (A5)", mergeable, CI FAILURE=1 |
| A6 virgil fix/042-validation-bugs | DONE on virgil side (not a vv PR): ledger cites virgil#749, #750, #770, #793; v0.4.2 tagged 1ef68e71; F26/F27/F28/F31/F36 deliberately deferred/accepted. vv #290 (pin bump) CLOSED; #312 "Evidence gate dry run against 0.4.2 RC" MERGED (12-06 mergedAt, earlier work) | |
| B1 | in A2 | #266 |
| B2 run-time via recording | OPEN | #277, CI FAILURE=1 |
| B3 invariant tests | MERGED | #271 (11-23) |
| B4 CI budget (<45 min) | MERGED but target not met | #269 (11-18), #287 (11-23, fast suite cut by 223 tier-B tests); tests.yml:24 comment says PR/push runs are "about 80-90 min" by 2026-12 |
| B5 no silent skips | OPEN | #280 (check_skips.py + allow-list), CI FAILURE=1 |
| C1 roots registry | MERGED | #262 (11-17); #323 (open) renames "Golden values" root class to "Recorded reference values" |
| C2 basis/grade | NOT STARTED (no `grade` in trust.py/trust.json) | |
| C3 dependency completeness report | NOT STARTED (no script, no PR) | |
| C4 `blocks: false` documentation findings | NOT STARTED (no `blocks`/`signed` fields in ledger); F28/F31 handled by `decision` text instead | |
| C5 controls guard test | NOT STARTED (no PR) | |
| C6 mutation testing of new nodes | NOT STARTED; old harness only on remote branches `review/integration`, `review2/precision` (commits 37dd804d, eeaea4f4, 872ae31e; `scripts/mutation.py`, `design/mutation.yml`), not on main | |
| D1 trust_render.py split | MERGED | #270 (11-18) |
| D2 skyline/foundation | MERGED | #276 (11-23) |
| D3 cone panel | MERGED | #288 (12-03) |
| D4 roots table | OPEN | #278, CI CANCELLED=1 (no failure) |
| D5 grade encoding | NOT STARTED (needs C2) | |
| D6 (extra) flow "From roots to pipelines" | OPEN | #321 |
| E1-E4 paper figure | NOT STARTED in vv (no `scripts/trust_figure.py`; virgil-paper not checked) | |

Other trust PRs merged: #289 (ignore weekly evidence older than 8 days), #282 (injection_recovery uncertainty=False independent check), the Nov 9 "Trust review A1-A15" series (#224-#240).

ALL 13 open vv PRs (state from `pr-status`; none draft):
- #340 alma_certify: certify a converged iterate whose offsets are unidentified (s4 ladder stuck at w=1e6); mergeable; CI cancelled x4, success x2.
- #323 Trust: rename Golden values root class to Recorded reference values; mergeable.
- #321 Trust page: "From roots to pipelines" interactive flow (D6); mergeable.
- #296 S2 tune: fix read-only lipschitz crash in FISTA; mergeable unknown.
- #285 postagb_imaging --companion/--hole-scale/--geometry/--white (stacked, base claude/postagb-use-vlti); CONFLICTING.
- #280 B5 no silent skips (check_skips.py + allow-list); CI FAILURE=1.
- #279 Trust swarm tidy (A5); CI FAILURE=1.
- #278 Trust page roots table (D4) and via-blocked wording; mergeable.
- #277 B2 record `via` at run time, replace item-level scanner; CI FAILURE=1.
- #274 Post-AGB parametric discs NUTS and injection-recovery checks (stacked on #273 base).
- #272 Post-AGB parametric report stages.
- #265 gp-polar azimuthal cap m<=3, cold logged grid cells, hyperparameter calibration stage.
- #250 Informed fits: move contest recipe into infrastructure.
(CI states are GitHub's mixed "CANCELLED" from superseded runs; read as indeterminate, only FAILURE rows are real.)

## 5. Mutation testing (untracked `/Users/benpope/code/virgil-validation/trust/mutation/`, files dated 2026-10-18)

- Run: `scripts/mutation.py` harness (branches `review/integration` / `review2/precision`, commit 37dd804d "100 virgil mutants pinned to 0c1be69, design registered before any run"; amendment 1 adds regression mutants M101-M116 which must all be killed). `design/mutation.yml` sha 2d1896315815, mutant list sha ceb194a1a9c7. Neither file is on main.
- Virgil pin: `0c1be69c61afc524c21ac327e41329d0ee15ac5d` (a v0.4.0-era commit, pre-0.4.1, not 0.4.2). Suite: tier A (`-m "not slow"`), baseline 21 min 11 s (1286 s): 751 passed, 79 skipped, 3 failed (test_epochs::test_epoch_positions_grid_and_gaps, test_no_private_ids, test_trust_rules::...uncommitted_or_foreign_code); those 3 deselected from every mutant run. Run at 2026-10-18T17:00:12. Per-mutant kill times 5-874 s.
- Result: 116 mutants run (of 116 listed): 99 killed, 15 survived, 0 timeout, 1 errored (M75 RV jitter sqrt), 1 equivalent (M64). Kill rate 87% (99/(99+15)). Regression mutants: 14 of 17 killed (survivors M108, M109, M111 = "a failure of the suite").
- Weakest classes: sqrt_missing 1/4 (33%), deg_rad 3/5, pa_sign 9/12, closure_covariance, closure_sign, flag_ignored, mjd_time_grouping, v_vs_v2 each 2/3.
- Survivors (15) with nodes: M09 read_oifits (OIFITS phase unit default rad vs deg); M10 coverage.vlti_oidata (CP errors rad vs deg); M108 read_oifits (INSNAME fallback); M109 read_oifits + OIData (reversed CP leg); M111 imaging.clean (flux-invariant pixels kept); M27 models.Image / Image.from_model (bilinear +yy North down); M34 coverage.mask_transfer + amigo.load_oi_data (DISCO grid rotation); M61 OIData (arg(V*) conjugate); M69 OIData.cp_noise + likelihood.model_loglike (sigma vs sigma^2 normaliser); M71 OIData (V^2->amplitude no sqrt); M72 OIData (error propagation sqrt); M73 OIData (amp->V^2 factor 2); M83 read_oifits (non-finite not flagged); M91 read_oifits (TIME 86.4 vs 86400); M95 orbits.KeplerOrbit (jaxoplanet omega pi shift). Per-node: OIData 17 mutants/5 survived (71%), read_oifits 18/5 (72%); `virgil.orbits.RVData` 1 mutant errored.
- Coverage limits: all 53 nodes it hit are old nodes (data, models, likelihood basic, orbits basics); none of the ~100+ nodes added by the swarm (imaging, ensemble, radio, orbit_cells, aliases). Is any of it tracked on main? Only a mention in `design/trust_review_2026-11.md` (B8 "Mutation rerun, then strengthen regression pins", lines 298-300; row 10 "Mutation results on node cards? Not yet"). The data are stale (pre-0.4.1, 2026-10-18); AGENTS.md says reproduce first. Handover says `design/mutation.yml` the report cites is "not there".

## 6. Tests (static AST count over `tests/`, vv-main; parametrisation not expanded)

1819 test functions (2399 distinct ids appear in deployed evidence, 1985 in latest.jsonl).
- By `tier=`: A 1558, B 251, C 10.
- By kind: guard 871, check 552, reference 205, control 147, regression 20, upstream 13, finding 7, definition 4.
- Markers: `slow` 250, `external` 132, `float32` 2, `campaign` 1, `x64` 556 (marker records precision), `xfail` 20.
- Tier x marker: A plain 1453; A external 93; A slow 6; A external+slow 5; A float32 1; B slow 206; B slow+external 31; B plain 11; B external 2; B float32+slow 1; C plain 9; C campaign+external+slow 1.
- Mismatch worth noting: 11 tier-A tests are marked `slow` (excluded from PR/push runs, which use `-m "not slow"`), and 13 tier-B tests are NOT marked `slow` (they do run on PRs). Tier is not the PR/weekly selector; `slow` is.
- `campaign` marker: one test, `test_orbitize.py::test_beta_pic_posterior_matches_orbitize:693` (tier C): needs env `VALIDATION_CAMPAIGNS=1` (or `smoke`), orbitize! installed (external env), virgil[orbits] NumPyro NUTS 4x5000, orbitize ptemcee 20 temps x 1000 walkers, hours of CPU on OzSTAR; "written but not yet run".
- Other tier C (9) are summary readers: `test_detection_campaign.py:40`, `test_pull_campaign.py:29`, `test_sbc_numpyro.py:38`, `test_sbc_v2.py:39` (need committed summary with criteria_commit), `test_m87_rings.py:98,110,125` (need `trust/campaigns/m87_stage1.json`; :110 needs virgil.metrics.ring_features), `test_score_2004.py:90,141` (no skipif; contest data).
- `importorskip` calls: 222 total: virgil 165, pmoired 13, jaxoplanet 7, virgil_bridge 5, oimodeler 5, frank 4, frap 4, vis_r 4, optax 3, jax 3, dLux 2, h5py 1, nbformat 1, alma_imlup_maxent 1, virgil_vlti 1, matplotlib 1, numpyro 1, corner 1. (CI sets `VV_REQUIRE_VIRGIL_IMPORTS=1` so a missing virgil module is a collection error, not a skip.)

## 7. `.github/workflows/tests.yml` (workflow name "validation")

Triggers: push to main, pull_request, cron `0 3 * * 1` (weekly Monday 03:00 UTC, installs virgil main and virgil-vlti main), workflow_dispatch.
Jobs:
1. `validate` (ubuntu-latest). timeout-minutes: 360 for schedule/dispatch, 150 for PR/push (comment: PR/push fast tests ~80-90 min on shared runner by 2026-12). Steps: apt libgfortran5/patchelf; uv venv 3.12; install `.[external,polar-disk]` + `virgil-astro[orbits,radio,pipeline] @ git+...virgil@$VIRGIL_REF` + virgil-vlti@$VLTI_REF; casatools 6.7.6.14 manylinux_2_28 patch; cache contest data, fetch contests 2004/2006/2008/2010; `scripts/setup_candid.sh`; `setup_external.sh ehtim mpol fouriever orbitize alma`; generate orbit page; then
   - PR/push: `pytest -m "not slow" -v --durations=60 --evidence evidence.jsonl` (env VV_REQUIRE_VLTI=1, VV_REQUIRE_VIRGIL_IMPORTS=1) with a 1-min memory logger.
   - weekly/dispatch: `pytest -v ... --evidence evidence.jsonl` (everything, incl. slow tier B; tier C skipped without VALIDATION_CAMPAIGNS), then downloads virgil's latest successful main CI evidence artifact (`virgil-evidence-ubuntu-latest-py3.12-x641`) and ingests to `virgil-evidence.jsonl`, checks out virgil history, builds trust.md/trust.json and appends to the job summary.
   - All events: benchmark harness (`benchmarks/paper_performance`: thread pinning, paper rows, IM Lup), memory log, evidence table in job summary, upload artifact `evidence-<event>-<run_id>` (evidence.jsonl, virgil-evidence.jsonl, evidence.md, mem.log, trust.md, trust.json).
   - PR only: "verdict diff against main" (informational, continue-on-error): marker inventory and trust_diff of PR evidence vs main's newest push evidence.
2. `report` (weekly/dispatch only, 90 min): `scripts/report.py --pulls 200` on virgil main, uploads docs/results.md and figures.
`docs.yml` (separate): on push to main, PR (strict), dispatch and after `validation` completes on main: fetches CI evidence (`scripts/fetch_ci_evidence.sh`: newest push + newest weekly, newest outcome per test, weekly older than 8 days ignored per #289), builds trust.json with `--strict-provenance`, deploys Pages.
Other workflows: claude-review.yml, mandate.yml, review-response-label.yml.

`VIRGIL_REF` now: `c24a2026f599aca860de0c486256e3bf1a4774f7` ("virgil main at the merge of virgil#813 ...; descends from the 0.4.2 release candidate 1ef68e7"), `VLTI_REF`: caf2d480 (2026-11-19).
Last changes (git log -G on the line; `-S` only found the first addition 9066603c 2026-10-04):
- 26253aa 2026-12-06 pin c24a2026 (virgil#813)
- 231279b 2026-12-06 pin 6495179a (virgil#812)
- e6bca5b 2026-12-03 frozen 0.4.2 RC 1ef68e71 (full tier green, run 47026886340)
- c34adca 2026-12-03 RC head d1904318
- 866ec4f 2026-12-03 RC head ac5b053a
- 0680dcc 2026-12-03 RC head 4ac766ed
- 658bd8b 2026-12-03 re-pin release-0.4.2 73f66168; close F30/F32, new F35
- f8d8f70 2026-12-02 dry run RC 56d4d98
- (then 0473d06 2026-11-15 pin virgil 0.4.2 dev, a6403ea 2026-11-07)

Is there a check relating the pinned commit to the released tag v0.4.2? NO. `grep 0.4.2` in `.github/workflows` and `scripts/check_evidence_pin.py` finds nothing but the comment on the VIRGIL_REF line. The only release-pin machinery is `check_evidence_pin.py --release --expect <sha>` (one virgil commit in evidence headers, clean tree, campaign records at the same commit) and the tier B test `tests/test_evidence_pin.py` (runs under `VALIDATION_RELEASE=1`; skipped otherwise). Nothing asserts VIRGIL_REF is the tag, an ancestor of it, or has an identical src tree; the PR/push evidence on the page is now measured on c24a2026 (src = v0.4.2 + newton_cg.py), not v0.4.2. Also note weekly runs test virgil main by design, so the page always blends commits.

## 8. Existing "full validation" / release-gate descriptions in the snapshot

- `docs/method/index.md:368-383` "Release gate" (5 items: tier A passes at release commit; all evidence pinned to one commit; no open `bug` ledger finding without decision; Gl 229 no longer a gate; trust page shows no changed/bug/failing/unchecked node for what the release changes, or release notes say which remain). Also :229-242 "One virgil commit per release" and tiers A/B/C table at :360 (A every PR ~2 min, B weekly ~1 h, C before release/on demand, hours on OzSTAR). Says "virgil's release checklist" / `RELEASING.md` in virgil holds the same items. Item 6 of "Order of work" ("Release gate in virgil's release checklist") is not ticked.
- `AGENTS.md` ("Evidence records", "Gate criteria are committed files", "Verifying reviews"): pin rule, `check_evidence_pin.py --release --expect`, campaign provenance, criteria-commit scheme, second-reviewer rule (Ben's 2026-12-03 ruling replaces cross-family requirement with an independent Opus session).
- `design/orbit_gate_042.md`: pre-registered orbit population injection-recovery gate for 0.4.2 (status "pre-registered, awaiting Ben's approval", 2026-10-28), companion `orbit_dehack.md` (absent from design/), plus `orbit_stage4_criteria.yml` (stage 4 alias redesign), `scripts/orbit_population.py`.
- `design/toeplitz_reexam_042.md/.yml` and `toeplitz_acceptance.yml`: Toeplitz chi2 gate G2 (pre-registered; OzSTAR job 22215780).
- `design/detection_v2.md/.yml`, `pull_campaign.yml`, `sbc_v2.yml`, `sbc_addendum.md/.yml`: criteria for the statistical campaigns (the committed summaries predate the criteria-commit scheme).
- `design/radio_trust_criteria.yml` (+ `scripts/check_radio_trust_criteria.py`): roots each radio node must show.
- `design/alma_imlup_gate_criteria.yml`, `m87_replication.md`, `contest_informed_criteria.md`, `oidb_binaries_criteria.md`, `trackb_criteria.md`: pipeline-level gates for ALMA IM Lup, M87*, contests, OiDB/Track B binaries.
- `design/trust_review_2026-11.md`, `trust_review_strategy.md`, `plan_trust_page.md`: review of what "verified" means and the backlog (B8 mutation rerun etc.). Untracked in the working checkout (not on main): `design/trust_graph_handover_2026-11-16.md`, `trust_review_strategy`, `trust_tierA_briefs`, `trust_overnight_summary`.
- `tests/test_gate_criteria.py`, `tests/test_evidence_pin.py`, `tests/test_campaign_stamp.py`, `tests/test_criteria_history.py`: enforcement.
No single "validate virgil fully" runbook exists: the closest are the Release gate list above plus the per-gate criteria files.

## 9. Not determined / caveats

- Which specific tests the weekly 'failure' conclusion comprises beyond the 3 Toeplitz failures in trust.json (didn't open run logs).
- Skip reasons per record (not stored in jsonl); inferred from test code only.
- Whether `RELEASING.md` in virgil lists the gate (not read; instructed to stay in vv).
- virgil-paper figure work (E1-E4) status: not checked (outside vv).
- Per-PR CI details: `pr-status` shows GitHub's mixed CANCELLED/SUCCESS counts; only #277, #279, #280 show real FAILURE.
- Whether the node-level "stale/changed" logic would flag more nodes against v0.4.2 specifically (page measures freshness against virgil-src main, not the tag).
- The "9 bug" list in section 1A: bug-verdict nodes are period_window, period_cut, outlier_log_density, position_cells, closure_offsets, ClosureOffsets, kkt_report, read_ms, log_evidence.
