# Adversarial Review of VR-1 (`PLAN.md`)

Reviewed `design/validation_release_2026-12/PLAN.md` (Draft 1, 2026-12-07) against `R1`–`R5`, `design/trust_graph_handover_2026-11-16.md`, `origin/main` (`35179e7`), `origin/review/integration` (`506359da`), `origin/review2/precision` (`6f80565e`), open PRs `#277`–`#280`, `/Users/benpope/code/virgil` (`v0.4.2`, `c24a2026`, `558e958c`), `/Users/benpope/code/ozstar_scripts` (`main`, `trust-repair-7-jobs`), and `/Users/benpope/code/claude-config/skills/antigravity-worker/SKILL.md`. Statistical claims were checked numerically in `pyquick`.

---

## BLOCKER Findings

### [BLOCKER B1] Provenance & Pinning (`N1`, `N3`, `N15`) Are Trivially Spoofed and Break Inside `virgil.sif`

- **Plan section**: §3 (`N1`, `N3`, `N15`), §5 (`OzSTAR`, `laptop`), §6 (`P2`, `C1`–`C3`, `C7`, `P5`), §8 (`T3`).

- **Evidence checked**: `git show origin/main:src/evidence/meta.py` (lines 66–88, 173–200); `git show origin/main:scripts/pull_campaign.py` (lines 85–98); `git show origin/main:scripts/detection_campaign.py` (lines 92–105); `git show origin/main:scripts/sbc_v2.py` (lines 355–359); `git show origin/main:src/crosscheck/preregistration.py` (lines 31–36); `git show origin/main:scripts/ingest_virgil_evidence.py` (lines 50–84); `git show origin/main:trust/evidence/NOTES.md` (lines 13–36); `git show origin/main:.github/workflows/docs.yml` (lines 46–56); `/Users/benpope/code/ozstar_scripts/scripts/virgil_sif/virgil.def` (lines 28–30).

- **Defect**: Five concrete mechanisms defeat single-commit provenance or crash the cluster batch outright:

  1. **Container provenance crash**: `virgil.def:29` runs `uv pip uninstall virgil-astro` so jobs load `virgil` from a `PYTHONPATH` snapshot. Inside `virgil.sif`, `evidence.meta.virgil_source()` calls `importlib.metadata.distribution("virgil-astro")`, hits `PackageNotFoundError`, and writes `{"commit": None, "url": None}` (omitting `dirty`), which `check_evidence_pin.py --release` refuses.

  2. **`PYTHONPATH` & environment-variable spoofing**: Where `virgil-astro` *is* installed in `.venv`, prepending a modified directory on `PYTHONPATH` changes `import virgil` while `virgil_source()` still reads `.venv`'s clean PEP 610 `direct_url.json` (`dirty: False`). Worse, `pull_campaign.py:85-98` and `detection_campaign.py:92-105` return `virgil_commit() -> os.environ["PIN_COMMIT"]` and `virgil_dirty() -> False` unconditionally whenever `PIN_COMMIT` is set, and `preregistration.py:32-36` blindly trusts `os.environ["CRITERIA_COMMIT"]` outside a git checkout (every `git archive` snapshot on OzSTAR). `ingest_virgil_evidence.py:50` accepts any `--commit SHA` CLI string without checking the XML.

  3. **`sbc_v2.py` omits `virgil_dirty`**: `sbc_v2.py:356` never writes `virgil_dirty` into its summary JSON, so `stamp_campaign` (`src/evidence/plugin.py:80`) unconditionally skips `test_sbc_v2` even after a clean OzSTAR run.

  4. **Row-level JSONL splicing**: `NOTES.md:13-30` shows 0.4.2's `latest.jsonl` was built by splicing test rows from three `vv` commits across two machines under one run header. Header-only checks in `P2`/`C7` cannot detect row replacement or selective omission of failed shards.

  5. **Post-merge overwrite by `docs.yml`**: Merging `T3` to `main` triggers `.github/workflows/docs.yml:46-52`, which runs `fetch_ci_evidence.sh` (blending `main` push + weekly `virgil main` CI) and overwrites `docs/index.md` and `docs/assets/trust.json`.

- **Proposed change**: Compute a runtime SHA-256 tree digest of `Path(virgil.__file__).resolve().parent` (all `.py` files) and of the loaded criteria YAML bytes inside `evidence.meta` and every campaign runner; verify both digests in `C7` (`readout`) against `git ls-tree` of `T` and `vr1-freeze` (banning env-var trust). Add `virgil_dirty` to `sbc_v2.py`, include `virgil_vlti` SHA and `/etc/virgil-sif-freeze.txt` SHA-256 in `N1`'s tuple, sign per-shard/per-task SHA-256 manifests verified against `pytest --collect-only`, and publish VR-1 permanently at `docs/release/vr1/` while pinning `docs.yml` or separating rolling CI from release pages.

---

### [BLOCKER B2] Mutation Testing (`N6`, `H6a`–`H6c`) Counts Smoke Guards as Kills, Skips Tier B, Weakens Survival Rules, and Times Out on OzSTAR

- **Plan section**: §2 (item 1), §3 (`N6`), §5 (`mutation`), §6 (`H6a`, `H6b`, `H6c`).

- **Evidence checked**: `git show origin/review/integration:scripts/mutation.py` (lines 174–217, 287–332); `git show origin/review/integration:scripts/mutation_order.py` (lines 18–45); `git show origin/review/integration:design/mutation.yml` (lines 18–29, 36–48); `/Users/benpope/code/ozstar_scripts/scripts/mutation_v1/README.md` (lines 32–53); `R1` (§5–§6).

- **Defect**:

  1. **Weakened survival threshold**: `design/mutation.yml:25` on `origin/review/integration` demoted a node to `"partly"` if *any* non-equivalent mutant survived (`survived > 0`). `N6` (`PLAN.md:94`) weakens this to *"with mutants and no kill"* (`killed == 0`): killing 1 trivial flux-scaling mutant out of 5 (`20%` kill rate, `4` survivors) passes `N6` unmarked.

  2. **Non-check kills fake test power**: `mutation_order.py:21` deselects only `kind in {"finding", "upstream"}`. If a mutant causes a shape/NaN crash in a `kind="guard"`, `kind="regression"`, or `roots=["self-consistency"]` test, `mutation.py` records `"killed"` even when the node's independent `check` test never noticed the mathematical error.

  3. **Tier-B checks never run**: `mutation.py:196` hardcodes `-m "not slow"`, skipping all 250 `slow` tests (SMC, SVI, dLux masking, radio Toeplitz). Nodes whose `check` tests are `slow` falsely score `0` kills.

  4. **Post-hoc equivalence laundering**: `H6c` allows another Sonnet worker to declare survivors `"equivalent"` in `trust/mutation/equivalent.yml` without numerical proof.

  5. **Cluster budget & missing packages**: `96 tasks x 4 h x 2 cores` (`768 core-h`, misstated as `700 core-h`) budgets ~10 min per mutant across ~2,200 mutants, but each mutant spawns a cold Python/JAX process with a distinct `PYTHONPATH` (`mutation.py:176`), and surviving mutants on base nodes (`OIData`, `fit`) run hundreds of cone tests taking 30–60+ min each. Worse, `virgil.sif` lacks 11 external packages (`candid`, `ehtim`, `mpol`, `fouriever`, `orbitize`, `casatools`, `basis`, `frank`, `vis-r`, `astro-frap`, `oimodeler`) and `virgil-vlti`.

- **Proposed change**: Run cone-targeted tests across tier A *and* tier B, deselecting `kind in {"guard", "regression", "control", "finding", "upstream", "definition"}` and `roots == ["self-consistency"]` so only independent `check`/`reference` assertions can kill. Restore `survived > 0` $\implies$ `"partly (mutant survived)"`. Require `equivalent.yml` entries to pass a 100-input float64 fuzz check (`max |f_mut - f_orig| == 0`) plus Ben's sign-off. Exclude AST mutations inside `raise` guards, run multiple mutants inside one warm-JAX worker process via module reload + shared `$SCRATCH/jax_cache`, and build an external-packages `.sif` overlay for OzSTAR.

---

### [BLOCKER B3] Clean-Room Contamination & Specification Loopholes Defeat `N10` (`H2`, `H7`)

- **Plan section**: §2, §3 (`N10`), §6 (`H2`, `H7`), §7 (item 3).

- **Evidence checked**: `design/trust_graph_handover_2026-11-16.md` (§1.3 item 1, §5 C2); `git show origin/main:trust/graph.yml`; `/Users/benpope/code/virgil` `pyproject.toml:106` (`mkdocstrings`); `/Users/benpope/code/claude-config/skills/antigravity-worker/SKILL.md` (§6 lines 128–131).

- **Defect**:

  1. **Opt-in `specification` label**: `H2` pins only the 7 restatements named in `handover §1.3`; all other ~278 `mathematics`-only nodes default to `verified, single` unless an agent voluntarily tags its own check `basis="specification"`. Claiming `N6` guards `N10` (`PLAN.md:98`) is backwards: an exact formula clone of `virgil` kills `5/5` mutants *more* reliably than an independent physical approximation.

  2. **Docstring recipe leakage into `crosscheck2`**: `H7` (`PLAN.md:208`) gives clean-room workers *"the node's documentation page and the cited formula"*. `virgil`'s documentation pages are built by `mkdocstrings` from `src/virgil/*.py` docstrings, which contain `virgil`'s exact discrete recipes, FFT scalings, tapers, and conventions (the exact source of the `period_window`, `spiral`, and `image_field` restatements in `handover §1.3`). Token-similarity scans against JAX/Equinox source will not flag fresh NumPy reimplementations of the same docstring recipe.

  3. **Filesystem & `.venv` leakage in sparse worktrees**: A sparse git worktree of `vv` hides nothing on Ben's Mac: Antigravity workers have read access to `/Users/benpope/code/virgil`, `/Users/benpope/code/virgil-validation`, and `.venv/lib/python3.12/site-packages/virgil/` (`SKILL.md:128`).

  4. **Premature launch**: §7 item 3 starts `H7` *"as soon as their briefs are written"*, before Wave 1 (`H1`, `A5`, `H2`) determines the complete node list and which nodes are `specification`-grade.

- **Proposed change**: Gate `H7` strictly after Wave 1 (`H1`, `A5`, `H2`). Audit all `mathematics`-only checks in `H2` so any check referencing `virgil`-defined recipes/constants (without an external textbook/paper equation) is forced to `basis="specification"`. Give `H7` workers *only* a sanitized brief (bare function signature, parameter names/units, and the external paper's equation verbatim — never `virgil` docstrings), run `H7` with a container/sandbox or post-hoc transcript audit verifying zero reads outside the sparse worktree (`transcript.jsonl` grep for `virgil` / `crosscheck` / `site-packages`), and classify nodes with no external equation outside `virgil` docs as `verified, specification` regardless of `crosscheck2`.

---

### [BLOCKER B4] Wave 1 `H3` Misuses Stale Gate `G2a` to Unblock Known Code Bug `F31`, Bypassing `N16`

- **Plan section**: §3 (`N16`), §6 (`H3`, line 191).

- **Evidence checked**: `git show origin/main:trust/ledger.yml` (`F31`, `F28`); `R1` (§1A, §2); `R3` (§3 `F31`, §5 `D-I`); `design/trust_graph_handover_2026-11-16.md` (§5 `C4`, lines 366–371).

- **Defect**: `H3` instructs a Sonnet worker to *"Apply `blocks: false` to F28 and F31 with Ben's signature of 2026-11-16 (gate G2a, already answered)."* On `origin/main:trust/ledger.yml`, `F31` (`virgil.fitting.kkt_report` scaling `LinearImage('sqrt')` dark-pixel `want_grow` deadband by $\sqrt{f_{\text{peak}}/f_i} > 1000$, suppressing $>3.8\times 10^4\times$ negative gradients and falsely certifying starved pixels `converged=True`) is `kind: bug (...)`, *not* `kind: documentation`. Furthermore, `virgil#793` (2026-12-02) *already* updated `kkt_report`'s docstring to describe the buggy behaviour while deferring the code fix to 0.4.3 (`I4`). Applying `blocks: false` to `F31` violates handover `C4`'s own guard (*"its pinning test compares a docstring with behaviour"*), turns `kkt_report`, `fit_staged_nuisances`, and `StagedFit` from `bug`/`relies` into `verified`, and hides a known 0.4.2 convergence bug without triggering `N16`.

- **Proposed change**: Restrict `blocks: false` strictly to entries with `kind: documentation` (`F28` only, after verifying `period_window`'s docstring at `T`). Keep `F31` blocking (`status: open`, `blocks: true`) throughout VR-1, and extend `N16` (two model families + Ben's fresh signature) to *every* pre-freeze change in Wave 0–3 (`K1`, `H3`, `H4b`, `C3`) that moves any node or test out of `failing`/`bug`/`relies`.

---

### [BLOCKER B5] `G5` Confirmation Rule, Uncontrolled `orbitize` MCMC Noise, and Unadjusted Suite Tests Break Statistical Validity

- **Plan section**: §4 (`G1b`, `G5`), §5 (`pull`, `detmc`, `sbc`, `orbitize`, `GitHub`), §6 (`C3`, `C4`), §8.

- **Evidence checked**: `git show origin/main:design/pull_campaign.yml`; `git show origin/main:design/sbc_v2.yml`; `git show origin/main:design/detection_v2.yml`; `git show origin/main:tests/test_orbitize.py` (lines 686–745); `git show origin/main:src/external_bridge/orbitize_worker.py` (lines 136–146); `git show origin/review/integration:design/precision_targets.md`; `git show origin/review/integration:design/detection_v3.md`; Monte Carlo verification in `pyquick`.

- **Defect**:

  1. **Inverted hypothesis direction & undefined rules in `G5`**: In `pull`, `sbc_v2`, and `detection_v2`, $H_0$ is *"virgil is calibrated"* and passing means *not rejecting $H_0$*. Re-running *only* failed cells while never re-running passing cells is a one-sided rescue filter: in `pyquick` ($m = 40$, $\alpha_1 = 2.5\times 10^{-4}$), `G5` rescues $64\%$–$90\%$ of $H_0$ rejections ($\alpha_{\text{eff}}$ drops to $2.8\times 10^{-5}$–$7.1\times 10^{-5}$) while rescuing $16\%$–$22\%$ of real $2\sigma$–$2.5\sigma$ miscalibrations, and rewards small $N$ (`min_draws_per_cell = 1000` already has a $20.9\%$ false-pass rate on a $10\%$ SD error). Worse, `G5` leaves four quantities undefined: (a) what a *"cell"* is in `detection_v2` (no cells; 3 coupled pools) and `sbc_v2` (2 `regimes` with 5 correlated rank tests per quantity); (b) what *"confirmation passes"* means ($p_2 > 0.01$ vs $p_2 > \alpha/m$); (c) the *"combined p-value"* formula (two-sided Fisher ignores sign reversals and passes $Z_1 = 3.70, Z_2 = 1.50$ with $p_{\text{Fisher}} = 3.0\times 10^{-4} > 2.5\times 10^{-4}$; pooled $Z$ is undefined for KS/AD/ECDF tests); and (d) non-$p$-value gates (`max_unhealthy_fraction <= 0.05`, `max_nonfinite_fraction <= 0.01`, `bookkeeping`).

  2. **`orbitize-posterior` (`G1b`) fails identical posteriors from Monte Carlo noise**: `test_orbitize.py:709-741` runs `ptemcee` with `20` temperatures $\times$ `1000` walkers and `total_orbits = 2_000_000` (`100` steps/walker after burn-in!) and asserts $\max |\hat{Q}_v - \hat{Q}_o| / \hat{\sigma}_o < 0.15$ across $6 \times 3 = 18$ quantiles with zero MCSE accounting. In `pyquick`, **two identical Gaussian posteriors fail `worst < 0.15` $63.1\%$ of the time** at $\mathrm{ESS}_v = 1000, \mathrm{ESS}_o = 500$ ($95.7\%$ at $\mathrm{ESS}_o = 250$; $11.6\%$ even at $\mathrm{ESS}_v = 2000, \mathrm{ESS}_o = 1000$), and on a skewed $\mathrm{Lognormal}(0.5)$ semi-major axis marginal a *single* 84th-percentile comparison at $\mathrm{ESS}_o = 200$ fails $20.2\%$ of the time.

  3. **Known-flawed `detection_v2` & uncontrolled batch-wide FWER**: `detection_v3.md` on `origin/review/integration` already proved `detection_v2.yml` buries a $p = 0.006$ tail discrepancy inside an 11-test bulk Holm family and confounds CPU vs GPU. Across the full batch (`3` campaigns at $1\%$ each + `10` unadjusted health/nonfinite binomial gates + `orbitize` + ~150–200 unadjusted $2.5\sigma$–$3\sigma$ stochastic suite tests across 115 files), the probability of $\ge 1$ false failure under complete truth exceeds **$50\%$**.

- **Proposed change**: Drop `G5`'s ad-hoc $p$-value pooling and port `origin/review2/precision` + `detection_v3`:

  1. Pair per-campaign Holm miscalibration tests at $\alpha_{\text{camp}} = 0.0025$ (Bonferroni $4 \times 0.0025 = 0.01$ batch-wide across the 4 campaigns) with **two one-sided equivalence tests (TOST)** at $\alpha = 0.05$/side (`precision_targets.md`: $N = 1875$/cell for `pull`, $N = 1280$/regime for `sbc_v2` + `sbc_v2_addendum`, importance-sampled `detection_v3` tail within $\pm \ln 1.3$, joint intersection-union power $\ge 0.86$), yielding `pass`, `fail`, or `inconclusive`.

  2. Replace `G5` with `precision_targets.md`'s pre-registered rule: an `inconclusive` cell/regime or isolated Holm rejection whose point estimate lies strictly inside the equivalence margin triggers *one* full-size rerun on a fixed fresh `seed_base`; **Run 2 alone** must pass both Holm ($\alpha_{\text{camp}}$) and TOST, with both runs published. Non-$p$-value health/nonfinite gates have no rescue unless $k_{\text{bad},1}$ falls within the 99% Clopper–Pearson band of the cap, in which case $k_{\text{bad},2}/N \le p_{\max}$ must hold strictly.

  3. In `C4` (`orbitize_posterior.yml`), require $\mathrm{ESS} \ge 2500$ on both samplers (increasing `orbitize!` walker steps or using `OFTI` for independent draws) and test $|\hat{Q}_v - \hat{Q}_o| \le \sqrt{(0.10\,\hat{\sigma}_o)^2 + z_{0.0025/36}^2 (\mathrm{MCSE}_v^2 + \mathrm{MCSE}_o^2)}$ on sky-plane ephemeris/Thiele–Innes quantiles.

  4. Require stochastic checks inside `validation-release.yml` to use $z \ge 3.89$ ($\alpha_0 \le 10^{-4}$, keeping 200-test suite FWER $\le 2\%$).

---

### [BLOCKER B6] Power-Audit Rule (`N14`, `H9`) Omits Power/$(1-\beta)$ and Disqualifies `pull_campaign` and `sbc_v2`

- **Plan section**: §3 (`N14`), §6 (`H9`, line 210).

- **Evidence checked**: `git show origin/main:design/pull_campaign.yml` (lines 35–43); `git show origin/review/integration:design/precision_targets.md` (lines 51–80); exact power calculations in `pyquick`.

- **Defect**: `H9` sets minimum detectable error (MDE) thresholds of `10 % on an uncertainty, 0.1 σ on a bias` without specifying the required power $(1 - \beta)$ or significance level $\alpha$:

  | Test threshold $\alpha$ | Power $50\%$ ($N_{\text{bias}} / N_{\text{sd}}$) | Power $80\%$ ($N_{\text{bias}} / N_{\text{sd}}$) | Power $90\%$ ($N_{\text{bias}} / N_{\text{sd}}$) |
  | --- | ---: | ---: | ---: |
  | Unadjusted $p = 0.05$ ($z = 1.96$) | $385$ / $193$ | $785$ / $393$ | $1051$ / $526$ |
  | $3\sigma$ band ($z = 3.00$) | $900$ / $450$ | $1476$ / $738$ | $1834$ / $917$ |
  | `pull` Holm $0.01/40$ ($z = 3.66$) | $1342$ / $671$ | $2029$ / $1015$ | $2445$ / $1223$ |
  | `sbc_v2` Holm $0.01/60$ ($z = 3.77$) | $1418$ / $709$ | $2122$ / $1061$ | $2547$ / $1274$ |

  Leaving $(1-\beta, \alpha)$ unpinned lets a worker game `H9` by plugging in $50\%$ power at $p = 0.05$. Conversely, at the repo's own standard ($80\%$–$90\%$ power at the test's actual Holm threshold), **both `pull_campaign` ($N = 1250$, `min_draws = 1000`, 90%-power bias MDE $= 0.14\sigma$ per `pull_campaign.yml:42`) and `sbc_v2` ($N = 1024$, width MDE $\approx 12\%$, bias MDE $\approx 0.14\sigma$ per `precision_targets.md:72`) fail `H9`** and get relabelled `kind="guard"`, stripping the `statistics` root from `laplace_cov` and `numpyro_model`. Furthermore, `H9` defines no MDE metric for non-Gaussian `statistics` checks (FAP tails, KS/AD, SMC $\ln Z$).

- **Proposed change**: Pre-register in `design/power.yml` **80% power evaluated at each check's actual pass/fail threshold $\alpha_{\text{crit}}$**, port `origin/review2/precision` ($N = 1875$/cell for `pull`, $N = 1280$/regime for `sbc_v2`), and set domain-matched MDEs: $10\%$ SD and $0.12\sigma$ bias for Laplace pulls ($N = 1875$ gives $80\%$ power at $z = 3.66$ down to $0.104\sigma$, or set $N = 2050$ for strict $0.10\sigma$), $12\%$ width and $0.15\sigma$ bias for MCMC/SBC, $\le 1.3\times$ FAP rate ratio at $10^{-2}, 10^{-3}$ for detection, and $0.3\text{ nat}$ bias on $\ln Z$.

---

### [BLOCKER B7] `tests/conftest.py` Forces Global `float64`, Leaving `virgil`'s Default `float32` User Path, GPU Paths, Python 3.11/3.13, and PyPI Wheel Untested

- **Plan section**: §1, §2, §4 (`G0`), §5, §10.

- **Evidence checked**: `git show origin/main:tests/conftest.py` (lines 8–22); `git -C /Users/benpope/code/virgil show c24a2026:src/virgil/_precision.py` (lines 1–68); `git -C /Users/benpope/code/virgil show c24a2026:pyproject.toml` (lines 1–65); `R1` (§6 line 199); `R2` (§5 lines 67–69); `R3` (§1 lines 35–37, §4 lines 13–17).

- **Defect**:

  1. **`float32` blind spot (`99.89%` x64)**: `virgil/_precision.py:3` explicitly states *"virgil never enables float64 globally: entry points such as `fit` run inside `run_in`"* — so every forward model, visibility/closure-phase evaluator, prior, and unwrapped helper runs in **`float32` / `complex64`** for default JAX users, and even `in_float64` entry points receive user arrays already rounded to `float32`. Yet `vv`'s `tests/conftest.py:10` sets `jax.config.update("jax_enable_x64", True)` globally at import; only **2 of 1,819 test functions** carry `@pytest.mark.float32` (`R1:199`).

  2. **PyPI wheel vs git commit `T`**: `T = c24a2026` is 19 commits past `v0.4.2` (`1ef68e71`), still declares `version = "0.4.2"` in `pyproject.toml:3`, and is installed from git source or `git archive` across all VR-1 legs. The actual `pip install virgil-astro==0.4.2` PyPI wheel (`1ef68e71`) is never installed or tested (missing wheel file-inclusion bugs, `virgil-pipeline` console entry point, metadata).

  3. **GPU, OS, Python versions, & dependency floors**: VR-1 runs exclusively on Linux x86_64 + Python 3.12 + CPU (except 12 `detmc` `gaussian_null` tasks on GPU), missing GPU-specific code paths (`_grid.py`/`epochs.py` `#806` GPU budgets, `nufftax` CUDA kernels, `ToeplitzVisData` with A100 TF32 vs `highest`), macOS arm64 / Python 3.11 (`#786` LAPACK deadlock), Python 3.13 (currently **5/6 shards red** in `virgil` nightly on `test_ensemble.py:351`, `R2:67`), and `virgil`'s `jax>=0.9.0` floor vs daily-failing `lock-upgrade` (`jax 0.12.0.1` vs `0.12.1`, `R2:68`). Moreover, GitHub Actions (`uv pip install` unpinned latest) and `virgil.sif` run **different JAX/NumPy/SciPy versions** inside the same VR-1 record.

- **Proposed change**: Add (a) one OzSTAR A100 GPU pytest job running all radio, NUFFT, grid, and forward-model checks under both `float64` and default `jax_enable_x64=False` (`float32`), (b) a GitHub shard running forward-model and entry-point checks with global `x64` *off* (`conftest.py` opt-out flag `--default-jax-dtype`) to verify both `float32` stability and `in_float64` promotion, (c) a smoke job installing the published PyPI `virgil-astro==0.4.2` wheel on Python 3.12 and 3.13 (plus macOS arm64) for `v0.4.2` transfer claims, and (d) lock identical dependency versions (`uv.lock` / constraints file) across GitHub Actions and `virgil.sif` (or state explicitly in §2 and `docs/release/vr1.md` that VR-1 validates *only* Linux x86_64, Python 3.12, CPU `float64` at locked versions).

---

### [BLOCKER B8] Plan Rebuilds Five Existing Packages on `origin/review/integration` and `#277`–`#280`, and Merges a 455-Commit-Stale Pre-2FA Cluster Branch

- **Plan section**: §5 (`sbc`, `detmc`), §6 (`P3`, `P5`, `H6a`, `H6c`, `H8`, `H9`, `H12`, `C2`, `C3`).

- **Evidence checked**: `git log --oneline origin/main..origin/review/integration` (27 commits); `git log -p origin/main..pr/280`; `git show pr/277 --stat`; `git show pr/279 --stat`; `git -C /Users/benpope/code/ozstar_scripts rev-list --left-right --count main...trust-repair-7-jobs` (`455 2`); `ls /Users/benpope/code/ozstar_scripts/scripts/`.

- **Defect**:

  1. **Unmerged `origin/review/integration` & `origin/review2/precision` ignored**: `PLAN.md` treats `review/integration` as holding only `mutation.py`, missing that it *already* contains:
     - `C3` (`sbc_v2` failure diagnosis + `design/sbc_v2_addendum.md`/`.yml` + `scripts/sbc_geometry_probe.py`, commit `ac56d87e`);
     - `C2` replacement (`design/detection_v3.md`/`.yml` + `crosscheck.tails`, commits `099b4184`, `82e6e43e`, with `scripts/detection_v3/` already on `ozstar_scripts` `main`);
     - `H9` + `G5` (`design/precision_targets.md`, `scripts/precision_power.py`, `src/crosscheck/precision.py`, commit `6f80565e`);
     - `H6c` + `H12` (`scripts/mutation_order.py`, `scripts/mutation_trust.py`, `trust/signoffs.yml`, commits `37dd804d`, `872ae31e`);
     - `coldstart_pull` (`design/coldstart_pull.yml`, `scripts/coldstart_pull.py`, commit `10bb0392`), which `sbc_v2_addendum.md` requires *before* `sbc_v2` because `sbc_v2` no longer tests multimodal mode-finding.

  2. **Open PRs `#280` and `#277` duplicated/conflicted**: `P3` invents `trust/expected_skips.yml`, conflicting with `#280`'s finished `trust/skip_allowlist.yml` + `scripts/check_skips.py` + `plugin.py` patch. `H8(a)` adds a new runtime import/subprocess recorder to the 3,824-line `src/evidence/plugin.py` while deferring `#277` (`B2`), which *already* hooks `import_module` and `external_bridge._subprocess.run` and cuts `plugin.py` back to ~600 lines.

  3. **Dangerous `P5` merge (`trust-repair-7-jobs`)**: `trust-repair-7-jobs` in `ozstar_scripts` is **455 commits behind `main`** (2026-10-06, before 2FA `bin/oz`, `virgil.sif`, `$SCRATCH` snapshots, and inode guards). Merging it risks clobbering `ozstar_scripts` infrastructure and reintroducing retired per-job conda envs.

- **Proposed change**: Cherry-pick/port the `sbc_v2_addendum`, `detection_v3`, `precision_targets`, `coldstart_pull`, `mutation_*`, and `signoffs.yml` commits from `origin/review/integration` in Wave 1 instead of re-deriving `C2`, `C3`, `H6c`, `H9`, and `H12`. Land rebased `#279`, `#280` (keeping `trust/skip_allowlist.yml`), and `#277` (`B2`) in Wave 1 *before* `H2`/`H8` touch `plugin.py`. In `P5`, never merge `trust-repair-7-jobs`; port only the `pull_campaign` and `sbc_v2` job scripts onto `ozstar_scripts` `main`'s `_template` (`virgil.sif`).

---

### [BLOCKER B9] Silent Allow-Listed Skips (`N9`, `P3`) Still Produce `verified` Verdicts, and OzSTAR `oz440` Inodes (`93%`) Block Submission

- **Plan section**: §3 (`N9`), §5 (lines 167–169), §6 (`P3`, `P5`).

- **Evidence checked**: `git show pr/280:scripts/check_skips.py`; `git show pr/280:trust/skip_allowlist.yml` (lines 31–48); `git show origin/main:scripts/trust.py` (lines 546–596); `/Users/benpope/.gemini/config/skills/ozstar-personal/SKILL.md` (lines 15, 37–43); `R4` (§5 line 101).

- **Defect**:

  1. **`N9` mechanism gap**: `N9` claims *"any skip outside the frozen allow-list makes the node 'not run'"*, but neither `check_skips.py` nor `scripts/trust.py` (`P3` does not even touch `trust.py`) marks a node `"not run"`. Worse, **skips *inside* the allow-list are ignored by `scripts/trust.py:547`**: `#280`'s `skip_allowlist.yml` allow-listed `test_pull_campaign`, `test_detection_campaign`, `test_sbc_v2`, and `test_read_ms_agrees_with_our_reader_on_im_lup_at_stride_1000`, allowing nodes to turn `verified` from a toy tier-A check even when their tier-C or real-MS check skipped! Also, pytest `-m`/`-k` deselections and conditional early `return`s write no `"skipped"` record at all.

  2. **Operational deadlock on `oz440` (`93%` inodes vs `< 85%` rule)**: §5 line 169 forbids submitting the OzSTAR leg until `oz440` inode usage drops from `93%` (~930k/1M files, where it has sat for a month, `R4:101`) to `< 85%` (>80,000 files freed), yet **no package prepares verified `maint/archive_dir.sh` blocks for Ben**, and `oz453` (`9%` inodes, `ozstar-personal:15`, `R4:101`) goes unused.

- **Proposed change**: Run VR-1 OzSTAR scratch/jobs under project `oz453` (`9%` inodes) or add a Wave-0 `maint/inode_report.sh` + `maint/archive_dir.sh` step for Ben (tarring all per-task outputs on `$JOBFS`/`$SCRATCH` so `/fred` receives $\le 20$ `.tar` files total). In `P3`/`C7`, split `skip_allowlist.yml` so `release` mode permits **zero** skips of `kind="check"` tests on `T`-present `virgil.*` nodes; make `C7` (`readout`) cap any node with a skipped `kind="check"` test at `partly`, check `header["invocation"]["deselected"] == 0` in merged release evidence, and ban assertion-free early `return` in `tests/` via AST lint.

---

## MAJOR Findings

### [MAJOR M1] Rule-by-Rule Audit of `N1`–`N17`: Every Rule Has a Concrete Mechanism Bypass

- **Plan section**: §3 (`N1`–`N17`, lines 87–109).

- **Evidence checked**: All files cited in `B1`–`B9` plus `git show origin/main:tests/test_orbitize.py`, `git show origin/main:trust/graph.yml` (lines 17–28), and `git grep -c -E "default_rng|PRNGKey|random\.key" origin/main -- tests/ src/crosscheck/`.

- **Defect & Smallest Fix per Rule (`N1`–`N17`)**:

| Rule | Concrete way to satisfy mechanism while defeating intent | Serious? | Smallest concrete fix |
| --- | --- | --- | --- |
| `N1` | Set `PIN_COMMIT=T` / `CRITERIA_COMMIT` or prepend patched `PYTHONPATH` while `.venv` holds clean `T`; `virgil.sif` yields `commit: None` (`B1`). | **SERIOUS (`B1`)** | Hash imported `virgil.__file__` tree and loaded YAML bytes at runtime; check against `T` and `vr1-freeze` in `readout`. |
| `N2` | Run new tests/references against `T` locally pre-freeze (`PLAN.md:107`) and tune starts/tolerances before first commit (invisible to `N5`); force-move `vr1-freeze` tag; `bin/oz push` sends dirty `ozstar_scripts` working tree, whose SHA is unchecked. | **SERIOUS** | Record dereferenced commit SHAs of both `vv` and `ozstar_scripts` in signed `freeze.yml`; deploy cluster jobs exclusively via `git archive`; forbid running `H7` against `virgil` pre-freeze. |
| `N3` | Edit grid/start/simulator constants in `scripts/sbc_v2.py` or `pull_campaign.py` (`C3`, `PLAN.md:221`), changing `design_hash()` while leaving `design/*.yml` and `criteria_commit` untouched (`changed after seeing a result: no`); inspect `R1` `--smoke` values locally. | **SERIOUS** | Require any change to `design_hash()` after any prior run at any commit to append a `yes` row in the YAML change log and mark the campaign `post-hoc`. |
| `N4` | Incremental checkpoints (`pull`, `sbc_v2`) preserve fast draws and re-draw only timed-out pathological seeds; or rerun `sbatch --array=k` directly outside `submit_all.sh`, bypassing its log (`readout` never checks `sacct`). | **MODERATE** | Write append-only `<task>.attempts.jsonl` on task start before draw 0; `readout` cross-checks attempts against stamped `sacct` `TIMEOUT`/`NODE_FAIL`/`OUT_OF_MEMORY` states. |
| `N5` | Keep assertion literals untouched (`assert err < TOL`) while widening module-level `TOL = 1e-2` (`test_orbitize.py:72`), switching `np.max` $\to$ `np.mean`, softening `1 + abs(y)` denominators, editing `src/virgil_bridge/*`, or citing an unrelated old `Ledger: D1` trailer. | **SERIOUS** | Resolve module/imported constants in `assert_drift`, diff LHS norm/denominator ASTs and `src/virgil_bridge/`, and require `Ledger: <id>` to name an entry listing that exact test nodeid. |
| `N6` | Kill 1 trivial mutant of 5 (`4` survive) to avoid `"unproven check"`; let `guard`/`regression`/`self-consistency` tests score kills; `-m "not slow"` skips tier-B checks; declare survivors `"equivalent"` without fuzzing (`B2`). | **SERIOUS (`B2`)** | Count kills only from `check`/`reference` tests across tiers A+B; flag `survived > 0` as `"partly"`; require 100-point float64 equality fuzzing for `equivalent.yml`. |
| `N7` | Use `RandomState`, `np.random.seed`, `random.Random`, `SeedSequence`, hash seeds (`toeplitz_scenes.py`), module-import-time RNG (`test_orbitize.py:85` `GRID = _grid()`), subprocess workers, known committed offsets, or `seed_locked` (`M2`). | **SERIOUS (`M2`)** | Patch all RNG APIs at `pytest_configure` before collection, forward `VV_SEED_OFFSET` to `_subprocess._env`, derive offsets at `R2` freeze from `SHA256(vr1-freeze)`, and ban `seed_locked` on `statistics` roots. |
| `N8` | `mathematics`/`standards`/`literature`/`statistics` (~85% of checks) have no distinct root package; for `EXTERNAL` roots, call `dlux` optics around our own cloud (`#255`, `handover §1.3`) or call `pmoired` without asserting on its output. | **SERIOUS** | Scope `N8` honestly to `EXTERNAL` roots, and require `external_bridge` / external wrappers to issue a taint/token verified inside `evidence.plugin.record()` on the asserted comparison metric. |
| `N9` | Put skipped real-data/campaign checks on `expected_skips.yml` (`#280`), leaving toy checks to turn the node `verified`; or use `-m`/`-k` deselection or early `if not path.exists(): return` (`B9`). | **SERIOUS (`B9`)** | Permit zero `check` skips on `T`-present nodes in VR-1; cap any node with a skipped `check` at `partly` in `readout`; enforce `deselected == 0` and ban assertion-free `return`. |
| `N10` | Leave ~278 math-only checks unlabelled (`single` by default); feed `mkdocstrings` `virgil` docstrings into `H7` clean room; read `.venv` / `~/code/virgil` from local worktree (`B3`). | **SERIOUS (`B3`)** | Audit all math-only checks for recipe restatement; strip `virgil` docstrings from `H7` briefs; audit `H7` transcripts for out-of-worktree reads. |
| `N11` | Add broad wildcards in `trust/excluded.yml` or waive edges in `H1`; omit `virgil`'s 16 private `src/virgil/_*.py` modules (`_grid.py`, `_closure.py`, etc.) and `virgil_bridge` imports (`alma_optim` $\to$ `newton_cg`) from file-to-node cones (`M5`). | **SERIOUS (`M5`)** | Ban globs outside `plotting.*`/`legacy.*` in `excluded.yml`; trace transitive imports through all `src/virgil/**/*.py` (including `_*.py`) and `via:` bridges in `H1` and `P2`. |
| `N12` | `H8(b)` writes a prose file `external_fairness.md` with no schema or gate in `trust.py`/`readout`; unfair checks (e.g. `virgil` evaluator on both arms, mismatched solver tolerances, unpinned `dLux>=0.15`) still grant `corroborated`. | **SERIOUS** | Replace `external_fairness.md` with schema-checked `external_fairness.yml` read by `C7`: any check failing a fairness boolean is downgraded to `weak` until fixed/ledgered. |
| `N13` | Skipping 4 real-data *pipelines* leaves real/informed tests in `tests/` (`test_contest_informed.py`, `test_oidb_fits.py`) active on nodes; `G1b` (`test_orbitize.py:735`) folds raw $(\omega, \Omega)$ at $180^\circ$ instead of sky-plane comparison. | **MODERATE** | Guard in `H8` that no informed-start test has `kind="check"` on a `virgil.*` node; evaluate `orbitize-posterior` on sky-plane / Thiele–Innes quantiles. |
| `N14` | Leave power $(1-\beta)$ and $\alpha$ unstated in `H9`, letting an agent plug in $50\%$ power at $p = 0.05$ (`B6`); or invent arbitrary MDEs for KS/AD/`ln Z` checks. | **SERIOUS (`B6`)** | Fix $80\%$ power at $\alpha_{\text{crit}}$ in `design/power.yml` before Wave 2 and adopt `origin/review2/precision` sample sizes and domain-specific MDEs. |
| `N15` | Splice `evidence.jsonl` rows before `readout` (`NOTES.md:13-30`) or let `docs.yml` overwrite the deployed Trust page immediately after `T3` merges (`B1`). | **SERIOUS (`B1`)** | Require signed shard/task SHA-256 manifests in `readout` and isolate `docs/release/vr1/` from `docs.yml`'s rolling CI build. |
| `N16` | Turn reds/bugs green *pre-freeze* in `K1`, `H3` (`F31`!), `H4b`, and `C3` with single Sonnet workers; fall back to same-family Opus (`G3`) in `T2` once the 41% Gemini quota is spent by `H4a`/`H6b`/`H7` (`B4`, `M7`). | **SERIOUS (`B4`)** | Apply `N16` to all pre-freeze red-to-not-red changes; drop `F31` from `H3`; reserve $\ge 15\%$ Gemini quota strictly for `R2` and `T2`. |
| `N17` | `H12`'s "one-sitting" sign-off upgrades on-sky conventions (`D24` `FlaredDisk`, `D26` `ArchimedeanSpiral`) to `verified` without external code/literature, violating `trust/graph.yml:17-26` and Ben's 2026-11-16 `G1a` ruling; `H12` forgets `scripts/trust.py`. | **SERIOUS** | Enforce `graph.yml:17-26` (`G1a`): human sign-off (`signoffs.yml` with required paper eq./commit) covers internal definitions (`D25`), while on-sky `convention:` nodes stay `convention` until an `EXTERNAL`/`literature` check passes. |

- **Proposed change**: Incorporate the 17 minimal fixes in the rightmost column into §3 and the corresponding §6 package acceptance criteria before starting Wave 1.

---

### [MAJOR M2] Seed-Sweep Rule (`> 2` Failures of `20` in `H5`) Simultaneously Floods False Positives and Misses $68\%$ of $10\%$-Broken Seed-Picked Checks

- **Plan section**: §3 (`N7`), §6 (`H5`, line 204), §8 (line 272).

- **Evidence checked**: Binomial exact probabilities verified in `pyquick` (`stats.binom.sf(2, 20, q)`).

- **Defect**: Applying one fixed cutoff ($K \ge 3$ failures in $M = 20$ offsets) regardless of each check's nominal false-alarm rate $q_0$ fails in both directions:

  - **False-alarm flood on valid 95%–98% checks**: A valid multi-parameter check with per-run false-positive rate $q_0 = 0.02$, $0.03$, or $0.05$ triggers $K \ge 3$ with probability $0.71\%$, $2.10\%$, or $7.55\%$ per test, giving a **$65.5\%$, $95.9\%$, or $100.0\%$ batch-wide false-flag probability** across 150 stochastic checks.

  - **Low power against genuine seed-picking**: A broken, seed-picked test that fails **$10\%$ of random seeds** ($q = 0.10$, $37\times$ worse than $3\sigma$) passes unflagged ($K \le 2$) **$67.7\%$ of the time**; at $q = 0.15$ it escapes **$40.5\%$ of the time**; even at $q = 0.20$ (failing 1 in 5 seeds) it escapes **$20.6\%$ of the time**. Meanwhile, on a true $3\sigma$ check ($q_0 = 0.0027$), $K = 2$ failures already has $p = 0.0014$ yet goes unflagged.

  - **Toothless verdict**: §8 line 272 publishes `"seed-dependent"` as a side note while leaving the node `verified` even if a check fails 19 of 20 seeds.

- **Proposed change**: Require every stochastic suite check to carry `@pytest.mark.stochastic` with nominal per-test $\alpha_0 \le 5 \times 10^{-4}$ ($3.5\sigma$ two-sided, sized via `H9`). Replace `> 2 of 20` with a two-stage rule on freeze-derived offsets: Stage 1 runs $M_1 = 20$ offsets (`pass` if $K_1 = 0$; `fail` if $K_1 \ge 2$; if $K_1 = 1$, run Stage 2 on $M_2 = 30$ disjoint offsets and `pass` iff $K_2 = 0$). Verified in `pyquick`: at $q_0 = 5 \times 10^{-4}$, per-test false-flag probability is $1.95 \times 10^{-4}$ (**batch-wide FWER $= 2.9\%$ across 150 checks**), while detection power jumps from $32.3\% \to \mathbf{86.7\%}$ at $q = 0.10$ and $59.5\% \to \mathbf{96.0\%}$ at $q = 0.15$. Demote any check failing the sweep from `good` in `scripts/trust.py`.

---

### [MAJOR M3] Clean-Room $15\%$ Sample (`H7`) Leaves up to $10\%$ Defective Math Nodes Uncaught, Allows Quota-Driven Sample Cuts, and Defers Escalation Past VR-1

- **Plan section**: §3 (`N10`), §6 (`H7`, line 208), §7 (item 3, lines 249–251), §10 (line 286).

- **Evidence checked**: Exact hypergeometric bounds verified in `pyquick` (`stats.hypergeom.pmf(0, N, D, n)` for $N = 270$, $n \in \{40, 20\}$).

- **Defect**:

  1. **Weak statistical bound**: For $N \approx 270$ non-specification `mathematics`-only nodes, a $15\%$ sample ($n = 40$) with $X = 0$ observed defects yields a one-sided **95% hypergeometric upper bound of $D \le 18$ broken nodes ($6.7\%$)** and a **99% upper bound of $D \le 27$ broken nodes ($10.0\%$)**. If $D = 5$ nodes in the graph share a misconception, the $15\%$ sample misses *all five* **$44.6\%$ of the time** ($61.7\%$ for $D = 3$), never triggering escalation.

  2. **Post-hoc quota sample shrinking**: §7 lines 249–251 state `H7` *"is the first to drop to a smaller sample if quota runs short"*. Dropping to $n = 20$ inflates the 95%/99% upper bounds to **$36$ ($13.3\%$) / $53$ ($19.6\%$)** broken nodes and misses $D = 5$ defects **$67.9\%$ of the time**, while violating pre-registered sample sizing.

  3. **Postponed escalation**: Even if $X \ge 1$ real bugs are found in the 40-node sample, `H7` defers checking the remaining ~230 `mathematics`-only nodes to `VR-2` (`0.4.3`), still publishing them as `verified, single` in VR-1.

- **Proposed change**: Stratify `mathematics`-only nodes: audit **100% in VR-1** of all `specification`-grade nodes, all `roots: 2` / `convention:` / `properties:` nodes, and all top-level nodes with zero externally corroborated dependents above them; take a fixed, non-shrinkable sample $n \ge 60$ of the remaining internal math helpers ($X = 0 \implies 95\%$ bound $\le 4.2\%$). Publish the exact 95% and 99% hypergeometric upper bounds in `record.json` and `trust_numbers.tex`, and if $X \ge 1$ defect is confirmed in a sampled stratum, label the unsampled remainder of that stratum `partly (sample escalation pending)` in VR-1 rather than `verified`.

---

### [MAJOR M4] Factual Audit of Sections 1 and 5: Twelve Wrong, Misattributed, or Unsupported Claims

- **Plan section**: §1 (lines 30–48), §2 (lines 80–81), §5 (lines 147–169), §6 (`C3`, `H10`).

- **Evidence checked**: Fifteen claims across §1 and §5 checked directly against `origin/main`, `origin/review/integration`, `/Users/benpope/code/virgil`, `/Users/benpope/code/ozstar_scripts`, and `R1`–`R5`:

| # | Claim in `PLAN.md` | Verdict | Evidence checked |
| --- | --- | --- | --- |
| 1 | §1: Committed evidence is *"tier A only ... slow tier is not in it; skip reasons are not stored"* (l. 38) | **WRONG** | `origin/main:trust/evidence/NOTES.md:23,27` and `R1:133`: `latest.jsonl` includes **10 tier-B rows** and **6 tier-C rows**; `origin/main:src/evidence/plugin.py:3816` *does* store `"reason"` on collection-skipped modules (only setup/call skips omit it). |
| 2 | §1 & §6 `C3`: *"SBC v2 never passed"* / *"find why it 'never passed (invalid start)'"* (ll. 39, 221) | **WRONG / STALE** | `origin/main:tests/test_sbc_v2.py:250-266` shows the `NaN` start bug was *already fixed*; `origin/review/integration:design/sbc_v2_addendum.md:45-68` already diagnosed the remaining failure (`low`-SNR fringe multimodality, `5/8` unhealthy) and registered `low_astrometric`. |
| 3 | §1: CI *"fast tier 91 min, everything 132 min"* (l. 41) | **MISLEADING** | `R2:10,16,20-21`: `91 min` was one push run (`47727194520`); PR fast-tier median is **73 min** (`64–103 min`), and the two scheduled full runs took **134 min and 159 min** (`131.8` and `157.3 min` in pytest). |
| 4 | §1: Weekly red *"3 Toeplitz `auto` vs `direct` tests, plus API drift from installing virgil main"* (l. 42) | **WRONG CAUSE** | `git log -n 2 -p origin/main -- src/virgil_bridge/alma.py` (`d1d3b1b6`) and `tests/test_alma_chi2_toeplitz.py:54,98`: `vv` itself changed `chi2_info` from `"direct"` to `"auto"` without updating its `@pytest.mark.slow` test. It fails at `T = c24a2026` too, *not* from `virgil main` drift (and 2026-12-07 had zero API-drift failures, `R2:20`). |
| 5 | §1: Mutation *"harness only on `review/integration`; none of the 200 nodes the swarm added was mutated"* (l. 43) | **WRONG** | `git branch -r` and `R1:158,192`: harness is on *both* `origin/review/integration` and `origin/review2/precision` (plus `ozstar_scripts` `scripts/mutation_v1/`); the 116 mutants hit **only 53 of 443 nodes**, leaving **390 nodes** (~180 pre-swarm + ~210 newer) unmutated. |
| 6 | §1: *"about 285 nodes rest on one agent-written formula"* (l. 44) | **STALE** | Taken from `handover §1.1` (l. 54) on the 2026-11-16 **428-node** branch union, never recomputed on `origin/main`'s **443-node** graph (`R1` did not recount). |
| 7 | §1: *"Handover packages never done: C2, C3, C4, C5, C6, D5, E1–E4; open with red CI: A5 #279, B2 #277, B5 #280"* (l. 45) | **INCOMPLETE** | `R1:161,163`: omits open unmerged handover package **D4 (`#278`, roots table)** and **D6 (`#321`)**. |
| 8 | §1 & §6 `H10`: Open integrity items include *"non-strict xfails, F28 and F33 without a decision"* (ll. 46, 216) | **WRONG REPO** | `git grep xfail origin/main -- tests/` and `tests/test_evidence_pin.py:98`: `vv` enforces `strict=True, raises=...` at collection and has **zero** non-strict xfails; the two non-strict xfails (`#778`, `#788`, `R3:43,88`) are in `benjaminpope/virgil` (off-limits per §0 l. 24). Also open `D13` and `D15` in `vv`'s ledger lack decisions (`R1:96-97`). |
| 9 | §2: Transfer from `T` to `v0.4.2`: *"Today that is every node except `virgil.newton_cg`"* (ll. 80–81) | **WRONG** | `origin/main:trust/graph.yml:292-293` & commit `231279b3`: `virgil_bridge.alma_optim` (and `alma_certify` above it) runs on `virgil.newton_cg` (absent in `v0.4.2`) but is missing `depends: [virgil.newton_cg]` in `graph.yml`. |
| 10 | §5 `GitHub`: *"8 jobs, 4 vCPU, ≤ 45 min each \| 5 runner-h"* (l. 149) | **WRONG MATH** | $8 \times 45\text{ min} = 6.0\text{ runner-h}$ ceiling (plus merge job). |
| 11 | §5 `sbc`: *"SBC v2 with its addendum (after C3) \| ... \| 200 core-h"* (l. 152) | **WRONG FILE & $20\times$ COST** | On `origin/main`, `design/sbc_addendum.yml` is for **SBC v1** (`sbc_numpyro.py`), *not* `sbc_v2`; `origin/review/integration:design/sbc_v2_addendum.md:73` measured `sbc_v2` at **9 core-h** (`7–18 core-h` at $N = 1280$, `R5:21` said `UNKNOWN`). |
| 12 | §5 `orbitize`: *"4 CPU tasks \| 50 core-h"* (l. 153) | **WRONG SHAPE & UNMEASURED** | `ozstar_scripts/scripts/orbitize_posterior/orbitize_posterior.sbatch:4,11-13` and `test_orbitize.py:709` run **1 monolithic task** (`2` CPUs, `48 h` limit, `num_threads=1`), never measured on OzSTAR (`README.md:22`). |
| 13 | §5 `mutation`: *"~250 of reference nodes ... 96 CPU tasks × 4 h × 2 cores \| 700 core-h"* (l. 155) | **WRONG MATH & COUNT** | $96 \times 4 \times 2 = \mathbf{768\text{ core-h}}$, not `700`; of `81` `references`-layer nodes (`R1:26`), `12` are external packages (`pmoired`, `mpol`, ...) and ~21 are bridges, leaving $\le 48$ `crosscheck` nodes ($\le 144$ mutants at 3/node, not `~250`). |
| 14 | §1: `v0.4.2 = 1ef68e71`, `VIRGIL_REF = c24a2026` (+`newton_cg.py`), `main = 558e958c` (+`#806`) (ll. 31–34) | **VERIFIED** | Confirmed via `git -C /Users/benpope/code/virgil diff --stat` across all three refs (`19` and `6` commits). |
| 15 | §0 & §1: Checkout `919` commits behind; `443` nodes (`362` virgil, `81` reference), `9` pipelines; `80` runs lost to postagb path (ll. 19, 35, 41) | **VERIFIED** | Confirmed via `git rev-list --left-right --count HEAD...origin/main` (`0 919`), `origin/main:trust/graph.yml`, and `R2:32`. |

- **Proposed change**: Correct items 1–13 in §1, §2, §5, and §6 (`K1`, `H10`, `C3`, `C4`, `P5`) before handing the plan to a coordinator so workers do not chase phantom bugs (`sbc_v2` NaN start, `vv` non-strict xfails, `virgil main` Toeplitz drift) or size Slurm jobs from wrong numbers.

---

### [MAJOR M5] Completeness Gaps: Unmapped Verdicts in §2, Uncovered Private `_*.py` Cones, `virgil-vlti`, and Tutorials

- **Plan section**: §2 (lines 55–81), §5 (lines 163–165), §6 (`P2`, `H1`), §9.

- **Evidence checked**: `git show origin/main:scripts/trust.py` (lines 50–61); `git -C /Users/benpope/code/virgil ls-tree -r c24a2026 src/` (16 `src/virgil/_*.py` files); `git -C /Users/benpope/code/virgil grep -c "def ring_features" v0.4.2 c24a2026 558e958c -- src/` (0 matches); `R3` (§1 line 35).

- **Defect**:

  1. **Incomplete state partition in §2**: §2 says VR-1 is complete when *every node and every pipeline* is in *exactly one* of 6 states (`verified corroborated`, `verified single`, `verified specification`, `known bug`, `convention unsigned`, `not validated`). `scripts/trust.py:50-61` emits 8 node verdicts: **where do `failing` (a check failed at `T`), `relies` (10 nodes depending on open bugs `F26`–`F36`), `relies-unverified`, `partly` (including 8 external-package nodes `pmoired`..`mpol` with open upstream bugs `P1`–`P15`), and `virgil.metrics.ring_features` (in `graph.yml`, absent from `virgil` at `T`!) map?** Collapsing `failing` or `relies` into `not validated` or `known bug` hides new regressions among deferred pipelines.

  2. **Private modules (`src/virgil/_*.py`) & bridge edges break `source_identity.py` (`P2`, §9)**: `virgil` has 16 private modules (`_grid.py`, `_closure.py`, `_elr.py`, `_gauss_newton.py`, `_linear.py`, `_marginal.py`, `_nufft_spread.py`, `_orbit_coordinates.py`, etc.) plus `pipeline/_*.py`. Many nodes list only their public module (`src/virgil/models.py`) in `source:`. In `#806` (`558e958c`), `_grid.py` changed while `models.py` did not: a `source_identity.py` script reading only `graph.yml` `source:` + `depends:` misses edits to transitive private `_*.py` imports *and* `via:` bridge imports (`alma_optim` $\to$ `newton_cg`), invalidating both the `v0.4.2` transfer (§2) and the `0.4.3` VR-2 delta (§9). Also, carrying over Toeplitz G2 from `virgil 4ac766e` / `vv 23a2887` (§5 l. 163) directly contradicts §2 l. 56 (*"made by this batch at `T` and nothing else"*) and `N1` unless explicitly carved out in `C7`'s schema.

  3. **Uncovered `virgil-vlti` & broken documentation claims**: `virgil-vlti` (`caf2d480`) is required in CI (`VV_REQUIRE_VLTI=1`) and feeds calibrated VLTI fits, yet has zero nodes in `graph.yml`. And `virgil`'s own tutorials (`radio_tutorial` block 7 failed at `0.4.2` via `#809`; 4 other tutorial pages did not run cleanly, `R3:35`) have zero coverage in VR-1.

- **Proposed change**: Expand §2's state table to include `failing` (check failed at `T`), `relies on bug / unverified` (transitively blocked), `upstream limit` (external-root nodes with open `P*`), and `not in target` (`ring_features` at `T`). Make `H1(b)` and `P2` (`source_identity.py`) compute transitive file cones over *all* Python AST imports in `src/virgil/**/*.py` (including `_*.py`) plus `via:` reference modules. Add an explicit `carried_over` provenance stanza to `C7` for Toeplitz G2 (if `source_identity` passes), add `virgil-vlti` nodes (or list it in `excluded.yml` with scope note), and include `virgil`'s docs-examples batch status in VR-1's release notes.

---

### [MAJOR M6] Hidden File-Ownership Collisions and Inverted Dependencies Across Waves 0–3

- **Plan section**: §6 (Waves 0–3, lines 176–225), §7 (lines 244–253).

- **Evidence checked**: File lists in §6 cross-checked against `origin/main` and open PRs `#277`–`#280`, `#321`, `#323`, `#340`.

- **Defect**: §7 claims *"Within a wave the file lists are disjoint except where noted (`scripts/trust.py` in H2/H3)."* In reality, seven collisions and ordering bugs exist:

  1. **Wave 0**: §6 lists `P1` and `K1` together, while §7.2 says *"Nothing else starts until P1 is merged"*; if `K1` opens a PR before `P1` merges, it runs on the 91-min unsharded CI. Also `K1` touches `test_alma_optim_certify.py`, colliding with active paper-coordinator PR `#340` (`R4:6,12`).

  2. **Wave 1 (`src/evidence/plugin.py` & `trust/graph.yml`)**: `P3` and `H2` *both* edit `src/evidence/plugin.py`; `H1` and `A5` (`#279`) *both* edit `trust/graph.yml`; `H2`/`H3` editing `scripts/trust.py` also intersect Coordinator 2's open `#278` and `#321`.

  3. **Wave 2 internal dependencies**: `H4b` cannot run until `H4a` merges; `H6b` and `H6c` cannot run until `H6a` ports `mutation.py` and `mutants.yml`; `H7` cannot freeze its node sample until Wave 1 (`H1`, `A5`, `H2`) merges.

  4. **Wave 2 "new files" claim is false**: `H4b` edits `.github/workflows/tests.yml` (colliding with `P1`); `H5` edits `tests/conftest.py` (colliding with `P1`); `H7` edits `tests/test_independence.py`; `H8` edits `src/evidence/plugin.py` *and* `scripts/trust.py`; `H9` edits `@pytest.mark.validates` across dozens of `tests/test_*.py` files.

  5. **Wave 2 vs Wave 3 (`tests/` & `assert_drift`)**: `H9` (re-marking `tests/`) and `H10` (`vv#328` 3-worker sweep across `tests/`) collide across test files, and if `H4b`'s `Ledger:` trailer CI check lands first, every test touch in `H9`/`H10`/`C4` triggers `assert_drift` failures unless coordinated.

  6. **Wave 3 (`H12` missing `scripts/trust.py`, `C7` premature start)**: `H12` omits `scripts/trust.py` from its file list (so `signoffs.yml` is never read by the engine), and `C7` (`validation_release.py`) cannot finalize readers in parallel with Wave 2/3 while `H5`, `H6c`, `H7`, `H8`, `H9`, and `C1`–`C4` are still defining their output JSON schemas.

  7. **Coordinator 2 collision on `trust_numbers.tex`**: Handover `E2` (`trust_graph_handover_2026-11-16.md:403`) assigns `trust_numbers.tex` to Coordinator 2 (`local_b1cf253b`), while VR-1 `C7`/`T3` also generates `trust_numbers.tex` without agreeing on macro names.

- **Proposed change**: Sequence Wave 0 strictly `P1` $\to$ `K1`; in Wave 1 merge `#279` (`A5`), `#280` (`P3`), and `#277` (`B2`) *first*, then run `P2` $\parallel$ `H1` $\parallel$ (`H2` $\to$ `H3`); split Wave 2 into **2a** (`H4a`, `H5`, `H6a`, `H8`, `H9` table-only) and **2b** (`H4b`, `H6b` $\to$ `H6c`, `H7`, `H9` marker-apply); move `C7` to **Wave 4** (just before `R1` rehearsal, once all artefact schemas exist, with schemas frozen upfront in a `design/vr1_schemas.py` contract); and coordinate `trust_numbers.tex` macro names with Coordinator 2 before `G3`.

---

### [MAJOR M7] Antigravity Marks Use a Non-Existent Model Slug (`neon-xhigh`), Violate `SKILL.md` Rules on `H7`, and Exhaust the $41\%$ Gemini Quota

- **Plan section**: §0 (lines 12–15), §4 (`G2`, `G3`), §6 (`H4a`, `H6b`, `H7`), §7 (lines 248–251, 259).

- **Evidence checked**: `/Users/benpope/code/claude-config/skills/antigravity-worker/SKILL.md` (lines 11–40, 65–75, 90); `<RULE[user_global]>` (Worker Routing); `PLAN.md` (lines 3, 202, 206, 208, 249).

- **Defect**:

  1. **Invalid model slug (`Neon xhigh`)**: `H4a` and `H6b` specify `*Antigravity: Neon xhigh.*` In `antigravity-worker` (`SKILL.md:73`), `--model=neon-xhigh` rewrites the slug to `gemini-4-neon-xhigh`, which does not exist (`gemini-4-neon-high` and `gemini-4-neon-medium` are the valid Neon tiers; `agy` exits 6 `FAILED`).

  2. **Plan-author gate (`SKILL.md:12`)**: `antigravity-worker` requires an *Opus-written, approved* plan (`carbon-run` enforces it); `PLAN.md:3` states it was written by a *Fable* session and is unreviewed.

  3. **`H7` violates "Narrow enough" & "Never Carbon" without ground-truth tests**: `SKILL.md:19,30` requires mechanical pass/fail acceptance tests with exact expected outputs and forbids conventions without explicit guardrails. Because `H7` workers cannot see `virgil` or `crosscheck`, their PRs have *no* cross-check oracle at PR time — a sign/PA/unit mismatch only surfaces days later in the OzSTAR `cleanroom` batch job, too late for `carbon-run send` rework!

  4. **Quota exhaustion**: Only **$41\%$ of weekly Gemini quota** remains (`PLAN.md:249`), shared across Neon, Carbon, automatic `carbon-review` sidecar runs on ~24 PRs, `R2` (`carbon-review --audit`), and `T2` cross-family rulings (`SKILL.md:39`). Seven Antigravity worker runs (`2` L-size Neon + `5` M/L-size Carbon) plus 24 PR reviews will hit exit 5 `QUOTA` mid-week, forcing `T2` onto same-family Opus (`G3`) and defeating `N16`.

- **Proposed change**: Replace `Neon xhigh` with `gemini-4-neon-high` (`--model=neon`) or keep `H4a` and `H6b` on Sonnet `pr-worker`s to conserve Gemini quota. Reserve the remaining $41\%$ Gemini pool strictly for (a) automatic PR reviews, (b) `H7` Carbon clean-room references (batched as 2–3 packages with fixed numerical input-grid smoke checks on closed-form limits in the brief), and (c) `R2` + `T2` cross-family audits. Have an Opus coordinator or Ben explicitly co-sign `PLAN.md` before `carbon-run`.

---

### [MAJOR M8] Efficiency & Failure-Mode Synthesis: Cut ~40% of Sessions and ~55% of Core-Hours for Higher Rigour

- **Plan section**: §5, §6, §7.

- **Evidence checked**: Synthesis of `B1`–`B9`, `M4`–`M7`, `R2`, `R4`, `R5`.

- **Defect (What will go wrong first)**: Under the plan as written, failure order is deterministic: (1) Wave 1 PRs collide on `src/evidence/plugin.py` and `trust/graph.yml` while `validation-release.yml` aborts on `$GITHUB_STEP_SUMMARY > 1024 KiB` (`R2:37`); (2) `carbon-run` fails immediately on `neon-xhigh` (`H4a`/`H6b`), then hits `QUOTA` in `H7`; (3) `P5` either conflicts across 455 commits merging `trust-repair-7-jobs` or blocks at `bin/oz submit` on `oz440`'s `93%` inode cap; (4) `R1` OzSTAR smoke fails with `virgil commit: None` inside `virgil.sif` (`virgil.def:29`) and missing external packages (`candid`, `ehtim`, `mpol`, `fouriever`, `orbitize`, `casatools`, `virgil-vlti`), followed by 4-hour timeouts on `mutation` survivors.

- **Proposed change (Cut / Merge / Reorder for more rigour at lower cost)**:

  1. **Merge 1 (`origin/review/integration` port)**: Replace `C2` (`detection_v2`), `C3` (`sbc_v2` diagnosis), `H6a`/`H6c` (`mutation_order`, `mutation_trust`), `H9` (`precision_power`), and `H12` (`signoffs.yml`) with one Wave-1 port PR + small adaptation PRs — **cuts 5 worker sessions and drops `sbc` from `200` to `~15 core-h` while upgrading `detection` to `v3` and `pull`/`sbc` to TOST equivalence**.

  2. **Merge 2 (Open PRs `#277`, `#279`, `#280`)**: Rebase and land `#279` (`A5`), `#280` (`P3`), and `#277` (`B2` runtime `via` + `_subprocess.run` hook) in Wave 1 right after `P1` — **cuts `plugin.py` by 3,200 lines and gives `H8(a)` its runtime hook almost for free**.

  3. **Cut `trust-repair-7-jobs` merge & move VR-1 jobs to `oz453`**: Build fresh `scripts/validation_release/` on `ozstar_scripts` `main` targeting `oz453` (`9%` inodes), tarring outputs from `$JOBFS`/`$SCRATCH`, and run multi-mutant warm-JAX workers — **eliminates the inode blocker and cuts `mutation` + `seedsweep` from `1008 core-h` (with timeouts) to `~250 core-h`**.

---

## MINOR Findings

### [MINOR m1] Duplicate Package IDs (`R1`/`R2`, `C2`/`C3`) and Missing `C5` Create Coordinator Ambiguity

- **Plan section**: §1 (line 45), §3 (`N3` line 91), §5 (lines 145, 152), §6 (lines 189–191, 220–221, 230–231).

- **Evidence checked**: `PLAN.md` cross-references.

- **Defect**: `R1` and `R2` denote *both* research reports (`R1_vv_trust_state.md`, `R2_ci_timing_failures.md`) and Rehearsal/Freeze packages (`§6` lines 230–231; `§5` l. 145 writes *"the rehearsal (R1)"*). `C2` and `C3` denote *both* 2026-11-16 handover packages ("basis and grade", "dependency completeness", ll. 45, 189–190) and Wave-3 campaign packages ("Detection campaign", "SBC v2", ll. 152, 220–221). `N3` (l. 91) cites `C1–C5`, whereas `C5` and `C6` do not exist in §6.

- **Proposed change**: Rename Rehearsal/Freeze packages to `F1` (`rehearsal`) and `F2` (`freeze`), prefix handover references as `HO-C2`..`HO-C6`, and fix `N3` to `C1–C4`.

---

### [MINOR m2] Eight New YAML/JSON Files Lack Schemas Needed by Parallel & Headless Workers

- **Plan section**: §2, §6 (`P3`, `H1`, `H5`, `H6c`, `H7`, `H9`, `H12`, `C7`, `R2`).

- **Evidence checked**: `PLAN.md` lines 55, 188, 189, 204, 207, 208, 210, 218, 223, 231; `antigravity-worker/SKILL.md` (§1 line 17).

- **Defect**: Zero field schemas are given for `trust/releases/VR-1/record.json`, `freeze.yml`, `trust/excluded.yml`, `design/seed_sweep.yml`, `trust/mutation/equivalent.yml`, `design/cleanroom.yml`, `design/power.yml`, or `design/orbitize_posterior.yml`. Without frozen schemas upfront, headless Antigravity workers (`SKILL.md:17`) and parallel Sonnet workers will invent incompatible keys that break `C7` (`validation_release.py`).

- **Proposed change**: Add a Wave-0 schema file (`src/evidence/vr1_schemas.py` or `design/vr1_schemas.md`, reviewed under `G3`) before dispatching Waves 1–3.

---

### [MINOR m3] Stale `virgil` Git Pins Inside `pyproject.toml` Extras Can Silently Downgrade `virgil`

- **Plan section**: §3 (`N1`), §6 (`P1`, `P2`).

- **Evidence checked**: `git show origin/main:pyproject.toml` (lines 14, 18).

- **Defect**: `pyproject.toml` hardcodes `orbit-aliases = ["virgil-astro[orbits] @ git+...@c2be8278..."]` and `postagb = ["virgil-astro @ git+...@6fa8afee..."]`. Any job or worker installing `.[orbit-aliases]` or `.[postagb]` silently replaces `T = c24a2026` with an older `virgil` commit.

- **Proposed change**: Remove commit-pinned `virgil-astro @ git+...` URLs from `pyproject.toml` optional extras in `P2` (leaving `VIRGIL_REF` / explicit install command as the sole source of `virgil`).

---

### [MINOR m4] `P1` Sharding Ignores the `$GITHUB_STEP_SUMMARY` $1024\,\mathrm{KiB}$ Hard Crash and Single-File $24\text{-min}$ Tail

- **Plan section**: §6 (`P1`, line 180).

- **Evidence checked**: `R2` (§2 line 37, §3 line 51); `git show origin/main:.github/workflows/tests.yml` (lines 112, 126).

- **Defect**: Weekly run `46344998958` aborted uploading `$GITHUB_STEP_SUMMARY` (`1671k > 1024k` GitHub hard limit, `R2:37`) because `tests.yml` concatenates both `trust.md` and `evidence.md` into `$GITHUB_STEP_SUMMARY`. Also, `P1` packs shards *by file* from a durations file, where `test_042_orbit_cells_arcs_aliases.py` alone takes $23.8\text{ min}$ ($>34\text{ min}$ on a $1.45\times$ slow runner, `R2:51`, `R3:113`), leaving almost no margin under `45 min`.

- **Proposed change**: Write only compact verdict/evidence count tables ($<50\,\mathrm{KiB}$) to `$GITHUB_STEP_SUMMARY` (uploading full `trust.md` and `evidence.md` as workflow artefacts), and shard heavy files at test-node granularity (or split `test_042_orbit_cells_arcs_aliases.py` into two files without touching assertions).

---

### [MINOR m5] Missing Operational Context for a Standalone Coordinator (`~/.claude/bin` Paths, `vv#328` Access, Review Commands)

- **Plan section**: §0 (lines 11–26), §6 (lines 173–174, 216, 224, 231), Appendix (lines 290–304).

- **Evidence checked**: `PLAN.md` §0, §6, Appendix; `<RULE[user_global]>` (prefix-matchable expanded paths, `gh api` restrictions).

- **Defect**: A coordinator handed `PLAN.md` with no other context lacks: (a) absolute expanded paths (`/Users/benpope/code/ozstar_scripts`, `/Users/benpope/.claude/bin/*` vs `/Users/benpope/.gemini/config/bin/*` for Antigravity workers where unexpanded `~` breaks prefix-matching); (b) the exact CLI invocations distinguishing *"Review standard"* from *"Review deep"* (`carbon-review` flags); (c) how `H10` fetches the 398 items / 73 decisions of `vv#328` cleanly (`gh issue view 328 --comments` vs local audit file); and (d) how `P5` commits the uncommitted `pyarrow`/`tqdm` edit in `/Users/benpope/code/ozstar_scripts/scripts/virgil_sif/virgil.def` without colliding with `srsc_gb_all`.

- **Proposed change**: Add a 10-line "Paths & CLI Reference" table in §0 with fully expanded `/Users/benpope/...` paths for both Claude and Antigravity workers, exact `carbon-review` CLI commands for standard vs deep reviews, `ozstar_scripts` path + `oz453` project code, and `gh issue view 328` export instructions.

---

## Verdict

Do **not** execute Draft 1 as written: nine blockers break provenance (`virgil.sif` `commit: None`, `PYTHONPATH`/`PIN_COMMIT` spoofing, `sbc_v2` missing `virgil_dirty`, `docs.yml` overwrite), statistical validity (`G5` rescue bias, `H9` disqualifying `pull`/`sbc_v2`, `orbitize` failing $63\%$ on MCSE noise), and integrity (`H3` unblocking bug `F31`, `N6` counting guard kills and skipping tier B, `H7` docstring/filesystem leakage, allow-listed check skips).
The plan also overlooks `virgil`'s default `float32` user path (`conftest.py` forces global `x64` on $1817/1819$ tests), the published PyPI `0.4.2` wheel, GPU/Python-3.13 regressions, and 27 finished commits on `origin/review/integration` (`sbc_v2_addendum`, `detection_v3`, `precision_targets`, `mutation_*`, `signoffs.yml`) plus `#277`–`#280`.
Executing §5–§7 unchanged will collide immediately on `src/evidence/plugin.py` and `trust/graph.yml`, fail `carbon-run` on the non-existent `neon-xhigh` slug and $41\%$ Gemini quota, stall at `oz440`'s $93\%$ inode cap or a 455-commit-stale `ozstar_scripts` merge, and time out on cold-JIT OzSTAR mutation tasks.
Revise to Draft 2 first: port `origin/review/integration` and `#277`–`#280` in Wave 1, enforce runtime source-tree hashing and TOST equivalence + MCSE rules, keep `F31` blocking, add `float32`/GPU/wheel gates, freeze all 8 schemas before Wave 2, and run tarred warm-JAX jobs on `oz453` with an external-packages `.sif`.
With those fixes applied, one frozen batch can settle `virgil`'s validation state honestly in ~60% of the sessions and under half the cluster cost.
