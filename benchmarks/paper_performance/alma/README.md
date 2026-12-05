# alma: virgil against MPoL on ALMA IM Lup, time to a matched MaxEnt objective

`run_imlup.py` times each code, from the same flat start, to the same value of the same objective, and writes one row per code
(`comparison alma`, `case IM-Lup`, `config maxent`, `t_warm = [time to target]`). It replaces the stale speed
comparison of virgil-validation#177 (virgil 0.3.0 against MPoL on an A100, MPoL's objective reached first at 21,728 s, virgil's 20,000
L-BFGS steps did not reach it in 17,078 s): since then #294 (optimiser head-to-head) and #302 (Newton-CG production) changed virgil's optimiser.

## What is compared

One objective, both codes (Track A of `scripts/alma_imlup_maxent.py`, `--reg mem:1e-9`): no blur kernel, nuisances frozen at nominal, weights as read,
1028^2 pixels at 5 mas, 4.24e7 visibilities.

    J(f) = 1/2 chi2(f) + lam_R S_M(f),   S_M = (1/F_tot) sum I ln(I/p),   I = f/dx^2,   p = 1e-4 Jy/arcsec^2,  F_tot = 0.253 Jy,  lam_R = 2 N lambda_M

(`lambda_M = 1e-9`; `lam_R` from `virgil_bridge.alma.lam_r`, the weight virgil sees from `lam_f_equivalent`; the benchmark checks the two agree.)
MPoL minimises it through its own modules (BaseCube softplus, ImageCube, `fourier.NuFFT`, `losses.neg_log_likelihood_avg + lambda_M losses.entropy`) with AdamW,
lr 1e-2, batches of 40,000, as the IM Lup example does. virgil minimises it with `alma_optim` Newton-CG (`cg_tol` 1e-3, G2's winner, `alma_certify.TUNED`, plus the later solver defaults S2 did not race: an Eisenstat-Walker forcing term floored at `cg_tol` and CG on the device;
`--optimiser lbfgsb_newton` is the runner-up) on its Toeplitz chi^2, in Skilling's form with the default image `p dx^2/e`, which is MPoL's entropy up to the constant `n q` (checked in the tests).

Caveat: #177's MPoL run was config R (30 mas blur, free nuisances), not this objective, so its 21,728 s is not a number for this comparison. Track A is the
`mem:X` mapping the task named, and it is the objective G2 certified virgil on (about 122 s at S2's weight, 8.4-8.5 GB GPU).

Flat start (both): MPoL's own, softplus(-3) = 0.04859 Jy/arcsec^2 in every pixel, 1.2837 Jy in total (`--start-flux J` overrides). The scorer refuses a pair whose J at t = 0 differs.

## Target and matching

The run phase never judges itself. Every iterate either code saved (virgil from `alma_optim`'s Meter, MPoL from the loop; both exclude the time of writing them) is scored by one evaluator, `Scorer` in
`run_imlup.py`, in float64: virgil's direct NUFFT at accuracy 1e-12, chi^2 with the nuisances at nominal, plus MPoL's entropy written out in numpy (`imlup_lib.mpol_entropy_term`). Constants of -ln L are dropped.
Raw `chi2_per_n` is chi^2/(2N) at the iterate that hit the target.

Target = worse (higher) of the two codes' converged objectives (lowest scored J of each run) + `tol`, `tol = tol_frac (J_start - J_worse)`, `--tol-frac` default 1e-3 (`--tol-abs`
for a floor; `--target J` declares one; `--target-file target.json` reuses one). `t_warm` is the training-clock time of the first scored iterate at or below the target
(conservative: not interpolated; `accuracy.t_interp` has the interpolation). Not reached: status `timeout`, `matched_objective False`, the best J reached is recorded. Because MPoL's loop is noisy, a single dip below the target counts.

## What is in and out of each timing

| | virgil | MPoL |
|---|---|---|
| In `t_warm` | the optimiser loop on the GPU from the flat start (value-and-gradient, Hessian-vector products, CG, line search; accepted-step bookkeeping) | AdamW steps on the GPU (NuFFT forward, loss, backward, step) on device-resident data, clock synchronised |
| Out, recorded | data read (`t_load`), problem build and Toeplitz precompute (`t_init`), jit compile (`t_compile`: a 2-step run twice, cold minus warm) | data read, upload and model build (`t_init`), first-step CUDA/cuFFT set-up (`t_compile`: first step minus later median) |
| Out, not recorded | snapshot writing and everything in the score phase | same; plus the example's DataLoader (batches are drawn on the device) |

`t_cold = t_init + t_compile + t_warm`. MPoL runs for the whole `--max-time` (it cannot stop at a target it does not score); its stop is a budget, not a convergence test.
MPoL's own float64 chi^2 of its last image is stored (`mpol_own_chi2`) and compared with the evaluator's (`mpol_vs_evaluator.json`; 2e-5 relative on the tiny set).

## Running it

Three processes, run phase per code in its own environment (the MPoL env has no virgil, the virgil env no torch), then score in the virgil env.

**Run phase, MPoL (alma-mpol env, GPU):**

    $MYFRED/.conda/envs/alma-mpol/bin/python run_imlup.py --code mpol --device gpu --max-time 25000 --data $VIS --out $RUN

**Run phase, virgil (virgil env, GPU; `JAX_ENABLE_X64=1`, `PYTHONPATH` the pinned vv `src`, as `alma_optim_s2/env.sh`):**

    $MYFRED/.conda/envs/virgil/bin/python run_imlup.py --code virgil --device gpu --max-time 900 --snap-every 15 --data $VIS --out $RUN

**Score phase (virgil env, GPU), writes `target.json` and both rows to `results/raw/` (or `--rows-dir`):**

    $MYFRED/.conda/envs/virgil/bin/python run_imlup.py --score --device gpu --out $RUN

Each run phase also writes `$RUN/<code>/final_image.npz`, the code's last iterate for figures: `image` (Jy/pixel, npix², row 0 North, column 0 East),
`pixel_mas`, `npix` and `phase_centre_pix = (npix - 2) / 2`, the pixel at the measurement set's phase direction (virgil's half-pixel map, as `exact_vis`).

`--device cpu` exists for both (CPU rows are not the paper's). Repeat runs: `--target-file $RUN/target.json` keeps the target fixed.
`--tiny` makes a 32^2 synthetic set (64^2 decimated from `--data`) and defaults `--lam-m` to 1e-4; used by the tests and smoke runs.

## Cluster requirements (to confirm on the first run; none of this has been measured at full scale)

* Data: the per-ddid `ddid_NN.npz` of `alma_imlup_read`, `$MYFRED/alma_imlup/vis/55eb2e9` (42.4 M points, u and v in lambda, V conjugated as MPoL expects). `--shat DIR` divides weights by s_d^2 for both codes (off by default).
* MPoL: the `alma-mpol` conda env of `ozstar_scripts/scripts/alma_mpol_ref/setup_env.sh` (python 3.12, torch cu126, mpol 0.3.1, astropy < 8); same A100 as #177. Resident data about 1 GB, batches a few GB: 16 GB is ample. Wall: budget 25,000 s plus about 10 min.
  The per-batch speed without the DataLoader is not measured, hence the long budget.
* virgil: the shared `virgil` env (`alma_optim_s2/env.sh`: `ALMA_ENV`, `PIN_SNAP`, x64, GPU refusal); 8.5 GB peak on S2, an A100-40 or larger. Wall: about 15 min budget, plus load and compile (about 5 min).
* Score: virgil env, GPU. Each snapshot costs one NUFFT over 42 M points (not measured; guess 5-20 s), 200-400 snapshots: request 4 h, 16 GB. Raise `--snap-every` to cut it.
* Suggested sbatch: two A100 jobs, run phases independent, a third `afterok` for the score.

## Files

`run_imlup.py` (CLI, both codes, scorer), `imlup_lib.py` (numpy only: problem, layout map, tiny data, time-to-target, target, row), `test_imlup.py`.
Tests: `cd benchmarks/paper_performance && pyquick <bench python> -m pytest alma -q` (the MPoL tiny test needs torch and mpol, which the bench venv lacks and is skipped there; run it with the MPoL env's python, `run_imlup.py --code mpol --tiny`).
