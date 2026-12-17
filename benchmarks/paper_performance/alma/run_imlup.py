"""virgil against MPoL on ALMA IM Lup: time to a matched MaxEnt objective, one process per code (README.md in this directory).

    # virgil environment (JAX; GPU on the cluster)
    python run_imlup.py --code virgil --device gpu --max-time 900  --data DIR --out RUN
    # MPoL environment (torch + mpol; no virgil, no jax)
    python run_imlup.py --code mpol   --device gpu --max-time 21600 --data DIR --out RUN
    # virgil environment again: score both codes' iterates with one evaluator, set the target, write the rows
    python run_imlup.py --score --device gpu --out RUN [--tol-frac 1e-3 | --target J]

``--tiny`` swaps in a small synthetic (or, with ``--data``, cropped and decimated) data set on a 32^2 (64^2) grid for smoke tests.

The objective both codes minimise (Track A of ``scripts/alma_imlup_maxent.py``: no blur kernel, regulariser on the image; nuisances frozen at nominal, weights as read)::

    R(f) = 1/2 chi2(f) + lam_R S_M(f),   S_M = (1/F_tot) sum I ln(I/p),  I = f / dx^2,  p = 1e-4 Jy/arcsec^2, F_tot = 0.253 Jy,  lam_R = 2 N lambda_M

with lambda_M = 1e-9 as ``--reg mem:1e-9`` (``virgil_bridge.alma.reg_regularisers``: ``lam_f_equivalent(lam_r(N, lambda_M))``). MPoL minimises it through its own
modules (BaseCube softplus, ImageCube, NuFFT, ``losses.neg_log_likelihood_avg`` + ``lam_M * losses.entropy``) with AdamW as the IM Lup example runs it; virgil
through ``alma_optim`` (Newton-CG, G2's winner and ``dsharp_fit``'s production optimiser) on the same function (Skilling's form with the default image p dx^2 / e, which equals
MPoL's entropy up to the constant n q). Neither run judges itself: every iterate either code saved is scored by ``Scorer`` below (float64, direct NUFFT at 1e-12, MPoL's
entropy written out), and the time to target is read from those scores.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import common  # noqa: E402  (stdlib only)
import imlup_lib as lib  # noqa: E402

OPTIMISER_MPOL = "AdamW lr 1e-2, batch 40000 (ddid-agnostic shuffled), softplus base cube, float32 (mpol 0.3.1 IM Lup example, FWHM kernel off, nuisances frozen)"


def say(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------------------------------------------
# data (numpy only: both environments)
# ----------------------------------------------------------------------------------------------------------------


def read_shat(path, n_ddid):
    """The model-free noise scales of ``alma_imlup_read`` (``ddid_NN.json``, ``sigma.all.s``) per ddid; same file read as ``virgil_bridge.alma.read_shat``."""
    return np.array([json.loads((Path(path).expanduser() / f"ddid_{d:02d}.json").read_text())["sigma"]["all"]["s"] for d in range(n_ddid)])


def read_arrays(directory, shat=None):
    """``u, v`` (lambda), complex ``vis``, ``weight``, ``ddid`` of every ``ddid_NN.npz`` of ``directory``, in sorted file order (the order
    ``virgil_bridge.alma.load_dir`` has). With ``shat`` (a directory) the weights are divided by s_d^2, as ``scripts/alma_optim_s2.py``'s laptop path does."""
    files = sorted(Path(directory).expanduser().glob("ddid_*.npz"))
    if not files:
        raise FileNotFoundError(f"no ddid_*.npz in {directory}")
    zs = [np.load(p) for p in files]
    cat = lambda k: np.concatenate([np.asarray(z[k]) for z in zs])  # noqa: E731
    vis = np.concatenate([np.asarray(z["vis"]) if "vis" in z else np.asarray(z["re"], float) + 1j * np.asarray(z["im"], float) for z in zs])
    ddid = np.concatenate([np.full(len(z["u"]), int(z["ddid"])) for z in zs])
    weight = cat("weight").astype(float)
    if shat:
        weight = weight / read_shat(shat, int(ddid.max()) + 1)[ddid] ** 2
    return dict(u=cat("u").astype(float), v=cat("v").astype(float), vis=vis.astype(complex), weight=weight, ddid=ddid)


def prepare(args, out):
    """``(Problem, data_dir)``: the real data (``--data``), or the tiny set under ``out / 'tiny_data'`` (synthetic, or decimated from ``--data``)."""
    out = Path(out)
    if args.tiny:
        tdir = out / "tiny_data"
        if args.data:
            _, n = lib.decimate_data(args.data, tdir, npix=64, pixel_mas=25.0)
            npix, px = 64, 25.0
        else:
            lib.make_tiny_data(tdir)
            npix, px = 32, 25.0
        data_dir = tdir
    else:
        if not args.data:
            raise SystemExit("--data DIR (the ddid_NN.npz of alma_imlup_read) is required without --tiny")
        data_dir, npix, px = Path(args.data), args.npix, args.pixel_mas
    n_vis = sum(len(np.load(p)["u"]) for p in sorted(Path(data_dir).glob("ddid_*.npz")))
    prob = lib.Problem(npix=npix, pixel_mas=px, lam_m=(args.lam_m if args.lam_m is not None else (1e-4 if args.tiny else lib.LAM_M)), n_vis=int(n_vis), start_flux_jy=args.start_flux, shat=args.shat,
                       data=str(data_dir), tiny=bool(args.tiny))
    return prob, data_dir


def versions(names):
    out = {}
    for n in names:
        try:
            from importlib import metadata

            out[n] = metadata.version(n)
        except Exception:  # noqa: BLE001
            out[n] = None
    return out


# ----------------------------------------------------------------------------------------------------------------
# virgil side
# ----------------------------------------------------------------------------------------------------------------


def _jax_gpu_name():
    import jax

    devs = [d for d in jax.devices() if d.platform == "gpu"]
    return devs[0].device_kind if devs else None


def matched_objective(ac, va, s2prob, problem):
    """``alma_certify.VirgilObjective`` on MPoL's entropy: weight ``lam_f_equivalent(lam_r(N, lambda_M), flux)`` (``--reg mem:lambda_M``) and the default image
    p dx^2 / e, so that ``w/F sum [f ln(f/q) - f + q]`` is ``lam_R S_M`` up to the constant ``c n q``. Start: the shared flat image."""

    class Matched(ac.VirgilObjective):
        def __init__(self):
            w = va.lam_f_equivalent(va.lam_r(problem.n_vis, problem.lam_m), flux=s2prob.flux, pixel_mas=problem.pixel_mas)
            super().__init__(s2prob, w)
            c = lib.entropy_coefficient(problem)
            if abs(w / s2prob.flux - c) > 1e-9 * c:
                raise RuntimeError(f"virgil_bridge's mem weight ({w / s2prob.flux:.6g} per Jy) and the benchmark's entropy coefficient ({c:.6g}) disagree")
            self.q = problem.q_skilling
            self.f_start = problem.start_jy_arcsec2 * problem.cell_arcsec**2
            self.const = c * self.n * self.q          # J_alma = (1/2 f'Tf - r'f) + lam_R S_M + const

        def flat(self):
            return np.full(self.n, self.f_start)

    return Matched()


def _alma_provenance(ac):
    """The imported virgil's commit (``alma_certify.provenance``; ``common.provenance`` reads the bench venv's pin file, which the
    cluster's virgil env does not have)."""
    try:
        return ac.provenance()
    except Exception as e:  # noqa: BLE001 - provenance only, recorded as the error
        return {"error": repr(e)}


def run_virgil(args, problem, data_dir, out):
    os.environ.setdefault("JAX_PLATFORMS", "cuda" if args.device == "gpu" else "cpu")
    import jax

    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, str(common.ROOT / "src"))
    import virgil_bridge.alma as va
    import virgil_bridge.alma_certify as ac
    import virgil_bridge.alma_lambda as vl
    import virgil_bridge.alma_optim as ao

    if args.device == "gpu" and _jax_gpu_name() is None:
        raise SystemExit(f"--device gpu but JAX sees {jax.devices()}")
    d = Path(out) / "virgil"
    lib.fresh_run_dir(d)
    t = time.perf_counter()
    data = va.load_dir(data_dir)
    if problem.shat:
        data = dataclasses.replace(data, weight=np.asarray(data.weight, float) / read_shat(problem.shat, int(np.asarray(data.ddid).max()) + 1)[np.asarray(data.ddid)] ** 2)
    t_load = time.perf_counter() - t
    if len(data.u) != problem.n_vis:
        raise SystemExit(f"virgil read {len(data.u)} points, the problem has {problem.n_vis}")
    ref, _ = vl.reference_obs(data)
    flux = vl.flux_scale(data)
    t = time.perf_counter()
    s2 = ac.build_s2_problem(data, npix=problem.npix, pixel_mas=problem.pixel_mas, flux=flux, ref_obs=ref, gains=False, offsets=False, alpha=False)
    obj = matched_objective(ac, va, s2, problem)
    f0 = obj.flat()
    jax.block_until_ready(obj.term.arrays if hasattr(obj.term, "arrays") else f0)
    t_init = time.perf_counter() - t
    opts = {**ac.TUNED.get(args.optimiser, {}), **json.loads(args.opts or "{}")}

    # One-off cost: the same two-step run twice in this process. The first pays the jit compiles of value-and-gradient and Hessian-vector product, the second does not;
    # their difference is the compile time (reported, not charged to the timed fit). Both are discarded; the timed fit starts from the shared flat image again.
    steps = max(1, args.warmup_steps)
    # lbfgsb_newton stops its warm-up inside the L-BFGS-B phase, so its Newton phase (the HVP) is warmed separately
    warm = [(args.optimiser, opts)] + ([("newton_cg", ac.TUNED.get("newton_cg", {}))] if args.optimiser == "lbfgsb_newton" else [])
    t = time.perf_counter()
    for m, o in warm:
        ao.run(m, obj, f0, budget_s=1e9, out=None, max_steps=steps, **o)
    t_cold_steps = time.perf_counter() - t
    t = time.perf_counter()
    for m, o in warm:
        ao.run(m, obj, f0, budget_s=1e9, out=None, max_steps=steps, **o)
    t_warm_steps = time.perf_counter() - t

    np.savez(d / "snaps" / "snap_start.npz", f=f0, t=0.0, steps=0, geq=0)
    res = ao.run(args.optimiser, obj, f0, budget_s=args.max_time, out=d / "snaps" / "ao", snap_every=args.snap_every, **opts)
    stats = (jax.local_devices()[0].memory_stats() or {}) if args.device == "gpu" else {}
    run = dict(code="virgil", run_id=os.environ.get("BENCH_RUN_ID"), slurm_job_id=os.environ.get("SLURM_JOB_ID"), device=args.device, problem=asdict(problem), n_vis=problem.n_vis, n_param=problem.npix**2, optimiser=f"{args.optimiser} (alma_optim) {opts}",
               optimiser_name=args.optimiser, options=opts, t_load=t_load, t_init=t_init, t_cold_steps=t_cold_steps, t_warm_steps=t_warm_steps,
               t_compile=max(0.0, t_cold_steps - t_warm_steps), warmup_steps=steps, wall_s=res.wall, reason=res.reason, steps=res.steps, geq=res.geq, grads=res.grads, hvps=res.hvps,
               n_snapshots=len(res.snapshots), peak_gpu_gb=stats.get("peak_bytes_in_use", float("nan")) / 1e9 if stats else None, gpu=_jax_gpu_name(), max_time=args.max_time,
               snap_every=args.snap_every, flux_ref=flux, weight_w=obj.weight, const_skilling_to_mpol=obj.const, size="tiny" if args.tiny else "full",
               versions=versions(("virgil-astro", "jax", "jaxlib", "numpy", "scipy")), provenance={**common.provenance(), "alma": _alma_provenance(ac)}, args=vars(args),
               what_is_timed="the optimiser loop (Meter clock) from the first accepted-step bookkeeping of the timed run; jit compile, data read, Toeplitz precompute and snapshot writing are outside")
    lib.save_final_image(d / "final_image.npz", res.f, problem, code="virgil", wall_s=res.wall, steps=res.steps)
    lib.write_json(d / "run.json", run)
    say(f"virgil: {res.reason} after {res.wall:.1f} s, {res.steps} steps, {res.geq} gradient-equivalents, {len(res.snapshots)} snapshots; compile {run['t_compile']:.1f} s; wrote {d}")
    return run


# ----------------------------------------------------------------------------------------------------------------
# MPoL side
# ----------------------------------------------------------------------------------------------------------------


def build_mpol(problem, device):
    """MPoL's modules for the common problem (``mpol.images.BaseCube`` -> ``ImageCube`` -> ``fourier.NuFFT``, the IM Lup example's ``Net`` without its Gaussian
    base layer and nuisance parameters). Returns ``(bcube, icube, nufft, params)``; the only trainable parameter is the base cube."""
    import torch
    from mpol import coordinates, fourier, images

    coords = coordinates.GridCoords(cell_size=problem.cell_arcsec, npix=problem.npix)
    kw = {} if problem.start_flux_jy is None else dict(base_cube=torch.full((1, problem.npix, problem.npix), float(problem.start_base_cube)))
    bcube = images.BaseCube(coords=coords, nchan=1, **kw)
    icube = images.ImageCube(coords=coords, nchan=1)
    nufft = fourier.NuFFT(coords=coords, nchan=1)
    mods = torch.nn.ModuleList([bcube, icube, nufft]).to(device)
    return mods[0], mods[1], mods[2], list(mods[0].parameters())


def mpol_image(bcube, problem):
    """The base cube's image as virgil pixel flux (Jy/pixel, row 0 North): ``unpack(softplus(base_cube)) dx^2``."""
    import torch

    with torch.no_grad():
        packed = bcube()[0].detach().double().cpu().numpy()
    return lib.unpack(packed) * problem.cell_arcsec**2


def run_mpol(args, problem, data_dir, out):
    import torch
    from mpol import losses

    gpu = args.device == "gpu"
    if gpu and not torch.cuda.is_available():
        raise SystemExit("--device gpu but torch.cuda is not available")
    dev = torch.device("cuda" if gpu else "cpu")
    d = Path(out) / "mpol"
    lib.fresh_run_dir(d)
    sync = (lambda: torch.cuda.synchronize()) if gpu else (lambda: None)
    t = time.perf_counter()
    arr = read_arrays(data_dir, problem.shat)
    t_load = time.perf_counter() - t
    if len(arr["u"]) != problem.n_vis:
        raise SystemExit(f"MPoL read {len(arr['u'])} points, the problem has {problem.n_vis}")
    torch.manual_seed(args.seed)
    t = time.perf_counter()
    bcube, icube, nufft, params = build_mpol(problem, dev)
    # data resident on the device in the example's own precision (float32 / complex64), the example's DataLoader replaced by a device-side shuffle (see README)
    uu, vv = (torch.tensor(arr[k], dtype=torch.float32, device=dev) for k in ("u", "v"))
    dat = torch.tensor(arr["vis"].astype(np.complex64), device=dev)
    wt = torch.tensor(arr["weight"], dtype=torch.float32, device=dev)
    n = len(uu)
    del arr
    state0 = {k: v.clone() for k, v in bcube.state_dict().items()}

    def new_optimiser():
        return torch.optim.AdamW(params, lr=args.lr)

    def batch_loss(idx):
        vis = nufft(icube(bcube()), uu[idx], vv[idx])[0]
        return losses.neg_log_likelihood_avg(vis, dat[idx], wt[idx]) + problem.lam_m * losses.entropy(icube.packed_cube, prior_intensity=lib.PRIOR, tot_flux=lib.F_TOT)

    sync()
    t_init = time.perf_counter() - t

    # One-off cost: a few real steps (the first pays CUDA / cuFFT / kernel set-up and autograd's first pass), timed one by one; then the model and optimiser are put back
    # to the shared flat start. ``t_compile`` is the first step's excess over the median of the later ones plus nothing else: the warm-up as a whole is outside the timed fit.
    opt = new_optimiser()
    g = torch.Generator(device=dev).manual_seed(args.seed)
    step_t = []
    t_w = time.perf_counter()
    for _ in range(max(4, args.warmup_steps)):
        t = time.perf_counter()
        idx = torch.randint(0, n, (min(lib.BATCH, n),), device=dev, generator=g)
        opt.zero_grad()
        batch_loss(idx).backward()
        opt.step()
        sync()
        step_t.append(time.perf_counter() - t)
    t_warmup = time.perf_counter() - t_w
    t_compile = max(0.0, step_t[0] - float(np.median(step_t[1:])))
    with torch.no_grad():
        bcube.load_state_dict(state0)
    opt = new_optimiser()
    torch.manual_seed(args.seed)

    snaps = []
    paused = 0.0
    last_loss = [float("nan")]

    def snapshot(step, epoch, el):
        nonlocal paused
        c0 = time.perf_counter()
        f = mpol_image(bcube, problem)
        np.savez(d / "snaps" / f"snap_{len(snaps):04d}.npz", f=f, t=el, steps=step, epoch=epoch, batch_loss=last_loss[0])
        snaps.append(dict(t=el, steps=step, epoch=epoch))
        paused += time.perf_counter() - c0

    snapshot(0, 0, 0.0)
    snapshot_every = args.snap_every
    t0 = time.perf_counter()
    paused = 0.0                              # the start snapshot is before the clock
    step = epoch = 0
    next_snap = snapshot_every
    check = max(1, args.check_every)
    done = False
    while not done:
        perm = torch.randperm(n, device=dev)
        for b in range(0, n, lib.BATCH):
            idx = perm[b:b + lib.BATCH]
            opt.zero_grad()
            loss = batch_loss(idx)
            loss.backward()
            opt.step()
            step += 1
            if step % check == 0:
                sync()
                el = time.perf_counter() - t0 - paused
                if el >= next_snap or el >= args.max_time:
                    last_loss[0] = float(loss.item())
                    snapshot(step, epoch, el)
                    while next_snap <= el:
                        next_snap += snapshot_every
                if el >= args.max_time:
                    done = True
                    break
        else:
            opt.step()                        # sgd.py steps once more at the end of every epoch
            epoch += 1
    sync()
    wall = time.perf_counter() - t0 - paused
    if not snaps or snaps[-1]["steps"] != step:
        last_loss[0] = float(loss.item())
        snapshot(step, epoch, wall)
    stats = torch.cuda.max_memory_allocated() / 1e9 if gpu else None
    gpu_name = torch.cuda.get_device_name(0) if gpu else None
    check_rec = mpol_own_chi2(args, problem, bcube, uu, vv, dat, wt, dev) if args.mpol_check else None
    run = dict(code="mpol", run_id=os.environ.get("BENCH_RUN_ID"), slurm_job_id=os.environ.get("SLURM_JOB_ID"), device=args.device, problem=asdict(problem), n_vis=problem.n_vis, n_param=problem.npix**2, optimiser=OPTIMISER_MPOL, optimiser_name="adamw",
               options=dict(lr=args.lr, batch=lib.BATCH, weight_decay=0.01, betas=[0.9, 0.999], seed=args.seed, dtype="float32", nufft="torchkbnufft table interpolation"),
               t_load=t_load, t_init=t_init, t_warmup=t_warmup, t_first_step=step_t[0], t_step_median=float(np.median(step_t[1:])), t_compile=t_compile,
               warmup_steps=len(step_t), wall_s=wall, reason="budget", steps=step, epochs=epoch, n_snapshots=len(snaps), peak_gpu_gb=stats, gpu=gpu_name, max_time=args.max_time,
               snap_every=args.snap_every, size="tiny" if args.tiny else "full", mpol_own_chi2=check_rec,
               versions=versions(("torch", "mpol", "torchkbnufft", "numpy")), provenance=common.provenance(extra_packages=("torch", "mpol", "torchkbnufft")), args=vars(args),
               what_is_timed="the AdamW loop (device-synchronised clock) after the warm-up steps and the reset to the flat start; data read, upload, model build and snapshot "
                             "writing are outside, the data are resident on the device (the example's DataLoader is not timed)")
    lib.save_final_image(d / "final_image.npz", mpol_image(bcube, problem), problem, code="mpol", wall_s=wall, steps=step)
    lib.write_json(d / "run.json", run)
    say(f"mpol: {step} steps ({epoch} epochs) in {wall:.1f} s, {len(snaps)} snapshots; wrote {d}")
    return run


def mpol_own_chi2(args, problem, bcube, uu, vv, dat, wt, dev, chunk=10**6):
    """MPoL's own float64 chi^2 of the final image over all points (its NuFFT, table interpolation): a cross-check of the evaluator, reported in ``run.json``."""
    import torch
    from mpol import fourier

    with torch.no_grad():
        P = bcube().detach().double()
        nu = fourier.NuFFT(coords=bcube.coords, nchan=1).to(dev).double()
        chi2 = 0.0
        for i in range(0, len(uu), chunk):
            sl = slice(i, i + chunk)
            m = nu(P, uu[sl].double(), vv[sl].double())[0]
            chi2 += float((wt[sl].double() * (dat[sl].to(torch.complex128) - m).abs() ** 2).sum())
    return dict(chi2_raw=chi2, note="MPoL's torchkbnufft table interpolation, float64, final iterate")


# ----------------------------------------------------------------------------------------------------------------
# the evaluator (virgil environment)
# ----------------------------------------------------------------------------------------------------------------


class Scorer:
    """The common objective R = 1/2 chi2 + lam_R S_M of any pixel image, in float64: chi^2 by virgil's direct NUFFT at accuracy 1e-12 (``virgil_bridge.alma.EPS_SCORE``,
    as the P3 scores) with the nuisances at nominal; S_M by ``imlup_lib.mpol_entropy_term``, MPoL's formula written out in numpy. Both codes' iterates go through
    this one function (neither code's own loss is used), which is what makes the comparison matched."""

    def __init__(self, data, problem, *, chunk=10**6):
        import jax.numpy as jnp
        import virgil_bridge.alma as va
        import virgil_bridge.alma_lambda as vl
        from virgil import LinearImage
        from virgil.radio import CalibrationNuisance

        self.va, self.problem, self.n = va, problem, len(data.u)
        ref, _ = vl.reference_obs(data)
        flux = vl.flux_scale(data)
        self.nuis = CalibrationNuisance(data, ref_obs=ref, alpha=False, gains=False, offsets=False, sigmas=False, fit_flux=False)
        self.defaults = {k: jnp.asarray(v, float) for k, v in self.nuis.defaults().items()}
        shift = -problem.pixel_mas / 2.0
        self.scene = lambda values: LinearImage(values["pixels"], problem.pixel_mas, dra=shift, ddec=shift, ft="nufft", parametrization="sqrt", reference_flux=flux)
        self.chunks = []
        for i in range(0, self.n, int(chunk)):
            keep = np.zeros(self.n, bool)
            keep[i:i + int(chunk)] = True
            self.chunks.append(data.subset(keep))

    def chi2(self, f):
        import jax.numpy as jnp

        values = dict(self.defaults)
        values["pixels"] = jnp.sqrt(jnp.asarray(np.asarray(f, float))).reshape(self.problem.npix, self.problem.npix)
        total = 0.0
        with self.va.ft_eps(self.va.EPS_SCORE):
            scene = self.scene(values)
            for sub in self.chunks:
                m = np.asarray(sub.model(scene, values, self.nuis))
                total += float(np.sum(np.asarray(sub.weight, float) * np.abs(np.asarray(sub.vis) - m) ** 2))
        return total

    def __call__(self, f):
        chi2 = self.chi2(f)
        return dict(J=0.5 * chi2 + lib.mpol_entropy_term(f, self.problem), chi2_raw=chi2, chi2_per_n=chi2 / (2 * self.n), entropy_term=lib.mpol_entropy_term(f, self.problem),
                    flux=float(np.sum(f)), n_vis=self.n)


def snapshot_files(run_dir):
    return sorted(Path(run_dir, "snaps").rglob("snap*.npz"))


def snapshot_key(run_dir, p):
    """The ``scored.json`` cache key of snapshot ``p``: a rewritten snapshot (new mtime or size) is scored again under a new key."""
    st = Path(p).stat()
    return f"{Path(p).relative_to(run_dir)}@{st.st_mtime_ns}:{st.st_size}"


def score_code(scorer, run_dir, *, log=say):
    """Score every snapshot of one code (cached per file in ``scored.json``); records sorted by ``t``."""
    cache_path = Path(run_dir) / "scored.json"
    cache = lib.read_json(cache_path) if cache_path.exists() else {}
    recs = []
    for p in snapshot_files(run_dir):
        key = snapshot_key(run_dir, p)
        if key not in cache:
            z = np.load(p)
            cache[key] = dict(scorer(z["f"]), t=float(z["t"]), steps=int(z["steps"]), geq=(int(z["geq"]) if "geq" in z else None), file=str(p.relative_to(run_dir)))
            log(f"  {run_dir.name}/{key}: t {cache[key]['t']:.1f} s  J {cache[key]['J']:.9g}  chi2/2N {cache[key]['chi2_per_n']:.6f}")
            lib.write_json(cache_path, cache)
        recs.append(cache[key])
    return sorted(recs, key=lambda r: r["t"])


def row_for(c, run, scored, target, problem, *, run_id=None, slurm_job_id=None):
    """The row of code ``c`` from its ``run.json`` dict, scored records, ``target.json`` dict and ``Problem``: the score phase's last step, also used by ``alma/rebuild_rows.py``.

    ``settings["run"]`` and ``["slurm_job_id"]`` are the timed run's (``run.json``'s ``run_id`` / ``slurm_job_id``, or the arguments), not the scoring process's
    environment; with neither, ``build_row``'s own environment fallback applies (the score phase in the same job)."""
    ident = {k: v for k, v in (("run", run_id or run.get("run_id")), ("slurm_job_id", slurm_job_id or run.get("slurm_job_id"))) if v}
    return lib.build_row(code=c, size=run.get("size", "full"), run=run, scored=scored, target=target, device=run["device"], provenance=run.get("provenance"),
                         settings=dict(optimiser=run["optimiser_name"], optimiser_options=run["options"], versions=run["versions"], max_time=run["max_time"],
                                       snap_every=run["snap_every"], lam_m=problem.lam_m, objective="R = 1/2 chi2 + 2 N lam_M S_M, MPoL entropy (p=1e-4, F_tot=0.253), no kernel",
                                       start_flux_jy=problem.start_flux, grid=f"{problem.npix}x{problem.npix} at {problem.pixel_mas} mas", nuisances="frozen at nominal",
                                       weights=("as read" if not problem.shat else f"as read / s_d^2 ({problem.shat})"), evaluator="direct NUFFT eps 1e-12, float64 (virgil)",
                                       t_cold_def="t_compile + t_warm[0] (t_init separate)", wall_s_run=run["wall_s"], run_reason=run["reason"], **ident))


def stored_target(path, j_start):
    """A ``target.json`` kept from an earlier run (``--target-file``), after the checks that make it this problem's: it must carry a target, a tolerance and
    the objective at the shared start, and that start must be the J of the iterates being scored (a target of another grid, data set or flat start would
    otherwise be charged to the codes silently). ``target["source"]`` records the file and its sha256; the row keeps it."""
    import hashlib

    raw = Path(path).read_bytes()
    target = json.loads(raw)
    missing = [k for k in ("target", "tol", "j_start", "rule", "converged", "worse_converged", "worse_code") if k not in target]
    if missing:
        raise SystemExit(f"--target-file {path}: no {missing} (not a target.json written by --score)")
    if abs(target["j_start"] - j_start) > 1e-6 * abs(j_start):
        raise SystemExit(f"--target-file {path}: its J_start {target['j_start']:.9g} is not the J of the iterates at t = 0 ({j_start:.9g}): a target of another problem or start")
    if target.get("valid", True) is False:
        raise SystemExit(f"--target-file {path} is marked invalid: {target.get('why_invalid')}")
    target["source"] = dict(file=Path(path).name, sha256=hashlib.sha256(raw).hexdigest())
    return target


def cmd_score(args):
    out = Path(args.out)
    os.environ.setdefault("JAX_PLATFORMS", "cuda" if args.device == "gpu" else "cpu")
    import jax

    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, str(common.ROOT / "src"))
    import virgil_bridge.alma as va

    if args.device == "gpu" and _jax_gpu_name() is None:
        raise SystemExit(f"--device gpu but JAX sees {jax.devices()}")
    codes = [c for c in ("virgil", "mpol") if (out / c / "run.json").exists()]
    if args.code:
        codes = [c for c in codes if c == args.code]
    if not codes:
        raise SystemExit(f"no run.json under {out}/virgil or {out}/mpol")
    runs = {c: lib.read_json(out / c / "run.json") for c in codes}
    problem = lib.Problem(**runs[codes[0]]["problem"])
    for c in codes[1:]:
        diff = problem.same_problem(runs[c]["problem"])
        if diff:
            raise SystemExit(f"the two runs are not the same problem: {diff} differ")
    data = va.load_dir(problem.data)
    if problem.shat:
        data = dataclasses.replace(data, weight=np.asarray(data.weight, float) / read_shat(problem.shat, int(np.asarray(data.ddid).max()) + 1)[np.asarray(data.ddid)] ** 2)
    scorer = Scorer(data, problem)
    scored = {c: score_code(scorer, out / c) for c in codes}
    starts = {c: scored[c][0] for c in codes}
    for c in codes:
        if starts[c]["t"] != 0.0:
            raise SystemExit(f"{c}: no start iterate at t = 0")
    j0 = [s["J"] for s in starts.values()]
    if max(j0) - min(j0) > 1e-6 * abs(max(j0)):             # MPoL starts in float32
        raise SystemExit(f"the two codes did not start from the same image (J_start {j0})")
    if args.target_file:
        target = stored_target(args.target_file, j0[0])
    else:
        if len(codes) < 2 and args.target is None:
            raise SystemExit("one code only: give --target J or --target-file (the matched target needs both codes' converged objectives)")
        conv = {c: lib.converged_objective(scored[c]) for c in codes}
        target = lib.make_target(conv, j0[0], tol_frac=args.tol_frac, tol_abs=args.tol_abs, fixed=args.target)
        wc = target["worse_code"]
        if wc in runs:
            target["set_by_budget"] = lib.set_by_budget(scored[wc], runs[wc].get("wall_s"))
    # The evaluator scores MPoL's iterates with virgil's transform and layout; MPoL's own float64 chi^2 of its final image must
    # agree, or a convention error (flip, half pixel, conjugation) would be charged to MPoL. A gate, not a note.
    check = {}
    if "mpol" in codes:
        own = runs["mpol"].get("mpol_own_chi2")
        if own:
            last = max(scored["mpol"], key=lambda r: r["t"])
            rel = abs(last["chi2_raw"] / own["chi2_raw"] - 1)
            check = dict(evaluator_chi2=last["chi2_raw"], mpol_chi2=own["chi2_raw"], rel=rel, tol=args.check_tol, passed=bool(rel <= args.check_tol))
        else:
            check = dict(passed=False, why="the MPoL run recorded no chi^2 of its own")
        lib.write_json(out / "mpol_vs_evaluator.json", check)
        say(f"MPoL's own float64 chi2 vs the evaluator at its last iterate: {check}")
        target["evaluator_check"] = check
        if not check["passed"] and target.get("valid", True):
            target.update(valid=False, why_invalid=f"evaluator disagrees with MPoL's own chi^2: {check}")
    if not args.target_file:
        lib.write_json(out / "target.json", target)
    say(f"target {target['target']:.9g} ({target['rule']}; worse converged {target['worse_converged']:.9g} by {target['worse_code']}, tol {target['tol']:.3g}); J_start {j0[0]:.9g}"
        f"; valid {target.get('valid', True)}; set by budget {target.get('set_by_budget')}")
    rows_dir = Path(args.rows_dir) if args.rows_dir else None
    for c in codes:
        run = runs[c]
        row = row_for(c, run, scored[c], target, problem)
        path = common.write_row(row, out_dir=rows_dir)
        say(f"{c}: {row['status']}  matched {row['accuracy']['matched_objective']}  t_warm {row['t_warm']}  J_reached {row['accuracy']['objective_reached']:.9g}  "
            f"chi2/2N {row['accuracy']['chi2_per_n']}  -> {path}")
    return 0


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--code", choices=["virgil", "mpol"], help="run phase: which code; with --score: restrict the rows written to this code")
    p.add_argument("--score", action="store_true", help="score phase (virgil env): score both codes' iterates, set the target, write the rows")
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    p.add_argument("--max-time", type=float, default=900.0, help="seconds on the code's own training clock (virgil: its budget; mpol: the whole run, it cannot stop at a target it does not score)")
    p.add_argument("--out", required=True, help="run directory (virgil/, mpol/, target.json)")
    p.add_argument("--data", help="directory of ddid_NN.npz (alma_imlup_read); with --tiny: decimated into a small set instead")
    p.add_argument("--tiny", action="store_true", help="small synthetic data on a 32^2 grid (64^2 decimated from --data) for smoke tests")
    p.add_argument("--shat", help="directory of ddid_NN.json (alma_imlup_read): weights divided by s_d^2 for both codes (default: weights as read)")
    p.add_argument("--npix", type=int, default=lib.NPIX)
    p.add_argument("--pixel-mas", type=float, default=lib.PIXEL_MAS)
    p.add_argument("--lam-m", type=float, default=None, help="MPoL lambda_M (--reg mem:LAMBDA_M of alma_imlup_maxent.py); default 1e-9, and 1e-4 with --tiny (lam_R scales with N, the tiny set has 10^4 times fewer points)")
    p.add_argument("--start-flux", type=float, default=None, help="flat start total flux in Jy (default: MPoL's own, softplus(-3) in every pixel = 1.2837 Jy at 1028^2 x 5 mas)")
    p.add_argument("--snap-every", type=float, default=None, help="seconds between saved iterates (default: virgil 5, mpol 120; 1 in --tiny)")
    p.add_argument("--optimiser", choices=["newton_cg", "lbfgsb_newton", "lbfgsb"], default="newton_cg", help="virgil: alma_optim method (default G2's winner, dsharp_fit's production optimiser)")
    p.add_argument("--opts", help="virgil: JSON options overriding alma_certify.TUNED")
    p.add_argument("--warmup-steps", type=int, default=2, help="virgil: accepted steps of the two warm-up runs; mpol: at least 4")
    p.add_argument("--lr", type=float, default=lib.LR)
    p.add_argument("--seed", type=int, default=1, help="mpol: torch seed (sgd.py's default)")
    p.add_argument("--check-every", type=int, default=20, help="mpol: batches between clock checks")
    p.add_argument("--no-mpol-check", dest="mpol_check", action="store_false", help="mpol: skip the float64 own-chi2 of the final image")
    p.add_argument("--tol-frac", type=float, default=1e-3, help="score: tolerance as a fraction of the objective drop from the shared start to the worse converged objective")
    p.add_argument("--tol-abs", type=float, default=0.0, help="score: absolute floor of the tolerance (objective units)")
    p.add_argument("--check-tol", type=float, default=1e-3, help="score: largest relative difference allowed between the evaluator's chi^2 and MPoL's own at MPoL's last iterate "
                   "(a convention error moves it by orders more; MPoL's table-interpolated NuFFT sets the floor, 2e-5 on the tiny set)")
    p.add_argument("--target", type=float, help="score: a declared target objective instead of 'worse converged + tol'")
    p.add_argument("--target-file", help="score: reuse a target.json (for a repeat of one code against a fixed target)")
    p.add_argument("--rows-dir", help="score: where the rows go (default results/raw/)")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    unknown = sorted(set(lib.EMITTED_FLAGS) - set(common.FLAGS))
    if unknown:                                  # fail now, not after hours of GPU time in write_row (job 22286010)
        raise SystemExit(f"flags {unknown} emitted by imlup_lib.build_row are not in common.FLAGS")
    if args.score:
        return cmd_score(args)
    if not args.code:
        raise SystemExit("--code virgil|mpol (run phase) or --score")
    if args.snap_every is None:
        args.snap_every = 1.0 if args.tiny else (5.0 if args.code == "virgil" else 30.0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problem, data_dir = prepare(args, out)
    say(f"{args.code} on {args.device}: {problem.n_vis:,} points, {problem.npix}^2 at {problem.pixel_mas} mas, lambda_M {problem.lam_m:g} (lam_R {problem.lam_r:.4g}), "
        f"start {problem.start_flux:.4f} Jy flat, budget {args.max_time:g} s")
    (run_virgil if args.code == "virgil" else run_mpol)(args, problem, data_dir, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
