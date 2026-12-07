"""Simulation-based calibration of virgil.likelihood.numpyro_model, version 2.

Version 1 (scripts/sbc_numpyro.py) started every chain at the truth, in one
bright regime. Version 2 (criteria and design committed in design/sbc_v2.yml,
whose last git commit is recorded in every task output and in the summary) tests the
pipeline a user runs:

* each replicate's chains start from virgil's own grid search and MAP fit on
  that replicate's data (virgil.grid_fit.likelihood_grid, then
  virgil.fitting.fit), jittered per chain;
* the NUTS mass matrix is dense on (pa_vec, sep, flux) and the AngleVector
  ring is narrower (ring_width does not change the prior on the angle);
* two regimes: ``bright`` (flux log-uniform 0.02 to 0.1, as v1) and ``low``
  (1e-3 to 2e-2, so posteriors reach the flux lower bound). The campaign
  (VR-1) replaces ``low`` by ``low_astrometric`` (design/sbc_v2_addendum.yml:
  the same flux range with a 0.5 mas measurement of the companion's position,
  which removes the multimodality) and adds equivalence targets and counts
  (design/sbc_v2_precision.yml); ``spec()`` is the registered file alone and
  ``campaign_spec()`` is the file with both addenda, which ``run`` and
  ``aggregate`` use. ``--regime low`` runs the registered regime for smoke
  tests only: ``aggregate`` refuses its output;
* the test quantities are the five parameters and the joint log-likelihood
  of the data: the rank of log p(y | truth) among log p(y | draw) is uniform
  when the posterior is right.

The generative model is ours, as in v1: truths from NumPy under the stated
priors, data from crosscheck.simulate.observe.

    python scripts/sbc_v2.py run --regime R --task T --seed-base S --out DIR [--replicates N]
    python scripts/sbc_v2.py aggregate DIR [DIR ...] --summary FILE

``run`` writes DIR/task_<regime>_<T>.json after every replicate (a task
stopped by its time limit resumes). ``aggregate`` applies the committed
criteria: Holm at 1% over every rank test of every regime and quantity, a
sampler-health criterion per regime, and the equivalence targets of the
precision addendum.

Provenance (N1): every task and the summary carry the git commit and the byte
SHA-256 of each of the three criteria files, the SHA-256 of the ``.py`` files
of the virgil package that was imported, the lock-file hash, the seed base and
``virgil_dirty``. ``PIN_COMMIT`` and ``CRITERIA_COMMIT`` set no commit. A summary
whose runs lack any of it cannot pass (``provenance_ok``).
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import crosscheck.preregistration as prereg  # noqa: E402
from evidence import fields  # noqa: E402

CRITERIA_FILE = ROOT / "design" / "sbc_v2.yml"
ADDENDUM_FILE = ROOT / "design" / "sbc_v2_addendum.yml"  # replaces the low regime (see the file)
PRECISION_FILE = ROOT / "design" / "sbc_v2_precision.yml"  # equivalence targets and the counts that give them power
LOCK_FILES = ("uv.lock", "requirements-vr1.txt")  # the lock of the release workflow (V12); hashed if present
SEED_OFFSET = {"bright": 0, "low": 10_000_000, "low_astrometric": 10_000_000}


def _v1():
    spec = importlib.util.spec_from_file_location("sbc_numpyro", ROOT / "scripts" / "sbc_numpyro.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v1 = _v1()


def spec():
    """design/sbc_v2.yml as registered (regimes bright and low)."""
    import yaml

    return yaml.safe_load(CRITERIA_FILE.read_text())


def campaign_spec():
    """The VR-1 campaign: design/sbc_v2.yml with the addendum's regime in place of the one it removes, and the precision
    addendum's counts, targets and quantities."""
    import yaml

    s = spec()
    a = yaml.safe_load(ADDENDUM_FILE.read_text())
    for name in a["removed_regimes"]:
        s["regimes"].pop(name)
    s["regimes"].update(a["regimes"])
    s["astrometry"] = a["astrometry"]
    q = yaml.safe_load(PRECISION_FILE.read_text())
    for name, counts in q["counts"]["regimes"].items():
        s["regimes"][name].update(counts)
    s["counts"] = {**s["counts"], "min_replicates_per_regime": q["counts"]["min_replicates_per_regime"]}
    s["precision"] = q["precision"]
    s["must_hold"] = q["must_hold"]
    return s


def _design():
    """What the draw, start and sampling code reads: the campaign, plus the registered regimes the addendum removes,
    kept so that a smoke run of ``low`` still works (``aggregate`` refuses it)."""
    c = campaign_spec()
    return {**c, "regimes": {**spec()["regimes"], **c["regimes"]}}


def file_sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def virgil_tree_sha256():
    """N1: SHA-256 over the ``.py`` files of the virgil package this process imported, by the one recipe of
    ``evidence.fields.tree_digest`` (path, length, bytes per file) that V04 also records, so every campaign and the
    pytest header agree. Recorded and compared between tasks, tied to no expected value here: the readout (V11)
    compares it with TAG. ``virgil_commit`` is recorded when known and null otherwise."""
    return fields.tree_digest(fields.virgil_package_dir())


def env_hash():
    """The installed-environment hash of ``evidence.fields.lock_hash`` (the V04 meaning of "lock hash")."""
    return fields.lock_hash()


def lock_file_hash():
    """SHA-256 of the committed lock file, or None while the repository has none (V12 adds one)."""
    for name in LOCK_FILES:
        if (ROOT / name).is_file():
            return file_sha256(ROOT / name)
    return None


def git_criteria_commit(path):
    """The last commit of ``path``, from git only: ``CRITERIA_COMMIT`` is never trusted. Outside a git checkout (a
    ``git archive`` snapshot) it is None and the byte digests are the record."""
    top = subprocess.run(["git", "-C", str(pathlib.Path(path).resolve().parent), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode:
        return None
    return prereg.criteria_commit(path, root=pathlib.Path(top.stdout.strip()))  # the repository the file is in


def provenance():
    """What a task or a summary records about the code and criteria it ran. Refuses uncommitted criteria (the
    registered file first)."""
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)  # noqa: E731
    head, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", "src", "scripts", "design", "tests")
    in_git = head.returncode == 0 and status.returncode == 0  # HEAD resolves but status fails: dirty (True), not unknown
    # fail closed: a checkout is clean only if git says so; a git-archive snapshot is unknown (None)
    return {"vv_commit": head.stdout.strip() if head.returncode == 0 else None,
            "vv_dirty": (bool(status.stdout.strip()) if in_git else True if head.returncode == 0 else None),
            "criteria_commit": git_criteria_commit(CRITERIA_FILE),
            "addendum_criteria_commit": git_criteria_commit(ADDENDUM_FILE),
            "precision_criteria_commit": git_criteria_commit(PRECISION_FILE),
            "criteria_sha256": file_sha256(CRITERIA_FILE), "addendum_criteria_sha256": file_sha256(ADDENDUM_FILE),
            "precision_criteria_sha256": file_sha256(PRECISION_FILE),
            "virgil_tree_sha256": virgil_tree_sha256(), "env_hash": env_hash(), "lock_file_hash": lock_file_hash()}


def campaign_seed_base(freeze_sha, name="sbc_v2"):
    """N6: the seed base of a campaign, from the freeze sha (the rehearsal passes the literal string ``rehearsal``)."""
    return int(hashlib.sha256(f"{freeze_sha}:campaign:{name}".encode()).hexdigest()[:8], 16)


def virgil_dirty():
    """Whether the virgil tree this process runs was edited, or is not the one the installer's record describes.
    ``PIN_COMMIT`` is not trusted; the tree digest of ``provenance`` is the evidence."""
    from evidence.meta import virgil_source

    import virgil

    src = virgil_source()
    if not src.get("commit"):
        return True  # unknown provenance is not clean
    tree = pathlib.Path(virgil.__file__).resolve().parent
    url = src.get("url") or ""
    if url.startswith("file://"):
        root = pathlib.Path(url[len("file://"):]).resolve()
        if root not in (tree, *tree.parents):
            return True  # the imported tree is not the checkout the record describes (PYTHONPATH shadowing)
    else:
        from importlib import metadata

        site = pathlib.Path(str(metadata.distribution("virgil-astro").locate_file(""))).resolve()
        if site not in tree.parents:
            return True
    return not (src.get("dirty") is False and bool(src.get("commit")) and bool(url))  # None (git failed) is dirty


def design_hash():
    """What the registered file does not state: v1's array, noise and
    simulator constants, the sources of the code that draws, starts and
    samples, and our simulator's. Replicates combine only when it matches."""
    config = {"UTS3": v1.UTS3.tolist(), "WAVELENGTHS": v1.WAVELENGTHS.tolist(),
              "HOUR_ANGLES": v1.HOUR_ANGLES.tolist(), "PARAMS": list(v1.PARAMS)}
    h = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for fn in (v1.observe, draw_truth, start_from_fit, jittered_inits, replicate, v1.circular_rank, astrometry_term):
        h.update(inspect.getsource(fn).encode())
    for name in ("simulate.py", "sky.py", "array.py"):
        h.update((ROOT / "src" / "crosscheck" / name).read_bytes())
    return h.hexdigest()[:16]


def virgil_commit():
    """The installed virgil's recorded commit (the installer's record, PEP 610), or None. ``PIN_COMMIT`` is not read:
    the digest of the imported tree (``provenance``) is the evidence."""
    from evidence.meta import virgil_source

    return virgil_source().get("commit")


def draw_truth(rng, regime):
    s = _design()
    g, r = s["generative"], s["regimes"][regime]
    bounds = {"diam": (g["diam"]["lo"], g["diam"]["hi"]), "flux": (r["flux_lo"], r["flux_hi"]),
              "sep": (g["sep"]["lo"], g["sep"]["hi"]), "vis_scale": (g["vis_scale"]["lo"], g["vis_scale"]["hi"])}
    t = {k: float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) for k, (lo, hi) in bounds.items()}
    t["pa"] = float(rng.uniform(0.0, 360.0))
    return t


def observe(path, truth, rng):
    """v1's data (its noise levels are the registered ones: a test checks)."""
    v1.observe(path, truth, rng)


def _axis(a):
    f = np.geomspace if a["spacing"] == "log" else np.linspace
    return f(a["lo"], a["hi"], a["n"])


def astrometry_term(meas, sigma):
    """virgil's ``likelihoods=`` hook: the Gaussian measurement of the companion's
    offset (mas), as whitened residuals of the sampled (sep, pa)."""
    import jax.numpy as jnp

    meas = jnp.asarray(meas)

    def term(values):
        p = jnp.deg2rad(values["pa"])
        return (jnp.stack([values["sep"] * jnp.sin(p), values["sep"] * jnp.cos(p)]) - meas) / sigma

    return term


def start_from_fit(data, regime, meas=None):
    """virgil's own start: the best point of a likelihood grid over (diam,
    dra, ddec, flux), refined by the MAP fit with the sampler's priors.
    With ``meas`` (the addendum's regime) the grid is over the diameter and
    flux at the measured offset and the fit includes the measurement term.
    Returns the fitted values (constrained, plus pa in degrees) and whether
    the fit reported convergence."""
    import numpyro.distributions as dist
    from virgil import models as vm
    from virgil.angles import AngleVector
    from virgil.fitting import fit
    from virgil.grid_fit import best_grid_point, likelihood_grid

    s = _design()
    g, rr = s["sampler"]["grid"], s["regimes"][regime]
    template = vm.System(star=vm.UniformDisk(1.0), comp=vm.PointSource(0.01, 0.0, 0.0))
    flux_axis = np.geomspace(rr["flux_lo"], rr["flux_hi"], g["flux"]["n"])
    if meas is None:  # nothing known of the position: the grid searches it
        off = np.linspace(-g["offset_mas"]["half_width"], g["offset_mas"]["half_width"], g["offset_mas"]["n"])
        samples = {"star.diam": _axis(g["diam"]), "comp.dra": off, "comp.ddec": off, "comp.flux": flux_axis}
    else:  # a position measurement: the grid is over the diameter and flux at that offset
        samples = {"star.diam": _axis(s["astrometry"]["grid_diam"]), "comp.dra": np.array([meas[0]]),
                   "comp.ddec": np.array([meas[1]]), "comp.flux": flux_axis}
    # keywords: virgil 0.4 made data and grid keyword-only (the positional call invalidated the only earlier run)
    best = best_grid_point(likelihood_grid(model=template, data=data, grid=samples), samples)
    sep = float(np.hypot(best["comp.dra"], best["comp.ddec"]))
    pa = float(np.rad2deg(np.arctan2(best["comp.dra"], best["comp.ddec"])) % 360.0)
    gen = s["generative"]
    priors = {"diam": dist.LogUniform(gen["diam"]["lo"], gen["diam"]["hi"]),
              "flux": dist.LogUniform(rr["flux_lo"], rr["flux_hi"]),
              "sep": dist.LogUniform(gen["sep"]["lo"], gen["sep"]["hi"]),
              "pa": AngleVector(ring_width=s["sampler"]["ring_width"])}
    noise = {"vis_scale": dist.LogUniform(gen["vis_scale"]["lo"], gen["vis_scale"]["hi"])}
    # the grid's end points are the priors' bounds, where the unconstrained
    # transform is infinite: start the fit strictly inside the support
    bounds = {"diam": (gen["diam"]["lo"], gen["diam"]["hi"]), "flux": (rr["flux_lo"], rr["flux_hi"]),
              "sep": (gen["sep"]["lo"], gen["sep"]["hi"])}
    raw = {"diam": best["star.diam"], "flux": best["comp.flux"], "sep": sep}
    init = {k: float(np.clip(x, bounds[k][0] * 1.001, bounds[k][1] / 1.001)) for k, x in raw.items()}
    init |= {"pa": pa, "noise.vis_scale": 1.0}
    extra = {} if meas is None else {"likelihoods": [astrometry_term(meas, rr["astrometry_sigma_mas"])]}
    result = fit(scene, priors, data, noise=noise, init=init, **extra)
    v = result.values
    values = {"diam": float(v["diam"]), "flux": float(v["flux"]), "sep": float(v["sep"]), "pa": float(v["pa"]),
              "vis_scale": float(v["noise.vis_scale"])}
    info = {"grid": {k: float(x) for k, x in best.items()}, "fit_finite": bool(np.all(np.isfinite(list(values.values()))))}
    if not info["fit_finite"]:  # fall back to the grid's point rather than start the chains at NaN
        values = {k: init[k] for k in ("diam", "flux", "sep", "pa")} | {"vis_scale": 1.0}
    return values, bool(result.info.get("converged")), info


def scene(diam, flux, sep, pa):
    return v1.scene(diam, flux, sep, pa)


def jittered_inits(start, regime, rng, chains):
    """One constrained starting point per chain, the fit's jittered, kept
    inside the prior's support. With a position measurement (the addendum's
    regime) the position is jittered by an absolute offset in (dra, ddec)."""
    s = _design()
    j, g, rr = s["sampler"]["jitter"], s["generative"], s["regimes"][regime]
    bounds = {"diam": (g["diam"]["lo"], g["diam"]["hi"]), "flux": (rr["flux_lo"], rr["flux_hi"]),
              "sep": (g["sep"]["lo"], g["sep"]["hi"]), "vis_scale": (g["vis_scale"]["lo"], g["vis_scale"]["hi"])}
    absolute = "astrometry_sigma_mas" in rr
    out = []
    for _ in range(chains):
        c = {}
        for k, (lo, hi) in bounds.items():
            x = start[k] * np.exp(j[k] * rng.standard_normal())
            c[k] = float(np.clip(x, lo * 1.001, hi / 1.001))
        pa = np.deg2rad(start["pa"] + (0.0 if absolute else j["pa_deg"] * rng.standard_normal()))
        if absolute:  # isotropic jitter of the offset, in mas
            p0 = np.deg2rad(start["pa"])
            x = start["sep"] * np.array([np.sin(p0), np.cos(p0)]) + s["astrometry"]["position_jitter_mas"] * rng.standard_normal(2)
            c["sep"] = float(np.clip(np.hypot(*x), bounds["sep"][0] * 1.001, bounds["sep"][1] / 1.001))
            pa = np.arctan2(x[0], x[1])
        c["pa_vec"] = np.array([np.cos(pa), np.sin(pa)])
        out.append(c)
    return out


def replicate(seed, regime, override=None):
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro import handlers
    from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
    from numpyro.infer import MCMC, NUTS
    from numpyro.infer.util import unconstrain_fn

    from virgil.angles import AngleVector
    from virgil.likelihood import numpyro_model
    from virgil.oidata import OIData

    s = _design()
    smp, g, rr = dict(s["sampler"]), s["generative"], s["regimes"][regime]
    if override:  # a smoke run only: its outputs are refused by aggregate
        smp.update(zip(("warmup", "samples", "chains"), override))
    rng = np.random.default_rng(seed)
    truth = draw_truth(rng, regime)
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "sbc.fits"
        observe(path, truth, rng)
        data = OIData(str(path))
    priors = {"diam": dist.LogUniform(g["diam"]["lo"], g["diam"]["hi"]),
              "flux": dist.LogUniform(rr["flux_lo"], rr["flux_hi"]),
              "sep": dist.LogUniform(g["sep"]["lo"], g["sep"]["hi"]),
              "pa": AngleVector(ring_width=smp["ring_width"])}
    noise = {"vis_scale": dist.LogUniform(g["vis_scale"]["lo"], g["vis_scale"]["hi"])}
    meas, extra = None, {}
    if "astrometry_sigma_mas" in rr:  # a position measurement, drawn after the data from the same stream
        sigma = rr["astrometry_sigma_mas"]
        pr = np.deg2rad(truth["pa"])
        meas = np.array([truth["sep"] * np.sin(pr), truth["sep"] * np.cos(pr)]) + sigma * rng.standard_normal(2)
        extra = {"likelihoods": [astrometry_term(meas, sigma)]}
    model = numpyro_model(scene, priors, data, noise=noise, **extra)

    start, converged, start_info = start_from_fit(data, regime, meas)
    inits = jittered_inits(start, regime, rng, smp["chains"])
    names = {"diam": "diam", "flux": "flux", "sep": "sep", "pa_vec": "pa_vec", "vis_scale": "noise.vis_scale"}
    site_values = [{names[k]: v for k, v in c.items()} for c in inits]
    unconstrained = [unconstrain_fn(model, (), {}, c) for c in site_values]
    init_params = {k: jnp.stack([u[k] for u in unconstrained]) for k in unconstrained[0]}
    kernel = NUTS(model, dense_mass=[tuple(smp["dense_mass"])])
    mcmc = MCMC(kernel, num_warmup=smp["warmup"], num_samples=smp["samples"], num_chains=smp["chains"],
                chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.key(seed), init_params=init_params)
    grouped = mcmc.get_samples(group_by_chain=True)
    divergences = int(np.sum(np.asarray(mcmc.get_extra_fields()["diverging"])))

    def loglike_of(values):
        trace = handlers.trace(handlers.substitute(model, data=values)).get_trace()
        return trace["loglike"]["fn"].log_factor

    L = s["draws_per_replicate"]
    flat = {k: np.asarray(v).reshape((-1,) + np.asarray(v).shape[2:]) for k, v in grouped.items()}
    idx = np.linspace(0, flat["diam"].size - 1, L).round().astype(int)
    thinned = {k: jnp.asarray(flat[k][idx]) for k in ("diam", "flux", "sep", "pa_vec", "noise.vis_scale")}
    ll_draws = np.asarray(jax.jit(jax.vmap(loglike_of))(thinned))
    p = np.deg2rad(truth["pa"])
    at_truth = {"diam": truth["diam"], "flux": truth["flux"], "sep": truth["sep"],
                "pa_vec": jnp.array([np.cos(p), np.sin(p)]), "noise.vis_scale": truth["vis_scale"]}
    ll_truth = float(loglike_of(at_truth))

    sites = {"diam": "diam", "flux": "flux", "sep": "sep", "pa": "pa", "vis_scale": "noise.vis_scale"}
    out = {"seed": int(seed), "regime": regime, "truth": truth, "ranks": {}, "ess": {}, "rhat": {},
           "divergences": divergences, "fit_converged": converged, "start": {**start, **start_info},
           "loglike_truth": ll_truth, "measured_offset": None if meas is None else meas.tolist()}
    for name, site in sites.items():
        chain_draws = np.asarray(grouped[site])
        draws = chain_draws.reshape(-1)[idx]
        if name == "pa":
            out["ranks"][name] = v1.circular_rank(draws, truth["pa"])
            ang = np.deg2rad(chain_draws)
            vec = np.stack([np.cos(ang), np.sin(ang)])
            out["ess"][name] = float(min(effective_sample_size(c) for c in vec))
            out["rhat"][name] = float(max(split_gelman_rubin(c) for c in vec))
        else:
            out["ranks"][name] = int(np.sum(draws < truth[name]))
            out["ess"][name] = float(effective_sample_size(chain_draws))
            out["rhat"][name] = float(split_gelman_rubin(chain_draws))
    out["ranks"]["loglike"] = int(np.sum(ll_draws < ll_truth))
    return out


def run(args, replicate_fn=None):
    import os

    import jax

    jax.config.update("jax_enable_x64", True)  # before anything imports virgil (provenance hashes its tree)
    prov = provenance()  # refuses uncommitted criteria (the registered file first) before any draw is made
    import virgil

    s = _design()
    if args.regime not in s["regimes"]:
        raise SystemExit(f"unknown regime {args.regime}: {sorted(s['regimes'])}")
    reps_per_task = args.replicates or s["regimes"][args.regime]["replicates_per_task"]
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = virgil_commit()  # None when virgil has no VCS record: then virgil_dirty is true and the summary cannot pass
    path = out_dir / f"task_{args.regime}_{args.task:04d}.json"
    head = {"regime": args.regime, "task": args.task, "virgil_commit": commit, "virgil_dirty": virgil_dirty(),
            "seed_base": args.seed_base, **prov, "design_hash": design_hash(), "replicates_planned": reps_per_task,
            # the job script's PIN_COMMIT, recorded as an unverified label and used for nothing but refusing to resume a
            # task under another label; it sets no commit and enters no verdict
            "job_label_unverified": os.environ.get("PIN_COMMIT"),
            "override": [args.warmup, args.samples, args.chains] if args.warmup else None}
    results, start = [], time.time()
    if path.exists():  # resume a task stopped by its time limit
        old = json.loads(path.read_text())
        if {k: old.get(k) for k in head} != head:
            raise SystemExit(f"{path} was made with another commit, criteria, design or size: move it before rerunning")
        results = list(old["replicates"])
    done = {r["seed"] for r in results}
    replicate_fn = replicate_fn or replicate
    seeds = [args.seed_base + SEED_OFFSET[args.regime] + args.task * reps_per_task + k for k in range(reps_per_task)]

    def write():
        record = {**head, "virgil": getattr(virgil, "__version__", "?"), "complete": len(results) == len(seeds),
                  "replicates": results, "elapsed_s": time.time() - start}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1))
        tmp.rename(path)

    if done:
        print(f"resuming {path}: {len(done)} of {len(seeds)} replicates already done", flush=True)
    for seed in seeds:
        if seed in done:
            continue
        t0 = time.time()
        results.append(replicate_fn(seed, args.regime, head["override"]))
        write()
        print(f"replicate regime={args.regime} seed={seed} elapsed={time.time() - t0:.1f}s "
              f"ranks={results[-1]['ranks']}", flush=True)
    write()
    print(f"wrote {path} elapsed={time.time() - start:.0f}s")


def unhealthy(r, health):
    return (r["divergences"] > health["max_divergent_draws"] or max(r["rhat"].values()) > health["max_rhat"]
            or min(r["ess"].values()) < health["min_bulk_ess"])


def precision_tests(by_regime, s):
    """The equivalence tests of design/sbc_v2_precision.yml: for each regime and quantity the exact
    interval of the coverage of the central 68% and 95% intervals, and the interval of the mean
    rank, each at alpha per side, inside the registered margin around the nominal value."""
    from crosscheck import precision as P

    cfg = s["precision"]
    L, a, margins = s["draws_per_replicate"], cfg["alpha"], cfg["margins"]
    sd_rank = float(np.sqrt(((L + 1) ** 2 - 1) / 12.0)) / L
    out = {}
    for regime, reps in by_regime.items():
        for q in s["quantities"]:
            ranks = np.array([r["ranks"][q] for r in reps], dtype=int)
            n = ranks.size
            if n == 0:
                continue
            for level in (68, 95):
                accepted = np.abs(np.arange(L + 1) - L / 2) < level / 100 * (L + 1) / 2
                nominal, k = float(accepted.mean()), int(accepted[ranks].sum())
                ci = P.cp_interval(k, n, a)
                m = margins[f"coverage_{level}"]
                out[f"{regime}:{q}:coverage_{level}"] = {"estimate": k / n, "nominal": nominal, "ci": list(ci), "margin": m,
                                                          "met": P.inside(ci, nominal - m, nominal + m)}
            ci = P.mean_ci(float(ranks.mean()) / L, sd_rank, n, a)
            m = margins["mean_rank"]
            out[f"{regime}:{q}:mean_rank"] = {"estimate": float(ranks.mean()) / L, "nominal": 0.5, "ci": list(ci), "margin": m,
                                              "met": P.inside(ci, 0.5 - m, 0.5 + m)}
    return out


def analyse(by_regime, s):
    """The registered analysis of {regime: replicates}: Holm over every rank
    test, the sampler-health criterion per regime, the equivalence (precision)
    tests when ``s`` carries them (the campaign's spec does), descriptive extras."""
    L, bins, tests = s["draws_per_replicate"], s["rank_bins"], s["rank_tests"]
    health = s["sampler_health"]
    out = {"regimes": {}, "pvalues": {}}
    pv = out["pvalues"]
    for regime, reps in by_regime.items():
        entry = {"n": len(reps)}
        for q in s["quantities"]:
            ranks = np.array([r["ranks"][q] for r in reps], dtype=int)
            p = v1.rank_pvalues(ranks, L, bins, tests, s["ecdf_simulations"], s["ecdf_seed"]) if ranks.size else {}
            pv.update({f"{regime}:{q}:{t}": v for t, v in p.items()})
        bad = [r for r in reps if unhealthy(r, health)]
        div = [r for r in reps if r["divergences"] > 0]
        n = max(len(reps), 1)
        entry["health"] = {
            "unhealthy": len(bad), "unhealthy_fraction": len(bad) / n,
            "with_divergences": len(div), "divergent_fraction": len(div) / n,
            "high_rhat": sum(max(r["rhat"].values()) > health["max_rhat"] for r in reps),
            "low_ess": sum(min(r["ess"].values()) < health["min_bulk_ess"] for r in reps),
            "pass": bool(len(bad) / n <= health["max_unhealthy_fraction"]
                         and len(div) / n <= health["max_divergent_fraction"])}
        entry["enough"] = len(reps) >= s["counts"]["min_replicates_per_regime"]
        good = [r for r in reps if not unhealthy(r, health)]
        entry["exclude_unhealthy"] = {
            "n": len(good),
            "p": {q: v1.rank_pvalues(np.array([r["ranks"][q] for r in good], dtype=int), L, bins,
                                     ["chi2_bins", "mean_rank"]) for q in s["quantities"]} if good else {}}
        entry["fit_converged_fraction"] = float(np.mean([bool(r.get("fit_converged")) for r in reps])) if reps else 0.0
        out["regimes"][regime] = entry
    rejected = v1.holm(pv, s["family_alpha"]) if pv else {}
    out["rejected"] = sorted(k for k, v in rejected.items() if v)
    out["tests"] = len(pv)
    healthy = all(e["health"]["pass"] for e in out["regimes"].values())
    complete = set(out["regimes"]) == set(s["regimes"]) and all(e["enough"] for e in out["regimes"].values())
    if "precision" in s:
        prec = precision_tests(by_regime, s)
        out["precision"] = {"tests": prec, "expected": s["precision"]["tests"],
                            "not_met": sorted(k for k, v in prec.items() if not v["met"])}
        out["precision"]["all_met"] = bool(prec and not out["precision"]["not_met"] and len(prec) == out["precision"]["expected"])
    precise = out["precision"]["all_met"] if "precision" in s else True  # the registered file alone has no targets
    # a rank test that returns no finite p-value is not a pass (Holm would leave a NaN unrejected), and not a rerun-able gap
    expected_tests = len(s["regimes"]) * len(s["quantities"]) * len(s["rank_tests"])
    pvalues_ok = bool(pv) and all(np.isfinite(v) for v in pv.values()) and (not complete or len(pv) == expected_tests)
    out["pass"] = bool(pvalues_ok and not out["rejected"] and complete and healthy and precise)
    # fail: a rejection or an unhealthy regime; inconclusive: nothing rejected but the margins are not shown
    # "incomplete" is not a registered verdict: a run cut short (a regime under its count, or missing) is not a result,
    # so it must not be read as the final "inconclusive" (published, no rerun)
    out["outcome"] = ("pass" if out["pass"] else "fail" if (out["rejected"] or not healthy or not pvalues_ok)
                      else "incomplete" if not complete else "inconclusive")
    out["signals"] = out["rejected"] + ([] if pvalues_ok else ["pvalues:non-finite-or-missing"]) + [f"unhealthy:{r}" for r, e in out["regimes"].items() if not e["health"]["pass"]] \
        + [f"incomplete:{r}" for r in s["regimes"] if r not in out["regimes"] or not out["regimes"][r]["enough"]] \
        + ([f"margin:{k}" for k in out["precision"]["not_met"]] if "precision" in s else [])
    return out


PROVENANCE_KEYS = ("criteria_commit", "addendum_criteria_commit", "precision_criteria_commit", "criteria_sha256",
                   "addendum_criteria_sha256", "precision_criteria_sha256")


def _hex64(x):
    return isinstance(x, str) and len(x) == 64 and set(x) <= set("0123456789abcdef")


def aggregate(args):
    import jax

    jax.config.update("jax_enable_x64", True)
    prov = provenance()  # refuses uncommitted criteria (the registered file first)
    crit_commit = prov["criteria_commit"]
    s = campaign_spec()
    files = [f for d in args.dirs for f in sorted(pathlib.Path(d).glob("task_*_*.json"))]
    if not files:
        raise SystemExit(f"no results found (no task_<regime>_<task>.json) in {', '.join(map(str, args.dirs))}")
    by_regime = {}
    designs, commits, versions, seeds, partial = set(), set(), set(), [], 0
    runs = []
    for f in files:
        r = json.loads(f.read_text())
        if r.get("override"):
            raise SystemExit(f"{f} is a smoke run (sampler overridden): remove it")
        partial += not r.get("complete", True)
        runs.append(r)
        designs.add(r.get("design_hash"))
        commits.add(r.get("virgil_commit"))
        versions.add(r.get("virgil"))
        by_regime.setdefault(r["regime"], []).extend(r["replicates"])
        if r["regime"] in s["regimes"]:  # a smoke task of the registered `low` regime shares seeds with low_astrometric
            seeds += [x["seed"] for x in r["replicates"]]
    # a run made from a git-archive snapshot (the cluster) has no commit (None): its byte digests are checked below; runs
    # that name a commit must all name this checkout's
    named = [r for r in runs if r.get("criteria_commit")]
    if named and prereg.require_same_commit(named) != crit_commit:  # no override: changed criteria mean a rerun
        raise SystemExit(f"the runs used criteria commit {prereg.require_same_commit(named)}, this checkout has {crit_commit}: rerun")
    if designs != {design_hash()}:
        raise SystemExit(f"the experiment changed since the runs (design {designs} vs {design_hash()})")
    if len(commits) != 1:
        raise SystemExit(f"the tasks ran on different or unknown virgil commits: {commits}")
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"{len(seeds) - len(set(seeds))} replicates repeat a seed: each must be counted once")
    for key in PROVENANCE_KEYS[1:]:  # a recorded value must be this checkout's: changed criteria mean a rerun
        seen = {r.get(key) for r in runs}
        if seen - {None} and seen != {prov[key]}:
            raise SystemExit(f"the runs used {key} {sorted(map(str, seen))}, this checkout has {prov[key]}: rerun")
    for key in ("virgil_tree_sha256", "seed_base", "env_hash", "lock_file_hash", "vv_commit", "vv_dirty"):
        seen = {r.get(key) for r in runs}
        if len(seen) != 1 or (key == "lock_file_hash" and seen != {prov[key]}):
            raise SystemExit(f"{key} differs between the tasks or from this checkout: {sorted(map(str, seen))}; rerun")
    # what the summary needs in order to be able to pass (N1, N6): fail closed, never an exception, so that a run
    # that lacks any of it is still aggregated and reported, as a summary that cannot pass
    problems = []
    for r in runs:
        name = f"{r['regime']} task {r.get('task')}"
        sb = r.get("seed_base")
        reg = s["regimes"].get(r["regime"])
        if reg is None:
            problems.append(f"{name}: regime {r['regime']} is not a campaign regime (the registered low regime is smoke only)")
        else:  # the registered layout: tasks 0..tasks-1 of replicates_per_task each, whatever the task file says
            task, planned = r.get("task"), r.get("replicates_planned")
            if not isinstance(task, int) or isinstance(task, bool) or not 0 <= task < reg["tasks"]:
                problems.append(f"{name}: task is outside 0..{reg['tasks'] - 1}")
            if planned != reg["replicates_per_task"]:
                problems.append(f"{name}: replicates_planned {planned} is not the registered {reg['replicates_per_task']}")
            if not isinstance(sb, int) or isinstance(sb, bool):
                problems.append(f"{name}: no integer seed_base")
            elif [x["seed"] for x in r["replicates"]] != [sb + SEED_OFFSET[r["regime"]] + r["task"] * r["replicates_planned"] + k
                                                          for k in range(len(r["replicates"]))]:
                problems.append(f"{name}: seeds are not those of seed_base {sb}")
        if not _hex64(r.get("virgil_tree_sha256")):
            problems.append(f"{name}: no virgil tree digest")
        if not _hex64(r.get("env_hash")):
            problems.append(f"{name}: no environment hash (env_hash)")
        if r.get("virgil_dirty") is not False:
            problems.append(f"{name}: virgil_dirty is {r.get('virgil_dirty')!r}, not false")
        # the byte digests are always required; the commits only of a run made in a git checkout (vv_commit named)
        needed = PROVENANCE_KEYS if r.get("vv_commit") is not None else [k for k in PROVENANCE_KEYS if k.endswith("_sha256")]
        if any(not r.get(k) for k in needed):
            problems.append(f"{name}: criteria commits or digests missing")
    task_ids = {g: sorted(r["task"] for r in runs if r["regime"] == g) for g in by_regime}
    print(f"{len(files)} task files ({partial} incomplete), {len(seeds)} replicates", file=sys.stderr)
    out = analyse({g: v for g, v in by_regime.items() if g in s["regimes"]}, s)
    if problems:
        out["pass"] = False
        out["outcome"] = "invalid"
        out["signals"] = out["signals"] + [f"provenance:{x}" for x in problems]
    summary = {"version": 2, "tasks": len(files), "incomplete_tasks": partial, "virgil": sorted(map(str, versions)),
               "virgil_dirty": any(r.get("virgil_dirty") is not False for r in runs), "virgil_commit": commits.pop(),
               "criteria_file": CRITERIA_FILE.relative_to(ROOT).as_posix(),
               "addendum_file": ADDENDUM_FILE.relative_to(ROOT).as_posix(),
               "precision_file": PRECISION_FILE.relative_to(ROOT).as_posix(),
               **prov, "virgil_tree_sha256": runs[0].get("virgil_tree_sha256"),
               "env_hash": runs[0].get("env_hash"), "seed_base": runs[0].get("seed_base"),
               # what produced the draws (None for a git-archive snapshot: unknown, checked by the readout); the
               # aggregating checkout is recorded apart, and fails closed
               "vv_commit": runs[0].get("vv_commit"), "vv_dirty": (None if all(r.get("vv_dirty") is None for r in runs) else any(r.get("vv_dirty") is not False for r in runs)),
               "aggregate_vv_commit": prov["vv_commit"], "aggregate_vv_dirty": prov["vv_dirty"] is not False,
               "provenance_ok": not problems, "provenance_problems": problems, "task_ids": task_ids,
               "design_hash": design_hash(), "criteria": s, **out}
    text = json.dumps(_finite(summary), indent=1, allow_nan=False)
    if args.summary:
        pathlib.Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.summary).write_text(text + "\n")
    print(text)


def _finite(x):
    """JSON without NaN or Infinity tokens: a non-finite number is written as null."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x if not isinstance(x, float) or np.isfinite(x) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--regime", required=True)
    r.add_argument("--task", type=int, required=True)
    r.add_argument("--replicates", type=int, default=0, help="per task (default: the registered number)")
    r.add_argument("--seed-base", type=int, default=20261007,
                   help="recorded. The campaign passes int(sha256(freeze_sha + ':campaign:sbc_v2')[:8], 16) "
                        "(campaign_seed_base); the default is the registered v2 base, for smoke runs")
    r.add_argument("--warmup", type=int, default=0, help="smoke runs only (with --samples, --chains)")
    r.add_argument("--samples", type=int, default=0)
    r.add_argument("--chains", type=int, default=0)
    r.add_argument("--out", required=True)
    a = sub.add_parser("aggregate")
    a.add_argument("dirs", nargs="+")
    a.add_argument("--summary")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else aggregate(args)


if __name__ == "__main__":
    main()
