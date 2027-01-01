"""Evidence weights against joint NUTS for the Gaussian-process hyperparameters.

Controlled comparison of virgil's provisional INLA-style weights
(``virgil.imaging.evidence_weights``, ``virgil.ensemble.hyper_weights`` and
``hyper_samples``) with NUTS sampling the latents, flux, sigma and length
together, on the part 3 scene of virgil's ``imaging_gp`` tutorial, under ONE
log-uniform prior box. The criteria (and every number that decides pass or
fail) are in ``design/gp_hyper_weights_vs_nuts.yml``, committed before the
production run; this script reads them and never overrides them.

Subcommands (the heavy ones run on the Pro through ``rjob``; ``analyse`` is
numpy only and runs anywhere)::

    grid      --out DIR [--rows A:B]    dense (sigma, length) grid: MAP fits + Laplace log evidence
    coarse    --out DIR                 tutorial 4x4 grid and its two refinement rounds
    images    --out DIR                 weights, hyper_samples and image moments from the grid files
    nuts      --out DIR --chain K       one joint NUTS chain (blocks of draws on disk)
    prior     --out DIR --chain K       the same chain with the likelihood off
    analyse   --out DIR                 results.json, results.md and figures

Everything is float64. ``--small`` shrinks the scene (16 pixels, a handful of
draws) for smoke tests of the driver only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as onp  # noqa: E402

HERE = Path(__file__).resolve().parent
CRITERIA = HERE.parent / "design" / "gp_hyper_weights_vs_nuts.yml"
SIGMA_SITE = "env.log_brightness.sigma"
LENGTH_SITE = "env.log_brightness.length_mas"
LATENT_SITE = "env.log_brightness.latent"


# ----------------------------------------------------------------------------
# Scene: the part 3 scene of notebooks/imaging_gp.ipynb, verbatim
# ----------------------------------------------------------------------------
def criteria():
    import yaml

    return yaml.safe_load(CRITERIA.read_text())


def build(small=False):
    """Data, start image and a scene factory, as in the tutorial."""
    import numpyro.distributions as dist

    from virgil.coverage import ami_grid_record
    from virgil.ensemble import EnsembleSpec
    from virgil.fields import GaussianField
    from virgil.imaging import beam, image_priors, starting_image
    from virgil.models import Image, PointSource, System
    from virgil.oidata import OIData
    from virgil.scenes import ring

    cfg = criteria()["scene"]
    npix, pixel_scale = (16, 80.0) if small else (cfg["npix"], cfg["pixel_scale_mas"])
    fov = npix * pixel_scale
    template = OIData(ami_grid_record(wavelength_m=4.8e-6, rotation_deg=-6.9))
    truth_image = ring(
        npix, pixel_scale, radius_mas=240.0, width_mas=36.0, inc_deg=50.0,
        pa_deg=30.0, asymmetry=0.6, asymmetry_pa_deg=90.0,
    )  # fmt: skip
    truth = System(
        star=PointSource(),
        dust=Image.from_brightness(truth_image, pixel_scale, flux=0.05),
    )
    data = template.with_model(truth, key=jax.random.PRNGKey(1))
    resolution = beam(data)
    start = starting_image(
        data, largest_mas=fov, hole_mas=0.5 * resolution.minor_mas, rotation_deg="grid"
    )
    n, h = start.env.log_brightness.shape[0], start.env.pixel_scale_mas
    gaussian_template = onp.asarray(start.env.brightness)

    def gp_scene(sigma, length):
        field = GaussianField(
            onp.zeros((n, n)), sigma, length, order=2.0, mean=gaussian_template
        )
        return System(
            star=PointSource(),
            env=Image(
                field, h, support=start.env.support, flux=start.env.flux,
                rotation_deg=start.env.rotation_deg,
            ),
        )  # fmt: skip

    spec = EnsembleSpec()
    minor = resolution.minor_mas
    box = {
        "sigma": [float(x) for x in spec.gp_sigma_limits],
        "length_mas": [float(f * minor) for f in spec.gp_length_limits],
    }
    widen = criteria()["box"].get("widened")
    if widen:
        box = {"sigma": list(widen["sigma"]), "length_mas": list(widen["length_mas"])}
    flux_prior = {
        "env.flux": dist.LogUniform(*(float(x) for x in criteria()["priors"]["flux"]))
    }
    return dict(
        data=data, resolution=resolution, n=n, h=h, npix=npix, fov=fov,
        gp_scene=gp_scene, flux_prior=flux_prior, box=box, minor=minor,
        image_priors=image_priors, truth_image=truth_image,
    )  # fmt: skip


def provenance(small):
    def git(path):
        try:
            return subprocess.check_output(
                ["git", "-C", str(path), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:  # noqa: BLE001
            return None

    import numpyro
    import virgil

    return {
        "virgil_commit": git(Path(virgil.__file__).resolve().parent),
        "validation_commit": git(HERE),
        "jax": jax.__version__,
        "numpyro": numpyro.__version__,
        "x64": bool(jax.config.jax_enable_x64),
        "small": bool(small),
    }


def mid_edges(axis, lo, hi):
    """Cell edges around geometric points: geometric midpoints, ends on the box."""
    axis = onp.asarray(axis, float)
    return onp.r_[lo, onp.sqrt(axis[1:] * axis[:-1]), hi]


# ----------------------------------------------------------------------------
# Arm W: dense grid of MAP fits + Laplace evidence
# ----------------------------------------------------------------------------
def axes_of(sc, npts):
    s0, s1 = sc["box"]["sigma"]
    l0, l1 = sc["box"]["length_mas"]
    return onp.geomspace(l0, l1, npts), onp.geomspace(s0, s1, npts)


def cmd_grid(args):
    from virgil.fitting import fit
    from virgil.imaging import log_evidence

    sc = build(args.small)
    npts = 5 if args.small else criteria()["weights"]["dense_points"]
    ls, ss = axes_of(sc, npts)
    out = Path(args.out) / "grid"
    out.mkdir(parents=True, exist_ok=True)
    a, b = (0, npts) if not args.rows else map(int, args.rows.split(":"))
    json.dump(
        {
            "lengths_mas": ls.tolist(),
            "sigmas": ss.tolist(),
            "box": sc["box"],
            **provenance(args.small),
        },
        open(out / "axes.json", "w"),
        indent=1,
    )
    for i in range(a, b):
        previous = None
        for j in range(npts):
            path = out / f"pt_{i:02d}_{j:02d}.npz"
            if path.exists():  # resuming: a cold start for the next point
                previous = None
                continue
            scene = sc["gp_scene"](float(ss[j]), float(ls[i]))
            priors = sc["image_priors"](scene) | sc["flux_prior"]
            t0 = time.time()
            result = fit(
                scene,
                priors,
                sc["data"],
                init=None if previous is None else previous.values,
            )
            previous = result
            logz = float(log_evidence(result, sc["data"], priors=priors))
            onp.savez(
                path,
                log_z=logz,
                latent=onp.asarray(result.values[LATENT_SITE]),
                flux=float(result.values["env.flux"]),
                converged=bool(result.info["converged"]),
                chi2_red=float(result.info["chi2_red"]),
                steps=int(result.info["steps"]),
                seconds=time.time() - t0,
            )
            print(f"({i},{j}) sigma={ss[j]:.3g} length={ls[i]:.4g} logZ={logz:.3f} "
                  f"conv={result.info['converged']} chi2r={result.info['chi2_red']:.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)  # fmt: skip


def cmd_coarse(args):
    """The tutorial's 4x4 grid, then virgil's own refinement rule for two rounds."""
    from virgil.ensemble import _refine_grid
    from virgil.fitting import fit
    from virgil.imaging import log_evidence

    sc = build(args.small)
    minor = sc["minor"]
    ls = [f * minor for f in (0.25, 0.5, 1.0, 2.0)]
    ss = [1.0, 2.0, 4.0, 8.0]
    state = {"previous": None}
    converged = []

    def evaluate(length, sigma):
        scene = sc["gp_scene"](sigma, length)
        priors = sc["image_priors"](scene) | sc["flux_prior"]
        result = fit(
            scene,
            priors,
            sc["data"],
            init=None if state["previous"] is None else state["previous"].values,
        )
        state["previous"] = result
        converged.append(bool(result.info["converged"]))
        return float(log_evidence(result, sc["data"], priors=priors))

    values = {(length, sigma): evaluate(length, sigma) for length in ls for sigma in ss}
    rounds = {}
    for r in range(3):
        if r:
            ls, ss, values = _refine_grid(evaluate, ls, ss, values, 1)
        table = onp.array([[values[length, sigma] for sigma in ss] for length in ls])
        rounds[f"round{r}"] = {
            "lengths_mas": list(ls),
            "sigmas": list(ss),
            "log_z": table.tolist(),
        }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(
        {"rounds": rounds, "all_converged": all(converged), **provenance(args.small)},
        open(out / "coarse.json", "w"),
        indent=1,
    )
    print(
        {k: onp.shape(v["log_z"]) for k, v in rounds.items()},
        "converged:",
        all(converged),
    )


def load_grid(out):
    out = Path(out) / "grid"
    axes = json.load(open(out / "axes.json"))
    ls, ss = onp.array(axes["lengths_mas"]), onp.array(axes["sigmas"])
    table = onp.full((len(ls), len(ss)), onp.nan)
    meta = {}
    for i in range(len(ls)):
        for j in range(len(ss)):
            p = out / f"pt_{i:02d}_{j:02d}.npz"
            if p.exists():
                z = onp.load(p)
                table[i, j] = float(z["log_z"])
                meta[i, j] = {
                    k: z[k]
                    for k in ("latent", "flux", "converged", "chi2_red", "steps")
                }
    return axes, ls, ss, table, meta


def render_draws(sc, latents, sigmas, lengths, fluxes, batch=50):
    """Environment images, flux times the unit-sum render, one per draw."""
    import jax.numpy as jnp

    model = sc["gp_scene"](1.0, 1.0)
    npix, fov = sc["npix"], sc["fov"]

    @jax.jit
    def one(z, s, ell, f):
        m = model.set(LATENT_SITE, z).set(SIGMA_SITE, s).set(LENGTH_SITE, ell)
        return f * m.env.render(npix, fov)

    many = jax.vmap(one)
    count = len(sigmas)
    total = onp.zeros((npix, npix))
    total2 = onp.zeros((npix, npix))
    for k in range(0, count, batch):
        sl = slice(k, k + batch)
        imgs = onp.asarray(
            many(
                jnp.asarray(latents[sl]),
                jnp.asarray(sigmas[sl]),
                jnp.asarray(lengths[sl]),
                jnp.asarray(fluxes[sl]),
            )
        )
        total += imgs.sum(0)
        total2 += (imgs**2).sum(0)
    return total, total2, count


def cmd_images(args):
    """Weights, ``hyper_samples`` and its image moments, from the grid files."""
    try:
        from virgil.ensemble import EvidenceGrid, GPFit, hyper_samples, hyper_weights
    except ImportError as err:
        raise SystemExit(
            "this step needs virgil 0.4.3 or earlier: virgil.ensemble.hyper_weights and hyper_samples were removed "
            "(virgil PR 923)"
        ) from err

    sc = build(args.small)
    axes, ls, ss, table, meta = load_grid(args.out)
    if onp.isnan(table).any():
        raise SystemExit("grid incomplete")
    ls_t, ss_t = tuple(float(x) for x in ls), tuple(float(x) for x in ss)
    fits = {}
    for i, length in enumerate(ls_t):
        for j, sigma in enumerate(ss_t):
            model = (
                sc["gp_scene"](sigma, length)
                .set(LATENT_SITE, meta[i, j]["latent"])
                .set("env.flux", float(meta[i, j]["flux"]))
            )
            fits["iso", length, sigma] = GPFit(
                "iso", length, sigma, float(table[i, j]), model, 2.0
            )
    best = max(fits.values(), key=lambda f: f.log_evidence)
    scene = sc["gp_scene"](1.0, 1.0)
    grid = EvidenceGrid(
        {"iso": ls_t}, {"iso": ss_t}, {"iso": table}, fits, best, True, None, None,
        sc["image_priors"](scene) | sc["flux_prior"], (), "env",
    )  # fmt: skip
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, weights, n_eff = hyper_weights(grid)
        n_draw = 40 if args.small else criteria()["images"]["n_draws"]
        drawn = hyper_samples(
            grid, sc["data"], n_draw, jax.random.PRNGKey(criteria()["images"]["seed"])
        )
    flux_of = {
        (f.length_mas, f.sigma): float(
            meta[ls_t.index(f.length_mas), ss_t.index(f.sigma)]["flux"]
        )
        for f in fits.values()
    }
    fluxes = onp.array(
        [
            flux_of[length, sigma]
            for length, sigma in zip(drawn["length_mas"], drawn["sigma"])
        ]
    )
    total, total2, count = render_draws(
        sc, drawn["latents"], drawn["sigma"], drawn["length_mas"], fluxes
    )
    mean = total / count
    std = onp.sqrt(onp.maximum(total2 / count - mean**2, 0.0))
    out = Path(args.out)
    onp.savez(
        out / "w_images.npz", mean=mean, std=std, n=count, sigma=drawn["sigma"], length_mas=drawn["length_mas"],
        weights=weights, n_eff=n_eff, warnings=onp.array([str(w.message) for w in caught]),
    )  # fmt: skip
    print("hyper_weights n_eff", n_eff, "warnings", [str(w.message) for w in caught])


# ----------------------------------------------------------------------------
# Arm N: joint NUTS
# ----------------------------------------------------------------------------
def start_point(sc, chain):
    c = criteria()["nuts"]["starts"][chain % len(criteria()["nuts"]["starts"])]
    return c["sigma"], c["length_factor"] * sc["minor"]


def cmd_nuts(args, prior_only=False):
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS, init_to_value

    from virgil.fitting import fit
    from virgil.likelihood import numpyro_model

    sc = build(args.small)
    cfg = criteria()["nuts"]
    block = 10 if args.small else cfg["block_draws"]
    n_blocks = 2 if args.small else cfg["n_blocks"]
    warmup = 10 if args.small else cfg["warmup"]
    if args.pilot:
        block, n_blocks, warmup = 50, 1, 50
    sigma0, length0 = start_point(sc, args.chain)
    scene = sc["gp_scene"](sigma0, length0)
    base = sc["image_priors"](scene) | sc["flux_prior"]
    t0 = time.time()
    start = fit(scene, base, sc["data"])
    print(f"start fit at sigma={sigma0:.3g} length={length0:.4g}: converged {start.info['converged']} "
          f"chi2r {start.info['chi2_red']:.3f} ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
    priors = base | {
        SIGMA_SITE: dist.LogUniform(*sc["box"]["sigma"]),
        LENGTH_SITE: dist.LogUniform(*sc["box"]["length_mas"]),
    }
    data = () if prior_only else sc["data"]
    model = numpyro_model(scene, priors, data, flat_coordinates=True)
    init = dict(start.values) | {SIGMA_SITE: sigma0, LENGTH_SITE: length0}
    kernel = NUTS(
        model, init_strategy=init_to_value(values=init),
        target_accept_prob=cfg["target_accept_prob"], max_tree_depth=cfg["max_tree_depth"],
    )  # fmt: skip
    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=block, progress_bar=False)
    out = Path(args.out) / ("prior" if prior_only else "nuts")
    out.mkdir(parents=True, exist_ok=True)
    json.dump(
        {"chain": args.chain, "start": [sigma0, length0], "box": sc["box"], "warmup": warmup, "block": block,
         "n_blocks": n_blocks, "cfg": cfg, **provenance(args.small)},
        open(out / f"chain{args.chain}_meta.json", "w"), indent=1,
    )  # fmt: skip
    key = jax.random.PRNGKey(cfg["seed_base"] + args.chain + (500 if prior_only else 0))
    for b in range(n_blocks):
        t0 = time.time()
        if b:
            mcmc.post_warmup_state = mcmc.last_state
            mcmc.run(
                mcmc.post_warmup_state.rng_key, extra_fields=("num_steps", "diverging")
            )
        else:
            mcmc.run(key, extra_fields=("num_steps", "diverging"))
        s = mcmc.get_samples()
        extra = mcmc.get_extra_fields()
        sig, ell, flx = (
            onp.asarray(s[k]) for k in (SIGMA_SITE, LENGTH_SITE, "env.flux")
        )
        record = dict(
            sigma=sig, length_mas=ell, flux=flx,
            num_steps=onp.asarray(extra["num_steps"]), diverging=onp.asarray(extra["diverging"]),
            seconds=time.time() - t0,
        )  # fmt: skip
        if not prior_only:
            total, total2, count = render_draws(
                sc, onp.asarray(s[LATENT_SITE]), sig, ell, flx
            )
            record |= dict(img_sum=total, img_sum2=total2, img_n=count)
        onp.savez(out / f"chain{args.chain}_b{b:02d}.npz", **record)
        print(f"block {b}: {time.time() - t0:.0f}s; median steps {onp.median(record['num_steps']):.0f}; "
              f"divergences {int(record['diverging'].sum())}; sigma {onp.percentile(sig, [16, 50, 84]).round(3)}; "
              f"length {onp.percentile(ell, [16, 50, 84]).round(1)}", flush=True)  # fmt: skip
    print("done", flush=True)


# ----------------------------------------------------------------------------
# Analysis (numpy; no virgil needed)
# ----------------------------------------------------------------------------
def w_quantiles(weights, values, axis, qs):
    """Quantiles of the marginal over one axis, interpolated in log value (the tutorial's rule)."""
    marginal = weights.sum(axis=1 - axis)
    cdf = onp.cumsum(marginal) - 0.5 * marginal
    return [float(onp.exp(onp.interp(q, cdf, onp.log(values)))) for q in qs]


def quantile_mcse(chains, p):
    """Monte Carlo standard error of the pooled p-quantile (Vehtari et al. 2021, Beta rule on the indicator)."""
    from numpyro.diagnostics import effective_sample_size
    from scipy.stats import beta

    pooled = chains.ravel()
    q = onp.quantile(pooled, p)
    ess = float(effective_sample_size((chains <= q).astype(float)))
    ess = max(ess, 2.0)
    lo, hi = beta.ppf([0.15866, 0.84134], ess * p + 1, ess * (1 - p) + 1)
    return float((onp.quantile(pooled, hi) - onp.quantile(pooled, lo)) / 2.0), ess


def load_chains(out, name, n_blocks=None):
    paths = sorted(Path(out, name).glob("chain*_b*.npz"))
    by_chain = {}
    for p in paths:
        chain = int(p.name.split("_")[0][5:])
        by_chain.setdefault(chain, []).append(p)
    arrays = {}
    for chain, ps in sorted(by_chain.items()):
        ps = sorted(ps)[:n_blocks] if n_blocks else sorted(ps)
        blocks = [onp.load(p) for p in ps]
        arrays[chain] = {
            k: onp.concatenate([b[k] for b in blocks])
            for k in ("sigma", "length_mas", "flux", "num_steps", "diverging")
        }
        if "img_sum" in blocks[0]:
            arrays[chain]["img_sum"] = sum(b["img_sum"] for b in blocks)
            arrays[chain]["img_sum2"] = sum(b["img_sum2"] for b in blocks)
            arrays[chain]["img_n"] = int(sum(int(b["img_n"]) for b in blocks))
    return arrays


def diagnostics(chains):
    from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

    result = {}
    for name, key in (
        ("log_sigma", "sigma"),
        ("log_length", "length_mas"),
        ("flux", "flux"),
    ):
        x = onp.stack(
            [
                onp.log(c[key]) if name.startswith("log") else c[key]
                for c in chains.values()
            ]
        )
        result[name] = {
            "rhat": float(split_gelman_rubin(x)),
            "ess_bulk": float(effective_sample_size(x)),
        }
    result["divergences"] = {
        int(k): int(c["diverging"].sum()) for k, c in chains.items()
    }
    result["median_steps"] = float(
        onp.median(onp.concatenate([c["num_steps"] for c in chains.values()]))
    )
    result["draws_per_chain"] = {
        int(k): int(len(c["sigma"])) for k, c in chains.items()
    }
    return result


def tv_and_counts(weights, ls, ss, box, sig, ell):
    """NUTS mass in the cells around the grid points, and the total variation distance from ``weights``."""
    le = mid_edges(ls, *box["length_mas"])
    se = mid_edges(ss, *box["sigma"])
    h, _, _ = onp.histogram2d(ell, sig, bins=[le, se])
    inside = h.sum()
    nuts = h / inside
    return h, nuts, 0.5 * float(onp.abs(weights - nuts).sum()), float(inside / len(sig))


def cmd_analyse(args):
    import numpyro  # noqa: F401  (diagnostics)

    out = Path(args.out)
    crit = criteria()
    qs = crit["primary"]["quantiles"]
    axes, ls, ss, table, meta = load_grid(out)
    box = axes["box"]
    from virgil.imaging import (
        evidence_weights,
    )  # numpy only; the weights are the code under test

    weights = evidence_weights(table, ls, ss)
    res = {
        "criteria_file": str(CRITERIA.name),
        "box": box,
        "provenance": {
            k: v for k, v in axes.items() if k not in ("lengths_mas", "sigmas", "box")
        },
    }
    res["grid_flags"] = {"points": int(table.size), "non_converged": int(sum(not m["converged"] for m in meta.values())),
                         "max_weight": float(weights.max()),
                         "edge_mass": float(max(weights[0].sum(), weights[-1].sum(), weights[:, 0].sum(), weights[:, -1].sum()))}  # fmt: skip

    def block(name, n_blocks=None):
        chains = load_chains(out, name, n_blocks)
        return chains, diagnostics(chains)

    primary_blocks = crit["nuts"]["primary_blocks"]
    chains, diag = block("nuts", primary_blocks)
    used = f"first {primary_blocks} blocks"
    ok = lambda d: all(
        d[k]["rhat"] <= crit["nuts"]["rhat_max"]
        and d[k]["ess_bulk"] >= crit["nuts"]["ess_min"]
        for k in ("log_sigma", "log_length")
    )  # noqa: E731
    if not ok(diag):
        chains_all, diag_all = block("nuts")
        res["nuts_primary_blocks_diagnostics"] = diag
        if sum(len(c["sigma"]) for c in chains_all.values()) > sum(
            len(c["sigma"]) for c in chains.values()
        ):
            chains, diag, used = (
                chains_all,
                diag_all,
                "all blocks (the registered extension)",
            )
    res["nuts_used"] = used
    res["nuts_diagnostics"] = diag
    res["nuts_requirements_met"] = bool(ok(diag))
    sig = onp.concatenate([c["sigma"] for c in chains.values()])
    ell = onp.concatenate([c["length_mas"] for c in chains.values()])
    divergent = onp.concatenate([c["diverging"] for c in chains.values()]).astype(bool)
    res["divergent_draws"] = {
        "n": int(divergent.sum()),
        "sigma": sig[divergent][:50].tolist(),
        "length_mas": ell[divergent][:50].tolist(),
    }

    def six(wq_sigma, wq_length):
        rows = []
        for name, key, wq in (
            ("log sigma", "sigma", wq_sigma),
            ("log length", "length_mas", wq_length),
        ):
            stack = onp.stack([onp.log(c[key]) for c in chains.values()])
            for p, w in zip(qs, wq):
                mcse, ess = quantile_mcse(stack, p)
                nq = float(onp.quantile(stack.ravel(), p))
                diff = onp.log(w) - nq
                tol = max(
                    crit["primary"]["abs_tol_nat"],
                    crit["primary"]["mcse_multiple"] * mcse,
                )
                rows.append(
                    {
                        "param": name,
                        "q": p,
                        "W": float(onp.log(w)),
                        "NUTS": nq,
                        "diff": float(diff),
                        "mcse": mcse,
                        "ess_indicator": ess,
                        "tol": tol,
                        "ok": bool(abs(diff) <= tol),
                    }
                )
        return rows

    dense = six(w_quantiles(weights, ss, 1, qs), w_quantiles(weights, ls, 0, qs))
    res["primary"] = {
        "rows": dense,
        "pass": all(r["ok"] for r in dense),
        "nuts_requirements_met": res["nuts_requirements_met"],
    }
    # Descriptive: coarse grids
    coarse = (
        json.load(open(out / "coarse.json")) if (out / "coarse.json").exists() else None
    )
    res["coarse"] = {}
    if coarse:
        for name, r in coarse["rounds"].items():
            w = evidence_weights(onp.array(r["log_z"]), r["lengths_mas"], r["sigmas"])
            rows = six(
                w_quantiles(w, r["sigmas"], 1, qs),
                w_quantiles(w, r["lengths_mas"], 0, qs),
            )
            _, _, tv, inside = tv_and_counts(
                w, onp.array(r["lengths_mas"]), onp.array(r["sigmas"]), box, sig, ell
            )
            res["coarse"][name] = {
                "shape": onp.shape(r["log_z"]),
                "max_weight": float(w.max()),
                "rows": rows,
                "tv": tv,
            }
    # Descriptive: sub-sampled dense grid (grid error at fixed Laplace)
    sub = {}
    for step in (2, 3):
        idx_l, idx_s = onp.arange(0, len(ls), step), onp.arange(0, len(ss), step)
        if idx_l[-1] != len(ls) - 1 or idx_s[-1] != len(ss) - 1:
            continue
        w = evidence_weights(table[onp.ix_(idx_l, idx_s)], ls[idx_l], ss[idx_s])
        sub[f"every{step}"] = six(
            w_quantiles(w, ss[idx_s], 1, qs), w_quantiles(w, ls[idx_l], 0, qs)
        )
    res["dense_subsampled"] = sub
    # Descriptive: TV and cell masses, neighbouring evidence differences
    h, nuts, tv, inside = tv_and_counts(weights, ls, ss, box, sig, ell)
    res["tv_dense"] = tv
    res["nuts_fraction_in_box"] = inside
    min_count = crit["descriptive"]["min_cell_count"]
    pairs = []
    for (i, j), (i2, j2) in [
        ((i, j), (i + di, j + dj))
        for i in range(len(ls))
        for j in range(len(ss))
        for di, dj in ((1, 0), (0, 1))
        if i + di < len(ls) and j + dj < len(ss)
    ]:
        if h[i, j] >= min_count and h[i2, j2] >= min_count:
            dw = float(table[i, j] - table[i2, j2])
            dn = float(onp.log(h[i, j] / h[i2, j2]))
            pairs.append((dw, dn))
    if pairs:
        a = onp.array(pairs)
        res["evidence_pairs"] = {
            "n": len(pairs),
            "median_abs_diff": float(onp.median(onp.abs(a[:, 0] - a[:, 1]))),
            "max_abs_diff": float(onp.abs(a[:, 0] - a[:, 1]).max()),
            "slope_nuts_on_laplace": float(onp.polyfit(a[:, 0], a[:, 1], 1)[0])
            if len(a) > 2
            else None,
        }
    else:
        res["evidence_pairs"] = {"n": 0}
    # Images
    if (out / "w_images.npz").exists() and all("img_sum" in c for c in chains.values()):
        w = onp.load(out / "w_images.npz")
        total = sum(c["img_sum"] for c in chains.values())
        total2 = sum(c["img_sum2"] for c in chains.values())
        count = sum(c["img_n"] for c in chains.values())
        nm = total / count
        ns = onp.sqrt(onp.maximum(total2 / count - nm**2, 0.0))
        mask = nm > crit["descriptive"]["image_mask_fraction"] * nm.max()
        dm = onp.abs(w["mean"] - nm)[mask] / ns[mask]
        sr = (w["std"] / ns)[mask]
        res["images"] = {"pixels": int(mask.sum()), "mean_diff_in_nuts_std": {"median": float(onp.median(dm)), "max": float(dm.max())},
                         "std_ratio_w_over_nuts": {"median": float(onp.median(sr)), "min": float(sr.min()), "max": float(sr.max())},
                         "w_draws": int(w["n"]), "nuts_draws": int(count), "hyper_weights_n_eff": float(w["n_eff"]),
                         "hyper_weights_warnings": [str(x) for x in w["warnings"]]}  # fmt: skip
    # Prior-only run
    if (out / "prior").exists():
        pc = load_chains(out, "prior")
        pd = diagnostics(pc)
        ps = onp.concatenate([c["sigma"] for c in pc.values()])
        pl = onp.concatenate([c["length_mas"] for c in pc.values()])
        from scipy.stats import kstest

        def logu_ks(x, lo, hi):
            return float(
                kstest(
                    (onp.log(x) - onp.log(lo)) / (onp.log(hi) - onp.log(lo)), "uniform"
                ).statistic
            )

        res["prior_only"] = {"diagnostics": pd, "ks_sigma": logu_ks(ps, *box["sigma"]), "ks_length": logu_ks(pl, *box["length_mas"]),
                             "n": int(len(ps)), "sigma_q": onp.quantile(ps, [0.16, 0.5, 0.84]).tolist(), "length_q": onp.quantile(pl, [0.16, 0.5, 0.84]).tolist()}  # fmt: skip
    json.dump(res, open(out / "results.json", "w"), indent=1, default=float)
    write_report(out, res, ls, ss, weights, h, sig, ell, box)
    print(
        json.dumps(
            {
                "primary_pass": res["primary"]["pass"],
                "nuts_requirements_met": res["nuts_requirements_met"],
            }
        )
    )


def write_report(out, res, ls, ss, weights, h, sig, ell, box):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = ["# GP hyperparameter weights against joint NUTS", "", f"NUTS draws used: {res['nuts_used']}; requirements met: {res['nuts_requirements_met']}.", "", "## Primary criterion", "",
             "| quantity | q | weights (dense) | NUTS | diff | NUTS MCSE | tolerance | ok |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in res["primary"]["rows"]:
        lines.append(
            f"| {r['param']} | {r['q']:.2f} | {r['W']:.3f} | {r['NUTS']:.3f} | {r['diff']:+.3f} | {r['mcse']:.3f} | {r['tol']:.3f} | {'yes' if r['ok'] else 'NO'} |"
        )
    lines += [
        "",
        f"Pass: {res['primary']['pass']} (requires the NUTS diagnostics below to be met too).",
        "",
        "## NUTS diagnostics",
        "",
        "```json",
        json.dumps(res["nuts_diagnostics"], indent=1),
        "```",
        "",
    ]
    for name, rows in list(res["coarse"].items()):
        lines += [
            f"## Coarse grid {name} {tuple(rows['shape'])} (max weight {rows['max_weight']:.2f}, TV {rows['tv']:.3f})",
            "",
            "| quantity | q | diff (W-NUTS) |",
            "|---|---|---|",
        ]
        lines += [
            f"| {r['param']} | {r['q']:.2f} | {r['diff']:+.3f} |" for r in rows["rows"]
        ]
        lines.append("")
    lines += [
        f"## Dense grid: TV distance {res['tv_dense']:.3f}; NUTS fraction in box {res['nuts_fraction_in_box']:.3f}",
        "",
        "```json",
        json.dumps(
            {
                k: res.get(k)
                for k in (
                    "grid_flags",
                    "evidence_pairs",
                    "images",
                    "prior_only",
                    "divergent_draws",
                )
            },
            indent=1,
            default=float,
        ),
        "```",
        "",
    ]
    (out / "results.md").write_text("\n".join(lines))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, values, axis, lim, name in (
        (axes[0], "length_mas", ls, 0, box["length_mas"], "length (mas)"),
        (axes[1], "sigma", ss, 1, box["sigma"], "sigma"),
    ):
        x = sig if key == "sigma" else ell
        edges = onp.geomspace(*lim, 40)
        ax.hist(x, bins=edges, density=True, alpha=0.4, label="NUTS")
        marginal = weights.sum(axis=1 - axis)
        centres = values
        width = onp.diff(onp.log(mid_edges(values, *lim)))
        ax.plot(
            centres,
            marginal / width / (onp.sum(marginal)) / centres,
            "k.-",
            label="dense weights",
        )
        ax.set(xscale="log", xlabel=name, ylabel="density in x")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "marginals.png", dpi=110)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    for ax, z, title in (
        (axes[0], weights, "dense weights"),
        (axes[1], h / h.sum(), "NUTS mass in the same cells"),
    ):
        im = ax.pcolormesh(
            mid_edges(ss, *box["sigma"]),
            mid_edges(ls, *box["length_mas"]),
            z,
            shading="flat",
        )
        ax.set(xscale="log", yscale="log", xlabel="sigma", title=title)
        fig.colorbar(im, ax=ax)
    axes[0].set_ylabel("length (mas)")
    fig.tight_layout()
    fig.savefig(out / "cells.png", dpi=110)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "cmd", choices=["grid", "coarse", "images", "nuts", "prior", "analyse"]
    )
    p.add_argument("--out", required=True)
    p.add_argument("--rows")
    p.add_argument("--chain", type=int, default=0)
    p.add_argument("--small", action="store_true")
    p.add_argument(
        "--pilot", action="store_true", help="50 warm-up + 50 draws, to time a chain"
    )
    args = p.parse_args(argv)
    if args.cmd == "analyse":
        return cmd_analyse(args)
    if args.cmd == "nuts":
        return cmd_nuts(args)
    if args.cmd == "prior":
        return cmd_nuts(args, prior_only=True)
    return {"grid": cmd_grid, "coarse": cmd_coarse, "images": cmd_images}[args.cmd](
        args
    )


if __name__ == "__main__":
    sys.exit(main())
