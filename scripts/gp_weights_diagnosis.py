"""Exploratory diagnosis of the weights-vs-NUTS failure (outside the pre-registered design).

What each test computes, and which outcome supports which hypothesis, is written in the
EXPLORATORY ADDENDUM of ``design/gp_hyper_weights_vs_nuts.yml``, committed before any of this ran.
This script reads its settings from there. Same scene, model, priors, box and virgil commit as
``gp_hyper_weights_vs_nuts.py``, whose helpers it imports. Everything is float64.

Subcommands (``--out`` is the main run's data directory, with ``grid/`` and ``nuts/``)::

    points                       choose A, B, C from the stored outputs
    test1                        Laplace-draw log-weights at A and B
    test1b                       scaling and subspace split of those log-weights (addendum 2)
    test1c                       chi-squared per datum of Laplace draws at A, B, T (addendum 3)
    test2 --chain K              joint NUTS started in the low-length region (chain 3 = control)
    test3 --point A|B --chain K  NUTS at fixed sigma, length; evidence gradient by autodiff
    analyse2, analyse3           tables and figures for tests 2 and 3
    posthoc                      the six quantile differences with both arms cut in length
    selftest                     k-hat of synthetic Pareto weights (a check of the estimator)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gp_hyper_weights_vs_nuts as drv  # noqa: E402  (sets jax_enable_x64)

import jax  # noqa: E402
import numpy as onp  # noqa: E402

LATENT, SIGMA, LENGTH, FLUX = (
    drv.LATENT_SITE,
    drv.SIGMA_SITE,
    drv.LENGTH_SITE,
    "env.flux",
)


def cfg():
    return drv.criteria()["exploratory"]


def diag_dir(out):
    d = Path(out) / "diag"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------
# Points A, B, C from stored outputs
# ----------------------------------------------------------------------------
def weights_of(table, ls, ss):
    from virgil.imaging import evidence_weights

    return evidence_weights(table, ls, ss)


def choose_points(out, one_pixel):
    axes, ls, ss, table, meta = drv.load_grid(out)
    w = weights_of(table, ls, ss)
    jA = int(onp.argmax(w[0]))
    pooled = drv.load_chains(out, "nuts")
    med_s = float(onp.median(onp.log(onp.concatenate([c["sigma"] for c in pooled.values()]))))
    med_l = float(onp.median(onp.log(onp.concatenate([c["length_mas"] for c in pooled.values()]))))
    d2 = (onp.log(ls)[:, None] - med_l) ** 2 + (onp.log(ss)[None, :] - med_s) ** 2
    iB, jB = (int(k) for k in onp.unravel_index(onp.argmin(d2), d2.shape))
    low = onp.where(ls < one_pixel)[0]
    cand = [(w[i, j], i, j) for i in low for j in range(len(ss)) if abs(onp.log(ss[j]) - onp.log(ss[jA])) >= 0.5]
    _, iC, jC = max(cand)
    pts = {}
    for name, (i, j) in {"A": (0, jA), "B": (iB, jB), "C": (int(iC), int(jC))}.items():
        pts[name] = {"i": i, "j": j, "length_mas": float(ls[i]), "sigma": float(ss[j]),
                     "weight": float(w[i, j]), "log_z": float(table[i, j])}  # fmt: skip
    pts["nuts_median"] = {"ln_sigma": med_s, "ln_length": med_l}
    return pts, (axes, ls, ss, table, meta, w)


def point_model(sc, meta, pt):
    scene = sc["gp_scene"](pt["sigma"], pt["length_mas"])
    m = meta[pt["i"], pt["j"]]
    model = scene.set(LATENT, m["latent"]).set(FLUX, float(m["flux"]))
    return scene, model, onp.asarray(m["latent"]), float(m["flux"])


def cmd_points(args):
    sc = drv.build(args.small)
    pts, _ = choose_points(args.out, sc["h"])
    json.dump(pts, open(diag_dir(args.out) / "points.json", "w"), indent=1)
    print(json.dumps(pts, indent=1))


# ----------------------------------------------------------------------------
# Test 1: Laplace-draw log-weights
# ----------------------------------------------------------------------------
def gpd_khat(x):
    """Zhang and Stephens (2009) fit of a generalized Pareto to positive exceedances ``x``
    (ascending); returns the shape k-hat (positive = heavy tail), regularized as in Vehtari et al. (2024)."""
    n = len(x)
    m = 30 + int(n**0.5)
    prior_k = 10.0
    bs = 1.0 - onp.sqrt(m / (onp.arange(1, m + 1, dtype=float) - 0.5))
    bs = bs / (3.0 * x[int(n / 4 + 0.5) - 1]) + 1.0 / x[-1]
    ks = onp.log1p(-bs[:, None] * x).mean(axis=1)
    loglik = n * (onp.log(-bs / ks) - ks - 1.0)
    wts = 1.0 / onp.exp(loglik - loglik[:, None]).sum(axis=1)
    keep = wts > 10 * onp.finfo(float).eps
    if keep.any():
        b = onp.sum(bs[keep] * wts[keep] / wts[keep].sum())
    else:
        b = bs[onp.argmax(wts)]
    k = onp.log1p(-b * x).mean()  # sign checked against Pareto weights by ``selftest``
    return float((n * k + prior_k * 0.5) / (n + prior_k))


def psis_khat(log_w):
    """PSIS k-hat of the importance weights ``exp(log_w)``: the tail is the largest min(0.2 N, 3 sqrt N)."""
    lw = onp.asarray(log_w, float)
    n_all = len(lw)
    lw = lw[onp.isfinite(lw)]
    tail = int(min(0.2 * n_all, 3 * n_all**0.5))
    order = onp.sort(lw)
    cut = order[-tail - 1]
    ex = onp.exp(order[-tail:] - order.max()) - onp.exp(cut - order.max())
    ex = ex[ex > 0]
    if len(ex) < 5:  # the tail underflows against the largest weight: one draw carries all of it
        return float("inf")
    return gpd_khat(onp.sort(ex))


def logmeanexp(a):
    a = onp.asarray(a, float)
    m = a.max()
    return float(m + onp.log(onp.mean(onp.exp(a - m))))


def test1_point(sc, model, z0, f0, stored_log_z, n_draws, seed, batch=500):
    import jax.numpy as jnp
    import scipy.linalg

    from virgil._precision import cast_tree, run_in
    from virgil.imaging import _residual_jacobian
    from virgil.likelihood import model_loglike

    data = sc["data"]
    nz, shape = z0.size, z0.shape
    r, jac = _residual_jacobian(model, data, (LATENT, FLUX), on_device=False)
    hess = jac.T @ jac
    hess[:nz, :nz] += onp.eye(nz)
    chol = onp.linalg.cholesky(hess)
    logdet_h = 2.0 * float(onp.sum(onp.log(onp.diag(chol))))
    flux_prior = sc["flux_prior"][FLUX]
    z0v = z0.ravel()

    with run_in("float64"):
        m64, d64 = cast_tree((model, data), "float64")

        def loglike(zf):
            m = m64.set(LATENT, zf[:nz].reshape(shape)).set(FLUX, zf[nz])
            return model_loglike(m, d64)

        many = jax.jit(jax.vmap(loglike))
        x0 = onp.r_[z0v, f0]
        logl0 = float(loglike(jnp.asarray(x0)))
        logp0 = logl0 - 0.5 * float(z0v @ z0v) + float(flux_prior.log_prob(f0))
        check = stored_log_z - (logp0 - 0.5 * logdet_h + 0.5 * onp.log(2 * onp.pi))
        rng = onp.random.default_rng(seed)
        parts = {k: [] for k in ("w", "lik_rem", "prior_rem", "grad", "flux_neg")}
        rj = r @ jac
        for k in range(0, n_draws, batch):
            nb = min(batch, n_draws - k)
            eps = rng.standard_normal((nb, nz + 1))
            delta = scipy.linalg.solve_triangular(chol.T, eps.T, lower=False).T
            x = x0 + delta
            f = x[:, nz]
            ok = f > 0
            ll = onp.asarray(many(jnp.asarray(x)))
            d_lik = ll - logl0
            jd = delta @ jac.T
            lik_rem = d_lik + delta @ rj + 0.5 * onp.sum(jd**2, axis=1)
            safe_f = onp.where(ok, f, 1.0)
            prior_rem = onp.where(ok, -onp.log(safe_f / f0), -onp.inf)
            grad = -(delta @ rj) - delta[:, :nz] @ z0v
            w = onp.where(ok, lik_rem + prior_rem + grad, -onp.inf)
            # the same weight computed directly, as a check of the decomposition
            d_prior = -0.5 * (onp.sum(x[:, :nz] ** 2, axis=1) - float(z0v @ z0v)) + prior_rem
            direct = d_lik + d_prior + 0.5 * onp.sum(eps**2, axis=1)
            good = ok & onp.isfinite(direct)
            if not onp.allclose(direct[good], w[good], rtol=1e-6, atol=1e-6):
                raise SystemExit(f"the log-weight decomposition does not add up: {onp.abs(direct[good] - w[good]).max()}")
            for key, val in zip(parts, (w, lik_rem, prior_rem, grad, ~ok)):
                parts[key].append(val)
    arr = {k: onp.concatenate(v) for k, v in parts.items()}
    w = arr["w"]
    fin = onp.isfinite(w)
    wn = w - w[fin].max()
    ess = float(onp.exp(wn[fin]).sum() ** 2 / onp.sum(onp.exp(2 * wn[fin])))
    summary = {
        "n_draws": int(n_draws), "n_negative_flux": int(arr["flux_neg"].sum()),
        "w_mean": float(onp.mean(w[fin])), "w_median": float(onp.median(w[fin])),
        "w_p05": float(onp.percentile(w[fin], 5)), "w_p95": float(onp.percentile(w[fin], 95)),
        "split_mean": {k: float(onp.mean(arr[k][fin])) for k in ("lik_rem", "prior_rem", "grad")},
        "khat": psis_khat(w), "is_ess": ess,
        "log_mean_weight": logmeanexp(w[fin]) + float(onp.log(fin.mean())),
        "logdet_H": logdet_h, "logp_map": logp0, "consistency_const": float(check),
        "stored_log_z": float(stored_log_z), "n_data_residuals": int(r.size),
        "n_latents": int(nz), "chi2_map": float(r @ r),
    }  # fmt: skip
    return summary, w


def cmd_test1(args):
    sc = drv.build(args.small)
    c = cfg()["test1"]
    pts, (axes, ls, ss, table, meta, w) = choose_points(args.out, sc["h"])
    out = diag_dir(args.out)
    json.dump(pts, open(out / "points.json", "w"), indent=1)
    n = 200 if args.small else c["draws"]
    res, consts = {"points": pts}, {}
    for name in ("A", "B"):
        _, model, z0, f0 = point_model(sc, meta, pts[name])
        summary, wlog = test1_point(sc, model, z0, f0, pts[name]["log_z"], n, c["seed"])
        res[name] = summary
        consts[name] = summary["consistency_const"]
        onp.save(out / f"test1_w_{name}.npy", wlog)
        print(name, json.dumps(summary, indent=1), flush=True)
    res["consistency_difference"] = consts["A"] - consts["B"]
    res["consistency_ok"] = bool(abs(res["consistency_difference"]) <= c["consistency_tol"])
    json.dump(res, open(out / "test1.json", "w"), indent=1, default=float)
    print("consistency A - B:", res["consistency_difference"], "ok:", res["consistency_ok"])


def test1b_point(sc, model, z0, f0, c):
    """Scaling and subspace split of the Laplace log-weight over the latents (flux held at its MAP)."""
    import jax.numpy as jnp

    from virgil._precision import cast_tree, run_in
    from virgil.imaging import _residual_jacobian
    from virgil.likelihood import model_loglike

    nz, shape, z0v = z0.size, z0.shape, z0.ravel()
    _, jac = _residual_jacobian(model, sc["data"], (LATENT,), on_device=False)
    _, sv, vt = onp.linalg.svd(jac, full_matrices=False)
    rng = onp.random.default_rng(c["seed"])
    n = c["draws"]
    e1, e2 = rng.standard_normal((n, len(sv))), rng.standard_normal((n, nz))
    d_data = (e1 / onp.sqrt(1.0 + sv**2)) @ vt
    d_prior = e2 - (e2 @ vt.T) @ vt
    with run_in("float64"):
        m64, d64 = cast_tree((model, sc["data"]), "float64")
        many = jax.jit(jax.vmap(lambda z: model_loglike(m64.set(LATENT, z.reshape(shape)), d64)))
        logl0 = float(model_loglike(m64, d64))

        def weight(delta):
            """log p(z0 + d) - log p(z0) + (1/2) d^T (I + J^T J) d, with the flux fixed."""
            ll = onp.asarray(many(jnp.asarray(z0v + delta)))
            jd = delta @ jac.T
            return (ll - logl0) - 0.5 * (onp.sum((z0v + delta) ** 2, axis=1) - z0v @ z0v) + 0.5 * (onp.sum(delta**2, axis=1) + onp.sum(jd**2, axis=1))

        stats = lambda x: {"mean": float(x.mean()), "median": float(onp.median(x)), "p05": float(onp.percentile(x, 5)), "p95": float(onp.percentile(x, 95))}  # noqa: E731
        res = {"rank_J": int(onp.sum(sv > 1e-10 * sv[0])), "n_latents": int(nz), "sigma_max": float(sv[0])}
        res["scaling"] = {f"{s:g}": stats(weight(s * (d_data + d_prior))) for s in c["scales"]}
        res["split"] = {"data_only": stats(weight(d_data)), "prior_only": stats(weight(d_prior)), "both": stats(weight(d_data + d_prior))}
    return res


def cmd_test1b(args):
    sc = drv.build(args.small)
    c = drv.criteria()["exploratory_1b"]
    if args.small:
        c = c | {"draws": 100}
    pts, (axes, ls, ss, table, meta, w) = choose_points(args.out, sc["h"])
    out = {"points": pts}
    for name in ("A", "B"):
        _, model, z0, f0 = point_model(sc, meta, pts[name])
        out[name] = test1b_point(sc, model, z0, f0, c)
        print(name, json.dumps(out[name], indent=1), flush=True)
    json.dump(out, open(diag_dir(args.out) / "test1b.json", "w"), indent=1, default=float)


def test1c_point(sc, model, z0, f0, priors, n, seed):
    """Chi-squared per datum (quoted errors) of the MAP and of Laplace draws, from two codes."""
    import jax.numpy as jnp
    import scipy.linalg

    from virgil._precision import cast_tree, run_in
    from virgil.imaging import _residual_jacobian, laplace_samples
    from virgil.likelihood import whitened_residuals

    data = sc["data"]
    nz, shape = z0.size, z0.shape
    r, jac = _residual_jacobian(model, data, (LATENT, FLUX), on_device=False)
    hess = jac.T @ jac
    hess[:nz, :nz] += onp.eye(nz)
    chol = onp.linalg.cholesky(hess)
    eps = onp.random.default_rng(seed).standard_normal((n, nz + 1))
    x = onp.r_[z0.ravel(), f0] + scipy.linalg.solve_triangular(chol.T, eps.T, lower=False).T
    with run_in("float64"):
        m64, d64 = cast_tree((model, data), "float64")

        def chi2(z, f):
            rr = whitened_residuals(m64.set(LATENT, z.reshape(shape)).set(FLUX, f), d64)
            return rr @ rr

        many = jax.jit(jax.vmap(chi2))
        run = lambda zs, fs: onp.concatenate([onp.asarray(many(jnp.asarray(zs[k : k + 200]), jnp.asarray(fs[k : k + 200]))) for k in range(0, len(zs), 200)])  # noqa: E731
        fpos = x[:, nz] > 0
        c_joint = run(x[:, :nz], onp.where(fpos, x[:, nz], f0)) / r.size
        c_fixed = run(x[:, :nz], onp.full(n, f0)) / r.size
        lap = laplace_samples(model, data, n, jax.random.PRNGKey(seed), priors=priors)["latents"]
        c_virgil = run(onp.asarray(lap).reshape(n, -1), onp.full(n, f0)) / r.size
    stats = lambda a: {"median": float(onp.median(a)), "p05": float(onp.percentile(a, 5)), "p95": float(onp.percentile(a, 95))}  # noqa: E731
    return {
        "n_data": int(r.size), "map_chi2_per_datum": float(r @ r / r.size),
        "joint_draws_flux_included": stats(c_joint) | {"flux_nonpositive_draws": int((~fpos).sum())},
        "my_draws_flux_at_map": stats(c_fixed), "virgil_laplace_samples_flux_at_map": stats(c_virgil),
    }  # fmt: skip


def cmd_test1c(args):
    sc = drv.build(args.small)
    c = drv.criteria()["exploratory_1c"]
    n = 100 if args.small else c["draws"]
    pts, (axes, ls, ss, table, meta, w) = choose_points(args.out, sc["h"])
    d2 = (onp.log(ls)[:, None] - onp.log(c["target"]["length_mas"])) ** 2 + (onp.log(ss)[None, :] - onp.log(c["target"]["sigma"])) ** 2
    iT, jT = (int(k) for k in onp.unravel_index(onp.argmin(d2), d2.shape))
    pts["T"] = {"i": iT, "j": jT, "length_mas": float(ls[iT]), "sigma": float(ss[jT]), "weight": float(w[iT, jT]), "log_z": float(table[iT, jT])}
    out = {"points": pts}
    for name in ("A", "B", "T"):
        scene, model, z0, f0 = point_model(sc, meta, pts[name])
        priors = sc["image_priors"](scene) | sc["flux_prior"]
        out[name] = test1c_point(sc, model, z0, f0, priors, n, c["seed"])
        print(name, json.dumps(out[name], indent=1), flush=True)
    json.dump(out, open(diag_dir(args.out) / "test1c.json", "w"), indent=1, default=float)


# ----------------------------------------------------------------------------
# Test 2: NUTS started in the low-length region
# ----------------------------------------------------------------------------
def _kernel(model, init, nuts_cfg):
    from numpyro.infer import NUTS, init_to_value

    return NUTS(
        model, init_strategy=init_to_value(values=init),
        target_accept_prob=nuts_cfg["target_accept_prob"], max_tree_depth=nuts_cfg["max_tree_depth"],
    )  # fmt: skip


def cmd_test2(args):
    import numpyro.distributions as dist
    from numpyro.infer import MCMC

    from virgil.fitting import fit
    from virgil.likelihood import numpyro_model

    sc = drv.build(args.small)
    nuts_cfg = drv.criteria()["nuts"]
    c = cfg()["test2"]
    warmup = 10 if args.small else nuts_cfg["warmup"]
    block = 10 if args.small else nuts_cfg["block_draws"]
    n_blocks = 2 if args.small else c["blocks"]
    pts, (axes, ls, ss, table, meta, w) = choose_points(args.out, sc["h"])
    out = Path(args.out) / "test2"
    out.mkdir(parents=True, exist_ok=True)
    control = args.chain == c["control_chain"]
    fields = ("num_steps", "diverging", "potential_energy")
    if control:  # main chain 3: same start, seed and path as drv.cmd_nuts, potential energy recorded
        sigma0, length0 = drv.start_point(sc, args.chain)
        scene = sc["gp_scene"](sigma0, length0)
        base = sc["image_priors"](scene) | sc["flux_prior"]
        start = fit(scene, base, sc["data"])
        init = dict(start.values) | {SIGMA: sigma0, LENGTH: length0}
        key = jax.random.PRNGKey(nuts_cfg["seed_base"] + args.chain)
        label = "control (main chain 3)"
    else:
        name, seed = ("C", c["seeds"]["C"]) if args.chain == 2 else ("A", c["seeds"][f"A{args.chain}"])
        pt = pts[name]
        scene, _, z0, f0 = point_model(sc, meta, pt)
        base = sc["image_priors"](scene) | sc["flux_prior"]
        # A sits exactly on the box's lower edge, where the log-uniform density is outside its support
        # and the sampler cannot start: start 0.1% (in log) inside the box, the same fit otherwise.
        inside = lambda v, lim: float(min(max(v, lim[0] * onp.exp(1e-3)), lim[1] * onp.exp(-1e-3)))  # noqa: E731
        init = {
            LATENT: z0, FLUX: f0,
            SIGMA: inside(pt["sigma"], sc["box"]["sigma"]),
            LENGTH: inside(pt["length_mas"], sc["box"]["length_mas"]),
        }  # fmt: skip
        key = jax.random.PRNGKey(seed)
        label = f"started at {name} (sigma {pt['sigma']:.3g}, length {pt['length_mas']:.4g} mas)"
    priors = base | {SIGMA: dist.LogUniform(*sc["box"]["sigma"]), LENGTH: dist.LogUniform(*sc["box"]["length_mas"])}
    model = numpyro_model(scene, priors, sc["data"], flat_coordinates=True)
    mcmc = MCMC(_kernel(model, init, nuts_cfg), num_warmup=warmup, num_samples=block, progress_bar=False)
    json.dump({"chain": args.chain, "label": label, "init_sigma": float(init[SIGMA]), "init_length_mas": float(init[LENGTH]),
               "box": sc["box"], "points": pts, **drv.provenance(args.small)}, open(out / f"chain{args.chain}_meta.json", "w"), indent=1, default=float)  # fmt: skip
    for b in range(n_blocks):
        t0 = time.time()
        rec = {}
        if b == 0 and not control:
            mcmc.warmup(key, collect_warmup=True, extra_fields=fields)
            ws, we = mcmc.get_samples(), mcmc.get_extra_fields()
            rec |= dict(w_sigma=onp.asarray(ws[SIGMA]), w_length_mas=onp.asarray(ws[LENGTH]),
                        w_flux=onp.asarray(ws[FLUX]), w_pe=onp.asarray(we["potential_energy"]))  # fmt: skip
            mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=fields)
        elif b == 0:
            mcmc.run(key, extra_fields=fields)
        else:
            mcmc.post_warmup_state = mcmc.last_state
            mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=fields)
        s, e = mcmc.get_samples(), mcmc.get_extra_fields()
        rec |= dict(sigma=onp.asarray(s[SIGMA]), length_mas=onp.asarray(s[LENGTH]), flux=onp.asarray(s[FLUX]),
                    num_steps=onp.asarray(e["num_steps"]), diverging=onp.asarray(e["diverging"]),
                    pe=onp.asarray(e["potential_energy"]), seconds=time.time() - t0)  # fmt: skip
        onp.savez(out / f"chain{args.chain}_b{b:02d}.npz", **rec)
        print(f"{label} block {b}: {time.time() - t0:.0f}s; steps {onp.median(rec['num_steps']):.0f}; "
              f"div {int(rec['diverging'].sum())}; length {onp.percentile(rec['length_mas'], [5, 50, 95]).round(1)}; "
              f"-PE {onp.percentile(-rec['pe'], [5, 50, 95]).round(1)}", flush=True)  # fmt: skip
    print("done", flush=True)


def load_t2(out):
    chains = {}
    for p in sorted(Path(out, "test2").glob("chain*_b*.npz")):
        k = int(p.name.split("_")[0][5:])
        z = onp.load(p)
        d = chains.setdefault(k, {"warm": None, "blocks": []})
        if "w_sigma" in z.files:
            d["warm"] = {n: z[n] for n in ("w_sigma", "w_length_mas", "w_flux", "w_pe")}
        d["blocks"].append({n: z[n] for n in ("sigma", "length_mas", "flux", "num_steps", "diverging", "pe")})
    for d in chains.values():
        d["samp"] = {n: onp.concatenate([b[n] for b in d["blocks"]]) for n in d["blocks"][0]}
    return chains


def leave_return(length, threshold):
    """Index of the first draw above ``threshold``, whether a later draw is below it again, and the count below."""
    above = length > threshold
    if not above.any():
        return None, False, int((~above).sum())
    first = int(onp.argmax(above))
    return first, bool((~above[first:]).any()), int((~above).sum())


def cmd_analyse2(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

    thr = cfg()["test2"]["leave_length_mas"]
    chains = load_t2(args.out)
    main = drv.load_chains(args.out, "nuts", 4)
    res = {"threshold_mas": thr, "chains": {}}
    for k, d in sorted(chains.items()):
        s = d["samp"]
        n_w = 0 if d["warm"] is None else len(d["warm"]["w_length_mas"])
        series = onp.r_[d["warm"]["w_length_mas"], s["length_mas"]] if n_w else s["length_mas"]
        first, back, n_below = leave_return(series, thr)
        res["chains"][k] = {
            "draws_warmup": n_w, "draws_sampling": int(len(s["sigma"])),
            "first_draw_above_threshold": first, "leaves_in_warmup": bool(first is not None and first < n_w),
            "returns_below_threshold_after_leaving": back, "draws_below_threshold": n_below,
            "ln_length_q5_50_95": onp.percentile(onp.log(s["length_mas"]), [5, 50, 95]).tolist(),
            "ln_sigma_q5_50_95": onp.percentile(onp.log(s["sigma"]), [5, 50, 95]).tolist(),
            "neg_pe_q5_50_95": onp.percentile(-s["pe"], [5, 50, 95]).tolist(),
            "neg_pe_min_max": [float((-s["pe"]).min()), float((-s["pe"]).max())],
            "warmup_neg_pe_first_last": None if not n_w else [float(-d["warm"]["w_pe"][0]), float(-d["warm"]["w_pe"][-1])],
            "divergences": int(s["diverging"].sum()), "median_steps": float(onp.median(s["num_steps"])),
        }  # fmt: skip
    if 3 in chains and 3 in main:
        mine = chains[3]["samp"]["length_mas"]
        stored = main[3]["length_mas"][: len(mine)]
        res["control_reproduces_main_chain3"] = {"max_abs_ln_length_diff": float(onp.abs(onp.log(stored) - onp.log(mine[: len(stored)])).max()), "n": int(len(stored))}  # fmt: skip
    if len(chains) > 1:
        m = min(len(d["samp"]["sigma"]) for d in chains.values())
        stack = onp.stack([onp.log(d["samp"]["length_mas"][:m]) for _, d in sorted(chains.items())])
        res["rhat_ln_length_all_chains"] = float(split_gelman_rubin(stack))
        res["ess_ln_length_all_chains"] = float(effective_sample_size(stack))
    json.dump(res, open(diag_dir(args.out) / "test2.json", "w"), indent=1, default=float)
    fig, axs = plt.subplots(3, 1, figsize=(9, 8))
    for k, d in sorted(chains.items()):
        has = d["warm"] is not None
        wl = list(d["warm"]["w_length_mas"]) if has else []
        ws = list(d["warm"]["w_sigma"]) if has else []
        wp = list(-d["warm"]["w_pe"]) if has else []
        x = onp.arange(len(wl) + len(d["samp"]["sigma"])) - len(wl)
        axs[0].plot(x, onp.log(onp.r_[wl, d["samp"]["length_mas"]]), lw=0.6, label=f"chain {k}")
        axs[1].plot(x, onp.log(onp.r_[ws, d["samp"]["sigma"]]), lw=0.6)
        axs[2].plot(x, onp.r_[wp, -d["samp"]["pe"]], lw=0.6)
    axs[0].axhline(onp.log(thr), color="k", ls="--", lw=0.8)
    axs[0].set(ylabel="ln length (mas)")
    axs[1].set(ylabel="ln sigma")
    axs[2].set(ylabel="-potential energy", xlabel="draw (negative: warm-up)")
    axs[0].legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(diag_dir(args.out) / "test2.png", dpi=100)
    print(json.dumps(res, indent=1, default=float))


# ----------------------------------------------------------------------------
# Test 3: evidence gradient at fixed hyperparameters
# ----------------------------------------------------------------------------
def cmd_test3(args):
    import jax.numpy as jnp
    from numpyro.infer import MCMC

    from virgil._precision import cast_tree, run_in
    from virgil.likelihood import model_loglike, numpyro_model

    sc = drv.build(args.small)
    nuts_cfg = drv.criteria()["nuts"]
    c = cfg()["test3"]
    pts, (axes, ls, ss, table, meta, w) = choose_points(args.out, sc["h"])
    pt = pts[args.point]
    scene, _, z0, f0 = point_model(sc, meta, pt)
    base = sc["image_priors"](scene) | sc["flux_prior"]
    model = numpyro_model(scene, base, sc["data"], flat_coordinates=True)
    init = {LATENT: z0, FLUX: f0}
    warmup = 10 if args.small else c["warmup"]
    block = 10 if args.small else c["block_draws"]
    n_blocks = 2 if args.small else c["max_blocks"]
    mcmc = MCMC(_kernel(model, init, nuts_cfg), num_warmup=warmup, num_samples=block, progress_bar=False)
    out = Path(args.out) / "test3"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.point}{args.chain}"
    json.dump({"point": args.point, "chain": args.chain, "pt": pt, **drv.provenance(args.small)}, open(out / f"{tag}_meta.json", "w"), indent=1, default=float)  # fmt: skip
    with run_in("float64"):
        s64, d64 = cast_tree((scene, sc["data"]), "float64")
        shape = z0.shape
        theta0 = jnp.asarray([onp.log(pt["sigma"]), onp.log(pt["length_mas"])])

        def loglike(theta, z, f):
            m = s64.set(LATENT, z.reshape(shape)).set(FLUX, f).set(SIGMA, jnp.exp(theta[0])).set(LENGTH, jnp.exp(theta[1]))
            return model_loglike(m, d64)

        vg = jax.jit(jax.vmap(jax.value_and_grad(loglike), in_axes=(None, 0, 0)))
        key = jax.random.PRNGKey(c["seed_base"] + (0 if args.point == "A" else 100) + args.chain)
        t_start = time.time()
        for b in range(n_blocks):
            t0 = time.time()
            if b == 0:
                mcmc.run(key, extra_fields=("num_steps", "diverging"))
            else:
                mcmc.post_warmup_state = mcmc.last_state
                mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=("num_steps", "diverging"))
            s, e = mcmc.get_samples(), mcmc.get_extra_fields()
            z = onp.asarray(s[LATENT]).reshape(block, -1)
            f = onp.asarray(s[FLUX])
            ll, gr = [], []
            for k in range(0, block, 100):
                v, g = vg(theta0, jnp.asarray(z[k : k + 100]), jnp.asarray(f[k : k + 100]))
                ll.append(onp.asarray(v))
                gr.append(onp.asarray(g))
            gr = onp.concatenate(gr)
            onp.savez(out / f"{tag}_b{b:02d}.npz", loglike=onp.concatenate(ll), g_ln_sigma=gr[:, 0], g_ln_length=gr[:, 1],
                      flux=f, num_steps=onp.asarray(e["num_steps"]), diverging=onp.asarray(e["diverging"]), seconds=time.time() - t0)  # fmt: skip
            print(f"{tag} block {b}: {time.time() - t0:.0f}s; steps {onp.median(onp.asarray(e['num_steps'])):.0f}; "
                  f"div {int(onp.asarray(e['diverging']).sum())}; mean grad ln sigma {gr[:, 0].mean():.3f} ln length {gr[:, 1].mean():.3f}", flush=True)  # fmt: skip
            if time.time() - t_start > c.get("deadline_s", 7200) and b + 1 < n_blocks:
                print("deadline reached: stopping after this block", flush=True)
                break
    print("done", flush=True)


def fd_gradients(table, ls, ss, i, j, steps):
    """Finite-difference gradients of the stored Laplace log Z at grid point (i, j), in ln length and ln sigma."""
    out = {}
    for name, axis, d in (
        ("ln_length", 0, float(onp.log(ls[1] / ls[0]))),
        ("ln_sigma", 1, float(onp.log(ss[1] / ss[0]))),
    ):
        k, n = (i, j)[axis], table.shape[axis]

        def at(offset, axis=axis):
            t = [i, j]
            t[axis] = (i, j)[axis] + offset
            return table[tuple(t)]

        for h in steps:
            if k - h >= 0 and k + h < n:
                out[f"{name}_central_{h}"] = float((at(h) - at(-h)) / (2 * h * d))
            if k + h < n:
                out[f"{name}_forward_{h}"] = float((at(h) - at(0)) / (h * d))
            if k - h >= 0:
                out[f"{name}_backward_{h}"] = float((at(0) - at(-h)) / (h * d))
        if k + 2 < n:
            out[f"{name}_forward_second_order"] = float((-3 * at(0) + 4 * at(1) - at(2)) / (2 * d))
    return out


def cmd_analyse3(args):
    from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

    c = cfg()["test3"]
    axes, ls, ss, table, meta = drv.load_grid(args.out)
    pts = json.load(open(diag_dir(args.out) / "points.json"))
    res = {}
    for name in ("A", "B"):
        by = {}
        for p in sorted(Path(args.out, "test3").glob(f"{name}*_b*.npz")):
            by.setdefault(int(p.name[1]), []).append(onp.load(p))
        if not by:
            continue
        m = min(sum(len(b["loglike"]) for b in v) for v in by.values())

        def cat(key, by=by, m=m):
            return onp.stack([onp.concatenate([b[key] for b in v])[:m] for _, v in sorted(by.items())])

        series = {"loglike": cat("loglike"), "g_ln_sigma": cat("g_ln_sigma"), "g_ln_length": cat("g_ln_length")}
        r = {"chains": len(by), "draws_per_chain": int(m),
             "divergences": {k: int(sum(int(b["diverging"].sum()) for b in v)) for k, v in by.items()},
             "median_steps": float(onp.median(onp.concatenate([b["num_steps"] for v in by.values() for b in v])))}  # fmt: skip
        for label, x in series.items():
            ess = float(effective_sample_size(x)) if m > 4 else float("nan")
            r[label] = {"mean": float(x.mean()), "rhat": float(split_gelman_rubin(x)) if len(by) > 1 else None, "ess": ess,
                        "mcse": float(x.std(ddof=1) / onp.sqrt(max(ess, 1.0))), "chain_means": x.mean(axis=1).tolist()}  # fmt: skip
        r["laplace_fd"] = fd_gradients(table, ls, ss, pts[name]["i"], pts[name]["j"], c["fd_steps"])
        res[name] = r
    json.dump(res, open(diag_dir(args.out) / "test3.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


# ----------------------------------------------------------------------------
# Post hoc: both arms cut in length
# ----------------------------------------------------------------------------
def cmd_posthoc(args):
    out = Path(args.out)
    qs = drv.criteria()["primary"]["quantiles"]
    axes, ls, ss, table, meta = drv.load_grid(out)
    box = axes["box"]
    weights = weights_of(table, ls, ss)
    chains = drv.load_chains(out, "nuts")
    edges = drv.mid_edges(ls, *box["length_mas"])
    res = {"label": "post hoc: the length cut is chosen after the primary result; no tolerance, no gate", "cuts": {}}
    for cut in [0.0] + list(cfg()["post_hoc"]["cuts_mas"]):
        keep = onp.where(ls >= cut)[0]
        lo_edge = float(edges[int(keep[0])])
        wr = weights[keep]
        mass_kept = float(wr.sum())
        wr = wr / wr.sum()
        masks = {k: c["length_mas"] >= lo_edge for k, c in chains.items()}
        sig = onp.concatenate([c["sigma"][masks[k]] for k, c in chains.items()])
        ell = onp.concatenate([c["length_mas"][masks[k]] for k, c in chains.items()])
        total = sum(len(c["sigma"]) for c in chains.values())
        boxr = {"sigma": box["sigma"], "length_mas": [lo_edge, box["length_mas"][1]]}
        _, _, tv, _ = drv.tv_and_counts(wr, ls[keep], ss, boxr, sig, ell)
        rows = []
        for pname, key, wq in (
            ("log sigma", "sigma", drv.w_quantiles(wr, ss, 1, qs)),
            ("log length", "length_mas", drv.w_quantiles(wr, ls[keep], 0, qs)),
        ):
            stack_list = [onp.log(c[key][masks[k]]) for k, c in chains.items()]
            m = min(len(a) for a in stack_list)
            if m < 10:  # a chain with (almost) no draws in the kept region: nothing to compare
                continue
            stack = onp.stack([a[:m] for a in stack_list])  # pooled quantile and Beta-rule MCSE on the kept draws
            for p, wv in zip(qs, wq):
                mcse, _ = drv.quantile_mcse(stack, p)
                nq = float(onp.quantile(onp.log(sig if key == "sigma" else ell), p))
                rows.append({"param": pname, "q": p, "W": float(onp.log(wv)), "NUTS": nq, "diff": float(onp.log(wv) - nq), "mcse": mcse})  # fmt: skip
        res["cuts"][f"{cut:g}"] = {"cut_mas": cut, "lower_cell_edge_mas": lo_edge, "rows_kept": int(len(keep)),
                                   "w_mass_kept": mass_kept, "nuts_fraction_kept": len(sig) / total, "tv": tv, "rows": rows}  # fmt: skip
        print(f"cut {cut:g} mas (edge {lo_edge:.1f}): W mass kept {mass_kept:.3f}, NUTS fraction kept {len(sig) / total:.3f}, TV {tv:.3f}")
        for r in rows:
            print(f"   {r['param']:10s} q={r['q']:.2f}  W {r['W']:.3f}  NUTS {r['NUTS']:.3f}  diff {r['diff']:+.3f}  mcse {r['mcse']:.3f}")
    json.dump(res, open(diag_dir(out) / "posthoc.json", "w"), indent=1, default=float)


def cmd_selftest(args):
    """k-hat of synthetic Pareto weights (a check of ``psis_khat``, not a result)."""
    rng = onp.random.default_rng(0)
    for xi in (0.2, 0.5, 1.0):
        w = (1 - rng.random(20000)) ** (-xi)
        print(f"Pareto tail index {xi}: k-hat {psis_khat(onp.log(w)):.3f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["points", "test1", "test1b", "test1c", "test2", "test3", "analyse2", "analyse3", "posthoc", "selftest"])
    p.add_argument("--out", default=".")
    p.add_argument("--chain", type=int, default=0)
    p.add_argument("--point", choices=["A", "B"], default="A")
    p.add_argument("--small", action="store_true")
    args = p.parse_args(argv)
    return {"points": cmd_points, "test1": cmd_test1, "test1b": cmd_test1b, "test1c": cmd_test1c, "test2": cmd_test2, "test3": cmd_test3, "analyse2": cmd_analyse2,
            "analyse3": cmd_analyse3, "posthoc": cmd_posthoc, "selftest": cmd_selftest}[args.cmd](args)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
