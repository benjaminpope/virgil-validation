"""Is the spatial spectrum that maximizes virgil's Laplace evidence close to the one that maximizes the exact evidence?

The criteria, and every number that decides pass or fail, are in ``design/spectrum_laplace_vs_nuts.yml``, committed
before any run; this script reads them and never overrides them.

For a Gaussian field with whitened coefficients ``z``, ``d ln Z / d ln S_k = (E[z_k^2] - 1) / 2`` exactly. The
expectation comes from NUTS over ``z`` (and the flux, where free) at fixed hyperparameters, in coordinates whitened
by the Gauss-Newton matrix at the MAP. Its noise is reduced by a second-order Stein control variate. The exact
``ln Z`` along a scan is the integral of a cubic spline through those gradients. The Laplace side is virgil's own
``log_evidence`` with a fresh MAP at every point.

Subcommands (``run`` is the heavy one and runs on the Pro through ``rjob``)::

    identity                        the identity on a linear Gaussian problem
    list      [--group toy|bright]  case names
    run       CASE... --out DIR     run cases; restartable, one JSON per point and per case
    aggregate --out DIR             summary.json from the case files
    report    --out DIR             README.md and figures from summary.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import pathlib
import subprocess
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as onp  # noqa: E402
from jax.scipy.fft import idctn  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

from crosscheck import preregistration as prereg  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
CRITERIA = HERE.parent / "design" / "spectrum_laplace_vs_nuts.yml"
DIRECTIONS = ("sigma", "length", "order", "departure_1", "departure_2")
BRIGHT_SEEDS = (1, 101, 102)  # the study's own noise seed and two new ones
MAX_TREE_DEPTH = 10
LATENT_SITE = "env.log_brightness.latent"
FLUX_SITE = "env.flux"


def criteria():
    import yaml

    return yaml.safe_load(CRITERIA.read_text())


# ----------------------------------------------------------------------------
# The identity and the estimators (no virgil)
# ----------------------------------------------------------------------------
def stein_terms(dq, q, grad_q, mu, m):
    """Per-draw control variate for ``E[x.D.x]``, in the eigenbasis of the Gauss-Newton matrix.

    ``dq = Q^T D Q``, ``q`` the draws and ``grad_q`` the gradient of the log posterior at them (rows), ``mu`` the
    eigenvalues and ``m`` the MAP. ``P = q.B.q/2 + c.q`` with ``B`` and ``c`` chosen so that ``x.D.x + L P`` is
    constant for the Laplace Gaussian; ``E[L P] = E[lap P + grad P . grad ln p] = 0`` for any posterior.
    """
    b = 2.0 * dq / (mu[:, None] + mu[None, :])
    c = (b @ (mu * m)) / mu
    return jnp.trace(b) + jnp.sum((q @ b + c) * grad_q, axis=1)


def linear_identity(seed=0, n=12, m=9):
    """Largest error of the identity and of the estimators on ``y = A sqrt(S) z + noise``, against the closed form."""
    rng = onp.random.default_rng(seed)
    a = jnp.asarray(rng.standard_normal((m, n)))
    y = jnp.asarray(rng.standard_normal(m) * 2.0)
    ln_s = jnp.asarray(rng.uniform(-2.0, 1.0, n))

    def ln_z(t):
        k = jnp.eye(m) + (a * jnp.exp(t)) @ a.T
        return -0.5 * y @ jnp.linalg.solve(k, y) - 0.5 * jnp.linalg.slogdet(k)[1]

    exact = jax.grad(ln_z)(ln_s)
    j = a * jnp.exp(0.5 * ln_s)
    h = jnp.eye(n) + j.T @ j
    cov = jnp.linalg.inv(h)
    mean = cov @ (j.T @ y)
    by_identity = 0.5 * (mean**2 + jnp.diag(cov) - 1.0)
    errors = [float(jnp.max(jnp.abs(by_identity - exact)))]
    # The control variate makes a Gaussian posterior's estimator exact at any points, not only at posterior draws.
    mu, qm = jnp.linalg.eigh(h)
    points = jnp.asarray(rng.standard_normal((5, n)))
    grads = -(points - mean) @ h
    weights = jnp.asarray(rng.uniform(-1.0, 1.0, n))
    dq = qm.T @ (weights[:, None] * qm)
    cv = stein_terms(dq, points @ qm, grads @ qm, mu, qm.T @ mean)
    estimate = points**2 @ weights - jnp.sum(weights) + cv
    target = 2.0 * weights @ exact  # E[z.D.z] - tr D, with D = diag(weights)
    errors.append(float(jnp.max(jnp.abs(estimate - target))))
    return max(errors)


# ----------------------------------------------------------------------------
# Spectra and fields
# ----------------------------------------------------------------------------
def departure_shapes(shape, pixel_scale, nodes=10, step=0.5):
    """The two smoothest departures ``u(ln k)``, per mode: ``(2, nrow, ncol)``, largest node value ``step``."""
    eigen = [(2.0 / pixel_scale * onp.sin(onp.pi * onp.arange(n) / (2 * n))) ** 2 for n in shape]
    lam = eigen[0][:, None] + eigen[1][None, :]
    live = lam > 0
    lnk = 0.5 * onp.log(onp.where(live, lam, 1.0))
    at = onp.linspace(lnk[live].min(), lnk[live].max(), nodes)
    second = onp.diff(onp.eye(nodes), 2, axis=0)
    left = onp.linalg.svd(onp.linalg.pinv(second))[0]
    out = []
    for k in range(2):
        v = left[:, k] * onp.sign(left[0, k])
        v = v * step / onp.abs(v).max()
        out.append(onp.where(live, onp.interp(lnk, at, v), 0.0))
    return onp.stack(out)


def spectrum(shape, pixel_scale, sigma, length, order, departure):
    """Matern variances times ``exp(departure)``, at the Matern total variance."""
    from virgil.fields import field_spectrum

    s = field_spectrum(shape, pixel_scale, sigma, length, order)
    t = s * jnp.exp(departure)
    return t * (jnp.sum(s) / jnp.sum(t))


def _field_classes():
    import equinox as eqx
    import zodiax as zdx

    def eta(amplitude, latent, mean, mean_floor):
        out = idctn(amplitude * latent, type=2, norm="ortho")
        if mean is None:
            return out
        template = jnp.maximum(mean, 0.0) / jnp.max(mean)
        return out + jnp.log(template + mean_floor)

    def root(s):
        return jnp.where(s > 0.0, jnp.sqrt(jnp.where(s > 0.0, s, 1.0)), 0.0)

    class AmplitudeField(zdx.Base):
        """A field with its amplitudes given: the NUTS forward model, with the spectrum as an argument."""

        latent: jax.Array
        amplitude: jax.Array
        mean: jax.Array | None
        mean_floor: float = eqx.field(static=True)

        @property
        def shape(self):
            return self.latent.shape

        def evaluate(self, pixel_scale_mas):
            return eta(self.amplitude, self.latent, self.mean, self.mean_floor)

    class DepartureField(zdx.Base):
        """``GaussianField`` with its spectrum multiplied by ``exp(departure)`` at fixed total variance."""

        latent: jax.Array
        sigma: jax.Array
        length_mas: jax.Array
        order: jax.Array
        departure: jax.Array
        mean: jax.Array | None
        mean_floor: float = eqx.field(static=True)

        @property
        def shape(self):
            return self.latent.shape

        def evaluate(self, pixel_scale_mas):
            s = spectrum(self.shape, pixel_scale_mas, self.sigma, self.length_mas, self.order, self.departure)
            return eta(root(s), self.latent, self.mean, self.mean_floor)

    return AmplitudeField, DepartureField, root


# ----------------------------------------------------------------------------
# Scenes and data
# ----------------------------------------------------------------------------
def all_cases(group=None):
    cfg = criteria()
    toy = [f"toy-{s}-{d}-{k}" for s in cfg["toy_cases"]["scenes"] for d in cfg["toy_cases"]["data"] for k in cfg["toy_cases"]["seeds"]]
    bright = [f"bright-{k}" for k in BRIGHT_SEEDS]
    return {"toy": toy, "bright": bright, None: toy + bright}[group]


def _gauss(xx, yy, x0, y0, fwhm, q=1.0):
    w = onp.exp(-4 * onp.log(2) * ((xx - x0) ** 2 + ((yy - y0) / q) ** 2) / fwhm**2)
    return w / w.sum()


def toy_truth(scene, npix, rng):
    from virgil.fields import field_spectrum

    yy, xx = onp.mgrid[:npix, :npix] - (npix - 1) / 2
    if scene == "core_halo":
        t = 0.4 * _gauss(xx, yy, 1.5, -1, 2.5) + 0.6 * _gauss(xx, yy, 0, 0, 14, 0.7)
    elif scene == "ring":
        r = onp.hypot(xx, yy / 0.8)
        w = onp.exp(-0.5 * ((r - 6.5) / 0.9) ** 2) * (1 + 0.6 * onp.cos(onp.arctan2(yy, xx) - 1))
        t = 0.75 * w / w.sum() + 0.05 * _gauss(xx, yy, 0, 0, 2) + 0.2 * _gauss(xx, yy, 0, 0, 16)
    elif scene == "matern":
        s = onp.sqrt(onp.asarray(field_spectrum((npix, npix), 1.0, 1.5, 4.0, 2.0)))
        eta = onp.asarray(idctn(jnp.asarray(s * rng.standard_normal((npix, npix))), norm="ortho"))
        t = onp.exp(eta - eta.max())
    else:
        raise ValueError(scene)
    return t / t.sum()


def _toy_data(scene, kind, seed, npix):
    """``(data, make)``: virgil data of a toy scene, and ``make(field)`` the model that is fitted to it."""
    from virgil.models import Image, PointSource, System
    from virgil.oidata import OIData

    class ComplexOIData(OIData):
        """Real and imaginary parts as two sets of Gaussian visibility observables, for ``log_evidence``."""

        def model(self, scene):
            v = self._cvis(scene)
            half = v.shape[0] // 2
            return jnp.concatenate([v[:half].real, v[:half].imag])

    cfg = criteria()["toy_cases"]["data"][kind]
    rng = onp.random.default_rng(seed)
    truth_image = toy_truth(scene, npix, rng)
    wavel, pixel_rad = 1e-6, math.radians(1.0 / 3.6e6)  # 1 mas pixels
    to_metres = wavel / pixel_rad  # baseline in cycles per pixel -> metres
    if kind == "complex_vis":
        n = cfg["n_uv"]
        r = cfg["max_baseline"] * onp.sqrt(rng.uniform(0, 1, n))
        p = rng.uniform(0, 2 * onp.pi, n)
        u, v = onp.tile(r * onp.cos(p), 2) * to_metres, onp.tile(r * onp.sin(p), 2) * to_metres
        template = ComplexOIData(
            dict(u=u, v=v, wavel=wavel, vis=onp.ones(2 * n), d_vis=onp.full(2 * n, cfg["error"]), v2_flag=False)
        )

        def make(field):
            return System(env=Image(field, 1.0))

        truth = System(env=Image.from_brightness(truth_image, 1.0))
        noise = rng.standard_normal(2 * n) * cfg["error"]
        data = template.set(["vis"], [template.model(truth) + noise])
    else:
        nt = cfg["telescopes"]
        pairs = [(a, b) for a in range(nt) for b in range(a + 1, nt)]
        uv, i1, i2, i3, offset = [], [], [], [], 0
        for _ in range(cfg["snapshots"]):
            st = rng.uniform(-cfg["half_width"], cfg["half_width"], (nt, 2))
            index = {pair: k + offset for k, pair in enumerate(pairs)}
            uv += [st[b] - st[a] for a, b in pairs]
            offset += len(pairs)
            for b in range(1, nt):
                for c in range(b + 1, nt):
                    i1.append(index[0, b])
                    i2.append(index[b, c])
                    i3.append(index[0, c])
        uv = onp.array(uv) * to_metres
        template = OIData(
            dict(
                u=uv[:, 0], v=uv[:, 1], wavel=wavel, vis=onp.ones(len(uv)), d_vis=onp.full(len(uv), cfg["v2_error"]),
                phi=onp.zeros(len(i1)), d_phi=onp.full(len(i1), math.radians(cfg["closure_error_deg"])),
                i_cps1=onp.array(i1), i_cps2=onp.array(i2), i_cps3=onp.array(i3), v2_flag=True, cp_flag=True,
            )
        )  # fmt: skip
        fraction = cfg["star_fraction"]
        env_flux = (1.0 - fraction) / fraction

        def make(field):
            return System(star=PointSource(), env=Image(field, 1.0, flux=env_flux))

        truth = System(star=PointSource(), env=Image.from_brightness(truth_image, 1.0, flux=env_flux))
        data = template.with_model(truth, key=jax.random.PRNGKey(seed))
    return data, make


def build(case):
    """Everything a case needs."""
    from virgil.fields import GaussianField
    from virgil.imaging import image_priors
    from virgil.models import Image, PointSource, System

    parts = case.split("-")
    cfg = criteria()
    if parts[0] == "toy":
        _, scene, kind, seed = parts
        npix = cfg["toy_cases"]["npix"]
        data, make = _toy_data(scene, kind, int(seed), npix)
        shape, pixel, mean, floor = (npix, npix), 1.0, None, 1e-3
        flux_prior = {}
        directions = DIRECTIONS
        bounds = dict(sigma=(0.05, 50.0), length=(cfg["scans"]["bounds"]["length_min_pixels"] * pixel, 10.0 * npix * pixel))
        start = (1.5, 4.0 * pixel, 2.0)
    else:
        seed = int(parts[1])
        spec = importlib.util.spec_from_file_location("gp_weights", HERE / "gp_hyper_weights_vs_nuts.py")
        gp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gp)
        sc = gp.build(noise_seed=seed)
        data = sc["data"]
        reference = sc["gp_scene"](1.0, sc["minor"])
        env, field = reference.env, reference.env.log_brightness
        shape, pixel, mean, floor = field.latent.shape, sc["h"], field.mean, field.mean_floor
        flux_prior = sc["flux_prior"]
        directions = tuple(cfg["bright_star_case"]["scans"])
        length_min = sc["minor"]
        bounds = dict(sigma=(0.05, 50.0), length=(length_min, 10.0 * shape[0] * pixel))
        start = (2.0, 2.0 * length_min, 2.0)

        def make(f, env=env):
            image = Image(f, env.pixel_scale_mas, support=env.support, flux=env.flux, rotation_deg=env.rotation_deg)
            return System(star=PointSource(), env=image)

    bounds["order"] = tuple(float(x) for x in cfg["scans"]["bounds"]["order"])
    AmplitudeField, DepartureField, root = _field_classes()
    zeros = jnp.zeros(shape)

    def gaussian_scene(sigma, length, order):
        return make(GaussianField(zeros, sigma, length, order, mean=mean, mean_floor=floor))

    def departure_scene(sigma, length, order, departure):
        return make(DepartureField(zeros, *(jnp.asarray(float(x)) for x in (sigma, length, order)), departure, mean, floor))

    def amplitude_scene(amplitude):
        return make(AmplitudeField(zeros, amplitude, mean, floor))

    probe = gaussian_scene(1.0, start[1], 2.0)
    return dict(
        case=case, data=data, shape=shape, pixel=pixel, bounds=bounds, start=start, directions=directions,
        flux_prior=flux_prior, free_flux=bool(flux_prior), priors=image_priors(probe) | flux_prior,
        gaussian_scene=gaussian_scene, departure_scene=departure_scene, amplitude_scene=amplitude_scene, root=root,
        shapes=departure_shapes(shape, pixel),
    )  # fmt: skip


# ----------------------------------------------------------------------------
# Laplace side: virgil's own fit and log_evidence
# ----------------------------------------------------------------------------
def laplace(pb, sigma, length, order, departure=None):
    from virgil.fitting import fit
    from virgil.imaging import log_evidence

    if departure is None:
        scene = pb["gaussian_scene"](sigma, length, order)
    else:
        scene = pb["departure_scene"](sigma, length, order, jnp.asarray(departure))
    result = fit(scene, pb["priors"], pb["data"])
    ln_z = float(log_evidence(result, pb["data"], priors=pb["priors"]))
    z = onp.asarray(result.values[LATENT_SITE], float).ravel()
    flux = float(result.values[FLUX_SITE]) if pb["free_flux"] else None
    return dict(ln_z=ln_z, converged=bool(result.info["converged"]), z=z, flux=flux, scene=scene)


def optimum(pb):
    """The Laplace optimum of (sigma, length, order)."""
    from scipy.optimize import minimize

    bounds = [tuple(onp.log(pb["bounds"][k])) for k in ("sigma", "length", "order")]
    seen = []

    def minus(t):
        value = laplace(pb, *(float(x) for x in onp.exp(t)))["ln_z"]
        seen.append((value, [float(x) for x in t]))
        return -value if onp.isfinite(value) else 1e12

    first = onp.log(pb["start"])
    second = onp.clip(first + onp.array([0.7, -0.7, -0.2]), [b[0] for b in bounds], [b[1] for b in bounds])
    for x0 in (first, second):
        simplex = [x0]
        for i in range(3):
            step = onp.zeros(3)
            step[i] = 0.5 if x0[i] + 0.5 <= bounds[i][1] else -0.5
            simplex.append(x0 + step)
        minimize(minus, x0, method="Nelder-Mead", bounds=bounds,
                 options=dict(initial_simplex=simplex, xatol=0.02, fatol=0.01, maxiter=200))  # fmt: skip
    best = max(seen)
    sigma, length, order = (float(x) for x in onp.exp(best[1]))
    return dict(sigma=sigma, length=length, order=order, ln_z=best[0], evaluations=len(seen))


# ----------------------------------------------------------------------------
# NUTS side: the forward model only
# ----------------------------------------------------------------------------
def make_sampler(pb):
    """Compiled functions of one case; the spectrum's amplitudes are an argument, so every point shares them."""
    import blackjax
    from virgil.likelihood import whitened_residuals

    n = pb["shape"][0] * pb["shape"][1]
    data = pb["data"]
    base = pb["amplitude_scene"](jnp.ones(pb["shape"]))

    def residuals(x, amplitude):
        scene = base.set("env.log_brightness.amplitude", amplitude).set(LATENT_SITE, x[:n].reshape(pb["shape"]))
        if pb["free_flux"]:
            scene = scene.set(FLUX_SITE, jnp.exp(x[n]))
        return whitened_residuals(scene, data)

    def log_p(x, amplitude):
        r = residuals(x, amplitude)
        out = -0.5 * r @ r - 0.5 * x[:n] @ x[:n]
        if pb["free_flux"]:
            prior = pb["flux_prior"][FLUX_SITE]
            inside = (x[n] > jnp.log(prior.low)) & (x[n] < jnp.log(prior.high))
            out = jnp.where(inside, out, -jnp.inf)
        return out

    def chains(keys, amplitude, x0, c, warmup, draws):
        lp = lambda w: log_p(x0 + c @ w, amplitude)  # noqa: E731

        def one(key):
            k1, k2, k3 = jax.random.split(key, 3)
            adapt = blackjax.window_adaptation(blackjax.nuts, lp, target_acceptance_rate=criteria()["nuts"]["target_accept"],
                                               max_num_doublings=MAX_TREE_DEPTH)  # fmt: skip
            (state, parameters), _ = adapt.run(k1, 0.5 * jax.random.normal(k3, x0.shape), warmup)
            kernel = blackjax.nuts(lp, **parameters).step

            def step(state, i):  # fold_in: the first draws of a longer run are those of the shorter one
                state, info = kernel(jax.random.fold_in(k2, i), state)
                return state, (state.position, info.is_divergent, info.num_integration_steps)

            return jax.lax.scan(step, state, jnp.arange(draws))[1]

        return jax.vmap(one)(keys)

    return dict(
        residuals=jax.jit(residuals),
        jacobian=jax.jit(jax.jacfwd(residuals) if n < 1000 else jax.jacrev(residuals)),
        log_p=jax.jit(log_p),
        gradients=jax.jit(jax.vmap(jax.grad(log_p), in_axes=(0, None))),
        many=jax.jit(jax.vmap(residuals, in_axes=(0, None))),
        chains=jax.jit(chains, static_argnums=(4, 5)),
        n=n,
    )


def check_agreement(pb, sampler, point):
    """The two arms' likelihood and prior agree, up to one constant, at a few points (virgil's numpyro model)."""
    from numpyro.infer.util import log_density
    from virgil.likelihood import numpyro_model

    n = sampler["n"]
    args = (point["sigma"], point["length"], point["order"])
    rng = onp.random.default_rng(7)
    out = {}
    for name, departure in (("gaussian", None), ("departure", pb["shapes"][0])):
        if departure is None:
            scene = pb["gaussian_scene"](*args)
            dep = jnp.zeros(pb["shape"])
        else:
            scene = pb["departure_scene"](*args, jnp.asarray(departure))
            dep = jnp.asarray(departure)
        amplitude = pb["root"](spectrum(pb["shape"], pb["pixel"], *args, dep))
        model = numpyro_model(scene, pb["priors"], pb["data"])
        differences = []
        for _ in range(3):
            z = rng.standard_normal(n) * 0.7
            values = {LATENT_SITE: jnp.asarray(z.reshape(pb["shape"]))}
            x = z
            jacobian = 0.0
            if pb["free_flux"]:
                flux = float(rng.uniform(0.03, 0.08))
                values[FLUX_SITE] = jnp.asarray(flux)
                x = onp.r_[z, math.log(flux)]
                jacobian = math.log(flux)
            theirs = float(log_density(model, (), {}, values)[0]) + jacobian
            differences.append(float(sampler["log_p"](jnp.asarray(x), amplitude)) - theirs)
        out[name] = float(onp.ptp(differences) / max(1.0, abs(theirs)))
    # Zero departure reproduces GaussianField exactly.
    a = pb["gaussian_scene"](*args).env.log_brightness
    b = pb["departure_scene"](*args, jnp.zeros(pb["shape"])).env.log_brightness
    latent = jnp.asarray(rng.standard_normal(pb["shape"]))
    out["zero_departure"] = float(jnp.max(jnp.abs(a.set("latent", latent).evaluate(pb["pixel"]) - b.set("latent", latent).evaluate(pb["pixel"]))))
    if out["gaussian"] > 1e-9 or out["departure"] > 1e-9 or out["zero_departure"] != 0.0:
        raise RuntimeError(f"the two arms disagree: {out}")
    return out


def log_spectrum_slopes(pb, sigma, length, order, offset):
    """``d ln S_k / d(offset)`` for the five directions at a point (``offset``: departure amplitudes), ``(5, n)``."""
    step = criteria()["scans"]["step"]
    size = dict(sigma=math.log(2) / 2, length=math.log(2) / 2, order=math.log(1.25))
    assert step["sigma"] == step["length"] == "ln sqrt 2" and step["order"] == "ln 1.25"
    shapes = jnp.asarray(pb["shapes"])

    def ln_s(t):
        departure = (offset[0] + t[3]) * shapes[0] + (offset[1] + t[4]) * shapes[1]
        s = spectrum(pb["shape"], pb["pixel"], sigma * jnp.exp(size["sigma"] * t[0]), length * jnp.exp(size["length"] * t[1]),
                     order * jnp.exp(size["order"] * t[2]), departure)  # fmt: skip
        return jnp.where(s > 0, jnp.log(jnp.where(s > 0, s, 1.0)), 0.0).ravel()

    return onp.asarray(jax.jacfwd(ln_s)(jnp.zeros(5))).T


def point_parameters(centre, direction, k):
    """``(sigma, length, order, departure offsets)`` at offset ``k`` of a scan."""
    sigma, length, order = centre["sigma"], centre["length"], centre["order"]
    offset = [0.0, 0.0]
    if direction == "sigma":
        sigma *= math.sqrt(2) ** k
    elif direction == "length":
        length *= math.sqrt(2) ** k
    elif direction == "order":
        order *= 1.25**k
    elif direction == "departure_1":
        offset[0] = float(k)
    elif direction == "departure_2":
        offset[1] = float(k)
    return sigma, length, order, offset


def inside(pb, centre, direction, k):
    if direction not in pb["bounds"]:
        return True
    sigma, length, order, _ = point_parameters(centre, direction, k)
    value = dict(sigma=sigma, length=length, order=order)[direction]
    lo, hi = pb["bounds"][direction]
    return lo * (1 - 1e-9) <= value <= hi * (1 + 1e-9)


def run_point(pb, sampler, centre, direction, k, draws, warmup):
    """One scan point: virgil's Laplace evidence and the NUTS gradient along the scan (all scans at the centre)."""
    from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

    t0 = time.time()
    cfg = criteria()["nuts"]
    n = sampler["n"]
    sigma, length, order, offset = point_parameters(centre, direction, k)
    departure = offset[0] * pb["shapes"][0] + offset[1] * pb["shapes"][1]
    lap = laplace(pb, sigma, length, order, departure if any(offset) else None)
    amplitude = pb["root"](spectrum(pb["shape"], pb["pixel"], sigma, length, order, jnp.asarray(departure)))
    x0 = jnp.asarray(onp.r_[lap["z"], math.log(lap["flux"])] if pb["free_flux"] else lap["z"])
    jac = sampler["jacobian"](x0, amplitude)
    prior = jnp.eye(x0.size)
    if pb["free_flux"]:
        prior = prior.at[n, n].set(0.0)
    mu, q = jnp.linalg.eigh(prior + jac.T @ jac)
    c = q / jnp.sqrt(mu)
    keys = jax.random.split(jax.random.fold_in(jax.random.key(sum(map(ord, pb["case"]))), 1000 * (DIRECTIONS + ("centre",)).index(direction or "centre") + k + 100), cfg["chains"])
    w, divergent, steps = sampler["chains"](keys, amplitude, x0, c, warmup, draws)
    x = x0 + w @ c.T
    flat = x.reshape(-1, x.shape[-1])
    batch = 200
    grads = jnp.concatenate([sampler["gradients"](flat[i : i + batch], amplitude) for i in range(0, len(flat), batch)])
    rhat = onp.concatenate([onp.atleast_1d(split_gelman_rubin(onp.asarray(x[..., i : i + 500]))) for i in range(0, x.shape[-1], 500)])
    slopes = log_spectrum_slopes(pb, sigma, length, order, offset)
    qx, gq, m = flat @ q, grads @ q, q.T @ x0
    wanted = pb["directions"] if direction is None else (direction,)
    gradient = {}
    for name in wanted:
        d = jnp.asarray(onp.r_[0.5 * slopes[DIRECTIONS.index(name)], onp.zeros(x0.size - n)])
        plain = onp.asarray((flat**2) @ d - jnp.sum(d)).reshape(cfg["chains"], draws)
        cv = onp.asarray(stein_terms(q.T @ (d[:, None] * q), qx, gq, mu, m)).reshape(cfg["chains"], draws)
        fitted = -onp.cov(plain.ravel(), cv.ravel())[0, 1] / cv.var(ddof=1)
        reduced = plain + fitted * cv
        out = {}
        for label, series in (("z2", plain), ("cv", reduced)):
            out[label] = float(series.mean())
            out[f"se_{label}"] = float(series.std(ddof=1) / math.sqrt(effective_sample_size(series)))
            out[f"rhat_{label}"] = float(split_gelman_rubin(series))
        out["coefficient"] = float(fitted)
        out["laplace_gradient"] = float(jnp.sum(d * (x0**2 + jnp.sum(c**2, axis=1) - 1.0)))
        gradient[name] = out

    def chi2(points):
        r = sampler["many"](points, amplitude)
        return float(onp.median(onp.asarray(jnp.sum(r**2, axis=1))) / r.shape[1])

    sub = flat[:: max(1, len(flat) // 200)]
    noise = jax.random.normal(jax.random.key(11), (200, x0.size))
    r0 = sampler["residuals"](x0, amplitude)
    record = dict(
        direction=direction, offset=k, draws=draws, warmup=warmup, sigma=sigma, length=length, order=order,
        laplace_ln_z=lap["ln_z"], map_converged=lap["converged"], flux=lap["flux"], n_data=int(r0.size),
        chi2_map=float(r0 @ r0 / r0.size), chi2_nuts=chi2(sub), chi2_laplace=chi2(x0 + noise @ c.T),
        rhat_max=float(onp.max(rhat)), divergences=int(onp.sum(onp.asarray(divergent))),
        tree_saturated=float(onp.mean(onp.asarray(steps) >= 2**MAX_TREE_DEPTH - 1)), steps=float(onp.mean(onp.asarray(steps))),
        gradient=gradient,
    )  # fmt: skip
    if direction is None:  # mean z^2 per band of spatial frequency at the Laplace optimum
        eigen = [(2.0 / pb["pixel"] * onp.sin(onp.pi * onp.arange(m_) / (2 * m_))) ** 2 for m_ in pb["shape"]]
        lnk = 0.5 * onp.log(onp.maximum((eigen[0][:, None] + eigen[1][None, :]).ravel(), 1e-300))[1:]
        band = onp.minimum((10 * (lnk - lnk.min()) / (lnk.max() - lnk.min())).astype(int), 9)
        nuts = onp.asarray(jnp.mean(flat[:, :n] ** 2, axis=0))[1:]
        lap2 = onp.asarray(x0**2 + jnp.sum(c**2, axis=1))[: n][1:]
        record["bands"] = dict(
            ln_k=[float(lnk[band == b].mean()) if (band == b).any() else None for b in range(10)],
            nuts=[float(nuts[band == b].mean()) if (band == b).any() else None for b in range(10)],
            laplace=[float(lap2[band == b].mean()) if (band == b).any() else None for b in range(10)],
        )
    record["seconds"] = time.time() - t0
    return record


# ----------------------------------------------------------------------------
# A scan
# ----------------------------------------------------------------------------
def laplace_best(pb, centre, direction, offsets, values):
    """The offset that maximizes virgil's evidence within the scanned range (R1): virgil itself, never a spline."""
    from scipy.optimize import minimize_scalar

    seen = dict(zip(offsets, values))

    def minus(t):
        sigma, length, order, off = point_parameters(centre, direction, float(t))
        departure = off[0] * pb["shapes"][0] + off[1] * pb["shapes"][1]
        value = laplace(pb, sigma, length, order, departure if any(off) else None)["ln_z"]
        value = value if onp.isfinite(value) else -1e12
        seen[float(t)] = value
        return -value

    top = max(range(len(offsets)), key=lambda i: values[i])
    lo, hi = offsets[max(top - 1, 0)], offsets[min(top + 1, len(offsets) - 1)]
    if hi > lo:
        minimize_scalar(minus, bounds=(lo, hi), method="bounded", options=dict(xatol=0.02, maxiter=30))
    best = max(seen, key=seen.get)
    return dict(offset=float(best), gain=float(seen[best] - seen[0]))


def analyse_scan(offsets, gradients, errors, laplace_ln_z, best_laplace, seed=0, resamples=2000):
    """Losses along one scan (R1): exact ln Z from a spline of the gradient, at the Laplace maximum ``best_laplace``."""
    offsets = onp.asarray(offsets, float)
    order = onp.argsort(offsets)
    x = offsets[order]
    g, se, lap = (onp.asarray(a, float)[order] for a in (gradients, errors, laplace_ln_z))
    fine = onp.linspace(x[0], x[-1], int(round((x[-1] - x[0]) * 500)) + 1)

    if len(x) > 2:
        basis = CubicSpline(x, onp.eye(len(x))).antiderivative()
        weights = basis(fine) - basis(onp.clip(0.0, x[0], x[-1]))
    else:
        slope = (fine - x[0]) / (x[-1] - x[0])
        weights = (x[-1] - x[0]) * onp.stack([slope - 0.5 * slope**2, 0.5 * slope**2], axis=1)
        weights = weights - weights[onp.argmin(onp.abs(fine))]
    exact = weights @ g
    i_exact, i_laplace = int(onp.argmax(exact)), int(onp.argmin(onp.abs(fine - best_laplace)))
    loss = float(exact[i_exact] - exact[i_laplace])
    rng = onp.random.default_rng(seed)
    noisy = weights @ (g[:, None] + se[:, None] * rng.standard_normal((len(x), resamples)))
    mcse = float(onp.std(noisy.max(axis=0) - noisy[i_laplace]))
    zero = int(onp.argmin(onp.abs(x)))
    at_points = onp.array([exact[onp.argmin(onp.abs(fine - t))] for t in x])
    return dict(
        offsets=x.tolist(), loss=loss, loss_mcse=mcse, exact_best=float(fine[i_exact]), laplace_best=float(fine[i_laplace]),
        exact=(at_points - at_points[zero]).tolist(), laplace=(lap - lap[zero]).tolist(),
        laplace_error=((lap - lap[zero]) - (at_points - at_points[zero])).tolist(),
    )  # fmt: skip


def point_problems(record, direction):
    """Why a point misses the per-point requirements of a scan (R2); empty if it meets them."""
    require = criteria()["nuts"]["require"]
    g = record["gradient"][direction]
    out = []
    if not record["map_converged"]:
        out.append("MAP not converged")
    if record["divergences"] > require["divergences"] or record.get("divergences_first", 0) > require["divergences"]:
        out.append("divergences")
    if not max(record["rhat_max"], g["rhat_z2"], g["rhat_cv"]) <= require["rhat_max"]:
        out.append("R-hat")
    if not abs(g["cv"] - g["z2"]) <= 4.0 * math.hypot(g["se_cv"], g["se_z2"]):
        out.append("plain and control-variate gradients disagree")
    return out


def provenance():
    import blackjax
    import virgil

    def git(path, *args):
        try:
            return subprocess.check_output(["git", "-C", str(path), *args], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:  # noqa: BLE001
            return None

    where = pathlib.Path(virgil.__file__).resolve().parent
    status = git(where, "status", "--porcelain", "--untracked-files=no")
    return dict(
        virgil_commit=git(where, "rev-parse", "HEAD"), virgil_dirty=None if status is None else bool(status),
        validation_commit=git(HERE, "rev-parse", "HEAD"), jax=jax.__version__, blackjax=blackjax.__version__,
        x64=bool(jax.config.jax_enable_x64),
    )  # fmt: skip


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def run_case(case, out, commit, smoke=False):
    pb = build(case)
    folder = pathlib.Path(out) / case
    folder.mkdir(parents=True, exist_ok=True)
    stamp = dict(criteria_commit=commit, **{k: v for k, v in provenance().items() if k != "validation_commit"})
    cfg = criteria()
    warmup, draws = (100, 100) if smoke else (cfg["nuts"]["warmup"], cfg["nuts"]["draws"])

    def cached(name, make):
        path = folder / f"{name}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if any(record.get(k) != v for k, v in stamp.items()):
                raise SystemExit(f"{path} was made with other criteria or software; use a new --out")
            return record
        record = make() | stamp
        write_json(path, record)
        return record

    centre = cached("optimum", lambda: optimum(pb))
    print(f"{case}: optimum sigma {centre['sigma']:.3g} length {centre['length']:.4g} order {centre['order']:.3g} "
          f"({centre['evaluations']} fits)", flush=True)  # fmt: skip
    sampler = make_sampler(pb)
    agreement = check_agreement(pb, sampler, centre)

    def point(direction, k, n_draws):
        direction = None if k == 0 else direction
        name = f"{direction or 'centre'}_{k:+d}_{n_draws}"

        def make():
            record = run_point(pb, sampler, centre, direction, k, n_draws, warmup)
            g = record["gradient"]
            print(f"{case} {name}: {record['seconds']:.0f} s, rhat {record['rhat_max']:.3f}, div {record['divergences']}, "
                  + ", ".join(f"{d} {v['cv']:+.2f}+-{v['se_cv']:.2f} (z2 {v['z2']:+.2f})" for d, v in g.items()), flush=True)  # fmt: skip
            return record

        return cached(name, make)

    require = cfg["nuts"]["require"]
    scans = {}
    for direction in pb["directions"]:
        offsets = [k for k in cfg["scans"]["offsets"] if inside(pb, centre, direction, k)]
        counts = {k: draws for k in offsets}
        extended = set()
        while True:
            records = {k: point(direction, k, counts[k]) for k in offsets}
            for k, r in records.items():  # a doubled run keeps the divergences of its first half
                if counts[k] > draws:
                    r["divergences_first"] = point(direction, k, draws)["divergences"]
            name = direction
            values = [records[k]["laplace_ln_z"] for k in offsets]
            best = cached(f"lapmax_{direction}_{offsets[0]:+d}_{offsets[-1]:+d}",
                          lambda: laplace_best(pb, centre, direction, offsets, values))  # fmt: skip
            result = analyse_scan(offsets, [records[k]["gradient"][name]["cv"] for k in offsets],
                                  [records[k]["gradient"][name]["se_cv"] for k in offsets], values, best["offset"])  # fmt: skip
            result["laplace_gain"] = best["gain"]  # over the scan's centre
            # the extension, once per side, if either maximum is at the end of the scan
            new = []
            for side, end in ((-1, min(offsets)), (1, max(offsets))):
                at_end = any(abs(result[key] - end) < 1e-9 for key in ("exact_best", "laplace_best"))
                k = end + side
                if at_end and side not in extended and inside(pb, centre, direction, k) and not smoke:
                    new.append(k)
                    extended.add(side)
            if new:
                offsets = sorted(offsets + new)
                counts |= {k: draws for k in new}
                continue
            bad = [k for k in offsets if set(point_problems(records[k], name)) & {"R-hat", "plain and control-variate gradients disagree"}]
            if not result["loss_mcse"] <= require["loss_mcse_max"]:
                bad = offsets
            bad = [k for k in bad if counts[k] == draws]  # doubled once
            if bad and not smoke:
                counts |= {k: 2 * draws for k in bad}
                continue
            break
        problems = [f"{k:+d}: {p}" for k in offsets for p in point_problems(records[k], direction)]
        if not result["loss_mcse"] <= require["loss_mcse_max"]:
            problems.append(f"loss MCSE {result['loss_mcse']:.3f}")
        if len(offsets) < 2:
            problems.append("fewer than two points inside the bounds")
        result |= dict(
            tested=not problems, problems=problems, draws=[counts[k] for k in offsets],
            divergences=sum(records[k]["divergences"] for k in offsets),
            rhat_max=max(max(records[k]["rhat_max"], records[k]["gradient"][direction]["rhat_cv"]) for k in offsets),
            tree_saturated=max(records[k]["tree_saturated"] for k in offsets),
            chi2_map=[records[k]["chi2_map"] for k in offsets], chi2_nuts=[records[k]["chi2_nuts"] for k in offsets],
            chi2_laplace=[records[k]["chi2_laplace"] for k in offsets],
        )  # fmt: skip
        scans[direction] = result
        print(f"{case} {direction}: loss {result['loss']:.3f} +- {result['loss_mcse']:.3f}, exact best {result['exact_best']:+.2f}, "
              f"Laplace best {result['laplace_best']:+.2f}, {'tested' if result['tested'] else 'NOT TESTED ' + str(problems[:3])}", flush=True)  # fmt: skip
    middle = point(None, 0, draws)
    write_json(folder / "case.json", dict(
        case=case, smoke=smoke, optimum={k: centre[k] for k in ("sigma", "length", "order", "ln_z", "evaluations")},
        agreement=agreement, chi2=dict(map=middle["chi2_map"], nuts=middle["chi2_nuts"], laplace=middle["chi2_laplace"]),
        n_data=middle["n_data"], bands=middle.get("bands"), scans=scans, validation_commit=provenance()["validation_commit"], **stamp,
    ))  # fmt: skip


# ----------------------------------------------------------------------------
# Aggregate and report (numpy only)
# ----------------------------------------------------------------------------
def verdict(group, scans, expected):
    """Pass, fail or no verdict for a group of ``expected`` scans; ``scans`` those that were tested."""
    cfg = criteria()
    rule = cfg["pass"][group]
    losses = [s["loss"] for s in scans]
    not_tested = expected - len(losses)
    good = sum(loss <= rule["loss"] for loss in losses)
    worst = max(losses, default=None)
    out = dict(expected=expected, tested=len(losses), not_tested=not_tested, within_loss=good, worst=worst,
               median=float(onp.median(losses)) if losses else None)  # fmt: skip
    if not_tested > cfg["pass"]["max_not_tested"] * expected:
        out["verdict"] = "no verdict"
        return out
    enough = good >= rule["at_least"] if "at_least" in rule else good >= rule["fraction"] * expected
    out["verdict"] = "pass" if enough and worst <= rule["worst"] else "fail"
    return out


def cmd_aggregate(args):
    commit = prereg.criteria_commit(CRITERIA)
    records = [json.loads(p.read_text()) for p in sorted(pathlib.Path(args.out).glob("*/case.json"))]
    records = [r for r in records if not r["smoke"] and r["case"] in all_cases()]
    if not records:
        raise SystemExit("no case files")
    if prereg.require_same_commit(records) != commit:
        raise SystemExit("the cases were run on other criteria than this checkout's")
    virgil = {r["virgil_commit"] for r in records}
    if len(virgil) != 1 or any(r["virgil_dirty"] is not False for r in records):
        raise SystemExit(f"runs come from different or dirty virgil checkouts: {virgil}")
    by_case = {r["case"]: r for r in records}
    cfg = criteria()
    groups = {}
    for group, directions in (("toy", len(DIRECTIONS)), ("bright", len(cfg["bright_star_case"]["scans"]))):
        cases = all_cases(group)
        scans = [s for c in cases if c in by_case for s in by_case[c]["scans"].values() if s["tested"]]
        key = "toy" if group == "toy" else "bright_star"
        groups[key] = verdict(key, scans, len(cases) * directions)
        groups[key]["cases_missing"] = [c for c in cases if c not in by_case]
    order = [groups[k]["verdict"] for k in ("toy", "bright_star")]
    overall = "fail" if "fail" in order else "no verdict" if "no verdict" in order else "pass"
    summary = dict(criteria_commit=commit, virgil_commit=virgil.pop(), virgil_dirty=False,
                   validation_commit=sorted({r["validation_commit"] for r in records}),
                   jax=sorted({r["jax"] for r in records}), blackjax=sorted({r["blackjax"] for r in records}),
                   verdict=overall, groups=groups, cases=records_summary(records))  # fmt: skip
    results = pathlib.Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    write_json(results / "summary.json", summary)
    print(json.dumps(dict(verdict=overall, groups=groups), indent=1))


def records_summary(records):
    """The case files, rounded, without their provenance (kept once)."""
    drop = {"criteria_commit", "virgil_commit", "virgil_dirty", "validation_commit", "jax", "blackjax", "x64", "smoke"}

    def rounded(x):
        if isinstance(x, float):
            return float(f"{x:.5g}")
        if isinstance(x, dict):
            return {k: rounded(v) for k, v in x.items() if k not in drop}
        if isinstance(x, list):
            return [rounded(v) for v in x]
        return x

    return [rounded(r) for r in records]


def cmd_report(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = pathlib.Path(args.results)
    s = json.loads((results / "summary.json").read_text())
    scans = [(r["case"], d, v) for r in s["cases"] for d, v in r["scans"].items()]
    colour = dict(toy="C0", bright="C3")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    rng = onp.random.default_rng(0)
    for case, direction, v in scans:
        x = DIRECTIONS.index(direction) + rng.uniform(-0.25, 0.25)
        bright = case.startswith("bright")
        ax.plot(x, max(v["loss"], 1e-4), "s" if bright else ".", color=colour["bright" if bright else "toy"],
                mfc="none" if not v["tested"] else None, ms=6 if bright else 5)  # fmt: skip
    for value, style in ((0.5, "--"), (2.0, ":")):
        ax.axhline(value, color="k", ls=style, lw=0.8)
    ax.set(yscale="log", ylabel="loss (nats of exact ln Z)", xticks=range(len(DIRECTIONS)), xticklabels=DIRECTIONS)
    ax.set_title("Loss per scan (blue: 24 px cases; red: bright star; open: not tested)", fontsize=10)
    fig.tight_layout()
    fig.savefig(results / "losses.png", dpi=120)

    fig, axes = plt.subplots(1, len(DIRECTIONS), figsize=(14, 3.2), sharey=True)
    for ax, direction in zip(axes, DIRECTIONS):
        for case, d, v in scans:
            if d == direction and v["tested"]:
                bright = case.startswith("bright")
                ax.plot(v["offsets"], v["laplace_error"], color=colour["bright" if bright else "toy"], alpha=1.0 if bright else 0.25, lw=1)
        ax.set(title=direction, xlabel="steps from the Laplace optimum")
    axes[0].set_ylabel("Laplace minus exact ln Z,\nrelative to the optimum (nats)")
    axes[0].set_yscale("symlog", linthresh=1.0)
    fig.tight_layout()
    fig.savefig(results / "laplace_error.png", dpi=110)

    lines = ["# Laplace-optimal and exact-optimal spatial spectra", "", "<!-- generated by scripts/spectrum_laplace_vs_nuts.py report -->", ""]
    note = results / "verdict.md"
    if note.exists():
        lines += [note.read_text().rstrip(), ""]
    lines += [f"**Verdict: {s['verdict']}.**", "", "| group | verdict | tested | loss <= 0.5 | median loss | worst loss |", "|---|---|---|---|---|---|"]
    for name, g in s["groups"].items():
        median = "-" if g["median"] is None else f"{g['median']:.3f}"
        worst = "-" if g["worst"] is None else f"{g['worst']:.2f}"
        lines.append(f"| {name} | {g['verdict']} | {g['tested']} of {g['expected']} | {g['within_loss']} of {g['expected']} | {median} | {worst} |")
    lines += ["", "## By direction (tested scans)", "",
              "| group | direction | tested | loss <= 0.5 | median loss | worst loss | median exact best | median Laplace best |",
              "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for group in ("toy", "bright"):
        for d in DIRECTIONS:
            every = [v for c, dd, v in scans if dd == d and c.startswith(group)]
            v = [x for x in every if x["tested"]]
            if not every:
                continue
            if not v:
                lines.append(f"| {group} | {d} | 0 of {len(every)} | - | - | - | - | - |")
                continue
            loss = [x["loss"] for x in v]
            lines.append(f"| {group} | {d} | {len(v)} of {len(every)} | {sum(x <= 0.5 for x in loss)} | {onp.median(loss):.3f} | {max(loss):.2f} | "
                         f"{onp.median([x['exact_best'] for x in v]):+.2f} | {onp.median([x['laplace_best'] for x in v]):+.2f} |")  # fmt: skip
    lines += ["", "## Raw chi^2/N at each case's Laplace optimum", "", "Median over draws for NUTS and for the Laplace Gaussian.", "",
              "| case | N | sigma | length | order | MAP | NUTS | Laplace |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in s["cases"]:
        o, c = r["optimum"], r["chi2"]
        lines.append(f"| {r['case']} | {r['n_data']} | {o['sigma']:.3g} | {o['length']:.4g} | {o['order']:.3g} | {c['map']:.3f} | {c['nuts']:.3f} | {c['laplace']:.3f} |")
    lines += ["", "## Mean z^2 per band of spatial frequency at the optimum", "",
              "Median over cases; band 1 holds the lowest frequencies. The prior value is 1.", "",
              "| group | arm | " + " | ".join(str(i) for i in range(1, 11)) + " |", "|---|---|" + "---|" * 10]  # fmt: skip
    for group in ("toy", "bright"):
        for arm in ("nuts", "laplace"):
            rows = [[onp.nan if x is None else x for x in r["bands"][arm]] for r in s["cases"] if r["case"].startswith(group)]
            if rows:
                lines.append(f"| {group} | {arm} | " + " | ".join(f"{x:.2f}" for x in onp.nanmedian(rows, axis=0)) + " |")
    missed = [(c, d, v) for c, d, v in scans if not v["tested"]]
    lines += ["", f"## Scans not tested: {len(missed)}", ""]
    lines += [f"- {c} {d}: {'; '.join(v['problems'][:4])}" for c, d, v in missed] or ["None."]
    missing = [c for g in s["groups"].values() for c in g["cases_missing"]]
    if missing:
        lines += ["", f"Cases not run: {', '.join(missing)}."]
    lines += ["", "![Loss per scan](losses.png)", "", "![Error of the Laplace ln Z along the scans](laplace_error.png)", "",
              "## Method and provenance", "",
              f"Criteria: `design/spectrum_laplace_vs_nuts.yml` at `{s['criteria_commit']}`. virgil `{s['virgil_commit']}` (clean). "
              f"jax {', '.join(s['jax'])}, blackjax {', '.join(s['blackjax'])}, float64, CPU. Driver: `scripts/spectrum_laplace_vs_nuts.py`. "
              f"NUTS tree depth at most {MAX_TREE_DEPTH}. Every number per scan is in `summary.json`.", ""]  # fmt: skip
    (results / "README.md").write_text("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["identity", "list", "run", "aggregate", "report"])
    p.add_argument("cases", nargs="*")
    p.add_argument("--out", help="where the run's files are")
    p.add_argument("--results", default=str(HERE.parent / "results" / "spectrum_laplace_vs_nuts"))
    p.add_argument("--group", choices=["toy", "bright"])
    p.add_argument("--smoke", action="store_true", help="short chains; never counts (use a pilot case)")
    args = p.parse_args(argv)
    if args.cmd == "identity":
        error = linear_identity()
        print(f"largest error {error:.2e} (limit {criteria()['method']['identity_tol']})")
        return int(not error <= criteria()["method"]["identity_tol"])
    if args.cmd == "list":
        print("\n".join(all_cases(args.group)))
        return 0
    if args.cmd == "aggregate":
        return cmd_aggregate(args)
    if args.cmd == "report":
        return cmd_report(args)
    commit = prereg.criteria_commit(CRITERIA)
    if linear_identity() > criteria()["method"]["identity_tol"]:
        raise SystemExit("the identity check failed: nothing runs")
    failed = []
    for case in args.cases:
        if not args.smoke and case not in all_cases():
            raise SystemExit(f"{case} is not a registered case; use --smoke for a pilot")
        try:
            run_case(case, args.out, commit, smoke=args.smoke)
        except Exception as e:  # one case must not take the others with it
            import traceback

            traceback.print_exc()
            failed.append(f"{case}: {e}")
        jax.clear_caches()
    if failed:
        print("FAILED:", *failed, sep="\n")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
