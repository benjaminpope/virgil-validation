"""Prototype check for design/bispectrum_likelihood.md: three ways to integrate out the amplitude scale of each exposure, s ~ N(1, width^2).

    python design/bispectrum_scale_prior.py      about 3 minutes; throwaway seed

The data's scales are drawn from N(1, scatter^2), with T3AMPERR scaled alike. Additive noise with known relative errors; 4 telescopes; one parameter is
fitted on a grid (the flux ratio of a binary of known position, or the diameter of a uniform disk), with a point source as the reference and then one refit. Prints the bias and scatter in quoted errors, and the 68 % coverage.
"""

import itertools
import sys

import jax
import jax.numpy as jnp
import numpy as np
from bispectrum_error_estimates import MAS, Q, geometry, simulate
from bispectrum_likelihood_prototype import bispectrum, covariance_root
from jax.scipy.linalg import solve_triangular

NOISE, N = 0.4, 50
TRUTH = {"binary": 0.3, "disk": 1.5}  # flux ratio; diameter in mas
WAYS = (
    "variance follows the model, with ln det",
    "the same, no ln det",
    "variance at the reference",
)


def baselines(F, W):
    """Baseline lengths in wavelengths, as in geometry(F, W)."""
    xy = np.random.default_rng(1).uniform(-60, 60, (F, 4, 2))
    return (
        np.stack(
            [
                np.hypot(*(xy[:, b] - xy[:, a]).T)
                for a, b in itertools.combinations(range(4), 2)
            ],
            1,
        )[:, None]
        / (2.0e-6 + 2e-7 * np.arange(W))[:, None]
    )


def disk(x):
    """2 J1(x) / x, by integrating over the disk in strips."""
    t = (np.arange(200) + 0.5) / 200
    w = np.sqrt(1 - t**2)
    return (jnp.cos(x[..., None] * t) * w).sum(-1) / w.sum()


def main(source, F, W, width, scatter, n=1500, seed=4804):
    tri, companion = geometry(F, W)
    truth = TRUTH[source]
    grid = truth * jnp.linspace(0.05, 2.0, 391)
    q = jnp.abs(baselines(F, W)) * np.pi * MAS

    def vis(f):
        if source == "disk":
            return disk(f * q) + 0j
        return (1 + f * companion) / (1 + f)

    def parts(b):
        return jnp.concatenate([b.real, b.imag], -1)

    models = jnp.moveaxis(
        parts(jax.vmap(lambda f: bispectrum(vis(f), tri))(grid)), 0, -1
    )

    def fit(y, along, phase_error, way):
        v = jnp.ones((F, W, 6)) + 0j
        for _ in range(2):
            ref = bispectrum(v, tri)
            L = covariance_root(abs(ref) * phase_error, along, v, v, tri, Q)
            a, r, m = (
                solve_triangular(L, x, lower=True)
                for x in (parts(y)[..., None], parts(ref)[..., None], models)
            )
            u = width * (r if way == 2 else m)
            c = (u * u).sum((1, 2))
            lnl = (
                -0.5 * ((a - m) ** 2).sum((1, 2))
                + 0.5 * ((a - m) * u).sum((1, 2)) ** 2 / (1 + c)
                - 0.5 * (way == 0) * jnp.log1p(c)
            )
            p = jax.nn.softmax(lnl.sum(0))
            mean = p @ grid
            v = vis(mean) + 0j
        return mean, jnp.sqrt(p @ (grid - mean) ** 2)

    rng, V = np.random.default_rng(seed), np.asarray(vis(truth))
    known = [
        np.sqrt(
            np.mean(
                [simulate(rng, V, tri, 10000, NOISE, 0.0)[k] ** 2 for _ in range(4)], 0
            )
            * 10000
            / N
        )
        for k in (3, 4)
    ]
    true = np.asarray(bispectrum(V, tri))
    s = np.maximum(1 + scatter * rng.standard_normal((n, F, 1, 1)), 0.05)
    y = s * np.stack([simulate(rng, V, tri, N, NOISE, 0.0)[0] for _ in range(n)])
    data = y, s * known[0], np.broadcast_to(known[1] / abs(true), y.shape)
    print(
        f"\n{source}, {F} exposures x {W} channels, prior width {width}, scatter of the scales {scatter}"
    )
    for way, label in enumerate(WAYS):
        run = jax.jit(jax.vmap(lambda *d: fit(*d, way)))
        f, e = (
            np.concatenate(x)
            for x in zip(
                *(
                    run(*(jnp.asarray(x[k : k + 50]) for x in data))
                    for k in range(0, n, 50)
                )
            )
        )
        z = (f - truth) / e
        c = np.mean(abs(z) < 1)
        print(
            f"  {label:42s} bias {z.mean():+.2f} ± {z.std() / n**0.5:.2f}  scatter {z.std():.2f}  coverage {c:.3f}  error {np.median(e):.4f}",
            flush=True,
        )


if __name__ == "__main__":
    for case in (
        (source, *c)
        for source in sys.argv[1:] or TRUTH
        for c in (
            (24, 1, 0.5, 0.0),
            (24, 1, 0.5, 0.05),
            (24, 1, 0.5, 0.2),
            (24, 1, 0.2, 0.2),
            (24, 1, 0.05, 0.05),
            (4, 20, 0.5, 0.05),
            (200, 1, 0.5, 0.05),
            (4, 20, 0.2, 0.2),
        )
    ):
        main(*case)
        jax.clear_caches()
