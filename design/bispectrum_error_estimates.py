"""Prototype check for design/bispectrum_likelihood.md: T3AMPERR and T3PHIERR estimated from the averaged frames themselves.

    python design/bispectrum_error_estimates.py [case ...]      about 1.5 minutes each; throwaway seeds

A binary of known position is fitted for its flux ratio on a grid: 4 telescopes, a point source as the first reference, one refit.
Prints the bias and scatter in quoted errors, and the 68 % coverage.
"""

import itertools
import sys

import jax
import jax.numpy as jnp
import numpy as np
from bispectrum_likelihood_prototype import Whiten, abs2, array, bispectrum, covariance_root
from jax.scipy.linalg import solve_triangular

jax.config.update("jax_enable_x64", True)
MAS, Q = np.pi / 180 / 3600 / 1000, 0.3
CASES = {  # short frames, noise (complex standard deviation), exposures, channels, flux ratio, jitter (rad), datasets, seed
    "faint": (50, 0.7, 4, 20, 0.3, 0.0, 1500, 51),
    "faint, 500 frames": (500, 0.7, 4, 20, 0.3, 0.0, 1000, 52),
    "10 frames": (10, 0.4, 4, 20, 0.3, 0.0, 800, 72),
    "jitter": (50, 0.2, 4, 20, 0.3, 0.5, 800, 61),
    "near null": (50, 0.3, 4, 20, 0.9, 0.0, 800, 62),
    "one channel": (50, 0.7, 24, 1, 0.3, 0.0, 1500, 65),
}


def geometry(F, W):
    pairs = list(itertools.combinations(range(4), 2))
    tri = np.array([[pairs.index(p) for p in ((a, b), (b, c), (a, c))] for a, b, c in itertools.combinations(range(4), 3)])
    xy = np.random.default_rng(1).uniform(-60, 60, (F, 4, 2))
    uv = np.stack([xy[:, b] - xy[:, a] for a, b in pairs], 1)[:, None] / (2.0e-6 + 2e-7 * np.arange(W))[:, None, None]
    return tri, jnp.exp(-2j * jnp.pi * MAS * (uv @ np.array([7.0, -4.0])))  # (F, W, baseline)


def simulate(rng, V, tri, N, noise, jitter):
    """Mean of N short frames, and the standard errors of that mean along and across its own phase, and along and across the true one."""
    z = V * np.exp(1j * jitter * rng.standard_normal((N, *V.shape))) if jitter else V
    z = z + noise * (rng.standard_normal((N, *V.shape)) + 1j * rng.standard_normal((N, *V.shape))) / np.sqrt(2)
    b = z[..., tri[:, 0]] * z[..., tri[:, 1]] * z[..., tri[:, 2]].conj() * np.exp(1.5 * jitter**2)
    mean, true = b.mean(0), V[..., tri[:, 0]] * V[..., tri[:, 1]] * V[..., tri[:, 2]].conj()
    parts = [b * np.exp(-1j * np.angle(x)) for x in (mean, true)]
    return mean, *(x.std(0, ddof=1) / np.sqrt(N) for p in parts for x in (p.real, p.imag))


def smooth(s, v, tri):
    """Errors with the shape of additive noise at the visibilities v, times a factor per exposure, per channel and per triangle."""
    i, p = [abs2(v[..., tri[:, k]]) for k in range(3)], Q * abs2(v).mean(-1, keepdims=True)
    size = i[1] * i[2] + i[0] * i[2] + i[0] * i[1] + p * sum(i) + p**2
    ratio = s**2 / size
    exposure, channel, triangle = (ratio.mean(ax, keepdims=True) for ax in ((1, 2), (0, 2), (0, 1)))
    return jnp.sqrt(size * exposure * channel * triangle / ratio.mean() ** 2)


def main(name):
    N, noise, F, W, flux, jitter, n, seed = CASES[name]
    tri, companion = geometry(F, W)
    grid = jnp.linspace(max(flux - 0.2, 0.02), flux + 0.2, 241)

    def vis(f):
        return (1 + f * companion) / (1 + f)

    models = jax.vmap(lambda f: bispectrum(vis(f), tri))(grid)
    T = array(4)[1]
    amplitude_white, phase_white = Whiten(abs(T) @ abs(T).T / 3), Whiten(T @ T.T / 3)
    scales = jnp.linspace(0.3, 1.9, 81)

    def parts(b):
        return jnp.concatenate([b.real, b.imag], -1)

    def posterior(lnl):
        p = jax.nn.softmax(lnl)
        return p @ grid, jnp.sqrt(p @ (grid - p @ grid) ** 2)

    def root(y, along, phase_error, v, scale, smoothed):
        v = v * scale[:, None, None] ** (1 / 3)
        across = abs(y if smoothed else bispectrum(v, tri)) * phase_error  # the noise of |T3AMP| cancels that of T3PHIERR
        along, across = (smooth(s, v, tri) for s in (along, across)) if smoothed else (along, across)
        return covariance_root(across, along, v, v, tri, Q)

    def plane(y, along, phase_error, smoothed, sd, log_det):
        v, white = jnp.ones((F, W, 6)) + 0j, lambda L, x: solve_triangular(L, x, lower=True)
        for _ in range(2):
            scale = jnp.ones(F)
            for _ in range(2 if sd else 0):
                L = root(y, along, phase_error, v, scale, smoothed)
                a, m = white(L, parts(y)[..., None]), white(L, parts(bispectrum(v, tri))[..., None])
                scale = abs(1 + sd**2 * ((a - m) * m).sum((1, 2, 3)) / (1 + sd**2 * (m * m).sum((1, 2, 3))))
            L = root(y, along, phase_error, v, scale, smoothed)
            a, m = white(L, parts(y)[..., None]), white(L, jnp.moveaxis(parts(models), 0, -1))
            b, c = (a * m).sum((1, 2)), (m * m).sum((1, 2))  # (exposure, flux)
            lnl = b - c / 2
            if sd:  # the scale s ~ N(1, sd^2) integrated out; without the log-determinant the prior is in effect flat in ln s
                lnl = lnl + 0.5 * sd**2 * (b - c) ** 2 / (1 + sd**2 * c) - 0.5 * log_det * jnp.log1p(sd**2 * c)
            mean, error = posterior(lnl.sum(0))
            v = vis(mean) + 0j
        return mean, error

    def polar(y, along, phase_error, smoothed, sd):
        def fit(along, phase_error):
            t = -0.5 * phase_white(jnp.angle(y * models.conj()) / phase_error, phase_error)[0].sum((1, 2))

            def at(s):
                return -0.5 * amplitude_white((abs(y) - jnp.sqrt((s * abs(models)) ** 2 + along**2)) / along, along)[0].sum(2)

            if not sd:
                return posterior(t + at(1.0).sum(1))
            prior = 0.5 * ((scales - 1) / sd)[:, None, None] ** 2
            return posterior(t + jax.scipy.special.logsumexp(jax.lax.map(at, scales) - prior, axis=0).sum(1))

        out = fit(along, phase_error)
        if smoothed:
            v = vis(out[0])
            b = abs(bispectrum(v, tri))
            b = b * ((abs(y) * b).sum((1, 2)) / (b * b).sum((1, 2)))[:, None, None]
            out = fit(smooth(along, v, tri), smooth(abs(y) * phase_error, v, tri) / b)
        return out

    rng, V = np.random.default_rng(seed), np.asarray(vis(flux))
    same, other = ([np.stack(x) for x in zip(*(simulate(rng, V, tri, N, noise, jitter) for _ in range(n)))] for _ in range(2))
    many = [simulate(rng, V, tri, 20000, noise, jitter)[3:] for _ in range(4)]
    known = [np.broadcast_to(np.sqrt(np.mean([m[k] ** 2 for m in many], 0) * 20000 / N), same[1].shape) for k in range(2)]
    true = np.asarray(bispectrum(V, tri))
    offset = ((same[0] - true) * np.exp(-1j * np.angle(true))).real
    r = np.corrcoef(offset.reshape(n, -1).T, same[3].reshape(n, -1).T ** 2)
    print(f"\n{name}: |B| / T3AMPERR at least {np.min(abs(true) / known[0]):.1f}, median {np.median(abs(true) / known[0]):.1f}; "
          f"correlation of the error along B with its estimated variance {np.mean(np.diag(r, offset[0].size)):+.2f}")
    errors = {"known": (known[0], known[1] / abs(true)), "same frames": (same[1], same[2] / abs(same[0])), "other frames": (other[1], other[2] / abs(other[0]))}
    # route, errors, smoothed, prior width of the scales (None: fixed at 1), log-determinant kept
    todo = [("plane", e, False, sd, True) for e in errors for sd in (0.5, None)]
    todo += [("plane", "same frames", True, 0.5, True), ("plane", "same frames", True, None, True), ("plane", "known", True, 0.5, True)]
    todo += [("plane", "known", False, 0.5, False), ("plane", "same frames", True, 0.5, False)]
    todo += [("T3AMP", e, s, 0.5, True) for e, s in (("known", False), ("same frames", False), ("same frames", True))]
    for route, e, smoothed, sd, log_det in todo:
        one = (lambda *d: plane(*d, smoothed, sd, log_det)) if route == "plane" else (lambda *d: polar(*d, smoothed, sd))
        run, data = jax.jit(jax.vmap(one)), (same[0], *errors[e])
        m, s = (np.concatenate(x) for x in zip(*(run(*(jnp.asarray(x[k : k + 50]) for x in data)) for k in range(0, n, 50))))
        z = (m - flux) / s
        c = np.mean(abs(z) < 1)
        label = f"{route}, {e}{', smoothed' if smoothed else ''}, scale {'free' if sd else '1'}{'' if log_det else ', no ln det'}"
        print(f"  {label:52s} bias {z.mean():+.2f} ± {z.std() / n**0.5:.2f}  scatter {z.std():.2f}  coverage {c:.3f} ± {(c * (1 - c) / n) ** 0.5:.3f}  "
              f"error {np.median(s):.4f}", flush=True)


if __name__ == "__main__":
    for case in sys.argv[1:] or CASES:
        main(case)
