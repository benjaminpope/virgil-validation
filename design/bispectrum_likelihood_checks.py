"""Prototype checks for design/bispectrum_likelihood.md: `zeros` (one triangle and equal binaries), `nulls` and `images`."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
from bispectrum_likelihood_prototype import Whiten, array, bispectrum, draw, loglikes, visibility
from scipy.optimize import minimize

PICK = ("current", "model axes", "polar", "proposal")


def forms(T, tri, q=0.3):
    f = loglikes(Whiten(abs(T) @ abs(T).T / 3), Whiten(T @ T.T / 3), tri, q)
    return {k: f[k] for k in PICK}


def zeros():
    one = np.array([[1.0, 1.0, -1.0]])
    print("One triangle, T3AMPERR = 1. Integral of the density over the data plane (1 is right) for fixed errors along and across,")
    print("the largest gradient within 0.01 of B = 0, and false minima of -ln L over the plane of B, for a datum of 3.")
    x = np.linspace(-1, 1, 241)
    for name, f in forms(one, np.array([[0, 1, 2]])).items():
        out = []
        for m, sp in ((0.01, 0.5), (1, 0.5), (3, 0.33), (3, 0.1), (10, 0.1), (10, 0.3)):
            h = 8 + 4 * m * sp + m
            X, Y = np.meshgrid(x * h, x * h)
            Bd = jnp.asarray(X + 1j * Y + 1e-7).reshape(-1, 1)
            st = max(m, 1) * sp
            v = f(Bd, jnp.ones_like(Bd.real), st / jnp.abs(Bd), jnp.full((len(Bd), 3), 1 + 0j).at[:, 0].set(m))
            out.append(float(jnp.exp(v).sum() * (x[1] * h - x[0] * h) ** 2 / 2 / np.pi))
        print(f"  {name:18s} integral " + " ".join(f"{o:6.3f}" for o in out), end="")
        for sp in (0.33, 0.1, 1.0):
            lnl = lambda q: f(jnp.full((1, 1), 3.0 + 0j), jnp.ones(1), jnp.full(1, sp), jnp.stack([q[0] + 1j * q[1], 1 + 0j, 1 + 0j])[None])[0]
            ring = 0.01 * np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 6.2, 40)])
            grad = np.asarray(jax.vmap(jax.grad(lnl))(jnp.asarray(ring)))
            at0 = np.asarray(jax.grad(lnl)(jnp.zeros(2)))
            g = np.linspace(-8, 8, 160)
            G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
            L = -np.asarray(jax.vmap(lnl)(jnp.asarray(G))).reshape(160, 160)
            mid = L[1:-1, 1:-1]
            low = np.all([mid < np.roll(np.roll(L, i, 0), j, 1)[1:-1, 1:-1] for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j], 0)
            print(f" | sp {sp}: gradient {np.abs(grad).max():7.1f}, at zero {'finite' if np.isfinite(at0).all() else 'NaN'}, minima {low.sum()}", end="")
        print()

    print("\nBinaries close to equal, so some bispectra pass near zero; 4T x 6 frames, 50 averaged, 400 draws, fitted")
    tri, T, uv = array(4)
    for f0, along in ((0.9, False), (0.9, True), (0.98, False), (0.98, True)):
        theta = np.array([f0, 3.0, 2.0])
        v = np.asarray(visibility(theta, uv, "binary"))
        B = np.asarray(bispectrum(v, tri))
        Bd = draw(np.random.default_rng(3), v, tri, 0.15, 0.3, 50, 4000, True)
        turned = Bd * np.exp(-1j * np.angle(Bd.mean(0)))
        sr = turned.real.std(0) if along else abs(Bd).std(0)
        sp = np.sqrt((np.angle(Bd * np.conj(Bd.mean(0))) ** 2).mean(0))
        print(f"  flux ratio {f0}, T3AMPERR = scatter {'along the mean phase' if along else 'of |B|'}: S/N of the bispectra {np.min(abs(B) / sr):.2f} to {np.max(abs(B) / sr):.1f}")
        for name, f in forms(T, tri).items():
            lnl = lambda t, d: f(d, sr, sp, visibility(t, uv, "binary")).sum()
            grid = jnp.linspace(0.6, 1.0, 401)
            on = lambda d: jax.vmap(lambda q: lnl(jnp.array([q, 3.0, 2.0]), d))(grid)
            L = np.asarray(jax.lax.map(on, jnp.asarray(Bd[:400]), batch_size=20))
            p = np.exp(L - L.max(1, keepdims=True))
            rank = np.cumsum(p, 1)[:, np.argmin(abs(grid - f0))] / p.sum(1)
            inside = np.mean((rank > 0.159) & (rank < 0.841)), np.mean((rank > 0.023) & (rank < 0.977))
            mean = (p * np.asarray(grid)).sum(1) / p.sum(1)
            sd = np.sqrt((p * (np.asarray(grid) - mean[:, None]) ** 2).sum(1) / p.sum(1))
            print(f"    {name:18s} coverage {inside[0]:.2f} {inside[1]:.2f} (0.68 0.95), mean error {np.mean(mean - f0):+.4f}, quoted {sd.mean():.4f}")


def nulls():
    print("Bias per frame and channel, and scatter over quoted error, of flux ratio, x and y; scatter along the mean phase")
    tri, T, uv = array(4)
    for f0, w, jitter, frames in ((0.9, 0.15, 0.3, 50), (0.9, 0.3, 0, 50), (0.9, 0.05, 0, 1), (0.9, 0.03, 0.5, 50), (0.6, 0.15, 0.3, 50)):
        theta = jnp.array([f0, 3.0, 2.0])
        v = np.asarray(visibility(theta, uv, "binary"))
        Bd = draw(np.random.default_rng(3), v, tri, w, jitter, frames, 4000, True)
        turned = Bd * np.exp(-1j * np.angle(Bd.mean(0)))
        sr, sp = turned.real.std(0), np.angle(turned).std(0)
        low = np.min(abs(np.asarray(bispectrum(v, tri))) / sr)
        print(f"  flux ratio {f0}, noise {w}, jitter {jitter}, {frames} frames; lowest S/N {low:.1f}")
        for name, f in forms(T, tri).items():
            lnl = lambda t, d: f(d, sr, sp, visibility(t, uv, "binary")).sum()
            g = np.asarray(jax.lax.map(lambda d: jax.grad(lnl)(theta, d), jnp.asarray(Bd[:2000]), batch_size=200))
            H = -np.asarray(jax.lax.map(lambda d: jax.hessian(lnl)(theta, d), jnp.asarray(Bd[:500]), batch_size=100)).mean(0)
            C = np.linalg.inv(H)
            q = np.sqrt(np.diag(C))
            width = np.sqrt(np.diag(C @ np.cov(g.T) @ C)) / q
            bias = C @ g.mean(0) / q / 6**0.5
            print(f"    {name:18s} bias " + " ".join(f"{b:+.3f}" for b in bias) + "   width " + " ".join(f"{x:5.2f}" for x in width))


def images(size=16, pixel=0.25, n_start=6, fine=False):
    tri, T, uv = array(4)
    uv = np.concatenate([uv * s for s in (1, 1.12, 1.25)])  # 3 channels
    ax = (np.arange(size) - size / 2) * 0.75  # the object is drawn on 0.75 units a pixel
    X, Y = np.meshgrid(ax, ax)
    truth = np.exp(-(X**2 + Y**2) / 8) + 0.5 * np.exp(-((X - 3) ** 2 + (Y - 2) ** 2) / 1.5)
    truth = truth / truth.sum()
    scale = pixel / 0.75
    F = jnp.asarray(np.exp(-2j * np.pi * (uv[..., 0, None] * X.ravel() * scale + uv[..., 1, None] * Y.ravel() * scale)))
    v = np.asarray(F @ truth.ravel())
    if fine:  # a source with structure finer than the pixels, which no image on this grid can fit
        rng = np.random.default_rng(4)
        spots, weight = rng.normal(0, 1.6, (12, 2)) * scale, rng.dirichlet(np.ones(12))
        v = np.exp(-2j * np.pi * uv @ spots.T) @ weight
    B = np.asarray(bispectrum(v, tri))
    level = 0.02
    Bd = draw(np.random.default_rng(8), v, tri, level * 5, 0.3, 50, 400, True)
    sr = abs(Bd).std(0)
    sp = np.sqrt((np.angle(Bd * np.conj(Bd.mean(0))) ** 2).mean(0))
    d = jnp.asarray(Bd[0])
    print(f"{size}x{size} image{', source finer than the pixels' if fine else ''}, {Bd[0].size} bispectra, S/N {np.min(abs(B) / sr):.1f} to {np.max(abs(B) / sr):.0f}")
    prior = np.exp(-(X**2 + Y**2) / 30).ravel()
    prior = jnp.asarray(prior / prior.sum())
    rng = np.random.default_rng(1)
    starts = [np.zeros(size**2)] + [rng.normal(0, 1.0, size**2) for _ in range(n_start - 1)]
    fs = forms(T, tri)

    def loss(f, widen):
        def fun(q):
            p = jax.nn.softmax(q + jnp.log(prior))
            return -f(d, sr * widen, sp * widen, F @ p).sum() + 3 * (p * jnp.log(p / prior)).sum()

        return jax.jit(jax.value_and_grad(fun))

    def run(steps, q):
        n = 0
        for fg in steps:
            r = minimize(lambda z: [np.asarray(x, float) for x in fg(jnp.asarray(z))], q, jac=True, method="L-BFGS-B",
                         options={"maxiter": 3000, "maxfun": 4000, "gtol": 1e-4, "ftol": 1e-13})
            q, n = r.x, n + r.nit
        return r, n

    judge = fs["proposal"]
    at_truth = float(judge(d, sr, sp, jnp.asarray(v)).sum())
    for name, f in fs.items():
        for label, scales in (("direct", (1,)), ("errors x10, x3, x1", (10, 3, 1))):
            steps = [loss(f, s) for s in scales]
            res = [run(steps, q) for q in starts]
            final = np.array([r.fun for r, _ in res])
            p = [np.asarray(jax.nn.softmax(jnp.asarray(r.x) + jnp.log(prior))) for r, _ in res]
            fit = [float(judge(d, sr, sp, F @ q).sum()) - at_truth for q in p]
            err = [np.sqrt(((q - truth.ravel()) ** 2).sum() / (truth**2).sum()) for q in p]
            print(f"  {name:18s} {label:18s} above best " + " ".join(f"{x:7.1f}" for x in final - final.min())
                  + " | gradient " + f"{max(np.abs(r.jac).max() for r, _ in res):.0e}" + f" | steps {np.mean([n for _, n in res]):4.0f}"
                  + f" | ln L - truth's {np.max(fit):+.0f}" + f" | image error {np.min(err):.2f} to {np.max(err):.2f}")


if __name__ == "__main__":
    {"zeros": zeros, "nulls": nulls, "images": images, "coarse": lambda: images(size=8, pixel=0.8, n_start=5, fine=True)}[sys.argv[1]]()
