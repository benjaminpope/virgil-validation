"""Prototype checks for design/bispectrum_likelihood.md: `zeros` (one triangle and equal binaries), `nulls` and `images`."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
from bispectrum_likelihood_prototype import Whiten, array, bispectrum, draw, loglikes, plane, visibility
from scipy.optimize import minimize
from scipy.stats import norm

PICK = ("current", "model axes", "polar", "proposal")


def forms(T, tri, q=0.3):
    f = loglikes(Whiten(abs(T) @ abs(T).T / 3), Whiten(T @ T.T / 3), tri, q)
    out = {k: f[k] for k in PICK}
    out["proposal, R fixed"] = lambda d, sr, sp, v, ref=None: plane(d, sr, sp, v, tri, q, v_R=jax.lax.stop_gradient(v) if ref is None else ref)
    return out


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
            lnl = lambda t, d, **k: f(d, sr, sp, visibility(t, uv, "binary"), **k).sum()
            grid = jnp.linspace(0.6, 1.0, 401)
            at = lambda q: jnp.array([q, 3.0, 2.0])
            on = lambda d, **k: jax.vmap(lambda q: lnl(at(q), d, **k))(grid)
            if name == "proposal, R fixed":  # at the best model of a first fit with R following the model
                first = lambda d: visibility(at(grid[jnp.argmax(jax.vmap(lambda q: plane(d, sr, sp, visibility(at(q), uv, "binary"), tri, 0.3).sum())(grid))]), uv, "binary")
                scan, on = on, lambda d: scan(d, ref=first(d))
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


def images(size=16, pixel=0.25, n_start=6, fine=False, staged=False):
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

    if staged:  # the whole covariance constant: first at a point source, then twice at the last image
        def with_reference(u):
            def fun(q):
                p = jax.nn.softmax(q + jnp.log(prior))
                lnl = plane(d, sr, sp, F @ p, tri, 0.3, v_R=u, v_chi=u, v_det=u, size=abs(bispectrum(u, tri)))
                return -lnl.sum() + 3 * (p * jnp.log(p / prior)).sum()

            return jax.jit(jax.value_and_grad(fun))

        for start in starts:
            out, q, u = [], start, jnp.ones_like(jnp.asarray(v)) * 0.5
            for _ in range(4):
                res, n = run([with_reference(u)], q)
                q = res.x
                p = np.asarray(jax.nn.softmax(jnp.asarray(q) + jnp.log(prior)))
                u = F @ p
                r = np.concatenate([(Bd[0] - np.asarray(bispectrum(u, tri))).real / sr], -1)
                out.append(f"loss {res.fun:9.1f} steps {n:4d} error {np.sqrt(((p - truth.ravel()) ** 2).sum() / (truth**2).sum()):.2f} rms residual {np.sqrt((r**2).mean()):.2f}")
            print("  start: " + " | ".join(out))
        return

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


def per_draw(lnl, theta, Bd, batch, n_curvature=400):
    """Each draw's shift of the parameters in quoted errors for 40 draws: the mean is the bias, the scatter gives the width."""
    H = -jax.lax.map(lambda d: jax.hessian(lnl)(theta, d), jnp.asarray(Bd[:n_curvature]), batch_size=max(batch // 3, 1)).mean(0)
    g = np.asarray(jax.lax.map(lambda d: jax.grad(lnl)(theta, d), jnp.asarray(Bd), batch_size=batch))
    cov = np.linalg.inv(H)
    return g @ cov / np.sqrt(np.diag(cov)) * 40**0.5, cov


def flux_bias(n_tel=6, only="", n=4000, w=0.058, seed=431001):
    """Where the bias in a binary's flux ratio comes from: additive noise, one frame, S/N 10."""
    n_tel, n, w = int(n_tel), int(n), float(w)
    tri, T, uv = array(n_tel)
    theta = jnp.array([0.25, 3.0, 2.0])
    see = lambda t: visibility(t, uv, "binary") + 0j
    v = np.asarray(see(theta))
    Bd = draw(np.random.default_rng(seed), v, tri, w * np.sqrt((abs(v) ** 2).mean()), 0, 1, n, False)
    B = np.asarray(bispectrum(v, tri))
    sr, sp = abs(Bd).std(0), np.angle(Bd * np.conj(B)).std(0)
    fixed = lambda q=0.3, **k: lambda d, t: plane(d, sr, sp, see(t), tri, q, **k).sum()
    axes = forms(T, tri)["model axes"]
    cases = {
        "model axes": lambda d, t: axes(d, sr, sp, see(t)).sum(),
        "proposal": fixed(),
        "q = 0.03": fixed(0.03),
        "q = 0.0067, the true value": fixed(2 * w**2),
        "ln det C at the truth": fixed(v_det=v),
        "all of C at the truth": fixed(v_det=v, v_chi=v),
        "correlation at the truth": fixed(v_R=v),
        "refitted": lambda d, t: plane(d, sr, sp, see(t), tri, 0.3, v_R=jax.lax.stop_gradient(see(t))).sum(),
        "correlation at a wrong binary": fixed(v_R=np.asarray(see(theta + jnp.array([0.1, 0.5, -0.5])))),
        "correlation at a point source": fixed(v_R=np.ones_like(v)),
        "across-error from the true |B|": fixed(size=abs(B)),
        "all of C at the truth, true |B|": fixed(v_det=v, v_chi=v, size=abs(B)),
    }
    batch = 1600 // n_tel**2
    print(f"{n_tel}T binary, additive noise, {n} draws: bias of flux ratio, x, y in quoted errors for 240 frames x channels (+-{(40 / n) ** 0.5:.2f} x width)", flush=True)
    for name, f in cases.items():
        if only and only not in name:
            continue
        shift, cov = per_draw(lambda t, d: f(d, t), theta, Bd, batch)
        print(f"  {name:32s} bias " + " ".join(f"{b:+6.2f}" for b in shift.mean(0)) + "   width " + " ".join(f"{x:5.2f}" for x in shift.std(0) / 40**0.5), flush=True)
        if name in ("model axes", "proposal", "refitted"):  # complete fits to sets of 40 draws, by scoring steps
            sets = jnp.asarray(Bd[: n // 40 * 40].reshape(-1, 40, *Bd.shape[1:]))
            fits = jnp.tile(theta + (10 * np.sqrt(np.diag(cov) / 40) if name == "refitted" else 0), (len(sets), 1))
            step = jax.jit(lambda ts: ts + jax.lax.map(lambda a: jax.grad(lambda t: f(a[1], t))(a[0]) / 40, (ts, sets), batch_size=1) @ cov)
            for _ in range(10):
                last, fits = fits, step(fits)
            err = (np.asarray(fits) - np.asarray(theta)) / np.sqrt(np.diag(cov) / 40)
            print(f"  {'  ' + str(len(sets)) + ' complete fits':32s} bias " + " ".join(f"{b:+6.2f}" for b in err.mean(0)) + "   width " + " ".join(f"{x:5.2f}" for x in err.std(0))
                  + f"   last step {float(abs((fits - last) / np.sqrt(np.diag(cov) / 40)).max()):.0e}", flush=True)


def phase_calibration(source="binary", n=3000, seed=431002, n_tel=4):
    """A random rotation of each averaged bispectrum, included in T3PHIERR: what it does to each likelihood."""
    n = int(n)
    tri, T, uv = array(n_tel)
    theta = jnp.array([0.8]) if source == "scale" else jnp.array([0.25, 3.0, 2.0])
    k = len(theta)
    see = lambda t: visibility(t, uv, source) + 0j
    v = np.asarray(see(theta))
    rng = np.random.default_rng(seed)
    still = draw(rng, v, tri, 0.2 * np.sqrt((abs(v) ** 2).mean()), 0.5, 440, n, True)
    turn = rng.standard_normal(still.shape)
    B = np.asarray(bispectrum(v, tri))
    for size in (0, 0.05, 0.1):
        Bd = still * np.exp(1j * size * turn)
        sr, sp = abs(Bd).std(0), np.angle(Bd * np.conj(B)).std(0)
        print(f"\n{n_tel}T {source}, mean of 440 frames with jitter, rotation {size} rad: S/N {np.median(abs(B) / sr):.0f}, T3PHIERR {np.median(sp):.3f}"
              f"; bias in quoted errors for 240 frames x channels (+-{(40 / n) ** 0.5:.2f} x width)", flush=True)
        f = loglikes(Whiten(abs(T) @ abs(T).T / 3), Whiten(T @ T.T / 3), tri, 0.3)
        f = {name: f[name] for name in ("current", "model axes", "model axes, loss", "polar")}
        f["proposal"] = lambda *a: plane(*a, tri, 0.3, v_R=v)
        f["proposal, rotation known"] = lambda *a, size=size: plane(*a, tri, 0.3, v_R=v, loss=np.exp(-(size**2) / 2))
        for free in (False, True)[: 1 + (source == "binary")]:
            start = jnp.concatenate([theta, jnp.zeros(6 * free)])
            for name, g in f.items():
                def lnl(t, d):
                    scale = jnp.exp(t[k:] / 3)[:, None] if free else 1  # of the bispectrum, one per frame
                    return g(d, sr, sp, see(t[:k]) * scale).sum()

                shift, cov = per_draw(lnl, start, Bd, 100)
                print(f"  {'free scales, ' * free + name:38s} bias " + " ".join(f"{b:+6.2f}" for b in shift.mean(0)[:k]) + "   width "
                      + " ".join(f"{x:5.2f}" for x in shift.std(0)[:k] / 40**0.5) + "   error " + " ".join(f"{x:.4f}" for x in np.sqrt(np.diag(cov)[:k] / 40)), flush=True)


# flux ratio, noise per part / |V|, jitter, frames averaged, unequal baselines
SCALED = {
    "additive S/N 10": (0.25, 0.058, 0, 1, False),
    "additive S/N 3": (0.25, 0.19, 0, 1, False),
    "100 noisy frames": (0.25, 0.45, 0, 100, False),
    "50 frames, jitter": (0.25, 0.2, 0.5, 50, False),
    "50 frames, jitter, unequal": (0.25, 0.2, 0.5, 50, True),
    "flux ratio 0.90": (0.9, 0.15, 0.3, 50, False),
    "flux ratio 0.98": (0.98, 0.15, 0.3, 50, False),
    "flux ratio 0.90, fainter": (0.9, 0.3, 0, 50, False),
}


def free_scales(n_tel, case, only="", along="", n=4000, per_set=8, seed=431003):
    """All forms with a free amplitude scale per frame: first order for 40 channels, and complete fits to `per_set` channels."""
    n_tel, n, per_set = int(n_tel), int(n), int(per_set)
    f0, w, jitter, frames, unequal = SCALED[case]
    tri, T, uv = array(n_tel)
    theta = jnp.array([f0, 3.0, 2.0] + [0.0] * 6)
    v = np.asarray(visibility(theta[:3], uv, "binary"))
    level = w * (np.linspace(0.4, 1.6, uv.shape[1]) if unequal else 1) * np.sqrt((abs(v) ** 2).mean())
    Bd = draw(np.random.default_rng(seed), v, tri, level, jitter, frames, n, True)
    turned = Bd * np.exp(-1j * np.angle(Bd.mean(0)))
    sr, sp = (turned.real if along else abs(Bd)).std(0), np.angle(turned).std(0)
    Wr, Wt, W1 = Whiten(abs(T) @ abs(T).T / 3), Whiten(T @ T.T / 3), Whiten(np.eye(len(T)))
    f = loglikes(Wr, Wt, tri, 0.3)
    f = {"current": f["current"], "model axes": f["model axes"], "polar": f["polar"],
         "polar, T3AMP independent": loglikes(W1, Wt, tri, 0.3)["polar"], "proposal": f["proposal, R fixed"]}

    def constant(ref):  # the whole covariance at the visibilities ref(v)
        def g(d, sr, sp, u):
            u0 = jax.lax.stop_gradient(ref(u))
            return plane(d, sr, sp, u, tri, 0.3, v_R=u0, v_chi=u0, v_det=u0, size=abs(bispectrum(u0, tri)))

        return g

    f["plane, C constant"] = constant(lambda u: u)
    f["C from a wrong binary"] = constant(lambda u: visibility(theta[:3] + jnp.array([-0.1, 0.5, -0.5]), uv, "binary") + 0j)
    f["C from a point source"] = constant(lambda u: jnp.ones_like(v) * np.sqrt((abs(v) ** 2).mean()) + 0j)
    snr = np.asarray(abs(bispectrum(v, tri))) / sr
    print(f"\n{n_tel}T {case}: S/N {snr.min():.1f} to {snr.max():.1f}; T3AMPERR = scatter {'along the mean phase' if along else 'of |B|'}; free scale per frame; flux ratio, x, y; {n} draws", flush=True)
    for name, g in f.items():
        if only and name != only:
            continue

        def lnl(t, d):
            return g(d, sr, sp, visibility(t[:3], uv, "binary") * jnp.exp(t[3:] / 3)[:, None]).sum()

        shift, cov = per_draw(lnl, theta, Bd, 1600 // n_tel**2, 200)
        bias, width = shift.mean(0)[:3], shift.std(0)[:3] / 40**0.5
        cover = norm.cdf((1 - bias) / width) - norm.cdf((-1 - bias) / width)
        quoted = np.sqrt(np.diag(cov)[:3] / 40)
        show = lambda x, how: " ".join(format(float(a), how) for a in x)
        print(f"  {name:25s} bias {show(bias, '+6.2f')}  width {show(width, '5.2f')}  coverage {show(cover, '5.2f')}  quoted {show(quoted, '.5f')}", flush=True)

        sets = jnp.asarray(Bd[: n // per_set * per_set].reshape(-1, per_set, *Bd.shape[1:]))
        loss = lambda t, a: -g(a, sr, sp, visibility(t[:3], uv, "binary") * jnp.exp(t[3:] / 3)[:, None]).sum()
        cap = 3 * np.sqrt(np.diag(cov) / per_set)

        def fit(a):
            t = theta
            for _ in range(15):
                t = t - jnp.clip(cov @ jax.grad(loss)(t, a) / per_set, -cap, cap)
            if name == "C from a point source":  # and one refit, with C at the first fit
                at = lambda q: visibility(q[:3], uv, "binary") * jnp.exp(q[3:] / 3)[:, None] + 0j
                u = at(t)
                again = lambda q, a: -plane(a, sr, sp, at(q), tri, 0.3, v_R=u, v_chi=u, v_det=u, size=abs(bispectrum(u, tri))).sum()
                for _ in range(8):
                    t = t - jnp.linalg.solve(jax.hessian(again)(t, a), jax.grad(again)(t, a))
                return t, jnp.abs(jax.grad(again)(t, a) @ cov / per_set / cap * 3).max(), jnp.linalg.inv(jax.hessian(again)(t, a))
            return t, jnp.abs(cov @ jax.grad(loss)(t, a) / per_set / cap * 3).max(), jnp.linalg.inv(jax.hessian(loss)(t, a))

        t, step, C = (np.asarray(x) for x in jax.lax.map(fit, sets, batch_size=max(200 // n_tel**2, 1)))
        z = (t - np.asarray(theta))[:, :3] / np.sqrt(np.diagonal(C, axis1=1, axis2=2))[:, :3]
        ok = np.isfinite(z).all(1) & (step < 0.01)
        print(f"      {len(sets)} fits to {per_set} channels: bias {show(z[ok].mean(0), '+6.2f')}  width {show(z[ok].std(0), '5.2f')}  coverage {show((abs(z[ok]) < 1).mean(0), '5.2f')}"
              f"  not converged {np.mean(~ok):.3f}", flush=True)


if __name__ == "__main__":
    {"zeros": zeros, "nulls": nulls, "images": images, "flux": flux_bias, "scales": free_scales, "staged": lambda: images(staged=True), "coarse_staged": lambda: images(size=8, pixel=0.8, n_start=5, fine=True, staged=True), "phasecal": phase_calibration, "coarse": lambda: images(size=8, pixel=0.8, n_start=5, fine=True)}[sys.argv[1]](*sys.argv[2:])
