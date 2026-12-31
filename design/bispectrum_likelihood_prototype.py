"""Prototype for design/bispectrum_likelihood.md: compare likelihoods of averaged bispectra. Not used by any test.

Simulates fringes (baseline phase jitter plus circular noise), multiplies them round triangles, averages frames and
divides by the calibrator's coherence loss. For each likelihood it takes the score and curvature at the truth, and
prints the bias of each parameter in quoted errors for 240 independent frames x channels, and the ratio of true
scatter to quoted error. First order in the parameters, so it says nothing about distant minima.
"""

import argparse
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
N_DATA = 240  # frames x channels the bias is scaled to


def array(n_tel, seed=5):
    rng = np.random.default_rng(seed)
    pairs = list(combinations(range(n_tel), 2))
    tri = np.array([[pairs.index(p) for p in ((i, j), (j, k), (i, k))] for i, j, k in combinations(range(n_tel), 3)])
    T = np.zeros((len(tri), len(pairs)))
    for row, (a, b, c) in enumerate(tri):
        T[row, [a, b, c]] = 1, 1, -1
    xy = rng.uniform(-60, 60, (n_tel, 2))
    uv = np.array([xy[j] - xy[i] for i, j in pairs])
    turns = np.radians(np.arange(6) * 12.0)
    rot = np.array([[[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]] for a in turns])
    return tri, T, np.einsum("fij,bj->fbi", rot, uv) / 1.65e-6 * np.pi / 180 / 3600e3  # per mas


def visibility(theta, uv, source):
    if source == "scale":
        return theta[0] * jnp.exp(1j * 0.004 * uv.sum(-1) ** 3 * 50)  # known, non-zero phases
    f, x, y = theta
    return (1 + f * jnp.exp(-2j * jnp.pi * (uv @ jnp.array([x, y])))) / (1 + f)


def bispectrum(v, tri):
    return v[..., tri[:, 0]] * v[..., tri[:, 1]] * jnp.conj(v[..., tri[:, 2]])


def draw(rng, v, tri, w, jitter, frames, n, calibrated):
    """n averaged bispectra (n, 6, triangles) for visibilities v (6, baselines); w is the noise per part."""
    total = 0
    for _ in range(frames):
        phase = np.exp(1j * jitter * rng.standard_normal((n, *v.shape)))
        noise = w * (rng.standard_normal((n, *v.shape)) + 1j * rng.standard_normal((n, *v.shape)))
        total = total + np.asarray(bispectrum(v * phase + noise, tri))
    return total / frames / (np.exp(-1.5 * jitter**2) if calibrated else 1)


class Whiten:
    """Whitening by a correlation matrix that may be singular, with errors that may depend on the model."""

    def __init__(self, R):
        val, vec = np.linalg.eigh(R)
        self.Q = vec[:, val > 1e-9].T
        self.half = np.diag(val[val > 1e-9] ** -0.5)

    def __call__(self, z, err):
        """chi^2 of normalized residuals z and the log-determinant of the errors, over the last axis."""
        a = z @ self.Q.T @ self.half
        cov = jnp.einsum("km,...m,lm->...kl", self.Q, err**2, self.Q)
        return (a**2).sum(-1), 2 * jnp.log(jnp.diagonal(jnp.linalg.cholesky(cov), axis1=-2, axis2=-1)).sum(-1)


def abs2(z):
    return z.real**2 + z.imag**2


def fit_correlation(phase, sp, T, top=0.28, usual=0.23):
    """c from the closure phases alone: combinations that vanish for every source show only noise.

    Only frames whose phase errors are all below 0.3 rad count; `usual` is returned if there are none.
    """
    bright = (sp < 0.3).all(-1)
    if not bright.any():
        return usual
    phase, sp = phase[..., bright, :], sp[bright]
    val, vec = np.linalg.eigh(T @ T.T)
    null = vec[:, val < 1e-9].T
    x = np.angle(np.exp(1j * phase)) @ null.T
    size = lambda R: np.einsum("nt,...t,tu,...u,nu->...n", null, sp, R, sp, null).sum()
    free, tied = size(np.eye(len(T))), size(T @ T.T / 3)
    return float(np.clip((free - (x**2).mean(0).sum()) / (free - tied) / 3, 0.03, top))


def noise_power(c):
    """q for which the triangles of a frame of equal baselines have the correlation c <= 1/3."""
    return (-3 + (9 - 4 * (3 - 1 / c)) ** 0.5) / 2


def correlation(v, tri, q):
    """R: correlation of the triangles (real parts, then imaginary) for circular noise q at visibilities v."""
    n = len(tri)
    v1, v2, v3 = (v[..., tri[:, i]] for i in range(3))
    q = q * abs2(v).mean(-1, keepdims=True)
    size = jnp.sqrt(abs2(v2 * v3) + abs2(v1 * v3) + abs2(v1 * v2) + q * (abs2(v1) + abs2(v2) + abs2(v3)) + q**2)
    J = jnp.zeros((*v.shape[:-1], 2 * n, 2 * v.shape[-1]))
    row, nv = np.arange(n), v.shape[-1]
    for leg, g, sign in ((0, v2 * v3.conj(), 1), (1, v1 * v3.conj(), 1), (2, v1 * v2, -1)):  # dB = g dv or g dv*
        g, col = g / size, tri[:, leg]
        J = J.at[..., row, col].set(g.real).at[..., n + row, col].set(g.imag)
        J = J.at[..., row, nv + col].set(-sign * g.imag).at[..., n + row, nv + col].set(sign * g.real)
    R = jnp.einsum("...ab,...cb->...ac", J, J)
    return R + (1 - jnp.diagonal(R, axis1=-2, axis2=-1))[..., None] * np.eye(2 * n)



def covariance_root(st, sr, v, v_R, tri, q):
    """Cholesky factor of W R W^T: R from the visibilities v_R, W from v and the errors across (st) and along (sr)."""
    B, n = bispectrum(v, tri), len(tri)
    m2 = abs2(B)
    fade = (2 * sr**2 + m2) / (m2 + sr**2) ** 2  # times |B|^2: from 0 at the zero to 1
    across = jnp.sqrt(sr**2 + m2 * fade * (st**2 - sr**2))
    pull = fade * (st**2 - sr**2) / (across + sr)  # (across - sr) / |B|^2
    t = jnp.concatenate([-B.imag, B.real], -1)  # W = sr + (across - sr) t t^T / |B|^2, triangle by triangle
    W = jnp.tile(sr, 2)[..., None] * np.eye(2 * n)
    W = W + jnp.tile(pull, 2)[..., None] * t[..., :, None] * np.tile(np.eye(n), (2, 2)) * t[..., None, :]
    return jnp.linalg.cholesky(jnp.einsum("...ab,...bc,...dc->...ad", W, correlation(v_R, tri, q), W))


def plane(Bd, sr, sp, v, tri, q, loss=1, size=None, v_R=None, v_chi=None, v_det=None):
    """The proposal: Gaussian in the complex plane, with a covariance that is a smooth function of the model.

    Circular noise of power q per baseline and frame (relative to the frame's mean |V|^2) goes through the triple product. What is
    linear in it is shared by triangles with a common baseline; the products of two or three noises are not, and
    keep the matrix invertible. The noise is then stretched to the reported errors, sr along the model bispectrum and
    st = |T3AMP| T3PHIERR across it, and is circular where the model is fainter than sr.

    `loss` multiplies the model, for a known phase error of the averaged bispectrum. For tests only: `size` replaces
    |T3AMP| in st, and v_R, v_chi and v_det hold the correlation, the covariance in chi^2 and that in ln det C at fixed visibilities.
    """
    st = (jnp.abs(Bd) if size is None else size) * sp

    def root(fixed):
        u = v if fixed is None else fixed
        return covariance_root(st, sr, u, u if v_R is None else v_R, tri, q)

    r = Bd - loss * bispectrum(v, tri)
    r = jnp.concatenate([r.real, r.imag], -1)
    z = jax.scipy.linalg.solve_triangular(root(v_chi), r[..., None], lower=True)[..., 0]
    return -0.5 * (z**2).sum(-1) - jnp.log(jnp.diagonal(root(v_det), axis1=-2, axis2=-1)).sum(-1)


def loglikes(Wr, Wt, tri, q, trial=()):
    """Each takes the data Bd, amplitude error sr, phase error sp and the model B; returns ln L per frame.

    The last argument is the model's visibilities, one per baseline.
    """

    def gauss(r, er, t, et):
        (a, da), (b, db) = Wr(r / er, er), Wt(t / et, et)
        return -0.5 * (a + b + da + db)

    def current(Bd, sr, sp, B):
        z, A = B * jnp.exp(-1j * jnp.angle(Bd)), jnp.abs(Bd)
        return gauss(z.real - A, sr, z.imag, A * sp)

    def model_axes(Bd, sr, sp, B, loss=False):
        A, m = jnp.abs(Bd), jnp.abs(B)
        z = Bd * jnp.conj(B) / m
        excess = jnp.maximum(sp**2 - (sr / A) ** 2, 0)
        return gauss(z.real - m * jnp.where(loss, jnp.exp(-excess / 2), 1), sr, z.imag, A * sp)

    def polar(Bd, sr, sp, B):
        A, m = jnp.abs(Bd), jnp.abs(B)
        d = jnp.angle(Bd * jnp.conj(B))
        (a, da), (b, db) = Wr((A - jnp.sqrt(m**2 + sr**2)) / sr, sr), Wt(jnp.sin(d) / sp, sp)
        return -0.5 * (a + b + da + db + ((1 - jnp.cos(d)) ** 2 / sp**2).sum(-1))

    def of_b(f, **k):
        return lambda Bd, sr, sp, v: f(Bd, sr, sp, bispectrum(v, tri), **k)

    return {
        "current": of_b(current),
        "model axes": of_b(model_axes),
        "model axes, loss": of_b(model_axes, loss=True),
        "polar": of_b(polar),
        **{f"proposal, q = {x:g}": lambda *a, x=x: plane(*a, tri, x) for x in trial},
        "proposal": lambda *a: plane(*a, tri, 0.3),
        "proposal, R fixed": lambda *a: plane(*a, tri, 0.3, v_R=jax.lax.stop_gradient(a[3])),
        "proposal, q fitted": lambda *a: plane(*a, tri, q),
    }


# name: noise per part / |V|, jitter (rad per baseline), frames averaged, unequal baselines, calibrated
NOISE = {
    "additive S/N 10": (0.058, 0, 1, False, False),
    "additive S/N 3": (0.19, 0, 1, False, False),
    "100 noisy frames": (0.45, 0, 100, False, False),
    "one frame, jitter": (0.03, 0.15, 1, False, False),
    "50 frames, jitter, calibrated": (0.2, 0.5, 50, False, True),
    "50 frames, jitter, not calibrated": (0.2, 0.5, 50, False, False),
    "50 frames, jitter, unequal": (0.2, 0.5, 50, True, True),
}


def first_order(lnl, theta, Bd, batch, n_curvature=1000):
    """Bias and scatter in quoted errors, and the quoted errors, for N_DATA frames x channels; Bd is (n, 6, triangles)."""
    g = jax.lax.map(lambda d: jax.grad(lnl)(theta, d), jnp.asarray(Bd), batch_size=batch)
    H = -jax.lax.map(lambda d: jax.hessian(lnl)(theta, d), jnp.asarray(Bd[:n_curvature]), batch_size=max(batch // 3, 1)).mean(0)
    cov = np.linalg.inv(H)
    quoted = np.sqrt(np.diag(cov) / (N_DATA / 6))
    bias = cov @ g.mean(0) / quoted
    width = np.sqrt(np.diag(cov @ np.cov(g.T).reshape(H.shape) @ cov) / (N_DATA / 6)) / quoted
    return bias, width, quoted


def compare(n_tel, source, noise, n=3000, seed=20261231, measured=False, trial=(), only=""):
    tri, T, uv = array(n_tel)
    w, jitter, frames, unequal, calibrated = NOISE[noise]
    theta = jnp.array([0.8]) if source == "scale" else jnp.array([0.25, 3.0, 2.0])
    v = np.asarray(visibility(theta, uv, source))
    level = w * (np.linspace(0.4, 1.6, uv.shape[1]) if unequal else 1) * np.sqrt((abs(v) ** 2).mean())
    rng = np.random.default_rng(seed)
    Bd = draw(rng, v, tri, level, jitter, frames, n, calibrated)
    B = np.asarray(bispectrum(v, tri))
    turned = Bd * np.exp(-1j * np.angle(Bd.mean(0)))
    sr, phase = abs(Bd).std(0), np.angle(turned)
    sp = phase.std(0)
    Rr, Rt = abs(T) @ abs(T).T / 3, T @ T.T / 3
    if measured:
        Rr = np.mean([np.corrcoef(abs(Bd[:, f]).T) for f in range(6)], 0)
        Rt = np.mean([np.corrcoef(phase[:, f].T) for f in range(6)], 0)
    c = fit_correlation(np.angle(Bd), sp, T)
    q = noise_power(c)
    shared = np.isclose(abs(T @ T.T), 1)
    seen = np.mean([(np.corrcoef(phase[:, f].T) * np.sign(T @ T.T))[shared].mean() for f in range(6)])
    print(f"\n{n_tel}T {source}, {noise}{', measured correlation' if measured else ''}: S/N {np.median(abs(B) / sr):.1f}, "
          f"phase error {np.median(sp):.3f} rad, correlation of phases sharing a baseline {seen:.2f}, fitted {c:.2f}, q {q:.2f}")
    for name, f in loglikes(Whiten(Rr), Whiten(Rt), tri, q, trial).items():
        if only and name != only:
            continue

        def lnl(t, data):
            return f(data, sr, sp, visibility(t, uv, source) + 0j).sum()

        bias, width, quoted = first_order(lnl, theta, Bd, 2000 // n_tel**2)
        error = np.sqrt(N_DATA / 6 / n)
        print(f"  {name:18s} bias " + " ".join(f"{b:+6.2f}" for b in bias) + f" (+-{error:.2f})   width "
              + " ".join(f"{x:5.2f}" for x in width) + "   error " + " ".join(f"{q:.4f}" for q in quoted))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tel", type=int, default=4)
    p.add_argument("--source", choices=("scale", "binary"), default="scale")
    p.add_argument("--noise", nargs="*", default=list(NOISE))
    p.add_argument("--draws", type=int, default=3000)
    p.add_argument("--q", nargs="*", type=float, default=[], help="also try the proposal with these noise powers")
    p.add_argument("--measured", action="store_true")
    p.add_argument("--only", default="", help="one likelihood, by name")
    a = p.parse_args()
    for name in a.noise:
        compare(a.tel, a.source, name, a.draws, measured=a.measured, trial=a.q, only=a.only)
