"""Synthetic data and references of the radio and cross-validation parts of the noise-scale check (N6, checks 4, 5).

Every number comes from the settings mapping (``design/n6_noise_criteria.yml``). Visibilities follow
``V = sum_p b_p exp(-2 pi i (u x_p + v y_p))``, x East and y North, u and v in wavelengths; a weight is ``1 / sigma^2``
of each of the real and imaginary parts.
"""

import numpy as np
from scipy.special import digamma

from . import noise_sim, sky

C = 299792458.0
# check5_cv.data of the criteria file states these in words (``sources``, ``folds``)
GRID, SPACING_MAS, FLUX_JY, N_FOLD = (5, 4), 10.0, 0.5, 5  # sources east x north; held out: index 0 mod 5


def radio_s0(cfg):
    """True error scale of each ddid: ``3^(d/7) / sqrt(3)``."""
    n = cfg["n_ddid"]
    return 3.0 ** (np.arange(n) / (n - 1)) / np.sqrt(3.0)


def radio_counts(cfg):
    """(points, adjacent pairs) of each ddid."""
    per_scan = np.asarray(cfg["samples_per_scan"])
    series = cfg["n_baseline"] * cfg["n_channel"] * cfg["n_scan"]
    return series * per_scan, series * (per_scan // 2)


def radio_draw(cfg, geometry, key):
    """Arrays of one dataset, named as the arguments of ``ComplexVisData.from_arrays``: a 1 Jy point source at the
    phase centre with noise ``s0_d`` times the quoted error."""
    rng = np.random.default_rng(key)
    u, v, wavel = noise_sim.geometry(geometry)
    quoted = np.asarray(cfg["quoted_sigma_jy"])
    s0 = radio_s0(cfg)
    parts = []
    for d, per_scan in enumerate(cfg["samples_per_scan"]):
        bl, chan, scan, t = (
            a.ravel()
            for a in np.meshgrid(
                np.arange(cfg["n_baseline"]),
                np.arange(cfg["n_channel"]),
                np.arange(cfg["n_scan"]),
                np.arange(per_scan),
                indexing="ij",
            )
        )
        sigma = quoted[t % quoted.size]
        noise = rng.standard_normal((bl.size, 2))
        parts.append(
            {
                "u": u[0, bl] / wavel[chan],
                "v": v[0, bl] / wavel[chan],
                "vis": 1.0 + s0[d] * sigma * (noise[:, 0] + 1j * noise[:, 1]),
                "weight": 1.0 / sigma**2,
                "freq": C / wavel[chan],
                "ddid": np.full(bl.size, d),
                "time": 1000.0 * scan + 10.0 * t,
                "ant1": np.array([noise_sim.BASELINES[k][0] for k in bl]),
                "ant2": np.array([noise_sim.BASELINES[k][1] for k in bl]),
                "chan": chan,
                "scan": scan,
            }
        )
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}


def radio_statistics(cfg, data, weight, pooled):
    """The two per-dataset bias statistics, from the rescaled weights and virgil's pair-weighted pooled ``s^2``."""
    chi2 = np.sum(weight * np.abs(data["vis"] - 1.0) ** 2)
    s0 = radio_s0(cfg)
    n, pairs = radio_counts(cfg)
    target = np.sum(n * s0**2) / n.sum()
    predicted = np.sum(pairs * s0**2) / pairs.sum()
    return {"chi2_bias": float(chi2 / (2 * data["vis"].size) - 1.0), "pooled_bias": float((pooled - predicted) / target)}


def linear_scene(geometry):
    """u, v (wavelengths), design matrix (complex, point x source), source positions (mas), true fluxes and folds."""
    u, v, wavel = noise_sim.geometry(geometry)
    u, v = ((a[..., None] / wavel).ravel() for a in (u, v))
    nx, ny = GRID
    east = np.tile((np.arange(nx) - (nx - 1) / 2) * SPACING_MAS, ny)
    north = np.repeat((np.arange(ny) - (ny - 1) / 2) * SPACING_MAS, nx)
    design = np.exp(-2j * np.pi * sky.MAS * (np.outer(u, east) + np.outer(v, north)))
    return {
        "u": u,
        "v": v,
        "freq": C / np.tile(wavel, u.size // wavel.size),
        "design": design,
        "east": east,
        "north": north,
        "flux": np.full(east.size, FLUX_JY),
        "fold": np.arange(u.size) % N_FOLD,
    }


def linear_draw(cfg, scene, key):
    """The visibilities of one dataset: noise ``s0`` times the quoted error."""
    noise = np.random.default_rng(key).standard_normal((scene["u"].size, 2))
    return scene["design"] @ scene["flux"] + cfg["s0"] * cfg["quoted_sigma_jy"] * (noise[:, 0] + 1j * noise[:, 1])


def linear_prediction(cfg, scene):
    """Expected held-out score per real datum, ``r^2 / (2 s^2) + ln s``, at the training fit's profiled ``s``.

    With n training data and G parameters, ``s^2 = s0^2 chi2_(n-G) / n``, independent of the held-out residuals, whose
    variance is ``s0^2 (1 + leverage)``.
    """
    test = scene["fold"] == 0
    stack = lambda a: np.vstack([a.real, a.imag]) / cfg["quoted_sigma_jy"]  # noqa: E731
    train, held = stack(scene["design"][~test]), stack(scene["design"][test])
    leverage = np.einsum("ij,ji->i", held, np.linalg.solve(train.T @ train, held.T))
    n, g = train.shape
    log_s = np.log(cfg["s0"]) + 0.5 * (digamma(0.5 * (n - g)) + np.log(2.0 / n))
    return float(log_s + 0.5 * (1.0 + leverage.mean()) * n / (n - g - 2))


def linear_reference(cfg, scene, vis):
    """(held-out score per real datum, maximum-likelihood s of the training data) by NumPy least squares."""
    test = scene["fold"] == 0
    stack = lambda a: np.concatenate([a.real, a.imag]) / cfg["quoted_sigma_jy"]  # noqa: E731
    x, y = stack(scene["design"][~test]), stack(vis[~test])
    flux = np.linalg.lstsq(x, y, rcond=None)[0]
    s2 = np.mean((y - x @ flux) ** 2)
    held = stack(vis[test]) - stack(scene["design"][test]) @ flux
    return float(np.mean(held**2) / (2 * s2) + 0.5 * np.log(s2)), float(np.sqrt(s2))
