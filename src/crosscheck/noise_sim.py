"""Synthetic data of the noise-scale check (N6): a binary seen by four telescopes, with gains and closure offsets.

Every number comes from the settings mapping (the ``generator`` block of ``design/n6_noise_criteria.yml``).

* Geometry: Thompson, Moran & Swenson (2017) eqs. 4.1-4.4 (``crosscheck.array``).
* Visibility: a direct sum over two point sources (``crosscheck.sky``).
* Gains: ``|V_ij|`` is multiplied by ``exp(g_i + g_j + b_ij)``, one draw per frame, the same in every channel, so V^2
  takes the factor squared and the triple amplitude the product over its three legs.
* Closure offsets: one per (frame, baseline), entering each triangle with the sign of its leg, and one per
  (frame, triangle), both the same in every channel.
* Closure noise: ``sigma / sqrt(3) * T e`` with ``e`` a unit normal per baseline, so that the covariance of the four
  closure phases is ``sigma^2 T T^T / 3``, correlated through shared baselines (Kammerer et al. 2020).
"""

import numpy as np
from astropy.io import fits

from . import array, oifits_writer, sky

N_TEL = 4
BASELINES = array.baselines(N_TEL)
TRIANGLES = array.triangles(N_TEL)


def _incidence():
    """T (triangle x baseline): +ab, +bc, -ac for the triangle (a, b, c)."""
    t = np.zeros((len(TRIANGLES), len(BASELINES)))
    for k, (a, b, c) in enumerate(TRIANGLES):
        t[k, BASELINES.index((a, b))] = 1.0
        t[k, BASELINES.index((b, c))] = 1.0
        t[k, BASELINES.index((a, c))] = -1.0
    return t


T = _incidence()


def geometry(cfg):
    """u, v (metres; frame x baseline) and wavelengths (m)."""
    stations = np.column_stack([np.asarray(cfg["stations_en_m"], float), np.zeros(N_TEL)])
    uv = [
        array.snapshot_uv(stations, ha, cfg["dec_deg"], cfg["latitude_deg"])
        for ha in np.linspace(*cfg["hour_angles_h"], cfg["n_frames"])
    ]
    u, v = (np.array([frame[i] for frame in uv]) for i in (0, 1))
    wavel = np.linspace(*cfg["wavelengths_m"], cfg["n_channels"]).astype(np.float32).astype(float)  # as stored
    return u, v, wavel


def truth(cfg):
    """(dra mas, ddec mas, flux ratio): separation ``separation_lambda_over_b * lambda_min / B_max``."""
    u, v, wavel = geometry(cfg)
    sep = cfg["separation_lambda_over_b"] * wavel.min() / np.hypot(u, v).max() / sky.MAS
    pa = np.deg2rad(cfg["pa_deg"])
    return np.array([sep * np.sin(pa), sep * np.cos(pa), cfg["flux_ratio"]])


def visibilities(cfg):
    """True complex visibilities, frame x baseline x channel."""
    u, v, wavel = geometry(cfg)
    dra, ddec, flux = truth(cfg)
    cloud = sky.Cloud(np.array([0.0, dra]), np.array([0.0, ddec]), np.array([1.0, flux]) / (1.0 + flux))
    return sky.visibility(cloud, u[..., None], v[..., None], wavel)


def draw(cfg, key=None):
    """One dataset: V^2, T3AMP and closure phases (rad). ``key`` seeds the generator; ``None`` gives noise-free data."""
    vis = visibilities(cfg)
    n_frame, n_bl, n_wl = vis.shape
    rng = None if key is None else np.random.default_rng(key)

    def normal(*shape):
        return np.zeros(shape) if rng is None else rng.standard_normal(shape)

    g = cfg["gain_telescope"] * normal(n_frame, N_TEL)
    b = cfg["gain_baseline"] * normal(n_frame, n_bl)
    log_gain = b + np.array([g[:, i] + g[:, j] for i, j in BASELINES]).T
    offset = cfg["offset_baseline_rad"] * normal(n_frame, n_bl) @ T.T
    offset += cfg["offset_triangle_rad"] * normal(n_frame, len(TRIANGLES))

    observed = vis * np.exp(log_gain)[..., None]
    legs = [[BASELINES.index(p) for p in ((a, b_), (b_, c), (a, c))] for a, b_, c in TRIANGLES]
    t3 = np.stack([observed[:, ab] * observed[:, bc] * np.conj(observed[:, ac]) for ab, bc, ac in legs], axis=1)

    sigma = cfg["sigma_true"]
    v2 = np.abs(observed) ** 2 + sigma["vis"] * normal(n_frame, n_bl, n_wl)
    t3amp = np.abs(t3) + sigma["t3amp"] * normal(n_frame, len(TRIANGLES), n_wl)
    eps = normal(n_frame, n_bl, n_wl)
    noise = sigma["phi_rad"] / np.sqrt(3.0) * np.einsum("tb,fbw->ftw", T, eps)
    cp = np.angle(t3 * np.exp(1j * (offset[..., None] + noise)))
    return {"v2": v2, "t3amp": t3amp, "cp_rad": cp}


def write(path, cfg, data, s0):
    """Write ``data`` as OIFITS with quoted errors ``sigma_true / s0[kind]`` (kinds ``vis``, ``phi``, ``t3amp``)."""
    u, v, wavel = geometry(cfg)
    n_frame, n_wl = u.shape[0], wavel.size
    mjd = 60000.0 + np.arange(n_frame) / 24.0
    quoted = {
        "vis": cfg["sigma_true"]["vis"] / s0["vis"],
        "phi": cfg["sigma_true"]["phi_rad"] / s0["phi"],
        "t3amp": cfg["sigma_true"]["t3amp"] / s0["t3amp"],
    }
    n_bl, n_tri = len(BASELINES), len(TRIANGLES)
    vis2 = {
        "vis2": data["v2"].reshape(-1, n_wl),
        "err": np.full((n_frame * n_bl, n_wl), quoted["vis"]),
        "u": u.ravel(),
        "v": v.ravel(),
        "sta": np.tile(BASELINES, (n_frame, 1)),
        "mjd": np.repeat(mjd, n_bl),
    }
    first = [BASELINES.index((a, b)) for a, b, c in TRIANGLES]
    second = [BASELINES.index((b, c)) for a, b, c in TRIANGLES]
    t3 = {
        "phi": np.rad2deg(data["cp_rad"]).reshape(-1, n_wl),
        "err": np.full((n_frame * n_tri, n_wl), np.rad2deg(quoted["phi"])),
        "u1": u[:, first].ravel(),
        "v1": v[:, first].ravel(),
        "u2": u[:, second].ravel(),
        "v2": v[:, second].ravel(),
        "sta": np.tile(TRIANGLES, (n_frame, 1)),
        "mjd": np.repeat(mjd, n_tri),
    }
    stations = np.column_stack([np.asarray(cfg["stations_en_m"], float), np.zeros(N_TEL)])
    oifits_writer.write(path, wavelengths=wavel, stations_xyz=stations, vis2=vis2, t3=t3)
    # the writer leaves T3AMP unused (ones, zero error): fill it
    with fits.open(path, mode="update") as hdus:
        hdus["OI_T3"].data["T3AMP"][:] = data["t3amp"].reshape(-1, n_wl)
        hdus["OI_T3"].data["T3AMPERR"][:] = quoted["t3amp"]
