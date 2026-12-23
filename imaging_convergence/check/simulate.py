"""Layouts, true skies and noisy datasets for the four data types, from the criteria's seed rule.

Geometry is Thompson, Moran & Swenson (``crosscheck.array``); the true visibilities are closed
forms (``crosscheck.sky``; Berger & Segransan 2007), so no truth depends on a pixel grid.
"""

from itertools import combinations

import numpy as np

from crosscheck import array, sky

from .data import OIData, RadioData

LIGHT = 299792458.0  # m/s
PILOT_ENTROPIES = (101, 102, 103)


def rng(entropy, data, morphology, sampling, seed, npix):
    """The dataset's generator: ``SeedSequence(entropy, spawn_key=(data, morphology, sampling, seed, npix))``."""
    key = (data, morphology, sampling, seed, npix)
    return np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=key))


def scene(components, unit_mas):
    """``V(u, v)`` (wavelengths) of components whose lengths are in units of ``unit_mas``.

    Each is ``{"type": "point" | "disc" | "annulus" | "gaussian", "flux": f, "east": x, "north": y}``
    with ``diam``, ``diam_in`` and ``diam_out``, or ``fwhm``. Fluxes are relative.
    """
    total = sum(c["flux"] for c in components)

    def visibility(u, v):
        out = 0.0
        for c in components:
            x, y = c.get("east", 0.0) * unit_mas, c.get("north", 0.0) * unit_mas
            if c["type"] == "point":
                part = sky.vis_point(u, v, 1.0, x, y)
            elif c["type"] == "disc":
                part = sky.vis_uniform_disk(u, v, 1.0, c["diam"] * unit_mas, x, y)
            elif c["type"] == "annulus":
                part = sky.vis_annulus(u, v, 1.0, c["diam_in"] * unit_mas, c["diam_out"] * unit_mas, x, y)
            elif c["type"] == "gaussian":
                part = sky.vis_gaussian(u, v, 1.0, c["fwhm"] * unit_mas / sky.FWHM_PER_SIGMA, x, y)
            else:
                raise ValueError(c["type"])
            out = out + c["flux"] / total * part
        return out

    return visibility


def _closing(n_station, n_frame):
    """Row indices ``(i1, i2, i3)`` of every triangle ``a<b<c`` in every frame: legs ab, bc, ac."""
    index = {pair: k for k, pair in enumerate(array.baselines(n_station))}
    legs = np.array([(index[a, b], index[b, c], index[a, c]) for a, b, c in combinations(range(n_station), 3)])
    return tuple((legs[None] + len(index) * np.arange(n_frame)[:, None, None]).reshape(-1, 3).T)


def mask_layout(holes_m, rolls_deg, wavel_m):
    """A non-redundant mask at several roll angles: ``(u, v, wavel, frame, i1, i2, i3)``."""
    holes = np.asarray(holes_m, float)
    u0, v0 = array.pupil_uv(holes)
    roll = np.deg2rad(np.asarray(rolls_deg, float))[:, None]
    u = (np.cos(roll) * u0 - np.sin(roll) * v0).ravel()
    v = (np.sin(roll) * u0 + np.cos(roll) * v0).ravel()
    frame = np.repeat(np.arange(len(roll)), len(u0))
    return u, v, np.full(len(u), wavel_m), frame, *_closing(len(holes), len(roll))


def track_layout(stations_enu, hour_angles_h, dec_deg, latitude_deg, wavels_m):
    """A ground array over an Earth-rotation track, every channel a frame of its own."""
    u, v, wavel = [], [], []
    for h in hour_angles_h:
        uh, vh = array.snapshot_uv(stations_enu, h, dec_deg, latitude_deg)
        for lam in wavels_m:
            u.append(uh), v.append(vh), wavel.append(np.full(len(uh), lam))
    n_frame = len(u)
    frame = np.repeat(np.arange(n_frame), len(u[0]))
    u, v, wavel = map(np.concatenate, (u, v, wavel))
    return u, v, wavel, frame, *_closing(len(stations_enu), n_frame)


def radio_layout(stations_enu, hour_angles_h, dec_deg, latitude_deg, freq_hz):
    """``(u, v, freq)``, u and v in wavelengths, every pair at every hour angle."""
    pairs = [array.snapshot_uv(stations_enu, h, dec_deg, latitude_deg) for h in hour_angles_h]
    u, v = (np.concatenate(x) * freq_hz / LIGHT for x in zip(*pairs))
    return u, v, np.full(len(u), float(freq_hz))


def simulate_oi(layout, visibility, sigma_vis2, sigma_cp_rad, generator):
    """V^2 and closure phases of the true sky plus noise.

    The closure noise is that of independent baseline phases of width ``sigma_cp / sqrt(3)``,
    whose covariance is the ``T T^t / 3`` the likelihood assumes. V^2 noise is drawn first.
    """
    u, v, wavel, frame, i1, i2, i3 = layout
    V = visibility(u / wavel, v / wavel)
    vis2 = np.abs(V) ** 2 + sigma_vis2 * generator.standard_normal(len(u))
    phase = sigma_cp_rad / np.sqrt(3.0) * generator.standard_normal(len(u))
    cp = np.angle(V[i1] * V[i2] * np.conj(V[i3])) + phase[i1] + phase[i2] - phase[i3]
    return OIData(
        u=u, v=v, wavel=wavel, frame=frame,
        vis2=vis2, d_vis2=np.full(len(u), float(sigma_vis2)),
        cp=np.angle(np.exp(1j * cp)), d_cp=np.full(len(i1), float(sigma_cp_rad)),
        i1=i1, i2=i2, i3=i3,
    )  # fmt: skip


def simulate_radio(layout, visibility, total_flux, sigma, generator):
    """Complex visibilities (Jy) with independent Gaussian noise ``sigma`` in Re and Im (Re drawn first)."""
    u, v, freq = layout
    noise = generator.standard_normal((2, len(u)))
    vis = total_flux * visibility(u, v) + sigma * (noise[0] + 1j * noise[1])
    return RadioData(u=u, v=v, vis=vis, weight=np.full(len(u), sigma**-2.0), freq=freq)
