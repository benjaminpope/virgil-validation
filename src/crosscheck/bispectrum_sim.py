"""Simulated triple products for the coverage study of virgil's bispectrum likelihood (``design/bispectrum_coverage.yml``).

Noise is put on the complex visibilities, and the triple products are then multiplied out; nothing is drawn from the
elliptical formula that virgil fits. With ``w`` the noise weight of a baseline, each frame has

    V_obs = V [exp(i s w e) + r w (a + i c)],     e, a, c ~ N(0, 1), independent per baseline, channel and frame,

``r`` the additive (photon or detector) noise per real part and ``s`` a phase jitter that leaves the amplitude alone. The
bispectrum is the mean over ``n_average`` frames of V_ab V_bc V*_ac. Station phases cancel in it and are left out.

Quoted errors are the true standard deviations, which a perfect error estimate would give. Without jitter the noise terms
of the product are circular, and E|prod(1 + n)|^2 = prod(1 + 2 r^2 w^2) for independent n, so each part of B/|B| has
variance ``[prod(1 + 2 r^2 w^2) - 1] / (2 n_average)``. The jitter adds ``s^2 sum(w^2)`` to the phase variance.

Geometry: ``crosscheck.array``; stations: ``crosscheck.orbit_population``; sources: ``crosscheck.sky``.
"""

import numpy as np
from scipy.optimize import brentq

from . import array, orbit_population, sky

ARRAYS = {4: (orbit_population.AT, -24.6276), 6: (orbit_population.CHARA, 34.2244)}


def geometry(n_tel, n_frames, n_channels, cfg):
    """Flat samples (frame, baseline, channel), the three legs of each triangle, and the baselines' stations."""
    stations, latitude = ARRAYS[n_tel]
    pairs, triangles = array.baselines(n_tel), array.triangles(n_tel)
    hours = np.linspace(*cfg["hour_angles_h"], n_frames)
    uv = np.array([array.snapshot_uv(stations, h, cfg["dec_deg"][n_tel], latitude) for h in hours])  # frame, 2, baseline
    centre, half = cfg["wavelength_m"], cfg["fractional_bandwidth"] / 2
    wavel = centre * np.linspace(1 - half, 1 + half, n_channels) if n_channels > 1 else np.array([centre])

    shape = (n_frames, len(pairs), n_channels)
    index = np.arange(np.prod(shape)).reshape(shape)
    legs = [index[:, [pairs.index(p) for p in side]].ravel()
            for side in zip(*[((a, b), (b, c), (a, c)) for a, b, c in triangles])]
    pair, frame = np.broadcast_to(np.arange(len(pairs))[:, None], shape), np.broadcast_to(np.arange(n_frames)[:, None, None], shape)
    return {
        "u": np.broadcast_to(uv[:, 0, :, None], shape).ravel(),
        "v": np.broadcast_to(uv[:, 1, :, None], shape).ravel(),
        "wavel": np.broadcast_to(wavel, shape).ravel(),
        "legs": np.array(legs),
        "pairs": np.array(pairs)[pair.ravel()],
        "frame": frame.ravel(),
    }


def source(scene, geo):
    """The source as a cloud: sizes are in units of the resolution lambda / B_max, so that both arrays resolve it alike."""
    unit = np.min(geo["wavel"] / np.hypot(geo["u"], geo["v"])) / sky.MAS
    if scene["kind"] == "binary":
        sep, pa = scene["separation"] * unit, np.deg2rad(scene["pa_deg"])
        truth = {"dra": sep * np.sin(pa), "ddec": sep * np.cos(pa), "flux": scene["flux"]}
        cloud = sky.mix([sky.point(), sky.point(truth["dra"], truth["ddec"])], [1.0, scene["flux"]])
    else:
        truth = {"diam": scene["diameter"] * unit}
        cloud = sky.uniform_disk(truth["diam"], n_r=32, n_theta=96)
    return cloud, truth


def weights(geo, noisy_station):
    """Noise weight of each sample: 1, or ``noisy_station`` on the baselines of the first telescope."""
    return np.where((geo["pairs"] == 0).any(axis=1), float(noisy_station), 1.0)


def additive_variance(r, w, legs, n_average):
    """Variance of each part of B / |B| from the additive noise (module docstring)."""
    return (np.prod(1.0 + 2.0 * (r * w[legs]) ** 2, axis=0) - 1.0) / (2.0 * n_average)


def noise_levels(w, legs, phase_error, amplitude_error, n_average):
    """(r, s) for which the worst triangle has the given fractional T3AMP error and closure-phase error (rad)."""
    if amplitude_error > phase_error:
        raise ValueError("additive noise puts the amplitude error on the phase too")
    r = brentq(lambda x: additive_variance(x, w, legs, n_average).max() - amplitude_error**2, 0.0, 10.0, xtol=1e-14)
    s2 = (phase_error**2 - amplitude_error**2) / np.sum(w[legs] ** 2, axis=0).max()
    if s2 > 0 and n_average > 1:
        raise ValueError("phase jitter is simulated for a single frame only")
    return r, np.sqrt(s2)


def draw(rng, vis, geo, cell):
    """One dataset: T3AMP, T3PHI (rad) and V^2 with their quoted errors.

    V^2 has noise of its own, unless ``cell["v2_same_frames"]`` takes it from the frame of the triple product (one frame).
    """
    legs, n_avg = geo["legs"], cell["n_average"]
    w = weights(geo, cell["noisy_station"])
    r, s = noise_levels(w, legs, cell["phase_error"], cell["amplitude_error"], n_avg)
    shape = (n_avg, vis.size)
    observed = vis * (np.exp(1j * s * w * rng.standard_normal(shape))
                      + r * w * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)))
    b = np.mean(observed[:, legs[0]] * observed[:, legs[1]] * np.conj(observed[:, legs[2]]), axis=0)

    true_amp = np.abs(vis[legs[0]] * vis[legs[1]] * vis[legs[2]])
    var = additive_variance(r, w, legs, n_avg)
    out = {
        "t3amp": np.abs(b),
        "d_t3amp": true_amp * np.sqrt(var),
        "t3phi": np.angle(b),
        "d_t3phi": np.sqrt(var + s**2 * np.sum(w[legs] ** 2, axis=0)),
    }
    out["d_v2"] = np.full(vis.size, float(cell["v2_error"] or 1.0))
    out["v2"] = np.abs(vis) ** 2 + out["d_v2"] * rng.standard_normal(vis.size)
    if cell.get("v2_same_frames"):  # debiased power of the same noisy visibilities, and its true standard deviation
        noise = 2.0 * (r * w * np.abs(vis)) ** 2
        out["v2"] = np.abs(observed[0]) ** 2 - noise
        out["d_v2"] = np.sqrt(2.0 * np.abs(vis) ** 2 * noise + noise**2)
    return out


def debiased(t3amp, d_t3amp):
    """T3AMP less its noise bias: the noise across the phase lengthens the modulus by variance / (2 T3AMP) on average."""
    return t3amp - d_t3amp**2 / (2.0 * t3amp)


def accepted(data, min_snr):
    """The triangles virgil's documented limits accept: T3AMP / T3AMPERR >= min_snr and T3PHIERR <= 1 / min_snr."""
    return (data["t3amp"] >= min_snr * data["d_t3amp"]) & (data["d_t3phi"] * min_snr <= 1.0)


def tangent_offset(data):
    """Q: the expected misfit of the elliptical noise model at the truth, in standard deviations, from quoted errors alone.

    The model replaces the arc of constant |B| by its tangent. To second order the radial residual then has mean
    -|B| (phi^2 + rho^2) / 2, where phi is the phase error and rho = T3AMPERR / T3AMP the additive part of it (the arc gives
    phi^2 / 2; the noise bias of |B| gives rho^2 / 2). In units of T3AMPERR that is q = (phi^2 + rho^2) / (2 rho) per
    triangle, and Q = sqrt(sum q^2): it grows as the square root of the number of triangles, while the error bars shrink.
    """
    phi, rho = data["d_t3phi"], data["d_t3amp"] / data["t3amp"]
    return float(np.sqrt(np.sum(((phi**2 + rho**2) / (2.0 * rho)) ** 2)))
