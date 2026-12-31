"""Simulated triple products for the coverage study of virgil's OI_T3 likelihoods (``design/triple_amplitude_coverage.yml``).

Noise is put on the complex visibilities, and the triple products are then multiplied out and averaged; nothing is drawn
from a covariance that virgil fits. With ``V0`` the rms visibility of the source and ``w`` the noise weight of a baseline,

    V_obs = V exp(i s e) + r w V0 (a + i c),     e, a, c ~ N(0, 1), independent per baseline, channel and short frame,

``r`` the additive (photon or detector) noise per real part and ``s`` a phase jitter. The additive noise does not depend on
the visibility of its own baseline, so triangles near a null are faint. The bispectrum is the mean over ``n_average`` short
frames of V_ab V_bc V*_ac, divided by the known coherence loss exp(-3 s^2 / 2). Station phases cancel in it and are left out.
Each averaged bispectrum may then be rotated by a random calibration phase, and T3AMP of each exposure is multiplied by a
calibration factor.

Quoted errors are the true scatter, measured on separate draws (``reference_errors``): a perfect error estimate. Or, as in
real files, they are estimated from the short frames that are averaged (``estimated_errors``).

Geometry: ``crosscheck.array``; stations: ``crosscheck.orbit_population``; sources: ``crosscheck.sky``.
"""

import numpy as np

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
    """Additive-noise weight of each sample: 1, or ``noisy_station`` on the baselines of the first telescope."""
    return np.where((geo["pairs"] == 0).any(axis=1), float(noisy_station), 1.0)


def triple(vis, legs):
    return vis[..., legs[0]] * vis[..., legs[1]] * np.conj(vis[..., legs[2]])


def short_frames(rng, vis, geo, cell):
    """Calibrated complex bispectra (short frame, triangle), the rotation of their average included."""
    r, s, n_average = (cell["noise"][k] for k in ("additive", "jitter_rad", "n_average"))
    shape = (n_average, vis.size)
    noise = r * weights(geo, cell["noisy_station"]) * np.sqrt(np.mean(np.abs(vis) ** 2))
    observed = vis * np.exp(1j * s * rng.standard_normal(shape)) if s else vis
    observed = observed + noise * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    b = triple(observed, geo["legs"]) * np.exp(1.5 * s**2)
    return b * np.exp(1j * cell["rotation_rad"] * rng.standard_normal(b.shape[1])) if cell["rotation_rad"] else b


def bispectra(rng, vis, geo, cell):
    """One averaged, calibrated complex bispectrum per triangle, frame and channel."""
    return short_frames(rng, vis, geo, cell).mean(axis=0)


def estimated_errors(b):
    """T3AMPERR and T3PHIERR (rad) as a pipeline gets them from the short frames it averages: the standard errors of the mean along
    and across its own phase, the second over its own modulus. They follow the noise of the data."""
    mean = b.mean(axis=0)
    turned = b * np.exp(-1j * np.angle(mean))
    along, across = (x.std(axis=0, ddof=1) / np.sqrt(len(b)) for x in (turned.real, turned.imag))
    return along, across / np.abs(mean)


def reference_errors(rng, vis, geo, cell, draws):
    """True scatter of T3AMP and T3PHI (rad). ``t3amperr`` of the cell says what T3AMPERR measures: the scatter of ``|B|``
    (``abs``) or that along the mean phase (``along``). Phases are taken about the true one."""
    true = triple(vis, geo["legs"])
    total, squares, phase2 = 0.0, 0.0, 0.0
    for _ in range(draws):
        turned = bispectra(rng, vis, geo, cell) * np.exp(-1j * np.angle(true))
        amplitude = np.abs(turned) if cell["t3amperr"] == "abs" else turned.real
        total, squares, phase2 = total + amplitude, squares + amplitude**2, phase2 + np.angle(turned) ** 2
    return np.sqrt((squares - total**2 / draws) / (draws - 1)), np.sqrt(phase2 / draws)


def draw(rng, vis, geo, cell, errors):
    """One dataset: T3AMP and T3PHI (rad), and the errors a file would quote: ``errors``, or estimates from the same short frames;
    too small by ``error_factor``."""
    frames = short_frames(rng, vis, geo, cell)
    b = frames.mean(axis=0)
    if cell["errors_from"] == "same_frames":
        errors = estimated_errors(frames)
    exposure = geo["frame"][geo["legs"][0]]
    factor = (1.0 + cell["scale_error"] * rng.standard_normal(exposure.max() + 1))[exposure]
    return {
        "t3amp": factor * np.abs(b),
        "d_t3amp": factor * errors[0] / cell["error_factor"],
        "t3phi": np.angle(b),
        "d_t3phi": errors[1] / cell["error_factor"],
    }
