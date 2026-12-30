"""Data simulators of the end-to-end tests ``binary_pipeline``, ``star_pipeline`` and ``gaussian_field``.

Written from the criteria files ``design/e2e/<family>.yml`` (drafts of 2026-12-25) and textbook definitions, without
reading or importing virgil. The only shared code is ``crosscheck.noise_imaging.covariance``, which the
``gaussian_field`` criteria name.

``simulate(family, arm, case, trial_seed)`` returns ``(truth, bytes of an OIFITS 2 file)``. The stream is
``default_rng([seed, stream, arm index, case])``, the keys of the sealed harness (stream 1 scored, 2 trial), and a
registered seed is refused without ``scored=True`` (``draw``, which takes the generator, lets the trial stream through,
as the harness's trial runs use the registered seed on it). ``plant(name, results, family=...)`` plants one of the criteria's
faults in the fits' outputs.

Conventions:

* Geometry (Thompson, Moran & Swenson 2017, eqs. 4.1-4.4): u East, v North, baseline ``x_j - x_i`` for stations
  ``i < j``. Position angles are East of North.
* ``V(u, v) = sum_k w_k exp(-2 pi i (u dra_k + v ddec_k) / lambda)`` (OIFITS; Pauls et al. 2005), dra towards East.
* Binary flux ratio is companion over primary; the primary is at the origin.
* V2 is ``|V|^2`` plus Gaussian noise, not debiased. A gain multiplies ``|V_ij|`` by ``exp(g_i + g_j)``, one ``g``
  per telescope and frame, the same in every channel; it cancels in closure phase.
* Closure noise: an independent phase of ``sigma / sqrt(3)`` per baseline, frame and channel, so the four closure
  phases have covariance ``sigma^2 T T^T / 3``.
* Triangle ``(a, b, c)``: ``(u1, v1)`` is ab, ``(u2, v2)`` is bc, ``T3PHI = arg V_ab V_bc conj(V_ac)``.
* Images: row 0 is North, column 0 is East, pixels are points at their centres (no pixel response).
"""

import copy
import functools
import io
from itertools import combinations

import numpy as np
from astropy import units
from astropy.coordinates import EarthLocation
from astropy.io import fits
from astropy.time import Time
from scipy.special import j1, jv

from . import noise_imaging

MAS = np.pi / 180.0 / 3600.0e3  # radians per milliarcsecond

REGISTERED_SEEDS = {"binary_pipeline": 2026122501, "star_pipeline": 2026122504, "gaussian_field": 2026122502}
STREAMS = {"scored": 1, "trial": 2}
# In the order of the criteria's ``arms``.
ARMS = {"binary_pipeline": ("matched", "realistic"), "star_pipeline": ("matched_uniform", "realistic"),
        "gaussian_field": ("matched", "realistic")}

# The four VLT Unit Telescopes: (East, North, Up) in metres (VLTI station table); Paranal.
STATIONS_ENU = np.array([[-9.925, -20.335, 0.0], [14.887, 30.502, 0.0], [44.915, 66.183, 0.0], [103.306, 43.999, 0.0]])
LATITUDE_DEG, LONGITUDE_DEG, HEIGHT_M = -24.6276, -70.4045, 2635.0
DEC_DEG = -50.0
HOUR_ANGLES_H = {"binary_pipeline": (-3.0, 3.0, 5.0), "star_pipeline": (-3.0, 3.0, 5.0),
                 "gaussian_field": (-4.0, -2.5, -1.0, 1.0, 2.5, 4.0)}
# OIFITS stores EFF_WAVE in single precision: simulate at the stored values.
WAVELENGTHS_M = np.linspace(1.5e-6, 2.4e-6, 6).astype(np.float32).astype(float)

SIGMA_V2 = 0.02
SIGMA_CP_DEG = 1.0
GAIN_SIGMA = 0.01  # on |V|, per telescope and frame, realistic arms only

BASELINES = list(combinations(range(4), 2))
TRIANGLES = list(combinations(range(4), 3))
LEGS = [[BASELINES.index(p) for p in ((a, b), (b, c), (a, c))] for a, b, c in TRIANGLES]

# binary
FLUX_PRIOR = (1e-5, 1.0)
REALISTIC_SEP_MAS = (2.4, 17.8)
REALISTIC_FLUX = (0.02, 0.5)
# star
MATCHED_DIAM_MAS = (0.59, 2.78)
REALISTIC_DIAM_MAS = (1.17, 2.78)
REALISTIC_Q1 = (0.03, 0.25)
REALISTIC_Q2 = (0.2, 0.5)
# gaussian_field
IMAGE = {"shape": (16, 16), "pixel_scale_mas": 1.0, "template_gaussian_fwhm_mas": 6.0, "mean_floor": 0.001,
         "field_sigma": 1.0, "length_mas": 2.0, "order": 2}
ENV_FLUX = 0.5  # image flux over star flux
CENTRAL_RADIUS_MAS = 2.6


# ------------------------------------------------------------------------------------------------------- geometry


def geometry(family):
    """``u, v`` in metres, shape (frame, baseline), and the wavelengths in metres."""
    b = np.array([STATIONS_ENU[j] - STATIONS_ENU[i] for i, j in BASELINES])
    east, north, up = b.T
    lat, dec = np.deg2rad(LATITUDE_DEG), np.deg2rad(DEC_DEG)
    x = -np.sin(lat) * north + np.cos(lat) * up
    y = east
    z = np.cos(lat) * north + np.sin(lat) * up
    h = np.deg2rad(15.0 * np.asarray(HOUR_ANGLES_H[family]))[:, None]
    u = np.sin(h) * x + np.cos(h) * y
    v = -np.sin(dec) * np.cos(h) * x + np.sin(dec) * np.sin(h) * y + np.cos(dec) * z
    return u, v, WAVELENGTHS_M.copy()


def box_half_width_mas(family="binary_pipeline"):
    """The coarsest fringe spacing of the data, lambda_max / B_min (22.3 mas in the binary criteria)."""
    u, v, wavel = geometry(family)
    return float(wavel.max() / np.hypot(u, v).min() / MAS)


# --------------------------------------------------------------------------------------------------- visibilities


def _frequencies(u, v, wavel):
    """Cycles per mas East and North, shape ``u.shape + (n_wavelength,)``."""
    wavel = np.asarray(wavel, float)
    return np.asarray(u, float)[..., None] / wavel * MAS, np.asarray(v, float)[..., None] / wavel * MAS


def vis_binary(u, v, wavel, dra, ddec, flux):
    fu, fv = _frequencies(u, v, wavel)
    return (1.0 + flux * np.exp(-2j * np.pi * (fu * dra + fv * ddec))) / (1.0 + flux)


def vis_uniform_disk(u, v, wavel, diam):
    x = np.pi * diam * np.hypot(*_frequencies(u, v, wavel))
    return (2.0 * j1(x) / x).astype(complex)


def quadratic_from_kipping(q1, q2):
    """``u1, u2`` of ``I(mu) / I(1) = 1 - u1 (1 - mu) - u2 (1 - mu)^2`` (Kipping 2013, eqs. 15 and 16)."""
    return 2.0 * np.sqrt(q1) * q2, np.sqrt(q1) * (1.0 - 2.0 * q2)


def vis_limb_darkened(u, v, wavel, diam, u1, u2):
    """Quadratic law in closed form. With ``I = c0 + c1 mu + c2 mu^2`` each power transforms to a Bessel function
    (Sonine's integral): ``int_0^1 mu^k J0(x r) r dr = 2^(k/2) Gamma(k/2 + 1) J_(k/2+1)(x) / x^(k/2+1)``."""
    x = np.pi * diam * np.hypot(*_frequencies(u, v, wavel))
    c0, c1, c2 = 1.0 - u1 - u2, u1 + 2.0 * u2, -u2
    top = c0 * j1(x) / x + c1 * np.sqrt(np.pi / 2.0) * jv(1.5, x) / x**1.5 + c2 * 2.0 * jv(2, x) / x**2
    return (top / (c0 / 2.0 + c1 / 3.0 + c2 / 4.0)).astype(complex)


def pixel_positions(shape=IMAGE["shape"], scale=IMAGE["pixel_scale_mas"]):
    """East and North offsets (mas) of the pixel centres, each of shape ``shape``."""
    n, m = shape
    north, east = np.meshgrid(((n - 1) / 2.0 - np.arange(n)) * scale, ((m - 1) / 2.0 - np.arange(m)) * scale,
                              indexing="ij")
    return east, north


def vis_star_image(u, v, wavel, image, env_flux=ENV_FLUX):
    """A point of flux 1 at the origin plus ``image`` (any normalisation) of total flux ``env_flux``."""
    fu, fv = _frequencies(u, v, wavel)
    east, north = pixel_positions(np.shape(image))
    weight = np.ravel(image) / np.sum(image)
    env = np.exp(-2j * np.pi * (fu[..., None] * east.ravel() + fv[..., None] * north.ravel())) @ weight
    return (1.0 + env_flux * env) / (1.0 + env_flux)


# ------------------------------------------------------------------------------------- the Gaussian-field images


@functools.lru_cache(maxsize=1)
def _field_root():
    """The symmetric square root of the field's covariance."""
    cov = noise_imaging.covariance(IMAGE)
    lam, vec = np.linalg.eigh(cov)
    return (vec * np.sqrt(np.where(lam > 1e-12 * lam.max(), lam, 0.0))) @ vec.T  # the constant mode is zero


def images_from_latents(xi):
    """Pixel flux fractions ``(mu / max mu + floor) exp(eta)``, ``eta = C^(1/2) xi``; ``xi`` is (..., 256)."""
    east, north = pixel_positions()
    mu = np.exp(-4.0 * np.log(2.0) * (east**2 + north**2) / IMAGE["template_gaussian_fwhm_mas"] ** 2)
    eta = np.asarray(xi) @ _field_root()
    b = (mu / mu.max() + IMAGE["mean_floor"]).ravel() * np.exp(eta)
    return (b / b.sum(axis=-1, keepdims=True)).reshape(np.shape(xi)[:-1] + IMAGE["shape"])


def image_parameters(image):
    """The three scored flux fractions of one image or a stack of images."""
    image = np.asarray(image)
    total = image.sum(axis=(-2, -1))
    n, m = image.shape[-2:]
    east, north = pixel_positions((n, m))
    central = np.hypot(east, north) <= CENTRAL_RADIUS_MAS
    return {
        "east_minus_west": (image[..., :, : m // 2].sum(axis=(-2, -1)) - image[..., :, m // 2:].sum(axis=(-2, -1))) / total,
        "north_minus_south": (image[..., : n // 2, :].sum(axis=(-2, -1)) - image[..., n // 2:, :].sum(axis=(-2, -1))) / total,
        "central_2p6_mas": (image * central).sum(axis=(-2, -1)) / total,
    }


# --------------------------------------------------------------------------------------------------------- truths


def _log_uniform(rng, bounds, size=None):
    return np.exp(rng.uniform(np.log(bounds[0]), np.log(bounds[1]), size))


def _binary_scene(arm, rng):
    if arm == "matched":
        half = box_half_width_mas("binary_pipeline")
        dra, ddec = rng.uniform(-half, half, 2)
        flux = _log_uniform(rng, FLUX_PRIOR)
        sep, pa = np.hypot(dra, ddec), np.rad2deg(np.arctan2(dra, ddec)) % 360.0
    else:
        sep, pa = rng.uniform(*REALISTIC_SEP_MAS), rng.uniform(0.0, 360.0)
        dra, ddec = sep * np.sin(np.deg2rad(pa)), sep * np.cos(np.deg2rad(pa))
        flux = _log_uniform(rng, REALISTIC_FLUX)
    truth = {"dra": float(dra), "ddec": float(ddec), "ln_flux": float(np.log(flux)), "flux": float(flux),
             "sep_mas": float(sep), "pa_deg": float(pa)}
    return truth, functools.partial(vis_binary, dra=dra, ddec=ddec, flux=flux)


def _star_scene(arm, rng):
    if arm == "matched_uniform":
        diam = _log_uniform(rng, MATCHED_DIAM_MAS)
        truth = {"ln_diam_uniform": float(np.log(diam)), "diam_mas": float(diam)}
        return truth, functools.partial(vis_uniform_disk, diam=diam)
    diam = _log_uniform(rng, REALISTIC_DIAM_MAS)
    q1, q2 = rng.uniform(*REALISTIC_Q1), rng.uniform(*REALISTIC_Q2)
    u1, u2 = quadratic_from_kipping(q1, q2)
    # ln_diam_uniform here is the logarithm of the true (limb-darkened) diameter, not of a uniform-disk equivalent
    truth = {"ln_diam_uniform": float(np.log(diam)), "diam_mas": float(diam), "q1": float(q1), "q2": float(q2)}
    return truth, functools.partial(vis_limb_darkened, diam=diam, u1=u1, u2=u2)


def _field_scene(arm, rng):
    image = images_from_latents(rng.standard_normal(int(np.prod(IMAGE["shape"]))))
    truth = {name: float(value) for name, value in image_parameters(image).items()}
    truth["image"] = image.tolist()
    return truth, functools.partial(vis_star_image, image=image)


SCENES = {"binary_pipeline": _binary_scene, "star_pipeline": _star_scene, "gaussian_field": _field_scene}


# ----------------------------------------------------------------------------------------------- noise and files


def observe(vis, gains=None, rng=None):
    """V2 and closure phases (degrees) of ``vis`` (frame, baseline, wavelength).

    ``gains`` is ``g`` (frame, telescope) on the logarithm of ``|V|``; noise is added only with ``rng``."""
    if gains is not None:
        vis = vis * np.exp(np.stack([gains[:, i] + gains[:, j] for i, j in BASELINES], axis=1))[..., None]
    v2 = np.abs(vis) ** 2
    phase = np.zeros(vis.shape)
    if rng is not None:
        v2 = v2 + SIGMA_V2 * rng.standard_normal(vis.shape)
        phase = np.deg2rad(SIGMA_CP_DEG) / np.sqrt(3.0) * rng.standard_normal(vis.shape)
    noisy = vis * np.exp(1j * phase)
    t3 = np.stack([noisy[:, ab] * noisy[:, bc] * np.conj(noisy[:, ac]) for ab, bc, ac in LEGS], axis=1)
    return v2, np.rad2deg(np.angle(t3))


def draw(family, arm, rng, noise=True, *, scored=False):
    """``(truth, data)`` of one case from ``rng``. With ``noise=False`` the same truth and gains without the noise.

    A generator seeded with a registered seed is refused unless ``scored=True`` or its key is on the trial stream."""
    key = np.ravel(np.asarray(rng.bit_generator.seed_seq.entropy, dtype=object)).tolist()
    if not scored and key[0] in REGISTERED_SEEDS.values() and key[1:2] != [STREAMS["trial"]]:
        raise ValueError(f"{key[0]} is a registered seed: pass scored=True for the scored run, else a trial seed")
    if arm not in ARMS[family]:
        raise ValueError(f"{family} has no arm {arm!r}")
    truth, vis_fn = SCENES[family](arm, rng)
    u, v, wavel = geometry(family)
    vis = vis_fn(u, v, wavel)
    gains = GAIN_SIGMA * rng.standard_normal((len(u), 4)) if arm == "realistic" else None
    v2, cp = observe(vis, gains, rng if noise else None)
    return truth, {"u": u, "v": v, "wavel": wavel, "vis": vis, "gains": gains, "v2": v2, "cp": cp,
                   "hour_angles_h": np.asarray(HOUR_ANGLES_H[family])}


def to_oifits(data):
    """The bytes of an OIFITS 2 file (Duvert, Young & Hummel 2017, A&A 597, A8) of ``data``.

    Nothing in it depends on anything but the geometry and the V2 and closure-phase values. T3AMP is not simulated
    and is null (NaN)."""
    u, v, wavel = data["u"], data["v"], data["wavel"]
    n_frame, n_wl = u.shape[0], wavel.size
    mjd = 60000.5 + np.asarray(data["hour_angles_h"]) / 24.0
    date_obs = Time(mjd.min(), format="mjd").isot[:10]
    arrname, insname = "VLTI", "SIMSPEC"
    fmt = f"{n_wl}D"

    def col(name, form, array, unit=None):
        return fits.Column(name=name, format=form, array=array, unit=unit)

    def table(name, columns, **header):
        hdu = fits.BinTableHDU.from_columns(columns, name=name)
        hdu.header["OI_REVN"] = 2
        for key, value in header.items():
            hdu.header[key.replace("_OBS", "-OBS")] = value
        return hdu

    primary = fits.PrimaryHDU()
    for key, value in (("CONTENT", "OIFITS2"), ("ORIGIN", "SIM"), ("DATE", "2000-01-01"), ("DATE-OBS", date_obs),
                       ("TELESCOP", arrname), ("INSTRUME", insname), ("OBSERVER", "SIM"), ("OBJECT", "SIM"),
                       ("INSMODE", "SIM")):
        primary.header[key] = value

    zero = np.array([0.0])
    target = table("OI_TARGET", [
        col("TARGET_ID", "I", [1]), col("TARGET", "16A", ["SIM"]), col("RAEP0", "D", zero, "deg"),
        col("DECEP0", "D", [DEC_DEG], "deg"), col("EQUINOX", "E", [2000.0], "yr"), col("RA_ERR", "D", zero, "deg"),
        col("DEC_ERR", "D", zero, "deg"), col("SYSVEL", "D", zero, "m/s"), col("VELTYP", "8A", ["LSR"]),
        col("VELDEF", "8A", ["OPTICAL"]), col("PMRA", "D", zero, "deg/yr"), col("PMDEC", "D", zero, "deg/yr"),
        col("PMRA_ERR", "D", zero, "deg/yr"), col("PMDEC_ERR", "D", zero, "deg/yr"), col("PARALLAX", "E", zero, "deg"),
        col("PARA_ERR", "E", zero, "deg"), col("SPECTYP", "16A", ["UNKNOWN"]),
    ])

    lon, lat = np.deg2rad(LONGITUDE_DEG), np.deg2rad(LATITUDE_DEG)
    enu_to_ecef = np.array([[-np.sin(lon), -np.sin(lat) * np.cos(lon), np.cos(lat) * np.cos(lon)],
                            [np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat) * np.sin(lon)],
                            [0.0, np.cos(lat), np.sin(lat)]])
    centre = EarthLocation.from_geodetic(LONGITUDE_DEG * units.deg, LATITUDE_DEG * units.deg, HEIGHT_M * units.m)
    names = ["UT1", "UT2", "UT3", "UT4"]
    array = table("OI_ARRAY", [
        col("TEL_NAME", "16A", names), col("STA_NAME", "16A", ["U1", "U2", "U3", "U4"]),
        col("STA_INDEX", "I", np.arange(1, 5)), col("DIAMETER", "E", np.full(4, 8.2), "m"),
        col("STAXYZ", "3D", STATIONS_ENU @ enu_to_ecef.T, "m"), col("FOV", "D", np.full(4, 0.06), "arcsec"),
        col("FOVTYPE", "6A", ["FWHM"] * 4),
    ], ARRNAME=arrname, FRAME="GEOCENTRIC", ARRAYX=centre.x.to_value(units.m), ARRAYY=centre.y.to_value(units.m),
        ARRAYZ=centre.z.to_value(units.m))

    # the simulation is monochromatic: a nominal, negligible bandwidth, so that nothing smears
    wave = table("OI_WAVELENGTH", [col("EFF_WAVE", "E", wavel, "m"), col("EFF_BAND", "E", np.full(n_wl, 1e-9), "m")],
                 INSNAME=insname)

    def common(n_row):
        times = np.repeat(mjd, n_row)
        return [col("TARGET_ID", "I", np.ones(times.size, int)), col("TIME", "D", np.zeros(times.size), "s"),
                col("MJD", "D", times, "day"), col("INT_TIME", "D", np.ones(times.size), "s")]

    def per_row(x):
        return np.asarray(x).reshape(-1, n_wl)

    n_vis = n_frame * len(BASELINES)
    vis2 = table("OI_VIS2", common(len(BASELINES)) + [
        col("VIS2DATA", fmt, per_row(data["v2"])), col("VIS2ERR", fmt, np.full((n_vis, n_wl), SIGMA_V2)),
        col("UCOORD", "D", u.ravel(), "m"), col("VCOORD", "D", v.ravel(), "m"),
        col("STA_INDEX", "2I", np.tile(BASELINES, (n_frame, 1)) + 1),
        col("FLAG", f"{n_wl}L", np.zeros((n_vis, n_wl), bool)),
    ], ARRNAME=arrname, INSNAME=insname, DATE_OBS=date_obs)

    n_t3 = n_frame * len(TRIANGLES)
    ab, bc = [legs[0] for legs in LEGS], [legs[1] for legs in LEGS]
    null = np.full((n_t3, n_wl), np.nan)
    t3 = table("OI_T3", common(len(TRIANGLES)) + [
        col("T3AMP", fmt, null), col("T3AMPERR", fmt, null),
        col("T3PHI", fmt, per_row(data["cp"]), "deg"),
        col("T3PHIERR", fmt, np.full((n_t3, n_wl), SIGMA_CP_DEG), "deg"),
        col("U1COORD", "D", u[:, ab].ravel(), "m"), col("V1COORD", "D", v[:, ab].ravel(), "m"),
        col("U2COORD", "D", u[:, bc].ravel(), "m"), col("V2COORD", "D", v[:, bc].ravel(), "m"),
        col("STA_INDEX", "3I", np.tile(TRIANGLES, (n_frame, 1)) + 1),
        col("FLAG", f"{n_wl}L", np.zeros((n_t3, n_wl), bool)),
    ], ARRNAME=arrname, INSNAME=insname, DATE_OBS=date_obs)

    out = io.BytesIO()
    fits.HDUList([primary, target, array, wave, vis2, t3]).writeto(out)
    return out.getvalue()


def simulate(family, arm, case, trial_seed, *, scored=False):
    """``(truth, OIFITS bytes)`` of case ``case`` of ``arm``.

    A registered seed is refused unless ``scored=True``, which takes that family's registered seed and no other."""
    if scored:
        if trial_seed != REGISTERED_SEEDS[family]:
            raise ValueError("a scored case takes the family's registered seed")
    elif trial_seed in REGISTERED_SEEDS.values():
        raise ValueError(f"{trial_seed} is a registered, scored seed: pass scored=True for the scored run, else a trial seed")
    key = [trial_seed, STREAMS["scored" if scored else "trial"], ARMS[family].index(arm), case]
    truth, data = draw(family, arm, np.random.default_rng(key), scored=scored)
    return truth, to_oifits(data)


# ------------------------------------------------------------------------------------------------- planted faults

FAULTS = {"binary_pipeline": ("small_bars", "east_flipped", "shuffled", "always_flagged", "prior_only"),
          "star_pipeline": ("small_bars", "diameter_off", "shuffled", "always_flagged", "prior_only"),
          "gaussian_field": ("small_bars", "east_flipped", "shuffled", "prior_only")}
EAST_PARAMETER = {"binary_pipeline": "dra", "gaussian_field": "east_minus_west"}
SHRINK = 1.5
DIAMETER_FACTOR = 1.2
PLANTED_FLAG = "detection"  # one of the flags that count in binary_pipeline


def prior_draws(family, n, rng):
    """``n`` draws of the scored parameters from their prior (for the star, the matched arm's)."""
    if family == "binary_pipeline":
        half = box_half_width_mas("binary_pipeline")
        return {"dra": rng.uniform(-half, half, n), "ddec": rng.uniform(-half, half, n),
                "ln_flux": rng.uniform(*np.log(FLUX_PRIOR), n)}
    if family == "star_pipeline":
        return {"ln_diam_uniform": rng.uniform(*np.log(MATCHED_DIAM_MAS), n)}
    return image_parameters(images_from_latents(rng.standard_normal((n, int(np.prod(IMAGE["shape"]))))))


def plant(name, results, *, family, rng=None):
    """A damaged copy of ``results``, ``{case id: {"draws": {parameter: [..]}, "flags": [..], ...}}``.

    Case ids are ``<arm>-<number>``. A failed case (no ``draws``) is left as it is. ``diameter_off`` also scales the
    reported diameter ``diam_mas`` if a result has one. The harness reads ``flags`` only when a result has no
    ``diagnostics.checks``, so ``always_flagged`` and ``prior_only`` write both."""
    if name not in FAULTS[family]:
        raise ValueError(f"{family} has no planted fault {name!r}")
    rng = np.random.default_rng(0) if rng is None else rng
    out = copy.deepcopy(results)
    good = [case for case, result in out.items() if "draws" in result]
    if name == "shuffled":  # every case of an arm gets another case's outputs (a single cycle: no fixed points)
        for arm in sorted({case.rsplit("-", 1)[0] for case in good}):
            ids = sorted(case for case in good if case.rsplit("-", 1)[0] == arm)
            order = [ids[i] for i in rng.permutation(len(ids))]
            for k, case in enumerate(order):
                out[case] = copy.deepcopy(results[order[k - 1]])
        return out
    for case in good:
        result = out[case]
        draws = {key: np.asarray(value, float) for key, value in result["draws"].items()}
        if name == "small_bars":
            draws = {key: d.mean() + (d - d.mean()) / SHRINK for key, d in draws.items()}
        elif name == "east_flipped":
            draws[EAST_PARAMETER[family]] = -draws[EAST_PARAMETER[family]]
        elif name == "diameter_off":
            draws["ln_diam_uniform"] = draws["ln_diam_uniform"] + np.log(DIAMETER_FACTOR)
            if "diam_mas" in result:
                result["diam_mas"] = result["diam_mas"] * DIAMETER_FACTOR
        elif name == "always_flagged":
            result["flags"] = [*result.get("flags", []), PLANTED_FLAG]
            result.setdefault("diagnostics", {}).setdefault("checks", {})[PLANTED_FLAG] = "fail"
        elif name == "prior_only":
            prior = prior_draws(family, len(next(iter(draws.values()))), rng)
            draws = {key: prior[key] for key in draws}
            result["flags"] = []
            checks = result.get("diagnostics", {}).get("checks", {})
            checks.update(dict.fromkeys(checks, "pass"))
        result["draws"] = {key: d.tolist() for key, d in draws.items()}
    return out
