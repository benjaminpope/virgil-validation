"""Five functions of virgil whose present tests would pass plausible mistakes: the Gauss-Newton mass matrix, writing an
``OIData`` to OIFITS, the Gaussian-process priors, resample-move and the numpyro model. Spec, with every expected value and
limit and its reason: design/trust_specs/tc16e_weak_nodes.md."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from astropy import units
from astropy.io import fits
from numpyro.infer.util import constrain_fn, log_density, potential_energy, unconstrain_fn
from scipy import special

from evidence.plugin import record
from virgil import fitting as vfit
from virgil import likelihood as vlike
from virgil import mode_search as vms
from virgil import models as vm
from virgil import oifits as voifits
from virgil.oidata import OIData

pytestmark = pytest.mark.x64

# crosscheck is imported inside the two functions that use it: evidence.plugin stamps every module-level import onto every
# check in the file (tests/test_via_references.py).

UTS = np.array([[-9.925, -20.335], [14.887, 30.502], [103.306, 43.999]])


# --------------------------------------------------------------------------- the binary and its data, our own code


def binary_vis(u, v, wl, dra, ddec, flux):
    from crosscheck import sky

    return (sky.vis_point(u, v, wl) + flux * sky.vis_point(u, v, wl, dra, ddec)) / (1 + flux)


def simulated_file(path, seed, hour_angles, sigma_v2, sigma_cp_deg):
    """A noisy OIFITS file of a binary with dra 3, ddec 2 mas and flux ratio 0.2, and its contents read with astropy."""
    from crosscheck import simulate

    simulate.observe(
        path,
        lambda u, v, w: binary_vis(u, v, w, 3.0, 2.0, 0.2),
        UTS,
        hour_angles_h=hour_angles,
        wavelengths=(1.9e-6, 2.3e-6),
        sigma_v2=sigma_v2,
        sigma_cp_deg=sigma_cp_deg,
        rng=np.random.default_rng(seed),
        phase_noise="triangle",
    )
    with fits.open(path) as h:
        wl = np.asarray(h["OI_WAVELENGTH"].data["EFF_WAVE"], float)[None, :]
        v2, t3 = h["OI_VIS2"].data, h["OI_T3"].data
        data = {
            "wl": wl,
            "u": np.array(v2["UCOORD"], float)[:, None],
            "v": np.array(v2["VCOORD"], float)[:, None],
            "v2": np.array(v2["VIS2DATA"], float).ravel(),
            "dv2": np.array(v2["VIS2ERR"], float).ravel(),
            "cp": np.deg2rad(np.array(t3["T3PHI"], float)).ravel(),
            "dcp": np.deg2rad(np.array(t3["T3PHIERR"], float)).ravel(),
            "tri": [np.array(t3[c], float)[:, None] for c in ("U1COORD", "V1COORD", "U2COORD", "V2COORD")],
        }
    return data


def binary_observables(data, p):
    """V² and closure phase (radians) of the binary at the samples of ``data``."""
    wl, scene = data["wl"], (p["dra"], p["ddec"], p["flux"])
    v2 = np.abs(binary_vis(data["u"], data["v"], wl, *scene)) ** 2
    u1, v1, u2, v2c = data["tri"]
    bispectrum = (
        binary_vis(u1, v1, wl, *scene)
        * binary_vis(u2, v2c, wl, *scene)
        * np.conj(binary_vis(u1 + u2, v1 + v2c, wl, *scene))
    )
    return v2.ravel(), np.angle(bispectrum).ravel()


def inflated(data, p, model_v2):
    """The errors with the error terms in ``p`` applied (docs/common_arguments.md, "noise")."""
    s_v2 = np.hypot(p.get("noise.vis_scale", 1.0) * data["dv2"], p.get("noise.vis_error_rel", 0.0) * model_v2)
    s_cp = np.hypot(p.get("noise.phi_scale", 1.0) * data["dcp"], p.get("noise.phi_error", 0.0))
    return s_v2, s_cp


# --------------------------------------------------------------------------- 1. gauss_newton_mass


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def to_x(spec, z):
    kind, a, b = spec
    if kind == "normal":
        return z
    if kind == "lognormal":
        return math.exp(z)
    return a + (b - a) * sigmoid(z)


def to_z(spec, x):
    kind, a, b = spec
    if kind == "normal":
        return x
    if kind == "lognormal":
        return math.log(x)
    t = (x - a) / (b - a)
    return math.log(t / (1.0 - t))


def prior_curvature(spec, z):
    """d²/dz² of -ln p(x(z)) - ln |dx/dz| (the table in the spec)."""
    kind, a, b = spec
    if kind in ("normal", "lognormal"):
        return 1.0 / b**2
    t = sigmoid(z)
    dt = t * (1.0 - t)
    jacobian = 2.0 * dt
    if kind == "uniform":
        return jacobian
    x = a + (b - a) * t
    return (b - a) * dt * (1.0 - 2.0 * t) / x - ((b - a) * dt / x) ** 2 + jacobian


DISTRIBUTIONS = {
    "normal": dist.Normal,
    "lognormal": dist.LogNormal,
    "uniform": dist.Uniform,
    "loguniform": dist.LogUniform,
}


def reference_covariance(datasets, specs, values, sites, *, through_scale=False, no_prior=()):
    """(J^T J + diag P)^-1 over ``sites``, with the rows of every dataset. ``through_scale`` differentiates the data rows through the error scale too, as
    the older reference does; ``no_prior`` names the coordinates whose P is left out."""
    z0 = np.array([to_z(specs[k], values[k]) for k in sites])

    def constrain(z):
        return {k: to_x(specs[k], float(x)) for k, x in zip(sites, z)}

    held = [inflated(d, constrain(z0), binary_observables(d, constrain(z0))[0]) for d in datasets]

    def rows(z):
        p = constrain(z)
        out = []
        for data, held_errors in zip(datasets, held):
            v2, cp = binary_observables(data, p)
            errors = inflated(data, p, v2)
            s_v2, s_cp = errors if through_scale else held_errors
            out += [(v2 - data["v2"]) / s_v2, 2.0 * np.sin((cp - data["cp"]) / 2.0) / s_cp]
            out += [math.sqrt(2.0) * np.log(e) for e in errors]
        return np.concatenate(out)

    h = 1e-6
    jac = np.column_stack([(rows(z0 + h * e) - rows(z0 - h * e)) / (2 * h) for e in np.eye(len(sites))])
    p = np.array([0.0 if k in no_prior else max(0.0, prior_curvature(specs[k], z)) for k, z in zip(sites, z0)])
    precision = jac.T @ jac + np.diag(p)
    return np.linalg.inv(precision), precision


def entry_errors(got, want):
    scale = np.sqrt(np.diag(want))
    return np.abs(got - want) / np.outer(scale, scale)


SCENE_PRIORS = {"dra": ("normal", 3.0, 0.5), "ddec": ("normal", 2.0, 0.5), "flux": ("uniform", 0.17, 0.23)}
SCENE_VALUES = {"dra": 3.03, "ddec": 1.98, "flux": 0.205}
# (seed, hour angles) of the simulated files; then the fitted error terms
ONE_NIGHT = [(5, [-3.0, -1.0, 1.0, 3.0])]
TWO_NIGHTS = ONE_NIGHT + [(6, [-2.0, 0.5, 2.5])]
MASS_CASES = {
    "scales": (
        ONE_NIGHT,
        {"noise.vis_scale": ("loguniform", 0.2, 5.0), "noise.phi_scale": ("lognormal", 0.0, 0.5)},
        {"noise.vis_scale": 1.2, "noise.phi_scale": 0.85},
    ),
    "added": (
        TWO_NIGHTS,
        {"noise.vis_error_rel": ("loguniform", 1e-3, 0.3), "noise.phi_error": ("loguniform", 1e-3, 0.3)},
        {"noise.vis_error_rel": 0.04, "noise.phi_error": 0.02},
    ),
}


@pytest.mark.validates("virgil.fitting.gauss_newton_mass", roots=["mathematics"], headline="max_entry_error")
@pytest.mark.parametrize("case", sorted(MASS_CASES))
def test_gauss_newton_mass_entry_by_entry(tmp_path, case):
    nights, noise_specs, noise_values = MASS_CASES[case]
    paths = [tmp_path / f"{seed}.fits" for seed, _ in nights]
    data = [simulated_file(path, seed, hours, 0.03, 3.0) for path, (seed, hours) in zip(paths, nights)]
    chi2, n_data = 0.0, 0
    for d in data:
        v2, cp = binary_observables(d, SCENE_VALUES)
        chi2 += np.sum(((v2 - d["v2"]) / d["dv2"]) ** 2) + np.sum(((cp - d["cp"]) / d["dcp"]) ** 2)
        n_data += v2.size + cp.size
    assert n_data == {"scales": 32, "added": 56}[case]
    assert 0.2 < chi2 / n_data < 3.0  # residuals of order 1 sigma, so that the references below differ

    specs = {**SCENE_PRIORS, **noise_specs}
    values = {**SCENE_VALUES, **noise_values}
    priors = {k: DISTRIBUTIONS[s[0]](s[1], s[2]) for k, s in SCENE_PRIORS.items()}
    noise = {k.removeprefix("noise."): DISTRIBUTIONS[s[0]](s[1], s[2]) for k, s in noise_specs.items()}
    oids = [OIData(str(path)) for path in paths]
    template = vm.BinaryModelCartesian(3.0, 2.0, 0.2)
    got = vfit.gauss_newton_mass(template, priors, oids if len(oids) > 1 else oids[0], values, noise=noise)

    ((sites, matrix),) = got["inverse_mass_matrix"].items()
    assert sorted(sites) == sorted(specs)
    assert [tuple(block) for block in got["dense_mass"]] == [tuple(sites)]
    assert "adapt_mass_matrix" in got and got["adapt_mass_matrix"] is False  # NUTS would otherwise replace the matrix
    assert got.flat_coordinates is False

    matrix = np.asarray(matrix)
    want, precision = reference_covariance(data, specs, values, sites)
    error = float(np.max(entry_errors(matrix, want)))
    record("max_entry_error", error)
    assert error <= 1e-6, entry_errors(matrix, want)
    scale = np.sqrt(np.diag(want))
    condition = np.linalg.cond(want / np.outer(scale, scale))
    assert got.condition == pytest.approx(condition, rel=1e-5)

    if case == "scales":  # the controls: the same limit sees each of these differences
        s = sites.index("noise.vis_scale")
        f = sites.index("flux")
        through, _ = reference_covariance(data, specs, values, sites, through_scale=True)
        record("through_scale_difference", float(entry_errors(through, want)[s, s]))
        assert entry_errors(through, want)[s, s] > 0.05
        no_jacobian, _ = reference_covariance(data, specs, values, sites, no_prior=("flux",))
        record("jacobian_difference", float(np.max(entry_errors(no_jacobian, want))))
        assert np.max(entry_errors(no_jacobian, want)) > 1e-4
        record("jacobian_share_of_flux_precision", float(prior_curvature(specs["flux"], to_z(specs["flux"], 0.205)) / precision[f, f]))


# --------------------------------------------------------------------------- 2. write_oifits from an OIData

WAVES = np.array([1.52e-6, 1.67e-6, 2.21e-6])
WIDTHS = np.array([3.0e-8, 5.0e-8, 9.0e-8])
MJDS = np.array([60123.1234567, 60125.7654321])
STATIONS = {11: (0.0, 0.0), 3: (31.7, 9.2), 8: (-12.4, 55.1), 6: (60.3, -23.8)}
PAIRS = [(11, 3), (11, 8), (11, 6), (3, 8), (3, 6), (8, 6)]
TRIANGLES = [(11, 3, 8), (11, 3, 6), (11, 8, 6), (3, 8, 6)]


def oidata_record(closure, seed=7):
    """A dictionary for ``OIData``: two frames of four stations, every number different."""
    rng = np.random.default_rng(seed)
    u, v, stations, mjd = [], [], [], []
    for mjd_k, angle in zip(MJDS, (0.0, 0.35)):
        c, s = math.cos(angle), math.sin(angle)
        for a, b in PAIRS:
            dx, dy = np.subtract(STATIONS[b], STATIONS[a])
            u.append(c * dx - s * dy)
            v.append(s * dx + c * dy)
            stations.append((a, b))
            mjd.append(mjd_k)
    n_b, n_w = len(u), WAVES.size
    record_ = {
        "u": np.array(u),
        "v": np.array(v),
        "wavel": WAVES,
        "bandwidth": WIDTHS,
        "vis": rng.uniform(0.05, 0.95, (n_b, n_w)),
        "d_vis": rng.uniform(0.005, 0.05, (n_b, n_w)),
        "mjd": np.array(mjd),
        "stations": np.array(stations),
        "v2_flag": True,
        "cp_flag": closure,
        "vis_flag": np.zeros((n_b, n_w), bool),
    }
    record_["vis_flag"][[1, 8, 8], [2, 0, 1]] = True
    n_phase = 2 * len(TRIANGLES) if closure else n_b
    record_["phi"] = np.deg2rad(rng.uniform(-150.0, 150.0, (n_phase, n_w)))
    record_["d_phi"] = np.deg2rad(rng.uniform(0.3, 6.0, (n_phase, n_w)))
    record_["phi_flag"] = np.zeros((n_phase, n_w), bool)
    record_["phi_flag"][[2, 5], [1, 2]] = True
    if closure:
        legs = [[], [], []]
        for frame in range(2):
            for a, b, c in TRIANGLES:
                for leg, pair in zip(legs, ((a, b), (b, c), (a, c))):
                    leg.append(frame * len(PAIRS) + PAIRS.index(pair))
        record_["i_cps1"], record_["i_cps2"], record_["i_cps3"] = (np.array(x) for x in legs)
    return record_


def table_rows(table, names):
    """``{(station indices, frame): row}`` of a data table, each key once; the frame is the nearer of the two times."""
    rows = {}
    for row in table:
        frame = int(np.argmin(np.abs(MJDS - row["MJD"])))
        assert abs(row["MJD"] - MJDS[frame]) < 1e-9, row["MJD"]
        key = (tuple(int(x) for x in row["STA_INDEX"]), frame)
        assert key not in rows, key
        rows[key] = row
    assert sorted(rows) == sorted((name, frame) for name in names for frame in (0, 1)), sorted(rows)
    return rows


def row_key(rec, b):
    return tuple(int(x) for x in rec["stations"][b]), int(np.argmin(np.abs(MJDS - rec["mjd"][b])))


def check_columns(row, flag, value, error, atol):
    """``value`` and ``error`` are (column name, values put in): flags as given, flagged values NaN, the rest equal."""
    np.testing.assert_array_equal(row["FLAG"], flag)
    name, want = value
    got = np.asarray(row[name], float)
    assert np.all(np.isnan(got[flag])), (name, got, flag)
    np.testing.assert_allclose(got[~flag], want[~flag], rtol=0, atol=atol, err_msg=name)
    name, want = error  # what a flagged sample's error holds is not documented
    np.testing.assert_allclose(np.asarray(row[name], float)[~flag], want[~flag], rtol=0, atol=atol, err_msg=name)


def check_baseline_table(table, rec, value, error, flags, atol):
    """OI_VIS2 or OI_VIS: coordinates, flags, values and errors, baseline by baseline."""
    rows = table_rows(table, PAIRS)
    for b in range(len(rec["u"])):
        row = rows[row_key(rec, b)]
        assert row["UCOORD"] == pytest.approx(rec["u"][b], abs=1e-9)
        assert row["VCOORD"] == pytest.approx(rec["v"][b], abs=1e-9)
        check_columns(row, flags[b], (value[0], value[1][b]), (error[0], error[1][b]), atol)


UNITS = {  # OIFITS2
    "OI_WAVELENGTH": {"EFF_WAVE": "m", "EFF_BAND": "m"},
    "OI_VIS2": {"UCOORD": "m", "VCOORD": "m", "MJD": "day", "TIME": "s"},
    "OI_VIS": {"UCOORD": "m", "VCOORD": "m", "MJD": "day", "TIME": "s", "VISPHI": "deg", "VISPHIERR": "deg"},
    "OI_T3": {
        **{name: "m" for name in ("U1COORD", "V1COORD", "U2COORD", "V2COORD")},
        **{"MJD": "day", "TIME": "s", "T3PHI": "deg", "T3PHIERR": "deg"},
    },
}


def check_units_and_links(h, phase_table):
    """Column units, and each data table's INSNAME, ARRNAME and TARGET_ID against the tables they name."""
    for extname in ("OI_WAVELENGTH", "OI_VIS2", phase_table):
        for name, unit in UNITS[extname].items():
            got = h[extname].columns[name].unit
            assert got is not None and units.Unit(got) == units.Unit(unit), (extname, name, got)  # "d" is FITS for day
    for extname in ("OI_VIS2", phase_table):
        assert h[extname].header["INSNAME"] == h["OI_WAVELENGTH"].header["INSNAME"], extname
        assert h[extname].header["ARRNAME"] == h["OI_ARRAY"].header["ARRNAME"], extname
        assert set(h[extname].data["TARGET_ID"]) <= set(h["OI_TARGET"].data["TARGET_ID"]), extname


@pytest.mark.validates("virgil.oifits.write_oifits", roots=["standards"])
@pytest.mark.parametrize("closure", [True, False], ids=["closure", "absolute"])
def test_write_oifits_oidata_read_with_astropy(tmp_path, closure):
    rec = oidata_record(closure)
    path = voifits.write_oifits(OIData(rec), tmp_path / "w.fits")
    phi, d_phi = np.rad2deg(rec["phi"]), np.rad2deg(rec["d_phi"])
    with fits.open(path) as h:
        wave = h["OI_WAVELENGTH"].data
        np.testing.assert_allclose(wave["EFF_WAVE"], WAVES, rtol=2e-7)  # float32 columns
        np.testing.assert_allclose(wave["EFF_BAND"], WIDTHS, rtol=2e-7)
        vis2 = ("VIS2DATA", rec["vis"]), ("VIS2ERR", rec["d_vis"]), rec["vis_flag"]
        check_baseline_table(h["OI_VIS2"].data, rec, *vis2, 1e-12)
        if closure:
            triangles = table_rows(h["OI_T3"].data, TRIANGLES)
            for t in range(len(rec["phi"])):
                frame, tri = divmod(t, len(TRIANGLES))
                row = triangles[(TRIANGLES[tri], frame)]
                ab, bc = rec["i_cps1"][t], rec["i_cps2"][t]
                for name, want in (
                    ("U1COORD", rec["u"][ab]),
                    ("V1COORD", rec["v"][ab]),
                    ("U2COORD", rec["u"][bc]),
                    ("V2COORD", rec["v"][bc]),
                ):
                    assert row[name] == pytest.approx(want, abs=1e-9), (name, TRIANGLES[tri], frame)
                check_columns(row, rec["phi_flag"][t], ("T3PHI", phi[t]), ("T3PHIERR", d_phi[t]), 1e-10)
        else:
            visphi = ("VISPHI", phi), ("VISPHIERR", d_phi), rec["phi_flag"]
            check_baseline_table(h["OI_VIS"].data, rec, *visphi, 1e-10)
        assert set(STATIONS) <= {int(x) for x in h["OI_ARRAY"].data["STA_INDEX"]}
        phase_table = "OI_T3" if closure else "OI_VIS"
        check_units_and_links(h, phase_table)
        assert "BANDEST" not in h["OI_WAVELENGTH"].header and "STAPLACE" not in h[0].header
        assert np.all(h["OI_VIS2"].data["TIME"] == 0) and np.all(h[phase_table].data["TIME"] == 0)


def frame_of(rows, stations, values, flags, column):
    """The input frame whose ``values`` (one row per entry of ``stations``, two frames) the rows of one TIME hold."""
    got = {tuple(int(x) for x in row["STA_INDEX"]): np.asarray(row[column], float) for row in rows}
    assert len(rows) == len(stations) and sorted(got) == sorted(stations), sorted(got)
    matches = []
    for frame in (0, 1):
        first = frame * len(stations)
        if all(
            np.allclose(got[key][~flags[first + i]], values[first + i][~flags[first + i]], rtol=0, atol=1e-10)
            for i, key in enumerate(stations)
        ):
            matches.append(frame)
    assert len(matches) == 1, (column, matches)
    return matches[0]


@pytest.mark.validates("virgil.oifits.write_oifits", roots=["self-consistency"])
@pytest.mark.parametrize("seconds_apart", [0.0, 3.0])
def test_write_oifits_keeps_frames_at_one_time_apart(tmp_path, seconds_apart):
    rec = oidata_record(True)
    mjds = [60123.5, 60123.5 + seconds_apart / 86400.0]
    rec["mjd"] = np.repeat(mjds, len(PAIRS))
    rec["frame"] = np.repeat([0, 1], len(PAIRS))
    with fits.open(voifits.write_oifits(OIData(rec), tmp_path / "w.fits")) as h:
        vis2, t3 = h["OI_VIS2"].data, h["OI_T3"].data
        times = np.unique(vis2["TIME"])
        assert times.size == 2 and times[1] - times[0] > 9.0, times
        np.testing.assert_array_equal(np.unique(t3["TIME"]), times)
        frames = []
        for time in times:
            baselines = [row for row in vis2 if row["TIME"] == time]
            triangles = [row for row in t3 if row["TIME"] == time]
            frame = frame_of(baselines, PAIRS, rec["vis"], rec["vis_flag"], "VIS2DATA")
            phi = np.rad2deg(rec["phi"])
            assert frame_of(triangles, TRIANGLES, phi, rec["phi_flag"], "T3PHI") == frame
            for row in baselines + triangles:
                assert abs(row["MJD"] - mjds[frame]) < 1e-9, (row["MJD"], mjds[frame])
            frames.append(frame)
        assert sorted(frames) == [0, 1]


@pytest.mark.validates("virgil.oifits.write_oifits", roots=["self-consistency"])
def test_write_oifits_overwrite(tmp_path):
    first, second = OIData(oidata_record(True, seed=1)), OIData(oidata_record(True, seed=2))
    path = tmp_path / "new" / "o.fits"
    voifits.write_oifits(first, path, overwrite=False)  # a new file, in a new directory
    before = path.read_bytes()
    try:
        voifits.write_oifits(second, path, overwrite=False)
        refused = False
    except OSError:
        refused = True
    assert path.read_bytes() == before, "overwrite=False changed the existing file"
    assert refused, "overwrite=False did not refuse an existing file"
    voifits.write_oifits(second, path)  # control: the default replaces it, and the files differ
    assert path.read_bytes() != before


# --------------------------------------------------------------------------- 3. gp_priors

BOUNDS = {"sigma": (0.07, 2.5), "ell": (0.6, 9.0), "ell_theta": (1.7, 31.0)}
LATENTS = [
    "disk.profile.z",
    "disk.harmonics.z",
    "disk.spectral_index.z",
    "outer.source.profile.base.z",
    "outer.source.harmonics.c.0.z",
    "outer.source.harmonics.s.0.z",
    "arm.profile.z",
    "arm.harmonics.re.0.z",
    "arm.harmonics.im.0.z",
]
# key -> which of the three bounds it takes
HYPERS = {
    "disk.profile.sigma": "sigma",
    "disk.profile.ell": "ell",
    "disk.harmonics.prior.sigma": "sigma",
    "disk.harmonics.prior.ell_r": "ell",
    "disk.harmonics.prior.ell_theta": "ell_theta",
    "disk.spectral_index.sigma": "sigma",
    "disk.spectral_index.ell": "ell",
    "outer.source.profile.base.sigma": "sigma",
    "outer.source.profile.base.ell": "ell",
    "outer.source.harmonics.c.0.sigma": "sigma",
    "outer.source.harmonics.c.0.ell": "ell",
    "outer.source.harmonics.s.0.sigma": "sigma",
    "outer.source.harmonics.s.0.ell": "ell",
    "arm.profile.sigma": "sigma",
    "arm.profile.ell": "ell",
    "arm.harmonics.re.0.sigma": "sigma",
    "arm.harmonics.re.0.ell": "ell",
    "arm.harmonics.im.0.sigma": "sigma",
    "arm.harmonics.im.0.ell": "ell",
}


def gp_scene():
    disk = vm.MultipoleDisk(
        vm.RadialGP(0.5, 12.0),
        harmonics=vm.Harmonics(degree=2, prior=vm.MultipoleKernel(ell_r=3.0, ell_theta=2.5, n=7)),
        spectral_index=vm.RadialGPFunction(n=6),
        wavel0=2.2e-6,
        n_r=20,
    )
    ring = vm.MultipoleDisk(
        vm.Gap(vm.RadialGP(1.0, 9.0), radius=5.0, sigma=0.8),
        harmonics=vm.Harmonics(c=vm.RadialGPFunction(n=5), s=vm.RadialGPFunction(n=4)),
        n_r=18,
    )
    arm = vm.MultipoleDisk(
        vm.RadialGP(1.0, 7.0),
        harmonics=vm.Harmonics(re=vm.RadialGPFunction(n=3), im=vm.RadialGPFunction(n=4)),
        n_r=16,
    )
    scene = vm.System(star=vm.PointSource(), disk=disk, outer=vm.Rotated(ring, 30.0), arm=arm)
    rng = np.random.default_rng(17)  # nonzero latents: a prior centred on the model's value is not Normal(0, 1)
    values = [jnp.asarray(rng.standard_normal(np.shape(scene.get(path)))) for path in LATENTS]
    return scene.set(LATENTS, values)


@pytest.mark.validates("virgil.models.gp_priors", roots=["mathematics"], headline="max_log_density_error")
def test_gp_priors_forms_and_bounds():
    scene = gp_scene()
    priors = vm.gp_priors(scene, **BOUNDS)
    assert sorted(priors) == sorted(LATENTS + list(HYPERS))

    worst = 0.0
    for key, which in HYPERS.items():
        scene.get(key)  # the path resolves
        lo, hi = BOUNDS[which]
        for x in (lo * (1 + 1e-6), 1.3 * lo, math.sqrt(lo * hi), 0.7 * hi, hi * (1 - 1e-6)):
            assert bool(priors[key].support(x)), (key, x)
            want = -math.log(x) - math.log(math.log(hi / lo))
            worst = max(worst, abs(float(priors[key].log_prob(x)) - want))
            assert worst <= 1e-12, (key, x, float(priors[key].log_prob(x)), want)
        for x in (lo / 10, lo * (1 - 1e-6), hi * (1 + 1e-6), 10 * hi):
            assert not bool(priors[key].support(x)), (key, x)
    record("max_log_density_error", worst)

    rng = np.random.default_rng(3)
    for key in LATENTS:
        shape = np.shape(scene.get(key))
        assert priors[key].batch_shape == () and priors[key].event_shape == shape, key  # one draw of the whole array
        for z in (np.zeros(shape), rng.normal(size=shape), np.full(shape, 30.0)):
            want = np.sum(-0.5 * z**2 - 0.5 * math.log(2 * math.pi))
            got = priors[key].log_prob(z)
            assert np.shape(got) == (), key
            assert float(got) == pytest.approx(want, rel=0, abs=1e-9 * max(1.0, abs(want))), key


@pytest.mark.validates("virgil.models.gp_priors", roots=["self-consistency"])
@pytest.mark.parametrize("given", [(), ("sigma",), ("ell",), ("ell_theta",)], ids=["none", "sigma", "ell", "ell_theta"])
def test_gp_priors_fixed_hyperparameters_are_left_out(given):
    priors = vm.gp_priors(gp_scene(), **{name: BOUNDS[name] for name in given})
    assert sorted(priors) == sorted(LATENTS + [key for key, which in HYPERS.items() if which in given])


BARE_KEYS = [
    "profile.z",
    "profile.sigma",
    "profile.ell",
    "harmonics.z",
    "harmonics.prior.sigma",
    "harmonics.prior.ell_r",
    "harmonics.prior.ell_theta",
    "spectral_index.z",
    "spectral_index.sigma",
    "spectral_index.ell",
]


@pytest.mark.validates("virgil.models.gp_priors", roots=["self-consistency"])
@pytest.mark.parametrize("rotated", [False, True], ids=["bare", "rotated"])
def test_gp_priors_of_a_disk_on_its_own(rotated):
    disk = vm.MultipoleDisk(
        vm.RadialGP(0.5, 12.0),
        harmonics=vm.Harmonics(degree=1, prior=vm.MultipoleKernel(ell_r=3.0, ell_theta=2.5, n=5)),
        spectral_index=vm.RadialGPFunction(n=4),
        wavel0=2.2e-6,
        n_r=16,
    )
    scene, prefix = (vm.Rotated(disk, 30.0), "source.") if rotated else (disk, "")
    priors = vm.gp_priors(scene, **BOUNDS)
    assert sorted(priors) == sorted(prefix + key for key in BARE_KEYS)
    for key in priors:
        scene.get(key)  # the path resolves


# --------------------------------------------------------------------------- 4. resample_move and Move


def evidence_of(x, log_w):
    return vms.Evidence(
        log_z=0.0,
        log_z_error=0.0,
        ess=1.0,
        x=jnp.asarray(x),
        log_w=np.asarray(log_w),
        at_floor=False,
        undersampled=False,
        n_inliers=0.0,
        n_nonfinite=0,
    )


def gaussian_target(x, theta):
    mean, precision = theta
    d = x - mean
    return -0.5 * d @ precision @ d


def counts_of(draws, points):
    """How many draws equal each point; every draw must be one of them."""
    distance = np.abs(np.asarray(draws)[:, None, :] - points[None, :, :]).max(axis=2)
    assert distance.min(axis=1).max() < 1e-12, "a draw is not one of the points"
    return np.bincount(distance.argmin(axis=1), minlength=len(points))


@pytest.mark.validates(
    "virgil.mode_search.resample_move", "virgil.mode_search.Move", roots=["mathematics"], headline="max_count_error"
)
def test_resample_move_counts_follow_the_weights():
    rng = np.random.default_rng(21)
    points = rng.normal(size=(40, 2))
    log_w = 3.0 * rng.standard_normal(40) + 700.0  # unnormalized, and too large to exponentiate directly
    log_w[[3, 11, 12, 30]] = -np.inf
    w = np.exp(log_w - 700.0)
    w /= w.sum()
    n = 4000
    theta = (jnp.zeros(2), jnp.eye(2))
    move = vms.resample_move(
        gaussian_target, theta, evidence_of(points, log_w), jax.random.PRNGKey(1), n_draws=n, n_moves=0
    )
    assert move.draws.shape == (n, 2) and move.n_moves == 0
    error = float(np.max(np.abs(counts_of(move.draws, points) - n * w)))
    record("max_count_error", error)
    assert error <= 1.0 + 1e-9
    assert move.stuck


@pytest.mark.validates(
    "virgil.mode_search.resample_move",
    "virgil.mode_search.Move",
    roots=["mathematics", "statistics"],
    headline="max_moment_error_sd",
)
def test_resample_move_rejuvenates_a_gaussian():
    mean = np.array([1.5, -0.7])
    cov = np.array([[1.0, 0.6], [0.6, 0.8]])
    precision = np.linalg.inv(cov)
    rng = np.random.default_rng(31)
    centre, q_cov = mean + np.array([0.8, -0.5]), 4.0 * cov
    points = centre + rng.standard_normal((3000, 2)) @ np.linalg.cholesky(q_cov).T

    def quad(x, c, p):
        return np.einsum("ni,ij,nj->n", x - c, p, x - c)

    log_w = -0.5 * quad(points, mean, precision) + 0.5 * quad(points, centre, np.linalg.inv(q_cov))
    ev = evidence_of(points, log_w)
    theta = (jnp.asarray(mean), jnp.asarray(precision))
    n = 2000
    move = vms.resample_move(gaussian_target, theta, ev, jax.random.PRNGKey(2), n_draws=n, n_moves=5)
    draws = np.asarray(move.draws)
    assert draws.shape == (n, 2) and move.n_moves == 5
    assert len(np.unique(draws, axis=0)) >= 0.99 * n, len(np.unique(draws, axis=0))
    assert 0.5 < move.acceptance <= 1.0 and not move.stuck

    mean_sd = np.sqrt(np.diag(cov) / n)
    cov_sd = np.sqrt((cov**2 + np.outer(np.diag(cov), np.diag(cov))) / n)
    mean_error = np.abs(draws.mean(axis=0) - mean) / mean_sd
    cov_error = np.abs(np.cov(draws.T) - cov) / cov_sd
    record("max_moment_error_sd", float(max(mean_error.max(), cov_error.max())))
    assert mean_error.max() <= 5.0, mean_error
    assert cov_error.max() <= 5.0, cov_error

    # controls: the source points do not have the target's covariance, and resampling alone leaves duplicates
    assert (np.abs(np.cov(points.T) - cov) / cov_sd).max() > 5.0
    unmoved = vms.resample_move(gaussian_target, theta, ev, jax.random.PRNGKey(2), n_draws=n, n_moves=0)
    assert len(np.unique(np.asarray(unmoved.draws), axis=0)) < 0.7 * n


def line_target(x, theta):
    """Flat on the line x_1 = 0 and nothing off it: any step in x_1 is rejected."""
    return jnp.where(x[1] == 0.0, 0.0, -jnp.inf)


@pytest.mark.validates("virgil.mode_search.resample_move", "virgil.mode_search.Move", roots=["mathematics"])
def test_resample_move_is_stuck_when_every_proposal_is_rejected():
    points = np.column_stack([np.arange(20.0), np.zeros(20)])
    log_w = np.linspace(0.0, 4.0, 20)
    w = np.exp(log_w) / np.exp(log_w).sum()
    n = 500
    move = vms.resample_move(
        line_target, 0.0, evidence_of(points, log_w), jax.random.PRNGKey(3), n_draws=n, n_moves=5, cov=jnp.eye(2)
    )
    assert move.n_moves == 5 and move.acceptance == 0.0
    assert move.stuck
    assert np.max(np.abs(counts_of(move.draws, points) - n * w)) <= 1.0 + 1e-9


@pytest.mark.validates(
    "virgil.mode_search.resample_move",
    "virgil.mode_search.Move",
    roots=["mathematics", "statistics"],
    headline="moved_minus_acceptance_sd",
)
def test_resample_move_makes_one_move_when_asked_for_one():
    n = 2000
    points = np.random.default_rng(51).standard_normal((n, 2))
    theta = (jnp.zeros(2), jnp.eye(2))
    ev = evidence_of(points, np.zeros(n))  # equal weights: systematic resampling takes each point once
    move = vms.resample_move(gaussian_target, theta, ev, jax.random.PRNGKey(4), n_draws=n, n_moves=1)
    draws = np.asarray(move.draws)
    nearest = np.array([np.abs(points - d).max(axis=1).min() for d in draws])
    moved, acceptance = float(np.mean(nearest > 1e-12)), move.acceptance
    assert move.n_moves == 1
    assert moved > 0.5, (moved, acceptance)
    sd = math.sqrt(max(acceptance * (1.0 - acceptance), 0.0) / n)
    record("moved_minus_acceptance_sd", abs(moved - acceptance) / max(sd, 1.0 / n))
    assert abs(moved - acceptance) <= 5.0 * sd, (moved, acceptance, sd)


@pytest.mark.validates("virgil.mode_search.Move", roots=["self-consistency"])
def test_move_stuck_threshold_is_one_accepted_move():
    cases = [  # acceptance, n_moves, stuck: fewer than one accepted move per particle
        (0.19, 5, True),
        (0.2, 5, False),
        (0.21, 5, False),
        (0.09, 5, True),
        (0.0, 5, True),
        (0.9, 5, False),
        (0.5, 1, True),
        (1.0, 1, False),
        (math.nan, 0, True),
    ]
    got = [vms.Move(draws=None, acceptance=a, step=0.1, n_moves=n).stuck for a, n, _ in cases]
    assert got == [stuck for _, _, stuck in cases], list(zip(cases, got))


# --------------------------------------------------------------------------- 5. numpyro_model

LN_2PI = math.log(2 * math.pi)


def normal_lp(x, mu, width):
    return -0.5 * ((x - mu) / width) ** 2 - math.log(width) - 0.5 * LN_2PI


def loguniform_lp(x, lo, hi):
    return -math.log(x) - math.log(math.log(hi / lo))


def data_loglike(data, scene, terms):
    """Gaussian V² and von Mises closure phases (docs/conventions.md, "Likelihood normalization")."""
    v2, cp = binary_observables(data, scene)
    s_v2, s_cp = inflated(data, {f"noise.{k}": v for k, v in terms.items()}, v2)
    gauss = np.sum(-0.5 * ((v2 - data["v2"]) / s_v2) ** 2 - np.log(s_v2) - 0.5 * LN_2PI)
    von_mises = np.sum(
        -2.0 * np.sin((cp - data["cp"]) / 2.0) ** 2 / s_cp**2 - np.log(2 * np.pi * special.i0e(1 / s_cp**2))
    )
    return float(gauss + von_mises)


class Pull:
    """A Gaussian log prior on one model parameter, as a regularizer."""

    def __init__(self, name, centre, width, probabilistic=True):
        self.name, self.centre, self.width, self.probabilistic = name, centre, width, probabilistic

    def value(self, model):
        return 0.5 * ((getattr(model, self.name) - self.centre) / self.width) ** 2


class TiedPhiError:
    def __call__(self, values):
        return 0.05 * values["flux"]

    def log_prior(self, values):
        return -3.0 * values["flux"]


def pair_term(values):
    """Two residuals, of opposite sign at the points used, so that the square of their sum is not the sum of squares."""
    return jnp.array([(values["flux"] - 0.25) / 0.01, (values["dra"] - 2.5) / 0.5])


def ddec_term(values):
    return jnp.atleast_1d((values["ddec"] - 1.5) / 0.25)


class OwnTerm:
    """A term with its own log density, which is not -sum(r^2)/2 of its residuals."""

    def __call__(self, values):
        return jnp.atleast_1d((values["dra"] - 2.8) / 0.1)

    def loglike(self, values):
        return -0.5 * ((values["ddec"] - 2.2) / 0.3) ** 2 - 11.0


def log_joint(model, params):
    """numpyro's log density, the names of the sampled parameters and the trace."""
    value, trace = log_density(model, (), {}, {k: jnp.asarray(v) for k, v in params.items()})
    sampled = {name for name, site in trace.items() if site["type"] == "sample" and not site["is_observed"]}
    return float(value), sampled, trace


def logit(t):
    return math.log(t / (1.0 - t))


NOISE_AND_FLUX_BOUNDS = {"flux": (0.05, 0.6), "noise.vis_scale": (0.3, 3.0), "noise.phi_error": (1e-3, 0.3)}


def unconstrained(params, flat):
    """The coordinates NUTS moves in: numpyro's bijection of each support, or with ``flat`` the logit of ln x on
    [ln a, ln b] for a LogUniform (docs/common_arguments.md, "flat_coordinates")."""
    out = {"dra": params["dra"], "ddec": logit(params["ddec"] / 4.0)}
    for key, (a, b) in NOISE_AND_FLUX_BOUNDS.items():
        x = params[key]
        out[key] = logit(math.log(x / a) / math.log(b / a)) if flat else logit((x - a) / (b - a))
    return out


def log_jacobian(params, flat):
    """Sum of ln |dx/dz| over the coordinates of ``unconstrained``. With x = a + (b - a) t and t = sigmoid(z),
    dx/dz = (b - a) t (1 - t); with ln x = ln a + ln(b/a) t, dx/dz = x ln(b/a) t (1 - t). dra is its own coordinate."""
    t = params["ddec"] / 4.0
    total = math.log(4.0 * t * (1.0 - t))
    for key, (a, b) in NOISE_AND_FLUX_BOUNDS.items():
        x = params[key]
        t = math.log(x / a) / math.log(b / a) if flat else (x - a) / (b - a)
        total += math.log((x * math.log(b / a) if flat else b - a) * t * (1.0 - t))
    return total


@pytest.mark.validates("virgil.likelihood.numpyro_model", roots=["mathematics"], headline="max_log_density_error")
def test_numpyro_model_log_density(tmp_path):
    files = [tmp_path / "a.fits", tmp_path / "b.fits"]
    sets = [
        simulated_file(files[0], 41, [-3.0, -1.0, 1.0, 3.0], 0.03, 3.0),
        simulated_file(files[1], 42, [-2.0, 0.5, 2.5], 0.02, 8.0),
    ]
    data = [OIData(str(f)) for f in files]
    template = vm.BinaryModelCartesian(3.0, 2.0, 0.2)
    priors = {"dra": dist.Normal(3.0, 1.0), "ddec": dist.Uniform(0.0, 4.0), "flux": dist.LogUniform(0.05, 0.6)}
    pulls = [Pull("dra", 2.5, 0.5), Pull("flux", 0.1, 0.1)]
    scale_prior, added_prior = dist.LogUniform(0.3, 3.0), dist.LogUniform(1e-3, 0.3)
    shared = {"vis_scale": scale_prior, "phi_error": added_prior}
    split = [{"vis_scale": scale_prior}, {"phi_scale": scale_prior}]
    tie = TiedPhiError()
    tied = [{"phi_error": tie}, {"phi_error": tie}]
    common = {"regularizers": pulls, "likelihoods": [pair_term, ddec_term, OwnTerm()], "vis_error_rel": 0.02}
    models = {
        "N1": vlike.numpyro_model(template, priors, data, noise=shared, **common),
        "N2": vlike.numpyro_model(template, priors, data, noise=shared, flat_coordinates=True, **common),
        "N3": vlike.numpyro_model(template, priors, data, noise=split),
        "N4": vlike.numpyro_model(template, priors, data, noise=tied),
    }

    rng = np.random.default_rng(11)
    worst = worst_z = 0.0
    for _ in range(5):
        scene = {
            "dra": 3.0 + 0.03 * rng.standard_normal(),
            "ddec": 2.0 + 0.03 * rng.standard_normal(),
            "flux": 0.2 + 0.005 * rng.standard_normal(),
        }
        scale, phi_scale = rng.uniform(0.8, 1.5, size=2)
        added = rng.uniform(0.005, 0.05)
        prior = normal_lp(scene["dra"], 3.0, 1.0) - math.log(4.0) + loguniform_lp(scene["flux"], 0.05, 0.6)

        noise_prior = loguniform_lp(scale, 0.3, 3.0) + loguniform_lp(added, 1e-3, 0.3)
        terms = {"vis_scale": scale, "phi_error": added, "vis_error_rel": 0.02}
        likelihood = sum(data_loglike(d, scene, terms) for d in sets)
        pull_lp = [-0.5 * ((scene["dra"] - 2.5) / 0.5) ** 2, -0.5 * ((scene["flux"] - 0.1) / 0.1) ** 2]
        pair = [-0.5 * ((scene["flux"] - 0.25) / 0.01) ** 2, -0.5 * ((scene["dra"] - 2.5) / 0.5) ** 2]
        single = -0.5 * ((scene["ddec"] - 1.5) / 0.25) ** 2
        own = -0.5 * ((scene["ddec"] - 2.2) / 0.3) ** 2 - 11.0
        extra = sum(pair) + single + own
        want_shared = prior + noise_prior + likelihood + sum(pull_lp) + extra
        # controls: leaving any one part out moves the expected value by far more than the limit
        for part in (
            likelihood,
            loguniform_lp(scale, 0.3, 3.0),
            loguniform_lp(added, 1e-3, 0.3),
            *pull_lp,
            *pair,
            single,
            own,
        ):
            assert abs(part) > 1e-3, part

        want_split = (
            prior
            + loguniform_lp(scale, 0.3, 3.0)
            + loguniform_lp(phi_scale, 0.3, 3.0)
            + data_loglike(sets[0], scene, {"vis_scale": scale})
            + data_loglike(sets[1], scene, {"phi_scale": phi_scale})
        )
        tied_terms = {"phi_error": 0.05 * scene["flux"]}
        want_tied = prior - 3.0 * scene["flux"] + sum(data_loglike(d, scene, tied_terms) for d in sets)

        shared_params = {**scene, "noise.vis_scale": scale, "noise.phi_error": added}
        cases = {
            "N1": (shared_params, want_shared),
            "N2": (shared_params, want_shared),
            "N3": ({**scene, "noise[0].vis_scale": scale, "noise[1].phi_scale": phi_scale}, want_split),
            "N4": (scene, want_tied),
        }
        for name, (params, want) in cases.items():
            got, sampled, trace = log_joint(models[name], params)
            assert sampled == set(params), (name, sampled)
            worst = max(worst, abs(got - want))
            assert abs(got - want) <= 1e-8, (name, got, want)
            if name == "N4":
                for site in ("noise[0].phi_error", "noise[1].phi_error"):
                    assert site in trace and trace[site]["type"] == "deterministic", (site, list(trace))
                    assert float(trace[site]["value"]) == pytest.approx(0.05 * scene["flux"], rel=0, abs=1e-12)
        for name, flat in (("N1", False), ("N2", True)):  # N6
            assert models[name].flat_coordinates is flat
            z = unconstrain_fn(models[name], (), {}, {k: jnp.asarray(v) for k, v in shared_params.items()})
            for key, want in unconstrained(shared_params, flat).items():
                assert float(z[key]) == pytest.approx(want, rel=0, abs=1e-9), (name, key)
            back = constrain_fn(models[name], (), {}, z)
            for key, x in shared_params.items():
                assert float(back[key]) == pytest.approx(x, rel=0, abs=1e-9), (name, key)
            # N7: what NUTS samples is the density in z, the density in x times |dx/dz|
            want_z = want_shared + log_jacobian(shared_params, flat)
            got_z = -float(potential_energy(models[name], (), {}, z))
            worst_z = max(worst_z, abs(got_z - want_z))
            assert abs(got_z - want_z) <= 1e-8, (name, got_z, want_z)
        # control: without the factor x of dx/d(ln x), N2 would sample priors flat in x, and the check would see it
        assert abs(sum(math.log(shared_params[key]) for key in NOISE_AND_FLUX_BOUNDS)) > 1.0
    record("max_log_density_error", worst)
    record("max_unconstrained_density_error", worst_z)

    with pytest.raises(ValueError):  # N5: a penalty is not a prior density
        vlike.numpyro_model(template, priors, data, regularizers=[Pull("dra", 0.0, 1.0, probabilistic=False)])
