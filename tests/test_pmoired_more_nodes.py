"""PMOIRED against virgil nodes that had no outside check: limb darkening, ring disks, amplitudes, files, images.

PMOIRED 26.10.1 (BSD-2-Clause, https://github.com/amerand/PMOIRED) computes each quantity with its own
code: a sampled radial profile and SciPy Bessel functions for disks and rings (``oimodels._Vazvar``), its
own OIFITS reader (``oifits.loadOI``). Its conventions are those of its documentation (the parameter list
in the docstring of ``oimodels.VsingleOI`` and the bundled notebook *Model definitions and examples*), as
pinned with negative controls on ``docs/method/pmoired.md``:

* ``x`` East and ``y`` North in mas, ``f`` the total flux, ``{'ud': 0}`` a point, ``fwhm`` in mas;
* ``incl`` compresses a component by cos(incl) across its major axis, whose position angle (North to
  East) is ``projang``;
* a ring from ``diamin`` to ``diamout`` (diameters) has the radial ``profile`` expression, in ``$R``
  (mas) or ``$MU`` = sqrt(1 - (2r / diamout)^2), sampled at ``Nr`` radii;
* ``az ampN`` / ``az projangN`` multiply it by 1 + amp cos(N (theta - projang_N)), theta the azimuth in
  the plane of the disk, measured from the major axis.

Tolerances are set from PMOIRED's numerics before comparing, not from the differences found. It
integrates the radial profile with the trapezium rule on ``Nr`` equally spaced radii: for a profile
going as mu^nu at the limb, (1 - r/R)^(nu/2), the error falls as Nr^-(1 + nu/2), which at ``Nr`` = 20000
and nu = 0.7 (the lowest power here) is 2e-6 of the visibility. So limb-darkened disks: 2e-5 in V^2
and 0.02 deg in closure phase (|V| > 0.1 in these scenes). A Gaussian ring is smooth and negligible at
both ends (6 sigma, exp(-18) = 2e-8, where both codes stop), with an h^2 error of 6e-8: 1e-6 in V^2 and
1e-3 deg. Closed forms (uniform disk, point, Gaussian) agree to rounding. Values that a file only
carries are doubles on both sides: 1e-12 (float32 wavelengths: 1e-7, relative).

Each comparison has a wrong mapping that must miss by at least 100 times the tolerance.

V^2 and closure phases do not change when a whole scene is translated, so the comparisons made with
them test shapes and the positions of components relative to one another, not where the scene sits. Only
the rendered-image test, which compares complex visibilities (PMOIRED's |V| and absolute PHI), tests that.
"""

import contextlib
import io

import numpy as np
import pytest
from virgil import models as vm
from virgil.likelihood import whitened_residuals
from virgil.oidata import OIData
from virgil.oifits import write_oifits

from crosscheck import array, simulate, sky
from evidence.plugin import record
from external_bridge.pmoired_models import model_samples

pytestmark = [pytest.mark.external, pytest.mark.x64]

UTS = np.array([[-9.925, -20.335], [14.887, 30.502], [44.915, 66.183], [103.306, 43.999]])
MAS = np.pi / 180 / 3600 / 1000
FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))
NR = 20000
LIMB_V2, LIMB_CP = 2e-5, 2e-2
RING_V2, RING_CP = 1e-6, 1e-3


@pytest.fixture(scope="module")
def carrier(tmp_path_factory):
    """4 UTs, 5 hour angles, 6 channels; both codes are evaluated at its coordinates. Its values do not
    matter. PMOIRED interpolates its Hankel transforms above 30 samples per baseline, so it stays at 30."""
    path = tmp_path_factory.mktemp("pm") / "carrier.fits"
    simulate.observe(
        path, lambda u, v, w: np.ones(np.broadcast(u, v, w).shape, complex), UTS,
        hour_angles_h=np.linspace(-3, 3, 5), wavelengths=np.linspace(1.5e-6, 2.4e-6, 6),
        dec_deg=-50.0, sigma_v2=0.01, sigma_cp_deg=0.5,
    )
    return path


def pm_point(name, flux, dra=0.0, ddec=0.0):
    return {f"{name},ud": 0.0, f"{name},f": flux, f"{name},x": dra, f"{name},y": ddec}


def pm_disk(name, diamin, diamout, profile, flux=1.0, dra=0.0, ddec=0.0):
    return {
        f"{name},diamin": diamin, f"{name},diamout": diamout, f"{name},profile": profile,
        f"{name},f": flux, f"{name},x": dra, f"{name},y": ddec,
    }


def differences(samples, vis):
    """Largest |dV^2| and |d closure phase| (deg) between ``vis(u, v)`` (u, v in wavelengths) and
    PMOIRED's model on its own samples (u / wavelength there is in m/um, 1e6 wavelengths)."""
    def at(u, v):
        return np.asarray(vis(u * 1e6, v * 1e6))

    s = samples
    v2 = np.abs(at(s["u"], s["v"])) ** 2
    t3 = at(s["u1"], s["v1"]) * at(s["u2"], s["v2_"]) * np.conj(at(s["u1"] + s["u2"], s["v1"] + s["v2_"]))
    dcp = (np.rad2deg(np.angle(t3)) - s["t3phi"] + 180.0) % 360.0 - 180.0
    return float(np.max(np.abs(v2 - s["v2"]))), float(np.max(np.abs(dcp)))


def of_model(scene):
    """``scene`` as a function of u, v in wavelengths (virgil takes u, v in metres and the wavelength)."""
    return lambda u, v: scene.model(u, v, 1.0)


def point(u, v, dra, ddec):
    """A point source at (East, North) = (dra, ddec) mas: V = exp(-2 pi i (u dra + v ddec))."""
    return np.exp(-2j * np.pi * (u * dra + v * ddec) * MAS)


def report(check, control, tol_v2, tol_cp):
    """Record a check's and its control's differences and require both verdicts."""
    dv2, dcp = record("max_abs_dV2", check[0]), record("max_abs_dCP_deg", check[1])
    record("control_max_abs_dV2", control[0])
    record("control_max_abs_dCP_deg", control[1])
    assert dv2 < tol_v2 and dcp < tol_cp, (dv2, dcp)
    assert control[0] > 100 * tol_v2 or control[1] > 100 * tol_cp, control


# ------------------------------------------------------------ limb darkening


@pytest.mark.validates("virgil.models.cvis_limb_darkened_disk", roots=["pmoired"], headline="max_abs_dV2")
def test_powers_of_mu_disk_against_pmoired_profile(carrier):
    """I = 0.25 + 0.9 mu^0.7 - 0.3 mu^2 + 0.2 mu^5 (a non-integer power), off centre, with a point
    companion. Control: the coefficients given to the wrong powers."""
    diam, at, comp, f = 2.2, (0.8, -0.5), (-3.1, 2.4), 0.15
    powers, coeffs = (0.0, 0.7, 2.0, 5.0), (0.25, 0.9, -0.3, 0.2)
    profile = "0.25 + 0.9*$MU**0.7 - 0.3*$MU**2 + 0.2*$MU**5"
    s = model_samples(carrier, {**pm_disk("A", 0.0, diam, profile, 1.0, *at), **pm_point("B", f, *comp)}, {"Nr": NR})

    def scene(cs):
        def vis(u, v):
            disk = np.asarray(vm.cvis_limb_darkened_disk(u, v, diam, np.array(cs), powers, dra=at[0], ddec=at[1]))
            return (disk + f * point(u, v, *comp)) / (1 + f)

        return vis

    report(differences(s, scene(coeffs)), differences(s, scene(coeffs[::-1])), LIMB_V2, LIMB_CP)


U_LAW = (0.5, -0.2, 0.35, -0.15)


def u_profile(u):
    return "1" + "".join(f" - ({c})*(1-$MU)**{n}" for n, c in enumerate(u, 1))


@pytest.mark.validates("virgil.models.LimbDarkenedDisk", roots=["pmoired"], headline="max_abs_dV2")
def test_fourth_order_limb_darkening_against_pmoired_profile(carrier):
    """I(mu)/I(1) = 1 - sum u_n (1 - mu)^n to fourth order, off centre, with a point companion.
    Control: the coefficients in the opposite order."""
    diam, at, comp, f = 2.2, (-0.6, 0.9), (2.7, 3.3), 0.15
    s = model_samples(carrier, {**pm_disk("A", 0.0, diam, u_profile(U_LAW), 1.0, *at), **pm_point("B", f, *comp)}, {"Nr": NR})

    def scene(u):
        return of_model(vm.System(star=vm.LimbDarkenedDisk(diam, u=u, dra=at[0], ddec=at[1]),
                                  comp=vm.PointSource(f, *comp)))

    report(differences(s, scene(U_LAW)), differences(s, scene(U_LAW[::-1])), LIMB_V2, LIMB_CP)


@pytest.mark.validates("virgil.models.EllipticalLimbDarkenedDisk", roots=["pmoired"], headline="max_abs_dV2")
def test_elliptical_limb_darkened_disk_against_pmoired_stretched_profile(carrier):
    """``diam`` is the major axis, ``pa`` its position angle and ``ratio`` cos(incl) in PMOIRED's terms.
    Control: the position angle mirrored (East for West)."""
    diam, ratio, pa, u = 2.6, 0.62, 35.0, (0.6, -0.15, 0.2)
    at, comp, f = (0.4, 0.7), (-3.4, -2.2), 0.15
    params = {**pm_disk("A", 0.0, diam, u_profile(u), 1.0, *at), "A,incl": np.rad2deg(np.arccos(ratio)),
              "A,projang": pa, **pm_point("B", f, *comp)}
    s = model_samples(carrier, params, {"Nr": NR})

    def scene(angle):
        star = vm.EllipticalLimbDarkenedDisk(diam, ratio=ratio, pa=angle, u=u, dra=at[0], ddec=at[1])
        return of_model(vm.System(star=star, comp=vm.PointSource(f, *comp)))

    report(differences(s, scene(pa)), differences(s, scene(-pa)), LIMB_V2, LIMB_CP)


# ------------------------------------------------------------ ring disks

R0, SIG, INC, PA = 1.3, 0.2, 50.0, 37.0
RING = f"np.exp(-0.5*(($R - {R0})/{SIG})**2)"


def pm_ring():
    return {**pm_disk("A", 2 * (R0 - 6 * SIG), 2 * (R0 + 6 * SIG), RING, 0.6), "A,incl": INC, "A,projang": PA}


@pytest.mark.validates("virgil.models.GaussianRing", roots=["pmoired"], headline="max_abs_dV2")
def test_gaussian_ring_profile_against_pmoired_formula(carrier):
    """An inclined ring of profile exp(-(r - r0)^2 / 2 sigma^2) with a star off its centre. Controls: the
    position angle mirrored (East for West), and ``sigma`` read as a FWHM."""
    comp = (0.9, -0.6)
    s = model_samples(carrier, {**pm_ring(), **pm_point("B", 1.0, *comp)}, {"Nr": NR})

    def scene(pa=PA, sigma=SIG):
        disk = vm.MultipoleDisk(vm.GaussianRing(R0, sigma), inc=INC, pa=pa, flux=0.6, n_r=64)
        return of_model(vm.System(disk=disk, star=vm.PointSource(1.0, *comp)))

    wide = differences(s, scene(sigma=SIG * FWHM))
    record("control_fwhm_max_abs_dV2", wide[0])
    assert wide[0] > 100 * RING_V2
    report(differences(s, scene()), differences(s, scene(pa=-PA)), RING_V2, RING_CP)


# (order, amplitude, azimuth of its maximum from the major axis in the disk plane, degrees)
HARMONICS = ((1, 0.4, 70.0), (2, 0.2, 15.0), (3, 0.25, 200.0), (4, 0.3, 40.0), (5, 0.15, 110.0))


@pytest.mark.validates("virgil.models.multipole_disk_cvis", roots=["pmoired"], headline="max_abs_dV2")
def test_multipole_engine_against_pmoired_azimuthal_harmonics(carrier):
    """The engine called directly, with our own Gauss-Legendre radial nodes (w = dr r I(r)) and linear
    coefficients c_m = A_m cos(m phi_m), s_m = A_m sin(m phi_m) of orders 1 to 5; PMOIRED takes A_m and
    phi_m. Control: the azimuth turning the other way (s_m -> -s_m)."""
    comp = (0.9, -0.6)
    params = {**pm_ring(), **pm_point("B", 1.0, *comp)}
    for m, amp, phi in HARMONICS:
        params |= {f"A,az amp{m}": amp, f"A,az projang{m}": phi}
    s = model_samples(carrier, params, {"Nr": NR})
    x, wx = np.polynomial.legendre.leggauss(64)
    r = R0 + 6 * SIG * x
    w = 6 * SIG * wx * r * np.exp(-0.5 * ((r - R0) / SIG) ** 2)
    c = np.array([[a * np.cos(np.deg2rad(m * p))] * r.size for m, a, p in HARMONICS])
    sn = np.array([[a * np.sin(np.deg2rad(m * p))] * r.size for m, a, p in HARMONICS])

    def scene(sine):
        def vis(u, v):
            disk = np.asarray(vm.multipole_disk_cvis(u, v, r, w, inc=INC, pa=PA, c=c, s=sine))
            return (0.6 * disk + point(u, v, *comp)) / 1.6

        return vis

    report(differences(s, scene(sn)), differences(s, scene(-sn)), RING_V2, RING_CP)


# ------------------------------------------------------------ files and amplitudes

WL = np.array([1.6e-6, 1.8e-6, 2.0e-6, 2.2e-6], np.float32).astype(float)  # EFF_WAVE is float32
UD, FLUX, COMP = 2.1, 0.3, (6.1, -3.9)


def truth(u, v):
    """Uniform disk and point companion on (n_row, n_wl) baselines in metres."""
    uu, vv = u[:, None], v[:, None]
    return (sky.vis_uniform_disk(uu, vv, WL[None, :], UD) + FLUX * sky.vis_point(uu, vv, WL[None, :], *COMP)) / (1 + FLUX)


STATIONS = ("U1", "U2", "U4")
STA_INDEX = np.array([3, 7, 5])  # arbitrary, so that names must be looked up, not counted


def tables(noise=0.0, flags=False):
    """Two snapshots of three telescopes (6 baselines, 2 triangles), with |V| and triple amplitudes."""
    rng = np.random.default_rng(5)
    stations = np.column_stack([UTS[[0, 1, 3]], np.zeros(3)])
    vis_rows, t3_rows = [], []
    for k, ha in enumerate((-1.0, 1.5)):
        u, v = array.snapshot_uv(stations, ha, -50.0, -24.6276)
        mjd = 60000.0 + k / 24
        vis_rows += [(mjd, STA_INDEX[i], STA_INDEX[j], uu, vv) for (i, j), uu, vv in zip(array.baselines(3), u, v)]
        a, b, c = array.triangles(3)[0]
        pairs = list(array.baselines(3))
        ab, bc = pairs.index((a, b)), pairs.index((b, c))
        t3_rows.append((mjd, STA_INDEX[[a, b, c]], u[ab], v[ab], u[bc], v[bc]))
    mjd, i, j, U, V = map(np.array, zip(*vis_rows))
    tm, sta, u1, v1, u2, v2 = map(np.array, zip(*t3_rows))
    vis = truth(U, V)
    t3 = truth(u1, v1) * truth(u2, v2) * np.conj(truth(u1 + u2, v1 + v2))

    def noisy(x, scale):
        return x + noise * scale * rng.standard_normal(x.shape)

    def errors(x, lo):
        return lo * (1 + rng.random(x.shape))

    sta_v = np.column_stack([i, j])
    out = {
        "OI_ARRAY": {"STA_INDEX": STA_INDEX, "STA_NAME": list(STATIONS), "TEL_NAME": list(STATIONS),
                     "STAXYZ": stations},
        "OI_WAVELENGTH": {"EFF_WAVE": WL, "EFF_BAND": np.array([4e-8, 5e-8, 6e-8, 7e-8])},
        "OI_VIS2": {"MJD": mjd, "UCOORD": U, "VCOORD": V, "STA_INDEX": sta_v,
                    "VIS2DATA": noisy(np.abs(vis) ** 2, 0.02), "VIS2ERR": errors(vis.real, 0.01)},
        "OI_VIS": {"MJD": mjd, "UCOORD": U, "VCOORD": V, "STA_INDEX": sta_v,
                   "AMPTYP": "absolute", "PHITYP": "absolute",
                   "VISAMP": noisy(np.abs(vis), 0.02), "VISAMPERR": errors(vis.real, 0.01),
                   "VISPHI": np.rad2deg(np.angle(vis)), "VISPHIERR": errors(vis.real, 1.0)},
        "OI_T3": {"MJD": tm, "U1COORD": u1, "V1COORD": v1, "U2COORD": u2, "V2COORD": v2, "STA_INDEX": sta,
                  "T3PHI": np.rad2deg(np.angle(t3)) + noise * rng.standard_normal(t3.shape),
                  "T3PHIERR": errors(t3.real, 1.0),
                  "T3AMP": noisy(np.abs(t3), 0.02), "T3AMPERR": errors(t3.real, 0.01)},
        "info": {"OBJECT": "test", "INSNAME": "SIM", "ARRNAME": "VLTI"},
    }
    if flags:
        for name in ("OI_VIS2", "OI_VIS", "OI_T3"):
            out[name]["FLAG"] = rng.random((len(out[name]["MJD"]), WL.size)) < 0.3
    return out


def pm_binary(comp=COMP):
    return {"A,ud": UD, "A,f": 1.0, **pm_point("B", FLUX, *comp)}


def pm_read_and_model(path, params, obs):
    """PMOIRED's reading of the file and its model of ``params`` on those samples."""
    import pmoired  # here, so that a checkout without PMOIRED can still collect this file
    import pmoired.oimodels as om

    with contextlib.redirect_stdout(io.StringIO()):
        oi = pmoired.OI(str(path), verbose=False)
        oi.setupFit({"obs": obs}, auto=False)
        model = om.VmodelOI(oi.data[0], params)
    return oi.data[0], model


def column(data, table, key):
    """One observable of every baseline or triangle, flattened."""
    return np.concatenate([np.asarray(data[table][k][key], float).ravel() for k in sorted(data[table])])


# table: (PMOIRED's key, column written), and which of them PMOIRED's model also predicts
FIELDS = {
    "OI_VIS2": (("V2", "VIS2DATA"), ("EV2", "VIS2ERR"), ("FLAG", "FLAG"), ("MJD", "MJD"),
                ("u", "UCOORD"), ("v", "VCOORD")),
    "OI_VIS": (("|V|", "VISAMP"), ("E|V|", "VISAMPERR"), ("PHI", "VISPHI"), ("EPHI", "VISPHIERR"),
               ("FLAG", "FLAG"), ("MJD", "MJD"), ("u", "UCOORD"), ("v", "VCOORD")),
    "OI_T3": (("T3AMP", "T3AMP"), ("ET3AMP", "T3AMPERR"), ("T3PHI", "T3PHI"), ("ET3PHI", "T3PHIERR"),
              ("FLAG", "FLAG"), ("MJD", "MJD"), ("u1", "U1COORD"), ("v1", "V1COORD"), ("u2", "U2COORD"),
              ("v2", "V2COORD")),
}
MODELLED = {"OI_VIS2": ("V2",), "OI_VIS": ("|V|",), "OI_T3": ("T3AMP", "T3PHI")}


def rows(t, table):
    """Each row of a written table with PMOIRED's name for it (its stations') and its number under that name."""
    names, seen = dict(zip(STA_INDEX.tolist(), STATIONS)), {}
    for r, sta in enumerate(t[table]["STA_INDEX"]):
        key = "".join(names[int(s)] for s in sta)
        seen[key] = seen.get(key, -1) + 1
        yield r, key, seen[key]


def file_against_pmoired(path, t):
    """Largest difference, sample by sample, between what was given to the writer and what PMOIRED reads,
    and between PMOIRED's model at the truth parameters and the (noise-free) observables given."""
    data, model = pm_read_and_model(path, pm_binary(), ["V2", "|V|", "T3AMP", "T3PHI"])
    read, predicted = 0.0, 0.0
    for table, fields in FIELDS.items():
        assert sorted(data[table]) == sorted({key for _, key, _ in rows(t, table)})
        assert sum(len(x["MJD"]) for x in data[table].values()) == len(t[table]["MJD"])
        for r, key, n in rows(t, table):
            for theirs, given in fields:
                a, b = np.asarray(data[table][key][theirs][n], float), np.asarray(t[table][given][r], float)
                read = np.maximum(read, np.max(np.abs(a - b)))  # np.maximum keeps a NaN; max() drops it
                if theirs in MODELLED[table]:
                    d = np.asarray(model[table][key][theirs][n], float) - b
                    if theirs == "T3PHI":
                        d = np.deg2rad((d + 180.0) % 360.0 - 180.0)
                    predicted = np.maximum(predicted, np.max(np.abs(d)))
    np.testing.assert_allclose(data["WL"], WL * 1e6, rtol=1e-7)
    np.testing.assert_allclose(data["dWL"], t["OI_WAVELENGTH"]["EFF_BAND"] * 1e6, rtol=1e-7)
    return float(read), float(predicted)


@pytest.mark.validates("virgil.oifits.write_oifits", roots=["pmoired"], headline="max_abs_model_minus_file")
def test_written_file_is_read_by_pmoired(tmp_path):
    """A dictionary of tables written by virgil and read by PMOIRED, sample by sample: every value, error,
    flag, MJD, (u, v) and station name of OI_VIS2, OI_VIS (VISAMP and VISPHI) and OI_T3, and the
    wavelengths and widths. PMOIRED's own model of the scene, at the coordinates it read, then reproduces
    V^2, |V|, triple amplitudes and closure phases (not VISPHI, which is only compared as read).

    Not covered: writing an ``OIData`` (only the dictionary path); OI_TARGET, OI_FLUX, TIME, INT_TIME,
    station positions and header keywords, none of which is compared here.

    Tolerances: doubles in the file, 1e-12 on values; closed-form models, 1e-9. Control: the same tables
    written with u and v exchanged."""
    t = tables(flags=True)
    read, predicted = file_against_pmoired(write_oifits(t, tmp_path / "v.fits"), t)
    record("max_abs_read_minus_given", read)
    record("max_abs_model_minus_file", predicted)
    swapped = {name: dict(cols) for name, cols in t.items()}
    for name, a, b in (("OI_VIS2", "UCOORD", "VCOORD"), ("OI_VIS", "UCOORD", "VCOORD"),
                       ("OI_T3", "U1COORD", "V1COORD"), ("OI_T3", "U2COORD", "V2COORD")):
        swapped[name][a], swapped[name][b] = t[name][b], t[name][a]
    _, wrong = file_against_pmoired(write_oifits(swapped, tmp_path / "s.fits"), swapped)
    record("control_max_abs_model_minus_file", wrong)
    assert read < 1e-12 and predicted < 1e-9, (read, predicted)
    assert wrong > 1e-2


@pytest.fixture(scope="module")
def noisy_file(tmp_path_factory):
    return write_oifits(tables(noise=1.0), tmp_path_factory.mktemp("amp") / "amp.fits")


def amplitude_comparison(path, extra, table, key, err, comp):
    """virgil's predictions of an extra observable against PMOIRED's, sample by sample (matched through the
    noisy data values both read), and the chi-squared it adds against PMOIRED's."""
    data, model = pm_read_and_model(path, pm_binary(comp), [key])
    scene = vm.System(star=vm.UniformDisk(UD), comp=vm.PointSource(FLUX, *COMP))
    both = OIData(str(path), extras=(extra,))
    plain = OIData(str(path))
    n = column(data, table, key).size
    values, _ = both.flatten_data()
    values, predicted = np.asarray(values)[-n:], np.asarray(both.model(scene))[-n:]
    theirs, their_model = column(data, table, key), column(model, table, key)
    i, j = np.argsort(values), np.argsort(theirs)
    np.testing.assert_allclose(values[i], theirs[j], rtol=1e-12)  # the same samples
    added = sum(float(np.sum(np.asarray(whitened_residuals(scene, d)) ** 2)) * sign
                for d, sign in ((both, 1.0), (plain, -1.0)))
    their_chi2 = float(np.sum(((their_model - theirs) / column(data, table, err)) ** 2))
    return float(np.max(np.abs(predicted[i] - their_model[j]))), abs(added / their_chi2 - 1.0)


def amplitude_check(path, *what):
    """Tolerances: closed forms, 1e-9 in the amplitude and 1e-6 in the chi-squared. Control: PMOIRED's
    companion mirrored East for West."""
    diff, chi2 = amplitude_comparison(path, *what, COMP)
    wrong, _ = amplitude_comparison(path, *what, (-COMP[0], COMP[1]))
    record("max_abs_damplitude", diff)
    record("rel_chi2_difference", chi2)
    record("control_max_abs_damplitude", wrong)
    assert diff < 1e-9 and chi2 < 1e-6, (diff, chi2)
    assert wrong > 1e-2


@pytest.mark.validates("virgil.observables.VisibilityAmplitude", roots=["pmoired"], headline="max_abs_damplitude")
def test_visibility_amplitude_against_pmoired(noisy_file):
    """|V| (``VISAMP``) against PMOIRED's ``|V|``."""
    amplitude_check(noisy_file, "visamp", "OI_VIS", "|V|", "E|V|")


@pytest.mark.validates("virgil.observables.TripleAmplitude", roots=["pmoired"], headline="max_abs_damplitude")
def test_triple_amplitude_against_pmoired(noisy_file):
    """|V_ab V_bc V_ac| (``T3AMP``) against PMOIRED's ``T3AMP``."""
    amplitude_check(noisy_file, "t3amp", "OI_T3", "T3AMP", "ET3AMP")


# ------------------------------------------------------------ rendered images


@pytest.mark.validates("virgil.models.SourceModel.render", roots=["pmoired"], headline="max_abs_dvis")
def test_rendered_image_has_pmoireds_visibilities(tmp_path):
    """An elliptical Gaussian and a fainter round one, both off centre, rendered on even and odd grids of
    about 0.125 mas pixels, then Fourier transformed by us with the phase centre at the middle of the grid,
    column 0 the most East and row 0 the most North, against PMOIRED's analytic complex visibility (|V| and
    the absolute phase PHI), so the image's position is tested too. The Gaussians are at least 3 pixels per
    sigma and end 8 sigma inside the field, so sampling and truncation are below 1e-9: tolerance 1e-6 in
    |V_ours - V_theirs|. Controls: East and West swapped in the image, North and South swapped, and the
    image moved by one pixel East or South."""
    fwhm, ratio, pa, sigma, f = 1.8, 0.5, 35.0, 0.5, 0.4
    at, comp = (-0.7, 0.9), (2.0, -1.3)
    fov = 16.0
    scene = vm.System(star=vm.EllipticalGaussian(fwhm, ratio, pa, dra=at[0], ddec=at[1]),
                      blob=vm.GaussianDisk(sigma, f, *comp))
    params = {"A,fwhm": fwhm, "A,incl": np.rad2deg(np.arccos(ratio)), "A,projang": pa, "A,f": 1.0,
              "A,x": at[0], "A,y": at[1], "B,fwhm": FWHM * sigma, "B,f": f, "B,x": comp[0], "B,y": comp[1]}
    path = tmp_path / "vis.fits"
    simulate.observe_visibilities(
        path, lambda u, v, w: np.ones(np.broadcast(u, v, w).shape, complex), UTS,
        hour_angles_h=np.linspace(-3, 3, 5), wavelengths=np.linspace(1.5e-6, 2.4e-6, 6), dec_deg=-50.0,
    )
    _, model = pm_read_and_model(path, params, ["|V|", "PHI"])
    wl = np.asarray(model["WL"])[None, :] * 1e-6  # um to m
    baselines = list(model["OI_VIS"].values())
    u = np.concatenate([(np.asarray(b["u"])[:, None] / wl).ravel() for b in baselines])  # wavelengths
    v = np.concatenate([(np.asarray(b["v"])[:, None] / wl).ravel() for b in baselines])
    theirs = np.concatenate([(b["|V|"] * np.exp(1j * np.deg2rad(b["PHI"]))).ravel() for b in baselines])

    def miss(im):
        npix = im.shape[0]
        offset = (0.5 * (npix - 1) - np.arange(npix)) * fov / npix  # East along columns, North along rows
        ex = np.exp(-2j * np.pi * MAS * u[:, None] * offset[None, :])  # (n, ncol)
        ey = np.exp(-2j * np.pi * MAS * v[:, None] * offset[None, :])  # (n, nrow)
        return float(np.max(np.abs(np.einsum("nr,rc,nc->n", ey, im, ex, optimize=True) - theirs)))

    diff, unit, control = 0.0, 0.0, np.inf
    for npix in (128, 127):
        image = np.asarray(scene.render(npix, fov))
        unit = np.maximum(unit, abs(image.sum() - 1.0))
        diff = np.maximum(diff, miss(image))
        control = min(control, miss(image[:, ::-1]), miss(image[::-1, :]),
                      miss(np.roll(image, -1, axis=1)), miss(np.roll(image, 1, axis=0)))
    record("max_abs_dvis", diff)
    record("unit_sum_error", unit)
    record("control_min_max_abs_dvis", control)
    assert unit < 1e-12 and diff < 1e-6, (unit, diff)
    assert control > 1e-4
