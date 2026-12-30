"""virgil's simulated uv coverage against PMOIRED and dLux, and its moving binary against orbitize!.

* ``virgil.coverage.vlti_oidata`` against PMOIRED 26.10.1's ``oifake.projBaseline`` (A. Mérand,
  github.com/amerand/PMOIRED). Its documented inputs are two station names, the target as (RA in
  hours, Dec in degrees) and the local sidereal time in hours; it returns ``u``, ``v`` in metres for
  station 1 minus station 2, from its own table of VLTI stations (East, North, m) and latitude.
  virgil takes station positions, latitude, declination and hour angles (h), and documents its
  stations as pairs i < j, so virgil's baseline (i, j) is PMOIRED's ``projBaseline(T_j, T_i)``.
  virgil is given PMOIRED's station positions and latitude, so the projection is what is compared.
* ``virgil.coverage.nrm_oidata`` against dLux (Desdoigts et al. 2023) Fraunhofer propagation of the
  mask (``crosscheck.nrm``). virgil documents V^2 at each pair of hole centres (metres), closure
  phases of every hole triangle, holes numbered from 1 in the order given, and ``rotation_deg`` the
  position angle (North to East) of the mask's "up" (+y) axis. The dLux mask is built from
  ``crosscheck.nrm.HOLES`` (typed there independently), turned by that rule.
* ``virgil.models.OrbitalBinary`` against orbitize! (Blunt et al. 2020, 2024) ``kepler.calc_orbit``,
  through the unedited worker and element mapping of ``external_bridge.orbitize_bridge``
  (``docs/method/orbitize.md``): RA and Dec offsets of the companion from the primary, East and
  North in mas, ``aop`` the companion's argument of periastron.

Tolerances, set before comparing:

* PMOIRED and virgil both project in double precision: 1e-9 m on baselines of order 100 m.
* dLux: a splodge centre of an N-hole mask has |transfer| = 1/N of the total. dLux's visibilities,
  calibrated by a point source, are good to 1e-3 of the total (the figure
  ``test_nrm_calibrated.py`` holds them to), so with 7 holes N |transfer| is good to 7e-3: within
  0.01 of 1. It is less than 0.9 of the peak 0.2 m away (the overlap of two 0.8 m discs falls by
  about a third there). V^2 to 2e-3. Closure phase: an error of 1e-3 on each complex visibility
  gives up to 1e-3 times the sum of 1/|V| over the triangle, so the derived bound is up to about
  1.2e-2 rad; 3e-3 rad is kept as a stricter limit, met with margin with a detector of 384 pixels
  (at 256 the error, which falls as the detector grows, was close to it).
* orbitize!: Kepler's equation solved to 1e-14 rad; an MJD is held to 1e-11 d. On orbits of at
  most 100 mas and periods over 20 d, 1e-7 mas is far above both. Visibilities of those positions:
  1e-9.
"""

from itertools import combinations

import numpy as np
import pytest

from crosscheck import array, nrm, sky
from evidence.plugin import record
from external_bridge import orbitize_bridge as ob
from virgil import coverage
from virgil import models as vm
from virgil.oidata import OIData
from virgil.orbits import KeplerOrbit

pytestmark = [pytest.mark.external, pytest.mark.x64]


# ------------------------------------------------------------------ PMOIRED

ARRAYS = {"UT": ["U1", "U2", "U3", "U4"], "AT": ["A0", "G1", "J3", "K0"]}
HA = np.array([-3.5, -1.0, 0.25, 2.0, 4.0])
RA = 5.0  # hours; only LST - RA enters
WAVES = np.array([3.0e-6, 3.4e-6, 4.1e-6])


def pmoired_uv(stations, dec, first_minus_second=False):
    """(snapshot, baseline) u, v in metres for the pairs i < j of ``stations``, as station j minus
    station i (or, for the wrong mapping, i minus j)."""
    from pmoired import oifake  # here, so that the other tests collect without PMOIRED

    u, v = [], []
    for i, j in combinations(range(len(stations)), 2):
        t1, t2 = (stations[i], stations[j]) if first_minus_second else (stations[j], stations[i])
        b = oifake.projBaseline(t1, t2, [RA, dec], RA + HA)
        u.append(b["u"])
        v.append(b["v"])
    return np.array(u).T, np.array(v).T


@pytest.mark.validates("virgil.coverage.vlti_oidata", roots=["pmoired"], headline="max_duv_m")
@pytest.mark.parametrize("dec", [-70.0, -24.0, 15.0])
@pytest.mark.parametrize("name", ARRAYS)
def test_vlti_uv_tracks_are_pmoireds(name, dec):
    from pmoired import oifake

    stations = ARRAYS[name]
    ground = np.array([oifake.layout[s][2:4] for s in stations])  # (East, North) m
    data = coverage.vlti_oidata(
        stations=ground, declination_deg=dec, hour_angles_h=HA, wavelengths_m=WAVES,
        latitude_deg=oifake.vlti_latitude, sigma_v2=0.02, sigma_cp_deg=0.7,
    )
    # the errors held by the data: V^2 as given, closure phases in radians (0.7 deg, typed by hand)
    assert data.d_vis.shape == (len(HA) * 6 * len(WAVES),) and data.d_phi.shape == (len(HA) * 4 * len(WAVES),)
    assert np.all(np.abs(np.asarray(data.d_vis) - 0.02) < 1e-15)
    assert np.all(np.abs(np.asarray(data.d_phi) - 0.012217304763960306) < 1e-15)
    pairs = [(i + 1, j + 1) for i, j in combinations(range(4), 2)]
    shape = (len(HA), len(pairs), len(WAVES))
    u, v, wl = (np.asarray(a).reshape(shape) for a in (data.u, data.v, data.wavel))
    np.testing.assert_array_equal(np.asarray(data.stations).reshape(*shape, 2)[0, :, 0], pairs)
    np.testing.assert_array_equal(wl, np.broadcast_to(WAVES, shape))
    want_u, want_v = pmoired_uv(stations, dec)
    err = np.abs(np.stack([u - want_u[:, :, None], v - want_v[:, :, None]]))
    record("max_duv_m", np.max(err))
    assert np.all(err < 1e-9)
    # wrong mappings: the other order of the pair, and the snapshots in reverse order
    other_u, other_v = pmoired_uv(stations, dec, first_minus_second=True)
    assert np.max(np.hypot(u[:, :, 0] - other_u, v[:, :, 0] - other_v)) > 10.0
    assert np.max(np.hypot(u[::-1, :, 0] - want_u, v[::-1, :, 0] - want_v)) > 10.0
    # closure phases: PMOIRED's baselines close on virgil's triangles, a < b < c of each snapshot
    i1, i2, i3 = (np.asarray(k) for k in (data.i_cps1, data.i_cps2, data.i_cps3))
    full = [np.broadcast_to(x[:, :, None], shape).ravel() for x in (want_u, want_v)]
    assert i1.size == len(HA) * 4 * len(WAVES)
    for x in full:
        np.testing.assert_allclose(x[i1] + x[i2], x[i3], rtol=0, atol=1e-9)


# --------------------------------------------------------------------- dLux

WL = 4.8e-6
PIX = 30.0
HOLES = nrm.HOLES
PAIRS = list(combinations(range(len(HOLES)), 2))
TRIPLES = list(combinations(range(len(HOLES)), 3))
BINARY = (120.0, -80.0, 0.6)  # dra, ddec (mas), flux ratio: closure phases of order a radian


def turned(holes, rotation_deg):
    """Sky (East, North) of the holes when the mask's +y is at position angle ``rotation_deg``."""
    r = np.deg2rad(rotation_deg)
    x, y = holes[:, 0], holes[:, 1]
    return np.stack([x * np.cos(r) + y * np.sin(r), -x * np.sin(r) + y * np.cos(r)], axis=1)


@pytest.fixture(scope="module", params=[0.0, 37.0])
def masked(request):
    rotation = request.param
    holes = turned(HOLES, rotation)
    optics = nrm.dlux_optics(npix=384, pixel_mas=PIX, holes=holes)
    point = nrm.image_dlux(sky.point(), WL, optics)
    dra, ddec, flux = BINARY
    science = nrm.image_dlux(sky.mix([sky.point(), sky.point(dra, ddec)], [1.0, flux]), WL, optics)
    return {"rotation": rotation, "holes": holes, "point": point, "science": science}


@pytest.mark.validates("virgil.coverage.nrm_oidata", roots=["dlux"], headline="max_abs_peak_minus_1")
def test_nrm_baselines_sit_on_the_splodges_of_dlux(masked):
    data = coverage.nrm_oidata(wavelength_m=WL, rotation_deg=masked["rotation"], sigma_v2=0.004, sigma_cp_deg=0.3)
    # the errors held by the data: closure phases in radians (0.3 deg, typed by hand)
    assert data.d_vis.shape == (len(PAIRS),) and data.d_phi.shape == (len(TRIPLES),)
    assert np.all(np.abs(np.asarray(data.d_vis) - 0.004) < 1e-15)
    assert np.all(np.abs(np.asarray(data.d_phi) - 0.005235987755982988) < 1e-15)
    u, v = np.asarray(data.u), np.asarray(data.v)
    assert u.size == len(PAIRS)

    def transfer(du=0.0, dv=0.0, mirror=1.0):
        image = masked["point"]
        return np.abs(nrm.fourier(image, mirror * u + du, v + dv, WL, PIX)) / image.sum() * len(HOLES)

    peak = transfer()
    record("max_abs_peak_minus_1", np.max(np.abs(peak - 1)))
    assert np.all(np.abs(peak - 1) < 0.01)
    for du, dv in ((0.2, 0.0), (-0.2, 0.0), (0.0, 0.2), (0.0, -0.2)):
        assert np.max(transfer(du, dv) / peak) < 0.9
    # every splodge once: the 21 points are distinct, either sign
    b = np.stack([u, v], axis=1)
    apart = np.array([[np.hypot(*(p - q)), np.hypot(*(p + q))] for p, q in combinations(b, 2)])
    assert np.all(apart > 0.8)
    # wrong mappings: the mask mirrored East-West, and turned the other way
    mirrored = transfer(mirror=-1.0)
    record("control_mirrored_min_peak", np.min(mirrored))
    assert np.min(mirrored) < 0.3
    if masked["rotation"]:
        other = coverage.nrm_oidata(wavelength_m=WL, rotation_deg=-masked["rotation"])
        image = masked["point"]
        wrong = np.abs(nrm.fourier(image, np.asarray(other.u), np.asarray(other.v), WL, PIX))
        assert np.min(wrong / image.sum() * len(HOLES)) < 0.3


@pytest.mark.validates("virgil.coverage.nrm_oidata", roots=["dlux"], headline="max_dcp_rad")
def test_nrm_observables_of_a_binary_are_dluxs(masked):
    """virgil's V^2 and closure phases of a binary, on its own coverage, against the calibrated
    dLux images at our hole baselines, matched by hole labels."""
    holes = masked["holes"]
    base = np.array([holes[j] - holes[i] for i, j in PAIRS])
    vis = nrm.calibrated_vis_fn(masked["science"], masked["point"], WL, PIX)(base[:, 0], base[:, 1], WL)
    v_of = dict(zip(PAIRS, vis))
    data = coverage.nrm_oidata(wavelength_m=WL, rotation_deg=masked["rotation"]).with_model(
        vm.BinaryModelCartesian(*BINARY))
    labels = [tuple(int(s) - 1 for s in pair) for pair in np.asarray(data.stations)]
    assert sorted(labels) == PAIRS
    want_v2 = np.array([np.abs(v_of[p]) ** 2 for p in labels])
    triples, want_cp = [], []
    for i1, i2 in zip(np.asarray(data.i_cps1), np.asarray(data.i_cps2)):
        (a, b), (b2, c) = labels[i1], labels[i2]
        assert b == b2 and a < b < c
        triples.append((a, b, c))
        want_cp.append(np.angle(v_of[a, b] * v_of[b, c] * np.conj(v_of[a, c])))
    assert sorted(triples) == TRIPLES
    want_cp = np.array(want_cp)
    dv2 = np.max(np.abs(np.asarray(data.vis) - want_v2))
    dcp = np.max(np.abs(np.angle(np.exp(1j * (np.asarray(data.phi) - want_cp)))))
    record("max_dv2", dv2)
    record("max_dcp_rad", dcp)
    record(f"max_dcp_rad_rotation_{masked['rotation']:.0f}", dcp)
    assert dv2 < 2e-3 and dcp < 3e-3
    # wrong mapping: the closure phases with the other sign (the baselines reversed)
    control = np.max(np.abs(np.angle(np.exp(1j * (np.asarray(data.phi) + want_cp)))))
    record("control_cp_sign_rad", control)
    assert control > 0.3


# ---------------------------------------------------------------- orbitize!

TAU_REF = 58849.0
# sma (au), ecc, inc, aop, pan (rad), tau (fraction of period), plx (mas), mtot (M_sun)
ORBITS = [
    dict(sma=9.0, ecc=0.3, inc=0.9, aop=2.0, pan=0.7, tau=0.2, plx=8.0, mtot=1.5),
    dict(sma=1.2, ecc=0.82, inc=2.4, aop=5.1, pan=3.9, tau=0.77, plx=25.0, mtot=3.0),
    dict(sma=0.5, ecc=0.0, inc=0.2, aop=0.4, pan=5.8, tau=0.5, plx=40.0, mtot=2.2),
    dict(sma=3.0, ecc=0.55, inc=1.55, aop=3.6, pan=1.9, tau=0.03, plx=12.0, mtot=8.0),
]
EPOCHS = np.array([55000.0, 58849.0, 58850.3, 59211.7, 59999.9, 60500.25, 61888.8])
FLUX = 0.25


@pytest.fixture(scope="module")
def orbits():
    periods = ob.periods([(el["sma"], el["mtot"]) for el in ORBITS])
    assert min(periods) > 20 and max(el["sma"] * el["plx"] * (1 + el["ecc"]) for el in ORBITS) < 100
    positions = ob.ephemeris(ORBITS, EPOCHS, TAU_REF)
    return [(el, p, np.array(r["raoff"]), np.array(r["deoff"])) for el, p, r in zip(ORBITS, periods, positions)]


def moving(el, period):
    return vm.OrbitalBinary(KeplerOrbit(**ob.to_virgil(el, period, TAU_REF)), FLUX)


@pytest.mark.validates("virgil.models.OrbitalBinary", roots=["orbitize"], headline="max_dposition_mas")
def test_snapshots_of_the_binary_are_at_orbitizes_positions(orbits):
    off, control = [], []
    for el, period, ra, dec in orbits:
        at = [moving(el, period).at(float(t)) for t in EPOCHS]
        dra = np.array([float(np.asarray(s.dra)) for s in at])
        ddec = np.array([float(np.asarray(s.ddec)) for s in at])
        np.testing.assert_allclose([float(np.asarray(s.flux)) for s in at], FLUX, rtol=1e-15)
        off.append(np.abs(np.stack([dra - ra, ddec - dec])))
        # wrong mapping: aop read as the primary's argument of periastron (the point reflection)
        control.append(np.max(np.hypot(dra + ra, ddec + dec)))
    off, control = np.array(off), np.array(control)
    record("max_dposition_mas", np.max(off))
    record("control_primary_omega_mas", np.min(control))
    assert np.all(off < 1e-7)
    assert np.all(control > 1.0)


@pytest.mark.validates("virgil.models.OrbitalBinary", roots=["orbitize", "mathematics"], headline="max_dcp_rad")
def test_data_see_the_binary_at_each_samples_own_time(orbits):
    """V^2 and closure phases of data with one time per snapshot, against the closed-form binary at
    orbitize!'s position for that snapshot."""
    ground = np.array([[-9.925, -20.335], [14.887, 30.502], [103.306, 43.999]])
    wl = 2.2e-6
    uv = [array.snapshot_uv(ground, h, -40.0, -24.6276) for h in np.linspace(-3, 3, len(EPOCHS))]
    u, v = (np.concatenate([s[k] for s in uv]) for k in (0, 1))  # pairs (01, 02, 12) per snapshot
    start = 3 * np.arange(len(EPOCHS))
    data = OIData({
        "u": u, "v": v, "wavel": wl, "vis": np.ones(u.size), "d_vis": np.full(u.size, 0.01),
        "phi": np.zeros(len(EPOCHS)), "d_phi": np.full(len(EPOCHS), 0.01), "phi_unit": "rad",
        "i_cps1": start, "i_cps2": start + 2, "i_cps3": start + 1, "mjd": np.repeat(EPOCHS, 3),
    })
    worst_v2, worst_cp = [], []
    for el, period, ra, dec in orbits:
        got = data.with_model(moving(el, period))

        def closed(x, y):
            vis = (1 + FLUX * sky.vis_point(u, v, wl, np.repeat(x, 3), np.repeat(y, 3))) / (1 + FLUX)
            return np.abs(vis) ** 2, np.angle(vis[start] * vis[start + 2] * np.conj(vis[start + 1]))

        def misses(x, y):
            v2, cp = closed(x, y)
            return (np.abs(np.asarray(got.vis) - v2),
                    np.abs(np.angle(np.exp(1j * (np.asarray(got.phi) - cp)))))

        dv2, dcp = misses(ra, dec)
        worst_v2.append(np.max(dv2))
        worst_cp.append(np.max(dcp))
        assert np.all(dv2 < 1e-9) and np.all(dcp < 1e-9)
        # wrong mappings: every snapshot at the first epoch's position, and East-West mirrored
        assert np.max(misses(np.full_like(ra, ra[0]), np.full_like(dec, dec[0]))[1]) > 0.05
        assert np.max(misses(-ra, dec)[1]) > 0.05
    record("max_dv2", np.max(worst_v2))
    record("max_dcp_rad", np.max(worst_cp))
