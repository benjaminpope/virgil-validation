"""``virgil.orbits.GaiaEpochAstrometry`` against a blind reference (design/trust_specs/tc8_gaia.md).

The expected values come from ``_gaia_reference.py``, written from the TC8 reference spec alone (NumPy and SciPy). The signs and
units of the public Gaia layout are those of the Gaia DR4 documentation and Lindegren et al. (2012); the spec file cites each.
Each check takes the function under test as an argument, so that the controls can put a wrong version in its place and require
the same check to fail. All inputs are fixed arrays: nothing here draws random numbers.
"""

import ast
import dataclasses
import pathlib
import warnings

import numpy as np
import pytest

import _gaia_reference as reference
from evidence.plugin import record
from virgil.orbits import GaiaEpochAstrometry, KeplerOrbit

pytestmark = pytest.mark.x64

NODE = "virgil.orbits.GaiaEpochAstrometry"
CHECK = pytest.mark.validates(NODE, roots=["mathematics", "standards"])
READER = pytest.mark.validates(NODE, roots=["standards"])  # the published file layout
DOCS = pytest.mark.validates(NODE, roots=["self-consistency"])  # refusals: documented behaviour, nothing outside virgil
CONTROL = pytest.mark.validates(NODE, roots=["mathematics", "standards"], kind="control")

DR4_EPOCH = 57936.375  # J2017.5 TCB as an MJD
TOL = 1e-8  # mas; see the spec
JULIAN_YEAR = 365.25


# ------------------------------------------------------------------ cases


@dataclasses.dataclass(frozen=True)
class Orbit:
    period: float
    dt_peri: float
    ecc: float
    inc: float
    omega: float
    Omega: float
    a_mas: float
    t_ref: float


@dataclasses.dataclass(frozen=True)
class Case:
    orbit: Orbit
    mjd: np.ndarray
    psi: np.ndarray
    plxf: np.ndarray
    t_ref: float | None = DR4_EPOCH  # the data's reference time
    mass: float = 0.35  # m2 / (m1 + m2)
    light: float = 0.08  # F2 / (F1 + F2)
    dra0: float = 1.7
    ddec0: float = -2.3
    pm_ra: float = 11.0
    pm_dec: float = -7.5
    plx: float = 23.0

    @property
    def epoch(self):
        """The documented reference time of the barycentre: ``t_ref``, by default the first epoch."""
        return float(np.min(self.mjd)) if self.t_ref is None else self.t_ref


def sampling(orbit, n=96):
    """Times over about 2000 d, with points at and beside periastron; scan angles in every quadrant; parallax factors."""
    k = np.arange(n)
    spread = 56900.0 + 2000.0 * ((0.137 + k * 0.6180339887498949) % 1.0)
    first = orbit.t_ref + orbit.dt_peri
    passes = first + orbit.period * np.arange(np.ceil((56900.0 - first) / orbit.period), (58900.0 - first) // orbit.period + 1)
    passes = passes[:4]
    near = np.concatenate([passes, passes + 1e-3 * orbit.period, passes - 0.02 * orbit.period])
    mjd = np.concatenate([spread, near])
    j = np.arange(mjd.size)
    psi = -180.0 + 360.0 * ((j * np.sqrt(2.0)) % 1.0)
    psi[:4] = [0.0, 90.0, 180.0, -90.0]
    assert all(np.any((psi > low) & (psi < low + 90.0)) for low in (-180.0, -90.0, 0.0, 90.0))
    plxf = 0.95 * np.cos(2.39996 * j + 0.4)
    return mjd, psi, plxf


def case(orbit, **changes):
    mjd, psi, plxf = sampling(orbit)
    return Case(orbit, mjd, psi, plxf, **changes)


# e = 0, 0.6, 0.95, each face-on, edge-on and general, and one retrograde; 40 d to 800 d over 2000 d of data.
ORBITS = {
    "circular face-on": Orbit(400.0, 37.0, 0.0, 0.0, 40.0, 110.0, 12.0, 57936.375),
    "circular edge-on": Orbit(150.0, -20.0, 0.0, 90.0, 300.0, 15.0, 6.0, 57936.375),
    "circular general": Orbit(800.0, 111.0, 0.0, 63.0, 70.0, 200.0, 18.0, 57936.375),
    "e06 face-on": Orbit(95.0, 11.0, 0.6, 0.0, 210.0, 280.0, 9.0, 57936.375),
    "e06 edge-on": Orbit(520.0, -77.0, 0.6, 90.0, 15.0, 165.0, 14.0, 57936.375),
    "e06 general": Orbit(233.0, -51.0, 0.6, 63.0, 250.0, 130.0, 8.0, 57936.375),
    "e095 face-on": Orbit(300.0, 5.0, 0.95, 0.0, 95.0, 42.0, 10.0, 57936.375),
    "e095 edge-on": Orbit(40.0, 7.0, 0.95, 90.0, 145.0, 75.0, 5.0, 57936.375),
    "e095 general": Orbit(610.0, 80.0, 0.95, 63.0, 33.0, 310.0, 20.0, 57936.375),
    "e095 retrograde": Orbit(333.0, -140.0, 0.95, 137.0, 320.0, 250.0, 15.0, 57936.375),
}
GENERAL = ORBITS["e06 general"]


def bound_orbits():
    return [case(orbit) for orbit in ORBITS.values()]


def single_terms():
    """One term at a time: the others are zero, and equal mass and light hides the orbit."""
    off = dict(mass=0.5, light=0.5, dra0=0.0, ddec0=0.0, pm_ra=0.0, pm_dec=0.0, plx=0.0)
    return {
        "offset": case(GENERAL, **{**off, "dra0": 1.7, "ddec0": -2.3}),
        "proper motion": case(GENERAL, **{**off, "pm_ra": 11.0, "pm_dec": -7.5}),
        "parallax": case(GENERAL, **{**off, "plx": 23.0}),
        "orbit": case(GENERAL, **{**off, "mass": 0.35, "light": 0.08}),
    }


def two_reference_times():
    later = dataclasses.replace(GENERAL, t_ref=58400.0)
    return [case(later), case(later, t_ref=57100.0), case(later, t_ref=None), case(GENERAL, t_ref=59000.0)]


def photocentres():
    return {
        "dark secondary": case(GENERAL, mass=0.4, light=0.0),
        "equal mass and light": case(GENERAL, mass=0.5, light=0.5),
        "companion brighter than its mass share": case(GENERAL, mass=0.2, light=0.7),
    }


# ------------------------------------------------------------------ predicted position


def expected(c):
    """The reference's along-scan position for a case."""
    o = c.orbit
    east, north = reference.relative_position(
        c.mjd - o.t_ref, o.period, o.ecc, o.inc, o.omega, o.Omega, o.a_mas, o.dt_peri
    )
    east_photo, north_photo = reference.photocentre_offset(east, north, c.mass, c.light)
    east_bary, north_bary = reference.barycentre_position(c.mjd - c.epoch, 0.0, c.dra0, c.ddec0, c.pm_ra, c.pm_dec)
    return reference.along_scan(east_bary + east_photo, north_bary + north_photo, c.psi, c.plx, c.plxf)


def virgil_model(c, phot_scale=None):
    data = GaiaEpochAstrometry(c.mjd, np.zeros_like(c.mjd), 0.1, c.psi, c.plxf, t_ref=c.t_ref)
    scale = c.mass - c.light if phot_scale is None else phot_scale  # f - beta
    return np.asarray(
        data.model(KeplerOrbit(**dataclasses.asdict(c.orbit)), scale, c.dra0, c.ddec0, c.pm_ra, c.pm_dec, c.plx)
    )


def largest_error(predict, cases):
    return max(float(np.max(np.abs(predict(c) - expected(c)))) for c in cases)


def check_model(predict, cases):
    worst = largest_error(predict, cases)
    assert worst <= TOL, f"largest along-scan error {worst:.3g} mas"
    return worst


@CHECK
@pytest.mark.parametrize("name", list(ORBITS))
def test_bound_orbits(name):
    record("max_error_mas", check_model(virgil_model, [case(ORBITS[name])]))


@CHECK
@pytest.mark.parametrize("term", ["offset", "proper motion", "parallax", "orbit"])
def test_each_term_alone(term):
    c = single_terms()[term]
    assert np.max(np.abs(expected(c))) > 0.5  # the term is there to be seen
    record("max_error_mas", check_model(virgil_model, [c]))


@CHECK
def test_data_and_orbit_reference_times_differ():
    record("max_error_mas", check_model(virgil_model, two_reference_times()))


@CHECK
@pytest.mark.parametrize("name", list(photocentres()))
def test_photocentre(name):
    c = photocentres()[name]
    record("max_error_mas", check_model(virgil_model, [c]))
    no_orbit = dataclasses.replace(c, orbit=dataclasses.replace(c.orbit, a_mas=0.0))
    moves = virgil_model(c) - virgil_model(no_orbit)
    if name == "equal mass and light":
        assert np.max(np.abs(moves)) <= TOL
    else:  # towards the primary for a dark secondary, towards the secondary for a bright one
        east, north = reference.relative_position(
            c.mjd - c.orbit.t_ref, c.orbit.period, c.orbit.ecc, c.orbit.inc, c.orbit.omega, c.orbit.Omega,
            c.orbit.a_mas, c.orbit.dt_peri,
        )
        secondary = reference.along_scan(east, north, c.psi, 0.0, 0.0)
        sign = -1.0 if c.light < c.mass else 1.0
        assert np.max(np.abs(secondary)) > 0.5
        assert np.all(sign * moves * secondary >= -TOL)


# ------------------------------------------------------------------ likelihood


def likelihood_data():
    """A case with every term, made-up measurements around the reference and unequal errors."""
    c = case(GENERAL)
    j = np.arange(c.mjd.size)
    d_cp = 0.05 + 0.25 * ((j * 0.37) % 1.0)
    cp = expected(c) + 1.5 * d_cp * np.sin(1.7 * j + 0.2)
    return c, cp, d_cp


def arguments(c):
    orbit = KeplerOrbit(**dataclasses.asdict(c.orbit))
    return orbit, c.mass - c.light, c.dra0, c.ddec0, c.pm_ra, c.pm_dec, c.plx


def virgil_likelihood(c, cp, d_cp, jitter):
    """``(errors, whitened residuals, log density)`` from the data's own methods."""
    data = GaiaEpochAstrometry(c.mjd, cp, d_cp, c.psi, c.plxf, t_ref=c.t_ref)
    return (
        np.asarray(data.errors(jitter)),
        np.asarray(data.whitened_residuals(*arguments(c), jitter=jitter)),
        float(data.loglike(*arguments(c), jitter=jitter)),
    )


def check_likelihood(evaluate):
    c, cp, d_cp = likelihood_data()
    worst = 0.0
    for jitter in (0.0, 0.3):
        errors, residuals, loglike = evaluate(c, cp, d_cp, jitter)
        sigma = np.sqrt(d_cp**2 + jitter**2)
        want = (cp - expected(c)) / sigma
        want_loglike = reference.log_density(cp, expected(c), d_cp, jitter)
        tol = TOL / sigma
        tol_loglike = float(np.sum(np.abs(want) * tol)) + 1e-12 * abs(want_loglike)
        assert np.all(np.abs(errors - sigma) <= 1e-12 * sigma), "errors"
        assert np.all(np.abs(residuals - want) <= tol), f"residuals differ by {np.max(np.abs(residuals - want)):.3g}"
        assert abs(loglike - want_loglike) <= tol_loglike, f"log density differs by {abs(loglike - want_loglike):.3g}"
        worst = max(worst, float(np.max(np.abs(residuals - want))))
    return worst


@CHECK
def test_whitened_residuals_and_log_density():
    record("max_residual_error", check_likelihood(virgil_likelihood))


@CHECK
def test_term():
    c, cp, d_cp = likelihood_data()
    data = GaiaEpochAstrometry(c.mjd, cp, d_cp, c.psi, c.plxf, t_ref=c.t_ref)

    def params(values):
        return arguments(c)

    plain, jittered = data.term(params), data.term(params, jitter="s")
    assert jittered.has_log_norm and not plain.has_log_norm  # fit adds the normalization only if told to
    plain_loglike = reference.log_density(cp, expected(c), d_cp, 0.0)
    plain_tol = np.sum(np.abs((cp - expected(c)) / d_cp) * TOL / d_cp) + 1e-12 * abs(plain_loglike)
    assert abs(float(plain.loglike({})) - plain_loglike) <= plain_tol
    sigma = np.sqrt(d_cp**2 + 0.3**2)
    want = (cp - expected(c)) / sigma
    assert np.all(np.abs(np.asarray(plain({})) - (cp - expected(c)) / d_cp) <= TOL / d_cp)
    assert np.all(np.abs(np.asarray(jittered({"s": 0.3})) - want) <= TOL / sigma)
    assert float(jittered.log_norm({"s": 0.3})) == pytest.approx(np.sum(np.log(sigma)), rel=1e-12)
    want_loglike = reference.log_density(cp, expected(c), d_cp, 0.3)
    tol = np.sum(np.abs(want) * TOL / sigma) + 1e-12 * abs(want_loglike)
    assert abs(float(jittered.loglike({"s": 0.3})) - want_loglike) <= tol


# ------------------------------------------------------------------ VOTable

SOURCE = 4000000000000000001  # its neighbour differs by one, which a float cannot tell apart
TANGENT = (123.456789012345, -45.678901234567)
TRANSIT = 100000000000000001  # ids differ by one; floats this large are 16 or more apart
NULL_TIME = -(2**63)
NS_PER_DAY = 86400e9
MJD_J2010 = 55197.0
N_CCD = 10  # SM, AF1 to AF9


def transits(source=SOURCE, offset=0.0):
    """Six made-up transits in the public column layout: the rows of a VOTable, before masking."""
    psi0 = [37.0, -112.0, 179.96, 95.0, 10.0, -60.0]
    rows = []
    for i, psi_start in enumerate(psi0):
        j = np.arange(N_CCD)
        time = int((56950.0 + 290.0 * i - MJD_J2010) * NS_PER_DAY) + j * 4_850_000_000
        rows.append(
            dict(
                source_id=source,
                ra0=TANGENT[0],
                dec0=TANGENT[1],
                transit_id=TRANSIT + i,
                obs_time_tcb=[int(t) for t in time],
                obs_time_bary_corr=float(np.float32((-1) ** i * (3.1e11 - 4.0e10 * i))),
                scan_pos_angle=[float((psi_start + 0.012 * m + 180.0) % 360.0 - 180.0) for m in j],
                parallax_factor_al=float(np.float32(0.9 * np.cos(1.9 * i + 0.3))),
                centroid_pos_al=[float(offset + 3.0 * np.sin(i + 0.7 * m) + 0.01 * m) for m in j],
                centroid_pos_error_al=[float(np.float32(0.05 + 0.013 * ((3 * m + i) % 7))) for m in j],
                used_by_agis_al=[True] * N_CCD,
                multipeak=False,
                blended=False,
            )
        )
    for row in rows:  # the Sky Mapper entry looks valid and must still be dropped
        row["centroid_pos_al"][0] = 999.0
    rows[0]["centroid_pos_al"][3] = np.nan
    rows[1]["scan_pos_angle"][5] = np.nan
    rows[1]["centroid_pos_error_al"][6] = np.nan
    rows[2]["obs_time_tcb"][4] = NULL_TIME
    rows[3]["used_by_agis_al"][2] = False
    rows[3]["used_by_agis_al"][7] = None
    rows[3]["centroid_pos_al"][9] = np.nan  # no AF9 in row 4
    rows[4]["parallax_factor_al"] = np.nan  # the whole transit goes
    rows[5]["obs_time_bary_corr"] = np.nan  # and this one
    return rows


FIELDS = {  # name: (datatype, arraysize, unit)
    "source_id": ("long", None, None),
    "ra0": ("double", None, "deg"),
    "dec0": ("double", None, "deg"),
    "transit_id": ("long", None, None),
    "obs_time_tcb": ("long", "*", "ns"),
    "obs_time_bary_corr": ("float", None, "ns"),
    "scan_pos_angle": ("double", "*", "deg"),
    "parallax_factor_al": ("float", None, None),
    "centroid_pos_al": ("double", "*", "mas"),
    "centroid_pos_error_al": ("float", "*", "mas"),
    "used_by_agis_al": ("boolean", "*", None),
    "multipeak": ("boolean", None, None),
    "blended": ("boolean", None, None),
}


def cell(value):
    if isinstance(value, list):
        return " ".join(cell(x) for x in value)
    if value is None:
        return "?"
    if isinstance(value, bool):
        return "T" if value else "F"
    if isinstance(value, float) and np.isnan(value):
        return "NaN"
    return repr(value)


def write_votable(path, rows, release="Gaia DR4", datalink=False, without=()):
    """A VOTable in the layout of the DR4 ``epoch_astrometry`` table. ``datalink`` puts the source and tangent point in PARAMs."""
    moved = ("source_id", "ra0", "dec0")
    names = [n for n in FIELDS if n not in without and not (datalink and n in moved)]
    params = [] if release is None else [f'<PARAM name="release" datatype="char" arraysize="*" value="{release}"/>']
    if datalink:
        params += [
            f'<PARAM name="{n}" datatype="{FIELDS[n][0]}" value="{rows[0][n]!r}"/>' for n in moved if n not in without
        ]
    fields = []
    for name in names:
        datatype, arraysize, unit = FIELDS[name]
        attributes = f'name="{name}" datatype="{datatype}"'
        attributes += f' arraysize="{arraysize}"' if arraysize else ""
        attributes += f' unit="{unit}"' if unit else ""
        null = f'<VALUES null="{NULL_TIME}"/>' if name == "obs_time_tcb" else ""
        fields.append(f"<FIELD {attributes}>{null}</FIELD>")
    body = "".join("<TR>" + "".join(f"<TD>{cell(row[n])}</TD>" for n in names) + "</TR>\n" for row in rows)
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
        f'<RESOURCE type="results"><TABLE>{"".join(params)}{"".join(fields)}'
        f"<DATA><TABLEDATA>{body}</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>\n"
    )
    return path


def measurements(rows, keep_unused=False):
    """The CCD measurements the file holds: ``(row, mjd, cp, d_cp, psi, plxf)``, one row each, in time order.

    ``row`` numbers the transit: its id would not survive the float array.
    """
    out = []
    for i, row in enumerate(rows):
        for m in range(1, N_CCD):  # AF1 to AF9
            values = (
                row["obs_time_tcb"][m],
                row["obs_time_bary_corr"],
                row["centroid_pos_al"][m],
                row["centroid_pos_error_al"][m],
                row["scan_pos_angle"][m],
                row["parallax_factor_al"],
            )
            time, correction, cp, d_cp, psi, plxf = values
            if time == NULL_TIME or any(np.isnan(x) for x in values[1:]):
                continue
            if not (keep_unused or row["used_by_agis_al"][m]):
                continue
            mjd = MJD_J2010 + (time + correction) / NS_PER_DAY
            out.append((i, mjd, cp, d_cp, psi, plxf))
    return np.array(sorted(out, key=lambda x: x[1]))


def merged(rows):
    """Inverse-variance weighted means per transit; the scan angle is averaged as a direction on the circle."""
    table = measurements(rows)
    out = []
    for transit in np.unique(table[:, 0]):
        _, mjd, cp, d_cp, psi, plxf = table[table[:, 0] == transit].T
        w = d_cp**-2
        mean = lambda x: np.sum(w * x) / np.sum(w)
        offsets = np.angle(np.exp(1j * np.deg2rad(psi - psi[0])), deg=True)
        out.append((transit, mean(mjd), mean(cp), np.sum(w) ** -0.5, psi[0] + mean(offsets), mean(plxf)))
    return np.array(sorted(out, key=lambda x: x[1]))


def check_read(data, want):
    _, mjd, cp, d_cp, psi, plxf = want.T
    order = np.argsort(np.asarray(data.dt))
    assert data.t_ref == DR4_EPOCH
    assert (data.ra_ref, data.dec_ref) == TANGENT
    assert np.asarray(data.dt).shape == mjd.shape, f"{np.asarray(data.dt).size} measurements, not {mjd.size}"
    assert np.max(np.abs(data.t_ref + np.asarray(data.dt)[order] - mjd)) <= 1e-10
    for name, values in (("cp", cp), ("d_cp", d_cp), ("plxf", plxf)):
        got = np.asarray(getattr(data, name))[order]
        assert np.all(np.abs(got - values) <= 1e-12 * np.maximum(np.abs(values), 1.0)), name
    turn = np.angle(np.exp(1j * np.deg2rad(np.asarray(data.scan_angle)[order] - psi)), deg=True)
    assert np.max(np.abs(turn)) <= 1e-10, "scan angle"


@READER
@pytest.mark.parametrize("keep_unused", [False, True], ids=["AGIS only", "all CCDs"])
def test_from_votable(tmp_path, keep_unused):
    rows = transits()
    path = write_votable(tmp_path / "one.vot", rows)
    data = GaiaEpochAstrometry.from_votable(path, drop_agis_flagged=not keep_unused)
    want = measurements(rows, keep_unused)
    assert len(want) == (31 if keep_unused else 29)  # 36 AF entries of four transits, less 5 masked (and 2 unused)
    check_read(data, want)


@READER
def test_from_votable_merged(tmp_path):
    rows = transits()
    want = merged(rows)
    assert len(want) == 4
    across = np.array(rows[2]["scan_pos_angle"][1:])
    assert across.max() > 179.9 and across.min() < -179.9  # this transit straddles +-180 deg
    data = GaiaEpochAstrometry.from_votable(write_votable(tmp_path / "one.vot", rows), merge_transits=True)
    check_read(data, want)


@READER
@pytest.mark.parametrize("datalink", [False, True], ids=["table", "datalink"])
def test_from_votable_picks_the_source(tmp_path, datalink):
    first, second = transits(SOURCE), transits(SOURCE + 1, offset=40.0)
    if datalink:
        data = GaiaEpochAstrometry.from_votable(write_votable(tmp_path / "s.vot", second, datalink=True))
        check_read(data, measurements(second))
        return
    path = write_votable(tmp_path / "two.vot", first + second)
    for source, rows in ((SOURCE, first), (SOURCE + 1, second)):
        check_read(GaiaEpochAstrometry.from_votable(path, source_id=source), measurements(rows))


@READER
@pytest.mark.parametrize("flag", ["multipeak", "blended"])
def test_from_votable_warns_and_keeps(tmp_path, flag):
    rows = transits()
    rows[1][flag] = True
    path = write_votable(tmp_path / "one.vot", rows)
    with pytest.warns(UserWarning, match=f"are {flag}"):
        data = GaiaEpochAstrometry.from_votable(path)
    check_read(data, measurements(rows))


@READER
@pytest.mark.parametrize("flag", ["multipeak", "blended"])
def test_from_votable_does_not_warn_for_a_dropped_transit(tmp_path, flag):
    rows = transits()
    rows[4][flag] = rows[5][flag] = True  # neither has a parallax factor or a time, so neither is kept
    path = write_votable(tmp_path / "one.vot", rows)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = GaiaEpochAstrometry.from_votable(path)
    assert not [w for w in caught if f"are {flag}" in str(w.message)]
    check_read(data, measurements(rows))


# ------------------------------------------------------------------ refusals


@DOCS
@pytest.mark.parametrize(
    "changes",
    [
        dict(mjd=[], cp=[], scan_angle=[], plxf=[]),
        dict(cp=[1.0, 2.0]),
        dict(scan_angle=[1.0, 2.0]),
        dict(plxf=[1.0, 2.0]),
        dict(d_cp=0.0),
        dict(d_cp=[0.1, -0.1, 0.1]),
        dict(d_cp=np.nan),
        dict(d_cp=np.inf),
    ],
    ids=["empty", "cp shape", "scan shape", "plxf shape", "d_cp zero", "d_cp negative", "d_cp nan", "d_cp inf"],
)
def test_constructor_refuses(changes):
    good = dict(
        mjd=[57000.0, 57100.0, 57200.0], cp=[0.0] * 3, d_cp=0.1, scan_angle=[0.0, 40.0, 80.0], plxf=[0.1, 0.2, 0.3]
    )
    GaiaEpochAstrometry(**good)
    with pytest.raises(ValueError):
        GaiaEpochAstrometry(**{**good, **changes})


def varying_tangent():
    rows = transits()
    rows[1]["ra0"] += 1e-3
    return rows


def nothing_left():
    rows = transits()
    for row in rows:
        row["used_by_agis_al"] = [False] * N_CCD
    return rows


REFUSALS = {  # name: (error, rows, how the file is written, keywords of from_votable)
    "DR3": (ValueError, transits, dict(release="Gaia DR3"), {}),
    "DR5": (NotImplementedError, transits, dict(release="Gaia DR5"), {}),
    "no release": (ValueError, transits, dict(release=None), {}),
    "no source_id": (ValueError, transits, dict(without=("source_id",)), {}),
    "no tangent point": (ValueError, transits, dict(without=("ra0",)), {}),
    "tangent point varies": (ValueError, varying_tangent, {}, {}),
    "absent source": (ValueError, transits, {}, dict(source_id=SOURCE + 1)),
    "ambiguous": (ValueError, lambda: transits() + transits(SOURCE + 1), {}, {}),
    "nothing left": (ValueError, nothing_left, {}, {}),
    "float source_id": (TypeError, transits, {}, dict(source_id=float(SOURCE))),
}


@DOCS
@pytest.mark.parametrize("name", list(REFUSALS))
def test_from_votable_refuses(tmp_path, name):
    error, rows, written, keywords = REFUSALS[name]
    path = write_votable(tmp_path / "bad.vot", rows(), **written)
    with pytest.raises(error):
        GaiaEpochAstrometry.from_votable(path, **keywords)


# ------------------------------------------------------------------ controls


def swapped(c):
    return virgil_model(dataclasses.replace(c, psi=90.0 - c.psi))


def negated(c):
    return virgil_model(dataclasses.replace(c, psi=-c.psi))


def photocentre_plus(c):
    return virgil_model(c, phot_scale=c.light - c.mass)


def parallax_flipped(c):
    return virgil_model(dataclasses.replace(c, plx=-c.plx))


def years_of_365(c):
    stretch = JULIAN_YEAR / 365.0
    return virgil_model(dataclasses.replace(c, pm_ra=c.pm_ra * stretch, pm_dec=c.pm_dec * stretch))


def epoch_from_orbit(c):
    years = (c.epoch - c.orbit.t_ref) / JULIAN_YEAR
    return virgil_model(dataclasses.replace(c, dra0=c.dra0 + c.pm_ra * years, ddec0=c.ddec0 + c.pm_dec * years))


def node_turned(c):
    orbit = dataclasses.replace(c.orbit, Omega=c.orbit.Omega + 180.0)
    return virgil_model(dataclasses.replace(c, orbit=orbit))


def sense_reversed(c):
    """Not a sign flip: for positions alone the node, omega and +phot_scale mistakes are all the same one."""
    orbit = dataclasses.replace(c.orbit, inc=180.0 - c.orbit.inc)
    return virgil_model(dataclasses.replace(c, orbit=orbit))


WRONG = {  # name: (wrong version, the checks' cases it is tried on)
    "sin and cos of the scan angle swapped": (swapped, bound_orbits),
    "scan angle negated": (negated, bound_orbits),
    "photocentre with +phot_scale": (photocentre_plus, lambda: [single_terms()["orbit"]]),
    "parallax sign flipped": (parallax_flipped, lambda: [single_terms()["parallax"]]),
    "years of 365 d": (years_of_365, lambda: [single_terms()["proper motion"]]),
    "proper motion epoch from the orbit": (epoch_from_orbit, two_reference_times),
    "node rotated by 180 deg": (node_turned, lambda: [single_terms()["orbit"]]),
    "sense of rotation reversed": (sense_reversed, lambda: [single_terms()["orbit"]]),
}


@CONTROL
@pytest.mark.parametrize("name", list(WRONG))
def test_wrong_version_is_rejected(name):
    wrong, cases = WRONG[name]
    with pytest.raises(AssertionError):
        check_model(wrong, cases())
    miss = largest_error(wrong, cases())
    record("max_error_mas", miss)
    assert miss > 0.01  # far above the tolerance, at the size of a Gaia error


@CONTROL
@pytest.mark.parametrize(
    "part, message",
    [(0, "errors"), (1, "residuals differ"), (2, "log density differs")],
    ids=["errors", "residuals", "log density"],
)
def test_jitter_added_linearly_is_rejected(part, message):
    """One part at a time, so that each assertion of the check is shown to refuse it on its own."""

    def linear(c, cp, d_cp, jitter):
        parts = list(virgil_likelihood(c, cp, d_cp, jitter))
        parts[part] = virgil_likelihood(c, cp, d_cp + jitter, 0.0)[part]
        return parts

    with pytest.raises(AssertionError, match=message):
        check_likelihood(linear)


# ------------------------------------------------------------------ the reference


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference")
def test_reference_checks_itself():
    reference._self_check()


@pytest.mark.validates(NODE, roots=["mathematics"], kind="guard")
def test_reference_uses_only_numpy_and_scipy():
    imported = set()
    for node in ast.walk(ast.parse(pathlib.Path(reference.__file__).read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported == {"numpy", "scipy"}
