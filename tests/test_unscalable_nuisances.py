"""``virgil.imaging.unscalable_nuisances`` (design/trust_specs/tc6_small_nodes.md).

An empty list must mean that multiplying every error by s divides chi-squared by s squared; with each documented nuisance the
list is not empty and that scaling fails. Errors are multiplied in a second OIFITS file, not by virgil. No random inputs.

Premise: chi-squared is the sum of squares of virgil's ``whitened_residuals``, because the function describes how virgil's own
covariance behaves. ``whitened_residuals`` has its own checks against eht-imaging, fouriever and mathematics.
"""

import equinox as eqx
import numpy as np
import pytest
from scipy.special import j1

import virgil.models as vm
from evidence.plugin import record
from virgil.imaging import unscalable_nuisances
from virgil.likelihood import whitened_residuals
from virgil.oidata import OIData
from virgil.oifits import write_oifits

pytestmark = pytest.mark.x64

NODE = "virgil.imaging.unscalable_nuisances"
ROOTS = ["mathematics"]
TOL = 1e-9  # roundoff of the whitening
FAILS = 1e-2  # a nuisance several times the errors changes chi-squared s^2 by far more
SCALES = (0.5, 3.0)
DIAM = 1.2  # mas, of the data and of the model
MODEL = vm.System(star=vm.UniformDisk(DIAM))

MAS = np.pi / 180.0 / 3600.0 / 1000.0
WL = np.linspace(2.05e-6, 2.35e-6, 5)
UTS = np.array([[-9.9, -20.3, 0.0], [14.9, 30.5, 0.0], [44.9, 66.2, 0.0], [103.3, 44.0, 0.0]])
NFRAME = 3
SIG_V2, SIG_AMP, SIG_CP, SIG_PHI, SIG_FLUX = 0.01, 0.01, 1.0, 1.0, 0.01  # CP and visphi errors in degrees


def disk(u, v):
    """Visibility of the model's own 1.2 mas uniform disk, u and v in metres, one row per baseline."""
    x = np.pi * DIAM * MAS * np.hypot(u, v)[:, None] / WL[None, :]
    return 2 * j1(x) / x


def tables(s=1.0, ntel=4, amptyp="absolute", signal=()):
    """OIFITS tables with every error multiplied by ``s``. The values are the model's plus a sin pattern of one error, plus
    the residuals named in ``signal``, each several times the prior width of the nuisance that takes it up: "gain", a factor
    per frame and baseline on the amplitudes; "offset", an offset per frame on the closure phases; "slope", an offset and
    slope per spectrum on the differential phases; "curve", one curvature on every differential-phase spectrum; "level", a
    grey factor 1.3 on the fluxes and correlated fluxes; "grey" and "tilt", one factor on every amplitude and one offset on
    every closure phase, the shape of the single modes."""
    pairs = [(i, j) for i in range(ntel) for j in range(i + 1, ntel)]
    tris = [(i, j, k) for i in range(ntel) for j in range(i + 1, ntel) for k in range(j + 1, ntel)]
    x = np.linspace(-1.0, 1.0, WL.size)
    wiggle = np.sin(7.0 * np.arange(WL.size) + 1.0)
    v2rows, t3rows, frows = [], [], []
    for f in range(NFRAME):
        mjd = 60000.0 + f / 24
        a = 0.4 * f - 0.4
        pos = UTS[:ntel, :2] @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        for b, (i, j) in enumerate(pairs):
            v2rows.append((mjd, i, j, *(pos[j] - pos[i]), 1.0 + 0.2 * np.cos(2.0 * f + b), np.cos(b + 2.0 * f)))
        for t, (i, j, k) in enumerate(tris):
            t3rows.append((mjd, (i, j, k), pos[j] - pos[i], pos[k] - pos[j]))
        for i in range(ntel):
            frows.append((mjd, i))
    n, t = len(v2rows), len(t3rows)
    mjd_v = np.array([r[0] for r in v2rows])
    sta_v = np.array([[r[1] + 1, r[2] + 1] for r in v2rows])
    U, V = np.array([r[3] for r in v2rows]), np.array([r[4] for r in v2rows])
    gain = np.array([r[5] for r in v2rows])[:, None] if "gain" in signal else np.ones((n, 1))
    level = 1.3 if "level" in signal else 1.0
    ph = np.array([r[6] for r in v2rows])[:, None]
    phi = 12.0 * ph * (1 + x) if "slope" in signal else np.zeros((n, WL.size))
    phi = phi + (15.0 * x**2 if "curve" in signal else 0.0)
    offset = np.array([15.0 * np.cos(r[0] * 24 * 2.0) for r in t3rows])[:, None] if "offset" in signal else 0.0
    offset = offset + (15.0 if "tilt" in signal else 0.0)  # one mode: the same on every closure phase
    if "grey" in signal:  # one mode: the same factor on every amplitude
        gain = 1.2 * gain
    vis = disk(U, V)
    u1, v1 = (np.array([r[2][q] for r in t3rows]) for q in (0, 1))
    u2, v2 = (np.array([r[3][q] for r in t3rows]) for q in (0, 1))
    t3 = disk(u1, v1) * disk(u2, v2) * disk(u1 + u2, v1 + v2)
    return {
        "OI_WAVELENGTH": {"EFF_WAVE": WL, "EFF_BAND": np.full(WL.size, 2e-8)},
        "OI_VIS2": {"MJD": mjd_v, "UCOORD": U, "VCOORD": V, "STA_INDEX": sta_v,
                    "VIS2DATA": vis**2 * gain**2 + SIG_V2 * wiggle, "VIS2ERR": np.full((n, WL.size), s * SIG_V2)},
        "OI_VIS": {"MJD": mjd_v, "UCOORD": U, "VCOORD": V, "STA_INDEX": sta_v, "AMPTYP": amptyp, "PHITYP": "differential",
                   "VISAMP": np.abs(vis) * gain * (level if amptyp == "correlated flux" else 1.0) + SIG_AMP * wiggle, "VISAMPERR": np.full((n, WL.size), s * SIG_AMP),
                   "VISPHI": phi + SIG_PHI * wiggle,
                   "VISPHIERR": np.full((n, WL.size), s * SIG_PHI)},
        "OI_T3": {"MJD": np.array([r[0] for r in t3rows]), "U1COORD": u1, "V1COORD": v1, "U2COORD": u2, "V2COORD": v2,
                  "STA_INDEX": np.array([[q + 1 for q in r[1]] for r in t3rows]),
                  "T3PHI": offset + SIG_CP * wiggle * np.ones((t, 1)),
                  "T3PHIERR": np.full((t, WL.size), s * SIG_CP),
                  "T3AMP": np.abs(t3) * 1.05 + SIG_AMP * wiggle, "T3AMPERR": np.full((t, WL.size), s * SIG_AMP)},
        "OI_FLUX": {"MJD": np.array([r[0] for r in frows]), "STA_INDEX": np.array([[r[1] + 1] for r in frows]),
                    "FLUXDATA": level + SIG_FLUX * wiggle * np.ones((len(frows), 1)),
                    "FLUXERR": np.full((len(frows), WL.size), s * SIG_FLUX)},
        "info": {"OBJECT": "test", "INSNAME": "SIM", "ARRNAME": "VLTI", "STAXY": UTS[:ntel, :2]},
    }


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """path(s, ntel, amptyp): the file with every error multiplied by s."""
    root, made = tmp_path_factory.mktemp("tc6"), {}

    def path(s=1.0, ntel=4, amptyp="absolute", signal=()):
        key = (s, ntel, amptyp, signal)
        if key not in made:
            made[key] = str(write_oifits(tables(*key), root / f"{len(made)}.fits"))
        return made[key]

    return path


def mode(size, width):
    """One nuisance mode over ``size`` samples: the same value on all of them."""
    return np.full((1, size), width)


def phase_modes(d):
    """Curvature in wavenumber, one mode for all baselines: the shape the data's differential phases carry."""
    x = 1.0 / np.asarray(d.wavel)
    x = 2 * (x - x.min()) / (x.max() - x.min()) - 1
    return (0.03 * x**2)[None, :]


def load(path, extras=()):
    return OIData(path, extras=extras)


def phi_block(path, extras=("visphi",), **kw):
    d = load(path, extras)
    if kw.pop("modes", False):
        kw["modes"] = phase_modes(d)
    return d.with_continuum(**kw)


FLUX_SCALE = (1.0, 0.1)  # against a data level of 1.3

ALL = {"signal": ("gain", "offset", "slope", "curve", "level")}
GAIN, OFFSET, LEVEL = ({"signal": (name,)} for name in ("gain", "offset", "level"))
SLOPE, CURVE, BOTH = ({"signal": names} for names in (("slope",), ("curve",), ("slope", "curve")))

def four(path):
    """Gains, closure offsets, normalized flux and a differential-phase prior together."""
    d = phi_block(path, ("nflux", "visphi"), prior_width=0.05)
    return d.with_gains(telescope=0.03, baseline=0.03).with_closure_offsets(triangle=0.05)


FOUR = {"signal": ("gain", "offset", "level", "slope")}

# name -> (build(path), file settings)
EMPTY = {
    "plain": (load, ALL),
    "three telescopes": (load, {"ntel": 3, **ALL}),
    "visamp": (lambda p: load(p, ("visamp",)), ALL),
    "t3amp": (lambda p: load(p, ("t3amp",)), ALL),
    "visphi projected": (lambda p: load(p, ("visphi",)), ALL),
    "all plain blocks": (lambda p: load(p, ("visamp", "t3amp", "visphi")), ALL),
    "visphi nuisances removed": (lambda p: phi_block(p, prior_width=0.1, modes=True).with_continuum(
        prior_width=None, modes=None), ALL),
}
NUISANCE = {
    "gains": (lambda p: load(p).with_gains(telescope=0.03, baseline=0.03), GAIN),
    "gain modes": (lambda p: load(p).with_gains(modes=mode(load(p).u.size, 0.03)), {"signal": ("grey",)}),
    "triangle offsets": (lambda p: load(p).with_closure_offsets(triangle=0.05), OFFSET),
    "baseline offsets": (lambda p: load(p).with_closure_offsets(baseline=0.03), OFFSET),
    "offset modes": (lambda p: load(p).with_closure_offsets(modes=mode(load(p).phi.size, 0.03)), {"signal": ("tilt",)}),
    "nflux": (lambda p: load(p, ("nflux",)), LEVEL),  # virgil's default scale prior, (1, 0.1)
    "flux": (lambda p: load(p, ("flux",)).with_flux_scale(scale=FLUX_SCALE), LEVEL),
    "corrflux": (lambda p: load(p, ("visamp",)).with_flux_scale(scale=FLUX_SCALE, kinds="corrflux"),
                 {"amptyp": "correlated flux", **LEVEL}),
    "visphi prior width": (lambda p: phi_block(p, prior_width=0.05), SLOPE),
    "visphi modes": (lambda p: phi_block(p, modes=True), CURVE),
    "visphi both": (lambda p: phi_block(p, prior_width=0.05, modes=True), BOTH),
    "four together": (four, FOUR),
    "plain block before a nuisance": (lambda p: phi_block(p, ("visamp", "visphi"), prior_width=0.05), SLOPE),
}


def chi2(data):
    return float(np.sum(np.asarray(whitened_residuals(MODEL, data)) ** 2))


def departures(files, build, settings):
    """|chi2(s) s^2 / chi2(1) - 1| for each s."""
    one = chi2(build(files(1.0, **settings)))
    assert np.isfinite(one) and one > 1.0
    return [abs(chi2(build(files(s, **settings))) * s**2 / one - 1) for s in SCALES]


def check(files, name, empty, function=unscalable_nuisances):
    build, settings = (EMPTY if empty else NUISANCE)[name]
    reasons = function(build(files(1.0, **settings)))
    worst = departures(files, build, settings)
    if empty:
        assert reasons == [], reasons
        record("max_departure", max(worst))
        assert max(worst) < TOL
    else:
        assert reasons
        record("min_departure", min(worst))
        assert min(worst) > FAILS, worst


@pytest.mark.validates(NODE, roots=ROOTS)
@pytest.mark.parametrize("name", list(EMPTY))
def test_an_empty_list_means_the_errors_rescale(files, name):
    check(files, name, empty=True)


@pytest.mark.validates(NODE, roots=ROOTS)
@pytest.mark.parametrize("name", list(NUISANCE))
def test_a_nuisance_is_listed_and_the_errors_do_not_rescale(files, name):
    check(files, name, empty=False)


# --- controls: a list that leaves one kind out -------------------------------------------------------------------------


def _without_field(field):
    def function(d):
        return unscalable_nuisances(eqx.tree_at(lambda x: getattr(x, field), d, None, is_leaf=lambda x: x is None))

    return function


def _without_blocks(left_out):
    def function(d):
        kept = tuple(b for b in d.extras if not left_out(b))
        return unscalable_nuisances(eqx.tree_at(lambda x: x.extras, d, kept))

    return function


def _marginalized(b):
    return b.kind in ("flux", "nflux", "corrflux")


def _prior_width(b):
    return getattr(b, "prior_width", None) is not None and getattr(b, "modes", None) is None


def _modes(b):
    return getattr(b, "modes", None) is not None and getattr(b, "prior_width", None) is None


CONTROLS = {
    "gains left out": ("gains", _without_field("gains")),
    "offsets left out": ("triangle offsets", _without_field("phase_offsets")),
    "marginalized blocks left out": ("nflux", _without_blocks(_marginalized)),
    "finite prior widths left out": ("visphi prior width", _without_blocks(_prior_width)),
    "nuisance modes left out": ("visphi modes", _without_blocks(_modes)),
    "only the first block read": ("plain block before a nuisance", lambda d: unscalable_nuisances(
        eqx.tree_at(lambda x: x.extras, d, d.extras[:1]))),
    "always empty": ("flux", lambda d: []),
}


@pytest.mark.validates(NODE, roots=ROOTS, kind="control")
@pytest.mark.parametrize("name", list(CONTROLS))
def test_a_list_that_leaves_a_kind_out_fails_the_check(files, name):
    case, function = CONTROLS[name]
    with pytest.raises(AssertionError):
        check(files, case, empty=False, function=function)


@pytest.mark.validates(NODE, roots=ROOTS, kind="control")
def test_a_list_that_is_never_empty_fails_the_check(files):
    with pytest.raises(AssertionError):
        check(files, "plain", empty=True, function=lambda d: ["anything"])


def check_every_entry(files, function=unscalable_nuisances):
    reasons = function(four(files(1.0, **FOUR)))
    assert len(reasons) == len(set(reasons)) == 4, reasons


@pytest.mark.validates(NODE, roots=ROOTS)
def test_each_of_four_nuisances_is_listed(files):
    check_every_entry(files)


@pytest.mark.validates(NODE, roots=ROOTS, kind="control")
def test_a_list_cut_to_its_first_entry_fails(files):
    with pytest.raises(AssertionError):
        check_every_entry(files, lambda d: unscalable_nuisances(d)[:1])
