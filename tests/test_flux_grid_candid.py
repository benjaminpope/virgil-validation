"""virgil's companion-flux grids against CANDID's chi-squared (Gallenne et al. 2015).

CANDID (github.com/amerand/CANDID) reads the OIFITS file with its own reader and evaluates its own
chi-squared of a uniform-disk primary with a point companion, through the unedited worker of
``src/external_bridge`` (task ``chi2``). CANDID has no flux-only fit at a fixed position, so the
minimum over the flux, the Gaussian log likelihood there and the curvature along the flux are taken
here, from CANDID's chi-squared alone (a parabola through three points, and second differences).
virgil's ``OIData`` is built here from the arrays of the same file; no virgil bridge is imported.

Conventions (``docs/method/candid.md``): CANDID's ``x`` is East and ``y`` North in mas, ``f`` the
companion flux in percent of the primary, ``diam*`` the primary's uniform-disk diameter in mas, its
reduced chi-squared the mean of the squared residuals, no bandwidth smearing. virgil's ``dra`` and
``ddec`` are East and North in mas and ``flux`` the companion/primary ratio. virgil's log likelihood
is the Gaussian one, -chi2/2 - sum(ln sigma) - (N/2) ln 2 pi.

Tolerances, set before comparing:

* V^2 alone: both codes have one definition of chi-squared and agree to the precision of the file's
  single-precision wavelengths (1e-6, as ``test_candid.py`` states). So chi-squared (and Delta ln L)
  to 1e-6 of chi-squared, the best flux to 1e-3 sigma and the curvature error to 1e-5.
* V^2 and closure phase: CANDID's closure residual is the plain difference D, virgil's the chord
  2 sin(D/2) (ledger D5). A 3 % companion has closure phases below 0.09 rad, so model and data differ
  by less than D_max = 0.18 rad at any position. Then chi-squared differs by at most D_max^2/12 of
  itself (2.7e-3), the best flux by at most (D_max^2/6) sqrt(chi2) sigma, and the curvature error
  by at most D_max^2/4 (8e-3).
"""

import numpy as np
import pytest

from crosscheck import chi2 as ours, simulate, sky
from evidence.plugin import record
from external_bridge import candid_bridge as cb
from virgil import models as vm
from virgil.grid_fit import laplace_flux_uncertainty_grid, optimized_flux_grid, optimized_likelihood_grid
from virgil.oidata import OIData

pytestmark = [pytest.mark.external, pytest.mark.x64]

UTS3 = np.array([[-9.925, -20.335], [14.887, 30.502], [103.306, 43.999]])
HA = np.linspace(-3, 3, 7)
WL = np.linspace(1.5e-6, 2.4e-6, 6)
DIAM, DRA, DDEC, FLUX = 0.8, 6.0, -4.0, 0.03
# every position of this grid; (6, -4) is the companion and (-6, 4) its mirror image
AXIS_DRA = np.array([6.0, 2.0, -6.0])
AXIS_DDEC = np.array([-4.0, 4.0, 1.0, -1.0])  # unequal lengths: a transpose cannot pass
GRID = {"comp.dra": AXIS_DRA, "comp.ddec": AXIS_DDEC, "comp.flux": np.array([0.005, 0.02, 0.04])}
D_MAX = 0.18  # rad, see above


SHAPE = (3, 4)


def scene_vis(u, v, w, flux=FLUX):
    return (sky.vis_uniform_disk(u, v, w, DIAM) + flux * sky.vis_point(u, v, w, DRA, DDEC)) / (1 + flux)


def template():
    return vm.System(star=vm.UniformDisk(DIAM), comp=vm.PointSource(0.01, 0.0, 0.0))


def oidata_from_arrays(d):
    """virgil's ``OIData`` from the arrays of the file: one row per baseline and snapshot, and each
    closure phase's three rows found by matching its (u, v) within its snapshot."""
    data = {
        "u": d["u"][:, 0], "v": d["v"][:, 0], "wavel": d["wl"][0].copy(),
        "vis": d["v2"], "d_vis": d["dv2"], "phi_unit": "rad",
    }
    if "cp" not in d:  # visibilities alone: no phases, no triangles
        return OIData(data)

    def row(mjd, u, v):
        hit = np.flatnonzero((d["v2_mjd"] == mjd) & (np.hypot(d["u"][:, 0] - u, d["v"][:, 0] - v) < 1e-6))
        assert hit.size == 1
        return hit[0]

    rows = [
        (row(t, a, b), row(t, c, e), row(t, a + c, b + e))
        for t, a, b, c, e in zip(d["t3_mjd"], d["u1"][:, 0], d["v1"][:, 0], d["u2"][:, 0], d["v2_"][:, 0])
    ]
    i1, i2, i3 = (np.array(k) for k in zip(*rows))
    data.update(phi=d["cp"], d_phi=d["dcp"], i_cps1=i1, i_cps2=i2, i_cps3=i3)
    return OIData(data)


def candid_chi2(path, observables, params):
    """CANDID's chi-squared (not reduced) at (x, y, f in percent) triples."""
    res = cb.run({"task": "chi2", "path": path, "observables": observables,
                  "params": [{"x": float(x), "y": float(y), "f": float(f), "diam*": DIAM} for x, y, f in params]})
    return np.array(res["chi2r"]) * res["ndata"]


def candid_profile(path, observables, positions):
    """At each position: the flux (percent) minimising CANDID's chi-squared, the minimum, and the
    Gaussian error sqrt(2 / chi2'') in percent."""
    coarse = np.linspace(0.0, 10.0, 101)  # CANDID takes |f|: it has no negative flux
    c = candid_chi2(path, observables, [(x, y, f) for x, y in positions for f in coarse]).reshape(len(positions), -1)
    best = coarse[np.argmin(c, axis=1)]
    assert np.all((best > coarse[0]) & (best < coarse[-1]))
    for h in (0.1, 0.02, 0.02):
        c = candid_chi2(path, observables,
                        [(x, y, f) for (x, y), f0 in zip(positions, best) for f in (f0 - h, f0, f0 + h)])
        lo, mid, hi = c.reshape(len(positions), 3).T
        curv = (lo - 2 * mid + hi) / h**2
        assert np.all(curv > 0)
        best = best - (hi - lo) / (2 * h) / curv
    return best, candid_chi2(path, observables, [(x, y, f) for (x, y), f in zip(positions, best)]), np.sqrt(2 / curv)


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    root = tmp_path_factory.mktemp("fluxgrid")
    positions = [(float(x), float(y)) for x in AXIS_DRA for y in AXIS_DDEC]
    out = {}
    for cps in (False, True):
        path = root / f"{'cp' if cps else 'v2'}.fits"
        simulate.observe(path, scene_vis, UTS3, hour_angles_h=HA, wavelengths=WL, dec_deg=-50.0, sigma_v2=0.01,
                         sigma_cp_deg=0.5 if cps else 0.0, rng=np.random.default_rng(8), closure_phases=cps)
        d = ours.load(path)
        observables = ["v2", "cp"] if cps else ["v2"]
        best, chi2, sigma = candid_profile(path, observables, positions)
        out[cps] = {"path": path, "d": d, "data": oidata_from_arrays(d), "positions": positions,
                    "observables": observables, "best": best, "chi2": chi2, "sigma": sigma}
    return out


def as_grid(x):
    return np.asarray(x).reshape(len(AXIS_DRA), len(AXIS_DDEC))


MODES = [pytest.param(False, id="v2"), pytest.param(True, id="v2+cp")]


@pytest.mark.parametrize("cps", MODES)
@pytest.mark.validates("virgil.grid_fit.optimized_flux_grid", roots=["candid"], headline="max_dflux_over_sigma")
def test_best_flux_is_candids_minimum(cases, cps):
    c = cases[cps]
    got = np.asarray(optimized_flux_grid(template(), c["data"], GRID))
    assert got.shape == SHAPE
    want, sigma = as_grid(c["best"]) / 100, as_grid(c["sigma"]) / 100
    tol = D_MAX**2 / 6 * np.sqrt(as_grid(c["chi2"])) if cps else np.full(got.shape, 1e-3)
    off = np.abs(got - want) / sigma
    record("max_dflux_over_sigma", np.max(off))
    record("max_over_tolerance", np.max(off / tol))
    assert np.all(off < tol)
    assert np.max(want) > 0.02  # the companion is among the positions
    # wrong mapping, far outside the tolerance: CANDID's x read as North
    swapped = candid_profile(c["path"], c["observables"], [(y, x) for x, y in c["positions"]])[0] / 100
    north = np.max(np.abs(got - as_grid(swapped)) / sigma / tol)
    record("control_xy_swapped_over_tolerance", north)
    assert north > 10


def check_profile_likelihood(c, cps):
    got = np.asarray(optimized_likelihood_grid(template(), c["data"], GRID))
    assert got.shape == SHAPE
    chi2 = as_grid(c["chi2"])
    want = -0.5 * chi2
    if cps:
        got, want = got - got[0, 0], want - want[0, 0]
        tol = D_MAX**2 / 24 * (chi2 + chi2[0, 0])
    else:
        sigma = c["d"]["dv2"]
        want = want - np.sum(np.log(sigma)) - 0.5 * sigma.size * np.log(2 * np.pi)
        tol = 1e-6 * chi2 / 2 + 1e-8
    off = np.abs(got - want)
    record("max_dlnl_over_tolerance", np.max(off / tol))
    assert np.all(off < tol)
    # wrong mapping: the flux held at the companion's value instead of optimised at each position
    held = -0.5 * as_grid(candid_chi2(c["path"], c["observables"], [(x, y, 100 * FLUX) for x, y in c["positions"]]))
    held = held - held[0, 0] if cps else held + (want - (-0.5 * chi2))
    control = np.max(np.abs(got - held) / tol)
    record("control_flux_not_optimised_over_tolerance", control)
    assert control > 10


@pytest.mark.validates("virgil.grid_fit.optimized_likelihood_grid", roots=["candid", "mathematics"],
                       headline="max_dlnl_over_tolerance")
def test_profile_likelihood_is_candids_v2(cases):
    """V^2 alone: the Gaussian log likelihood itself, its normalisation written here."""
    check_profile_likelihood(cases[False], False)


@pytest.mark.validates("virgil.grid_fit.optimized_likelihood_grid", roots=["candid"],
                       headline="max_dlnl_over_tolerance")
def test_profile_likelihood_differences_are_candids_with_closure(cases):
    """With closure phases, whose normalisation is not the Gaussian's: differences between positions."""
    check_profile_likelihood(cases[True], True)


def candid_sigma_at(c, flux_percent):
    """sqrt(2 / chi2'') in percent at the given flux of each position, from CANDID's chi-squared."""
    h = 0.02
    chi2 = candid_chi2(c["path"], c["observables"],
                       [(x, y, f) for (x, y), f0 in zip(c["positions"], flux_percent) for f in (f0 - h, f0, f0 + h)])
    lo, mid, hi = chi2.reshape(len(c["positions"]), 3).T
    curv = (lo - 2 * mid + hi) / h**2
    assert np.all(curv > 0)
    return np.sqrt(2 / curv)


@pytest.mark.parametrize("cps", MODES)
@pytest.mark.validates("virgil.grid_fit.laplace_flux_uncertainty_grid", roots=["candid"],
                       headline="max_rel_sigma_difference")
def test_flux_uncertainty_is_candids_curvature(cases, cps):
    """At virgil's default flux, at CANDID's best flux handed to virgil, and off the optimum, where
    virgil's full second derivative along the flux (autodiff, not Gauss-Newton) is CANDID's second
    difference at that flux. With closure phases only half the best flux: there model and data
    still differ by less than D_max, so the bound above holds."""
    c = cases[cps]
    tol = D_MAX**2 / 4 if cps else 1e-5
    at_best = as_grid(c["sigma"]) / 100
    calls = [(None, at_best), (as_grid(c["best"]) / 100, at_best)]
    for factor in (0.5,) if cps else (0.5, 2.0):
        flux = factor * c["best"]
        calls.append((as_grid(flux) / 100, as_grid(candid_sigma_at(c, flux)) / 100))
    worst, controls = [], []
    for flux, want in calls:
        got = np.asarray(laplace_flux_uncertainty_grid(template(), c["data"], GRID, flux))
        assert got.shape == SHAPE
        off = np.abs(got / want - 1)
        worst.append(np.max(off))
        assert np.all(off < tol)
        # wrong mapping: CANDID's chi-squared curvature taken as that of -ln L (a factor sqrt 2)
        controls.append(np.max(np.abs(got / (want / np.sqrt(2)) - 1)))
        assert controls[-1] > 10 * tol
    record("max_rel_sigma_difference", np.max(worst))
    record("control_factor_sqrt2", np.min(controls))
    if not cps:  # wrong mapping: the flux argument ignored, the best-fit error returned instead
        ignored = np.array([np.max(np.abs(at_best / want - 1)) for _, want in calls[2:]])
        record("control_flux_ignored", np.min(ignored))
        assert np.all(ignored > 10 * tol)


@pytest.mark.validates("virgil.grid_fit.optimized_flux_grid", roots=["mathematics"],
                       headline="max_dflux_over_sigma")
def test_negative_best_flux_is_the_minimum_of_chi2(tmp_path):
    """A companion of negative flux in the data (V^2 alone). CANDID takes |f|, so the chi-squared
    is written here from the closed forms of ``crosscheck.sky``; same tolerance as above."""
    path = tmp_path / "negative.fits"
    simulate.observe(path, lambda u, v, w: scene_vis(u, v, w, -FLUX), UTS3, hour_angles_h=HA, wavelengths=WL,
                     dec_deg=-50.0, sigma_v2=0.01, sigma_cp_deg=0.0, rng=np.random.default_rng(8),
                     closure_phases=False)
    d = ours.load(path)
    u, v, wl = d["u"], d["v"], d["wl"]

    def chi2(flux, x, y):
        vis = (sky.vis_uniform_disk(u, v, wl, DIAM) + flux * sky.vis_point(u, v, wl, x, y)) / (1 + flux)
        return np.sum(((d["v2"] - np.abs(vis) ** 2) / d["dv2"]) ** 2)

    def profile(x, y):
        coarse = np.linspace(-0.08, 0.08, 321)
        best = coarse[np.argmin([chi2(f, x, y) for f in coarse])]
        assert coarse[0] < best < coarse[-1]
        for h in (1e-3, 2e-4, 2e-4):
            lo, mid, hi = (chi2(f, x, y) for f in (best - h, best, best + h))
            curv = (lo - 2 * mid + hi) / h**2
            assert curv > 0
            best -= (hi - lo) / (2 * h) / curv
        return best, np.sqrt(2 / curv)

    want, sigma = np.array([[profile(x, y) for y in AXIS_DDEC] for x in AXIS_DRA]).transpose(2, 0, 1)
    got = np.asarray(optimized_flux_grid(template(), oidata_from_arrays(d), GRID))
    assert got.shape == SHAPE
    off = np.abs(got - want) / sigma
    record("max_dflux_over_sigma", np.max(off))
    record("companion_flux", got[0, 0])
    assert np.all(off < 1e-3)
    assert got[0, 0] < -0.02  # at the companion's position, clearly negative
    # wrong mapping: the flux clipped at zero
    assert np.max(np.abs(np.maximum(got, 0.0) - want) / sigma) > 10
