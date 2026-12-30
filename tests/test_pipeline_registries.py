"""The ``StarPipeline`` and ``DiskPipeline`` registries (design/trust_specs/tc11_noise_spec_registries.md).

Expected values come from virgil's ``docs/pipeline.md`` and class docstrings, from 2 J1(z)/z, from ``crosscheck.limb`` for
limb darkening and from ``crosscheck.sky`` for the ring. The source tables are never copied. Each control runs a check on a
wrong version and requires it to fail. Nothing is random.
"""

import dataclasses
import math
import warnings

import numpy as np
import pytest
from astropy.io import fits
from scipy.special import i0e, j1

import virgil.models as vm
import virgil.pipeline.disk as disk
import virgil.pipeline.star as star
from crosscheck import limb, simulate, sky
from evidence.plugin import record
from virgil.oidata import OIData
from virgil.pipeline import DiskPipeline, StarPipeline

pytestmark = pytest.mark.x64

STAR_MODEL = "virgil.pipeline.star.StarModel"
STAR_MODELS = "virgil.pipeline.star.models"
LOBE = "virgil.pipeline.star.LobeFit"
DISK_MODEL = "virgil.pipeline.disk.DiskModel"
DISK_MODELS = "virgil.pipeline.disk.models"
MATHS = ["mathematics"]
DOCS = ["self-consistency"]  # virgil against its own documentation: nothing outside it enters

UTS = np.array([[-9.925, -20.335], [14.887, 30.502], [44.915, 66.183], [103.306, 43.999]])
WL = np.linspace(1.55e-6, 1.75e-6, 4)
BASELINES = np.array([12.0, 35.0, 60.0, 90.0, 120.0])  # metres, for the visibility of a built model
WAVE = 1.65e-6
POINTS = [(0.3, 0.2), (0.8, 0.9), (0.05, 0.5), (1.0, 0.0)]  # (q1, q2)


def uniform_visibility(diam, b, wavel):
    z = math.pi * diam * sky.MAS * b / wavel
    return 2.0 * j1(z) / z


# --------------------------------------------------------------------- the star registry


def check_build(registry):
    u, v = BASELINES * 0.6, BASELINES * 0.8
    wl = np.full(u.size, WAVE)
    for diam in (0.7, 2.5, 6.0):
        got = np.asarray(registry["uniform"].build({"diam": diam}).model(u, v, wl))
        np.testing.assert_allclose(got, uniform_visibility(diam, BASELINES, WAVE), atol=1e-10)
        for q1, q2 in POINTS:
            model = registry["limb_darkened"].build({"diam": diam, "q1": q1, "q2": q2})
            expected = limb.vis_hankel(u, v, wl, diam, limb.polynomial(limb.kipping_quadratic_u(q1, q2)))
            np.testing.assert_allclose(np.asarray(model.model(u, v, wl)), expected, atol=1e-9)
        parent = registry["uniform"].build({"diam": diam}).model(u, v, wl)
        child = registry["limb_darkened"].build({"diam": diam, "q1": 0.0, "q2": 0.37}).model(u, v, wl)
        np.testing.assert_allclose(np.asarray(child), np.asarray(parent), atol=1e-10)


def check_derived(registry):
    q1, q2 = (np.array(x) for x in zip(*POINTS))
    out = registry["limb_darkened"].derived({"diam": np.ones_like(q1), "q1": q1, "q2": q2})
    assert set(out) == {"u1", "u2"}
    np.testing.assert_allclose(out["u1"], 2.0 * np.sqrt(q1) * q2, atol=1e-12)
    np.testing.assert_allclose(out["u2"], np.sqrt(q1) * (1.0 - 2.0 * q2), atol=1e-12)


def check_priors(registry):
    lo, hi = 0.2, 30.0
    for name in ("uniform", "limb_darkened"):
        priors = registry[name].priors(lo, hi)
        assert set(priors) == set(registry[name].params)
        diam = priors["diam"]
        for theta in (0.25, 1.0, 4.0, 29.0):
            expected = -math.log(theta) - math.log(math.log(hi / lo))
            assert float(diam.log_prob(theta)) == pytest.approx(expected, abs=1e-6)
        for outside in (0.1, 31.0):
            assert not bool(diam.support(outside))
        assert bool(diam.support(lo * 1.01)) and bool(diam.support(hi * 0.99))
    for key in ("q1", "q2"):
        prior = registry["limb_darkened"].priors(lo, hi)[key]
        for q in (0.01, 0.3, 0.99):
            assert float(prior.log_prob(q)) == pytest.approx(0.0, abs=1e-6)
        assert not bool(prior.support(-0.01)) and not bool(prior.support(1.01))


def check_star_entries(registry):
    assert set(registry) == {"uniform", "limb_darkened"}
    ud, ld = registry["uniform"], registry["limb_darkened"]
    for name, entry in registry.items():
        assert isinstance(entry, star.StarModel) and entry.name == name
        assert entry.params[0] == "diam" and entry.n_params == len(entry.params)
        assert set(entry.start) == set(entry.params) - {"diam"}
        assert all(0.0 < value < 1.0 for value in entry.start.values())
    assert ud.classes == (vm.UniformDisk,) and ld.classes == (vm.QuadraticLimbDarkenedDisk,)
    assert ud.params == ("diam",) and ld.params == ("diam", "q1", "q2")
    assert ud.parent is None and ld.parent == "uniform"
    assert ud.scan and not ld.scan
    assert tuple(ld.shape) == ("q1", "q2")
    assert (ld.gain_check, ld.constrained_check) == ("limb_darkening_gain", "limb_darkening_constrained")


@pytest.mark.validates(STAR_MODELS, STAR_MODEL, roots=DOCS)
def test_star_entries_are_as_documented():
    check_star_entries(star.models())


@pytest.mark.validates(STAR_MODELS, STAR_MODEL, roots=MATHS)
def test_star_models_build_the_documented_disks():
    check_build(star.models())
    check_derived(star.models())


@pytest.mark.validates(STAR_MODELS, STAR_MODEL, roots=MATHS)
def test_star_priors_are_group_invariant():
    check_priors(star.models())


def _with(registry, name, **changes):
    return {**registry, name: dataclasses.replace(registry[name], **changes)}


@pytest.mark.validates(STAR_MODELS, roots=MATHS, kind="control")
def test_exchanged_q1_and_q2_are_caught():
    def build(values):
        return vm.QuadraticLimbDarkenedDisk(values["diam"], q1=values["q2"], q2=values["q1"])

    wrong = _with(star.models(), "limb_darkened", build=build)
    with pytest.raises(AssertionError):
        check_build(wrong)


@pytest.mark.validates(STAR_MODELS, roots=MATHS, kind="control")
def test_a_prior_uniform_in_diameter_is_caught():
    import numpyro.distributions as dist

    wrong = _with(star.models(), "uniform", priors=lambda lo, hi: {"diam": dist.Uniform(lo, hi)})
    with pytest.raises(AssertionError):
        check_priors(wrong)


# --------------------------------------------------------------------- LobeFit

TRUTH = 1.0  # mas: z = pi theta B / lambda stays below the first null
SIGMA_V2, SIGMA_CP_DEG = 0.01, 1.0


@pytest.fixture(scope="module")
def star_data(tmp_path_factory):
    """Three telescopes, V² and closure phases off the truth by a fixed alternating 2 and 1.5 quoted errors."""
    path = tmp_path_factory.mktemp("registries") / "star.fits"
    simulate.observe(
        path, lambda u, v, w: sky.vis_uniform_disk(u, v, w, TRUTH), UTS[:3], hour_angles_h=[-2.0, 0.0, 2.0],
        wavelengths=WL, dec_deg=-50.0, sigma_v2=SIGMA_V2, sigma_cp_deg=SIGMA_CP_DEG,
    )
    with fits.open(path, mode="update") as h:
        for name, column, step in (("OI_VIS2", "VIS2DATA", 2.0 * SIGMA_V2), ("OI_T3", "T3PHI", 1.5 * SIGMA_CP_DEG)):
            table = h[name].data
            sign = (-1.0) ** np.arange(table[column].size).reshape(table[column].shape)
            table[column] = table[column] + step * sign
    return OIData(str(path))


@pytest.fixture(scope="module", params=["uniform", "limb_darkened"])
def lobes(request, star_data, tmp_path_factory):
    """Every ``LobeFit`` a fit with fitted error scales builds, recorded as the pipeline builds them."""
    made = []

    @dataclasses.dataclass(frozen=True)
    class Recorded(star.LobeFit):
        def __post_init__(self):
            made.append(self)

    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        patch.setattr(star, "LobeFit", Recorded)
        StarPipeline(
            star_data, request.param, output=tmp_path_factory.mktemp("run") / "star", error_scale="fit", n_scan=400,
            quicklook_execute=False,
        ).run(through="fit")
    kind = vm.UniformDisk if request.param == "uniform" else vm.QuadraticLimbDarkenedDisk
    assert any(type(f.model) is kind for f in made)
    return made


def scores(data, values, vis_scale, phi_scale):
    """(χ², −2 ln L) of the disk of ``values`` (uniform, or limb-darkened) at the errors times the scales."""
    u, v, wl = (np.asarray(x, float) for x in (data.u, data.v, data.wavel))
    diam = float(np.asarray(values["diam"]))
    if "q1" in values:
        law = limb.kipping_quadratic_u(float(np.asarray(values["q1"])), float(np.asarray(values["q2"])))
        vis = limb.vis_hankel(u, v, wl, diam, limb.polynomial(law))
    else:
        vis = uniform_visibility(diam, np.hypot(u, v), wl)
    r_v2 = (np.asarray(data.vis, float) - vis**2) / (vis_scale * np.asarray(data.d_vis, float))
    phase = np.angle(vis + 0j)
    legs = [np.asarray(x) for x in (data.i_cps1, data.i_cps2, data.i_cps3)]
    delta = np.asarray(data.phi, float) - (phase[legs[0]] + phase[legs[1]] - phase[legs[2]])
    sigma = phi_scale * np.asarray(data.d_phi, float)
    chi2 = float(np.sum(r_v2**2) + np.sum((2.0 * np.sin(delta / 2.0) / sigma) ** 2))
    kappa = 1.0 / sigma**2
    m2_v2 = np.sum(r_v2**2 + 2.0 * np.log(vis_scale * np.asarray(data.d_vis, float)) + math.log(2.0 * math.pi))
    # von Mises: ln p = kappa cos d - ln 2 pi I0(kappa), with I0 = i0e(kappa) e^kappa
    m2_cp = -2.0 * np.sum(kappa * (np.cos(delta) - 1.0) - np.log(2.0 * math.pi * i0e(kappa)))
    return chi2, float(m2_v2 + m2_cp)


def check_lobe(data, lobe):
    diam = float(np.asarray(lobe.values["diam"]))
    s_v, s_p = lobe.scales["vis_scale"], lobe.scales["phi_scale"]
    assert 0.1 <= s_v <= 10.0 and 0.1 <= s_p <= 10.0  # the documented range of the fitted scales
    chi2, _ = scores(data, lobe.values, 1.0, 1.0)
    fitted, m2 = scores(data, lobe.values, s_v, s_p)
    record("rel_dchi2", abs(lobe.chi2 / chi2 - 1.0))
    record("abs_dm2loglike", abs(lobe.m2loglike - m2))
    assert lobe.chi2 == pytest.approx(chi2, rel=1e-6)
    assert lobe.chi2_fitted == pytest.approx(fitted, rel=1e-6)
    assert lobe.m2loglike == pytest.approx(m2, abs=1e-6)
    for up_v, up_p in ((1.02, 1.0), (0.98, 1.0), (1.0, 1.02), (1.0, 0.98)):
        if 0.1 <= s_v * up_v <= 10.0 and 0.1 <= s_p * up_p <= 10.0:
            assert scores(data, lobe.values, s_v * up_v, s_p * up_p)[1] > m2
    low, high = lobe.lobe["bounds"]
    assert low <= diam <= high


def check_best(lobe):
    assert lobe.scales["vis_scale"] > 1.5 and lobe.scales["phi_scale"] > 1.2  # fitted and quoted errors differ
    if "q1" not in lobe.values:  # below the first null, limb darkening is degenerate with the diameter
        assert abs(float(np.asarray(lobe.values["diam"])) - TRUTH) < 0.02


def best_of(lobes):
    return min(lobes, key=lambda f: f.m2loglike)


def lobes_of(lobes):
    assert all(isinstance(f, star.LobeFit) for f in lobes)
    return lobes


@pytest.mark.validates(LOBE, roots=MATHS, headline="rel_dchi2")
def test_lobe_fit_scores_are_recomputed(star_data, lobes):
    for lobe in lobes_of(lobes):
        check_lobe(star_data, lobe)
    check_best(best_of(lobes))


@pytest.mark.validates(LOBE, roots=MATHS, kind="control")
def test_chi2_taken_at_the_fitted_scales_is_caught(star_data, lobes):
    best = best_of(lobes)
    with pytest.raises(AssertionError):
        check_lobe(star_data, dataclasses.replace(best, chi2=best.chi2_fitted))


# --------------------------------------------------------------------- the disk registry

# The "Checks" table of docs/pipeline.md: its rows for DiskPipeline. The reduced chi-squared row is called "chi2" there and
# "chi2_reduced" by the pipeline (noted in the spec).
BOTH = {"chi2_reduced", "outer_edge", "inclination", "absorbed_companion", "at_bound", "laplace_pd"}
DOCUMENTED = {
    "rings": BOTH | {"ring_count"},
    "gp": BOTH | {"length_scale", "structure_unconstrained", "inner_edge", "render_consistency"},
}
PROFILE_CLASS = {"rings": "GaussianRing", "gp": "RadialGP"}


def check_disk_entries(registry):
    assert set(registry) == set(DOCUMENTED)
    for name, entry in registry.items():
        assert isinstance(entry, disk.DiskModel) and entry.name == name == entry.candidate
        assert len(set(entry.checks)) == len(entry.checks)
        assert set(entry.checks) == DOCUMENTED[name], f"checks of {name}"
        assert PROFILE_CLASS[name] in entry.disk, name
        assert callable(entry.profile) and callable(entry.compare)


@pytest.mark.validates(DISK_MODELS, DISK_MODEL, roots=DOCS)
def test_disk_entries_are_as_documented():
    check_disk_entries(disk.models())


@pytest.mark.validates(DISK_MODELS, roots=DOCS)
def test_the_default_disk_option_is_gp(star_data, tmp_path):
    assert DiskPipeline(star_data, output=tmp_path / "run").name == "gp"


@pytest.mark.validates(DISK_MODELS, roots=DOCS, kind="control")
def test_exchanged_disk_entries_are_caught():
    registry = disk.models()
    wrong = {
        "rings": dataclasses.replace(registry["gp"], name="rings", candidate="rings"),
        "gp": dataclasses.replace(registry["rings"], name="gp", candidate="gp"),
    }
    with pytest.raises(AssertionError, match="checks of rings"):
        check_disk_entries(wrong)


def parts(model, kind):
    """Every object of class ``kind`` inside a model."""
    found, seen, queue = [], set(), [model]
    while queue:
        item = queue.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if type(item).__name__ == kind:
            found.append(item)
        if isinstance(item, dict):
            queue += list(item.values())
        elif isinstance(item, (tuple, list)):
            queue += list(item)
        elif dataclasses.is_dataclass(item):
            queue += [getattr(item, f.name) for f in dataclasses.fields(item)]
    return found


RADIUS, INC, PA, RATIO = 4.0, 60.0, 25.0, 0.5  # the simulated thin ring (mas, degrees, flux over the star's)


@pytest.fixture(scope="module")
def rings_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("rings")
    path = folder / "ring.fits"
    scene = sky.mix([sky.point(), sky.inclined_ring(2.0 * RADIUS, inc=INC, pa=PA)], [1.0, RATIO])
    simulate.observe(
        path, lambda u, v, w: sky.visibility(scene, u, v, w), UTS, hour_angles_h=[-3.0, 0.0, 3.0], wavelengths=WL[::3],
        dec_deg=-50.0, sigma_v2=0.01, sigma_cp_deg=1.0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = DiskPipeline(
            OIData(str(path)), "rings", output=folder / "run", max_rings=1, n_inc=4, n_pa=4, r_out_mas=8.0, n_r=32, harmonic_degree=0, companion_step_mas=2.0,
            quicklook_execute=False,
        ).run(through="compare")
    return result, folder / "run"


@pytest.mark.validates(DISK_MODELS, DISK_MODEL, roots=DOCS)
def test_a_rings_run_is_named_and_checked_as_documented(rings_run):
    result, output = rings_run
    saved = sorted(p.name for p in (output / "models").iterdir())
    assert "rings_1" in saved and "best" in saved and not any(n.startswith("gp") for n in saved)
    rings = parts(result.model(), "GaussianRing")
    assert len(rings) == result.summary["disk"]["n_rings"] == 1
    names = {c.name for c in result.checks}
    assert DOCUMENTED["rings"] <= names, DOCUMENTED["rings"] - names
    assert names - DOCUMENTED["rings"] <= {"stage_warnings"}  # the docs' check for any stage warning


@pytest.mark.validates(DISK_MODELS, DISK_MODEL, roots=MATHS)
def test_a_rings_run_recovers_the_simulated_ring(rings_run):
    result, _ = rings_run
    (disk_,) = parts(result.model(), "MultipoleDisk")
    (star_,) = parts(result.model(), "PointSource")
    radius = float(np.asarray(disk_.profile.radius))
    ratio = float(np.asarray(disk_.flux) / np.asarray(star_.flux))
    inc = float(np.asarray(disk_.inc))
    d_pa = (float(np.asarray(disk_.pa)) - PA + 90.0) % 180.0 - 90.0
    record("radius_mas", radius)
    record("flux_ratio", ratio)
    record("inc_deg", inc)
    record("abs_dpa_deg", abs(d_pa))
    assert radius == pytest.approx(RADIUS, abs=0.4)
    assert ratio == pytest.approx(RATIO, abs=0.05)
    assert inc == pytest.approx(INC, abs=5.0)
    assert abs(d_pa) < 5.0
    reported = result.summary["disk"]
    assert reported["inc_deg"] == pytest.approx(INC, abs=5.0)
    assert abs((reported["pa_deg"] - PA + 90.0) % 180.0 - 90.0) < 5.0


@pytest.mark.validates(DISK_MODELS, DISK_MODEL, roots=DOCS)
def test_a_gp_run_builds_a_radial_gp(rings_run):
    _, output = rings_run
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = DiskPipeline(
            OIData(str(output.parent / "ring.fits")), "gp", output=output.parent / "gp", ell_halffringes=[2.0], n_inc=4,
            n_pa=4, r_out_mas=8.0, n_r=24, harmonic_degree=0, companion_step_mas=2.0, quicklook_execute=False,
        ).run(through="profile")
    (name,) = [p.name for p in (output.parent / "gp" / "models").iterdir() if p.name.startswith("gp")]
    model = result.model(name)
    assert len(parts(model, "RadialGP")) == 1 and not parts(model, "GaussianRing")
