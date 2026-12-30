"""The documented rules of ``virgil.ensemble``: the starting images, which Gaussian-process fits become members, what
``run_group`` asks ``l_curve`` to fit, and which members ``combine`` averages and how. Spec, with every limit and its
reason: design/trust_specs/tc16f_ensemble.md."""

import math
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, least_squares

from crosscheck import array
from evidence.plugin import record
from virgil import ensemble as ve
from virgil import imaging as vi
from virgil.fitting import FitResult
from virgil.models import Image, PointSource, System
from virgil.oidata import OIData

pytestmark = pytest.mark.x64

SEED = 20261224
MAS = np.pi / 180.0 / 3600.0 / 1000.0
STARTS = ("moments", "flat", "dirty")


def coverage():
    stations = np.array([[-9.925, -20.335], [14.887, 30.502], [44.915, 66.183], [103.306, 43.999]])
    u, v, w = [], [], []
    for hour in (-2.0, 0.0, 2.0):
        uh, vh = array.snapshot_uv(stations, hour, -30.0, -24.6276)
        for wavel in (2.0e-6, 2.2e-6, 2.4e-6):
            u.extend(uh)
            v.extend(vh)
            w.extend([wavel] * len(uh))
    return np.array(u), np.array(v), np.array(w)


U, V, WAVEL = coverage()
QE, QN = U / WAVEL * MAS, V / WAVEL * MAS  # cycles per mas, East and North


# --------------------------------------------------------------------------- the test's own images and visibilities


def offsets(n, scale):
    """Sky offsets of pixel centres: East left (column 0), North up (row 0)."""
    return (0.5 * (n - 1) - np.arange(n)) * scale


def grid(n, scale):
    return np.meshgrid(offsets(n, scale), offsets(n, scale))  # (east, north), rows are north


def blob(n, scale, dra=0.0, ddec=0.0, sigma=1.0):
    east, north = grid(n, scale)
    b = np.exp(-0.5 * ((east - dra) ** 2 + (north - ddec) ** 2) / sigma**2)
    return b / b.sum()


def pixel_vis(brightness, scale, index=slice(None)):
    x = offsets(brightness.shape[0], scale)
    cols = np.exp(-2j * np.pi * np.outer(QE[index], x))
    rows = np.exp(-2j * np.pi * np.outer(QN[index], x))
    return np.einsum("kr,rc,kc->k", rows, brightness / brightness.sum(), cols)


def star_vis(brightness, scale, flux, index=slice(None)):
    """A star of flux 1 plus the image of flux ``flux``."""
    return (1.0 + flux * pixel_vis(brightness, scale, index)) / (1.0 + flux)


def gaussian_vis(sigma_a, sigma_b, pa_deg, dra, ddec, flux, star):
    pa = math.radians(pa_deg)
    along, across = QE * math.sin(pa) + QN * math.cos(pa), QE * math.cos(pa) - QN * math.sin(pa)
    g = np.exp(-2 * np.pi**2 * ((sigma_a * along) ** 2 + (sigma_b * across) ** 2))
    g = g * np.exp(-2j * np.pi * (QE * dra + QN * ddec))
    return (1.0 + flux * g) / (1.0 + flux) if star else g


def resample_ref(image, scale, n_new, scale_new):
    """Each old pixel uniform, its flux integrated over the new pixels; both grids centred."""
    old, new = offsets(image.shape[0], scale), offsets(n_new, scale_new)
    upper = np.minimum(new[:, None] + scale_new / 2, old[None, :] + scale / 2)
    lower = np.maximum(new[:, None] - scale_new / 2, old[None, :] - scale / 2)
    r = np.clip(upper - lower, 0.0, None) / scale
    return r @ image @ r.T


def assert_same_shape(got, want):
    """``got`` is proportional to ``want`` where ``want`` is bright, and dark where it is not (the floor given to dark
    pixels is not documented)."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape
    bright = want > 0.01 * want.max()
    ratio = got[bright] / want[bright]
    c = np.median(ratio)
    scatter = float(np.max(np.abs(ratio / c - 1.0)))
    assert scatter <= 1e-8, scatter
    assert np.all(got[~bright] <= c * 0.01 * want.max() * (1 + 1e-8))
    return scatter


# --------------------------------------------------------------------------- A. reference_starts

SCENES = {  # sigma major, sigma minor, major-axis PA, East, North, flux, star
    "centred": (1.2, 1.2, 0.0, 0.0, 0.0, 0.6, True),
    "offset": (1.4, 0.8, 40.0, 1.2, -0.8, 0.8, True),
    "lone": (1.0, 0.6, 40.0, 1.2, -0.8, 1.0, False),
}
SIGMA_V2, SIGMA_PHASE = 0.002, 0.01


@pytest.fixture
def observed():
    out = {}
    for k, (name, scene) in enumerate(SCENES.items()):
        rng = np.random.default_rng(SEED + k)
        vis = gaussian_vis(*scene)
        v2 = np.abs(vis) ** 2 + SIGMA_V2 * rng.standard_normal(vis.size)
        phase = np.angle(vis) + SIGMA_PHASE * rng.standard_normal(vis.size)
        data = OIData(
            {"u": U, "v": V, "wavel": WAVEL, "vis": v2, "d_vis": np.full(v2.size, SIGMA_V2), "vis_mode": "v2",
             "phi": phase, "d_phi": np.full(v2.size, SIGMA_PHASE)}
        )
        out[name] = (data, v2, phase, scene[-1])
    return out


@pytest.fixture
def reference(observed):
    cache = {}

    def get(name):
        if name not in cache:
            data, _, _, star = observed[name]
            cache[name] = ve.reference_starts(data, star=star, starts=STARTS)
        return cache[name]

    return get


def round_v2(sigma, flux, star):
    g = np.exp(-2 * np.pi**2 * sigma**2 * (QE**2 + QN**2))
    return ((1.0 + flux * g) / (1.0 + flux)) ** 2 if star else g**2


def fit_round_gaussian(v2, star):
    """The test's own least-squares fit of the documented envelope, at the origin: ``(sigma, flux)``."""

    def residuals(p):
        return (round_v2(math.exp(p[0]), math.exp(p[1]) if star else 1.0, star) - v2) / SIGMA_V2

    starts = [[math.log(s), math.log(f)] if star else [math.log(s)] for s in (0.3, 1.0, 3.0) for f in (0.2, 1.0, 3.0)]
    fits = [least_squares(residuals, p0, xtol=1e-14, ftol=1e-14, gtol=1e-14) for p0 in starts]
    best = min(fits, key=lambda r: r.cost)
    return math.exp(best.x[0]), (math.exp(best.x[1]) if star else 1.0)


def moments_image(n, scale, sigma):
    """A round Gaussian sampled at pixel centres, dark pixels at ``Image.from_brightness``'s default floor."""
    east, north = grid(n, scale)
    b = np.exp(-0.5 * (east**2 + north**2) / sigma**2)
    b = np.maximum(b, 1e-6 * b.max())
    return b / b.sum()


def core_width(brightness, scale):
    east, north = grid(brightness.shape[0], scale)
    w = np.where(brightness > 1e-3 * brightness.max(), brightness, 0.0)
    return math.sqrt(np.sum(w * (east**2 + north**2)) / np.sum(w) / 2)


@pytest.mark.validates("virgil.ensemble.reference_starts", roots=["mathematics"], headline="sigma_pull", alpha=1.2e-6)
def test_a1_moments_of_a_centred_gaussian_are_the_truth(observed, reference):
    moments = reference("centred")["moments"]
    b, scale = np.asarray(moments.brightness), moments.pixel_scale_mas
    finest = np.min(WAVEL / np.hypot(U, V)) / MAS
    assert scale == pytest.approx(finest / 2 / 4, rel=1e-9)

    # statistical errors of (ln sigma, ln flux) from the quoted errors, at the truth
    sigma, flux = 1.2, 0.6
    step = 1e-6
    jac = np.stack(
        [(round_v2(sigma * math.exp(step), flux, True) - round_v2(sigma, flux, True)) / step,
         (round_v2(sigma, flux * math.exp(step), True) - round_v2(sigma, flux, True)) / step], axis=1) / SIGMA_V2
    err_sigma, err_flux = np.sqrt(np.diag(np.linalg.inv(jac.T @ jac))) * (sigma, flux)

    n = b.shape[0]
    assert n * scale / 2 > 3.8 * sigma, "the field does not hold the Gaussian's core"
    east, north = grid(n, scale)
    assert abs(np.sum(b * east)) <= 1e-9 and abs(np.sum(b * north)) <= 1e-9
    assert abs(np.sum(b * east**2) - np.sum(b * north**2)) <= 1e-9
    want = core_width(moments_image(n, scale, sigma), scale)
    pull = (core_width(b, scale) - want) / err_sigma
    record("sigma_pull", float(pull))
    assert abs(pull) <= 5
    assert abs(float(moments.flux) - flux) <= 5 * err_flux


@pytest.mark.validates("virgil.ensemble.reference_starts", roots=["mathematics"], headline="sigma_rel_err")
@pytest.mark.parametrize("name", ["offset", "lone"])
def test_a2_moments_is_the_fitted_round_gaussian(observed, reference, name):
    _, v2, _, star = observed[name]
    sigma, flux = fit_round_gaussian(v2, star)
    moments = reference(name)["moments"]
    assert isinstance(moments, Image)
    b, scale = np.asarray(moments.brightness), moments.pixel_scale_mas
    n = b.shape[0]
    c = (n - 1) // 2
    k = max(1, round(sigma / scale))
    x = offsets(n, scale)
    got = math.sqrt((x[c - k] ** 2 - x[c] ** 2) / (2 * math.log(b[c, c] / b[c, c - k])))
    record("sigma_rel_err", abs(got / sigma - 1))
    assert got == pytest.approx(sigma, rel=1e-3)
    want = moments_image(n, scale, sigma)
    assert np.max(np.abs(b - want)) <= 5e-3 * want.max()
    assert float(moments.flux) == pytest.approx(flux, rel=1e-3)


@pytest.mark.validates("virgil.ensemble.reference_starts", roots=["mathematics"], headline="max_flat_err")
@pytest.mark.parametrize("name", ["offset", "lone"])
def test_a3_flat_is_uniform_on_the_moments_grid(observed, reference, name):
    data, v2, _, star = observed[name]
    _, flux = fit_round_gaussian(v2, star)
    starts = reference(name)
    moments, flat = starts["moments"], starts["flat"]
    alone = ve.reference_starts(data, star=star, starts=("flat",))
    assert set(alone) == {"flat"}
    errors = []
    for image in (flat, alone["flat"]):
        b = np.asarray(image.brightness)
        assert b.shape == moments.brightness.shape and image.pixel_scale_mas == moments.pixel_scale_mas
        error = float(np.max(np.abs(b * b.size - 1.0)))
        errors.append(error)
        assert error <= 1e-12, error
        assert float(image.flux) == pytest.approx(flux, rel=1e-3)
    record("max_flat_err", max(errors))
    assert float(flat.flux) == pytest.approx(float(moments.flux), rel=1e-12)


def dirty_ref(v2, phase, n, scale, star):
    """The mean of Re[V exp(+2 pi i u.x)], with the best-fitting point source at the origin removed if ``star``."""
    vis = np.sqrt(np.maximum(v2, 0.0)) * np.exp(1j * phase)
    if star:
        vis = vis - np.mean(vis.real)
    x = offsets(n, scale)
    cols = np.exp(2j * np.pi * np.outer(QE, x))
    rows = np.exp(2j * np.pi * np.outer(QN, x))
    return np.einsum("k,kr,kc->rc", vis, rows, cols).real / vis.size


@pytest.mark.validates("virgil.ensemble.reference_starts", roots=["mathematics"], headline="ratio_scatter")
@pytest.mark.parametrize("name", ["offset", "lone"])
def test_a4_dirty_is_the_positive_dirty_image(observed, reference, name):
    _, v2, phase, star = observed[name]
    starts = reference(name)
    moments, dirty = starts["moments"], starts["dirty"]
    assert isinstance(dirty, Image)
    assert dirty.pixel_scale_mas == moments.pixel_scale_mas
    b = np.asarray(dirty.brightness)
    assert b.shape == moments.brightness.shape
    assert b.std() / b.mean() > 0.3, "not a uniform image"
    want = np.maximum(dirty_ref(v2, phase, b.shape[0], dirty.pixel_scale_mas, star), 0.0)
    record("ratio_scatter", assert_same_shape(b, want))
    assert float(dirty.flux) == pytest.approx(float(moments.flux), rel=1e-9)


@pytest.mark.validates("virgil.ensemble.reference_starts", roots=["self-consistency"], headline="widest_field_mas")
def test_a5_unknown_names_and_the_aperture(observed, reference):
    data = observed["offset"][0]
    for starts in (("nope",), ("moments", "nope")):
        with pytest.raises(ValueError, match="nope"):
            ve.reference_starts(data, star=True, starts=starts)
    free = reference("offset")["moments"]
    assert free.brightness.shape[0] * free.pixel_scale_mas > 7.0, "the ceiling below would not bite"
    capped = ve.reference_starts(data, star=True, starts=STARTS, aperture_mas=6.0)
    assert set(capped) == set(STARTS)
    widths = [image.brightness.shape[0] * image.pixel_scale_mas for image in capped.values()]
    record("widest_field_mas", max(widths))
    assert max(widths) <= 6.0 + free.pixel_scale_mas
    assert len({image.brightness.shape for image in capped.values()}) == 1


# --------------------------------------------------------------------------- B. gp_members

OFFSETS = (0.0, 0.3, 1.1, 1.9, 2.0, 2.1, 3.5, 4.9, 5.1, 20.0)  # nats below the best
BEST = -250.0


def stand_in_grid():
    values = [BEST - d for d in OFFSETS] + [float("nan"), float("inf"), float("-inf")]
    fits = []
    for k, z in enumerate(values):
        variant = "aniso" if k % 2 == 0 else "iso"  # the best is anisotropic: one window over both variants
        fits.append(ve.GPFit(variant, float(k + 1), 1.0, z, FitResult(model=None, values={}, info={})))
    order = np.random.default_rng(SEED).permutation(len(fits))
    table = {(fits[k].variant, fits[k].length_mas, fits[k].sigma): fits[k] for k in order}
    return fits, ve.EvidenceGrid({}, {}, {}, table, fits[0], True)


@pytest.mark.validates("virgil.ensemble.gp_members", roots=["self-consistency"], headline="n_members")
@pytest.mark.parametrize("window", [None, 5.0, 0.5])
def test_b1_members_are_the_fits_within_the_window(monkeypatch, window):
    fits, made = stand_in_grid()
    calls = []

    def evidence_grid(data, draw, **options):
        calls.append((data, draw, options))
        return made

    monkeypatch.setattr(ve, "evidence_grid", evidence_grid)
    spec = None if window is None else ve.EnsembleSpec(gp_window_nats=window)
    nats = 2.0 if window is None else window
    # OFFSETS ascend, so this is also "best first"
    want = [fits[k] for k, d in enumerate(OFFSETS) if d <= nats]
    data, starts = object(), {"flat": object()}
    draw = ve.Draw(3, "gp", 8, 1.0, "flat", ())
    for call, star in ((ve.gp_members, True), (ve.run_group, False)):
        group = call(data, draw, star=star, starts=starts, spec=spec, max_steps=3)
        assert [f.length_mas for f in group.gp] == [f.length_mas for f in want]
        assert all(got is expected for got, expected in zip(group.gp, want))
        assert group.grid is made and group.curve is None and group.draw is draw
        got_data, got_draw, options = calls[-1]
        assert got_data is data and got_draw is draw
        assert options["star"] is star and options["starts"] is starts and options["max_steps"] == 3
        assert options.get("spec") is spec or (spec is None and options["spec"].gp_window_nats == 2.0)
    assert len(calls) == 2
    record("n_members", len(group.gp))


# --------------------------------------------------------------------------- C. run_group

N_DRAW, P_DRAW = 12, 0.9


def hand_references():
    flat = np.full((16, 16), 1.0 / 256)
    moments = blob(16, 0.75, 1.5, 0.75, 1.3) + 1e-5
    dirty = blob(16, 0.75, -2.0, 1.0, 0.8) + 0.6 * blob(16, 0.75, 1.0, -2.5, 1.0) + 1e-5
    return {
        name: Image.from_brightness(b, 0.75, floor=1e-30, flux=flux)
        for name, b, flux in (("moments", moments, 0.4), ("flat", flat, 0.55), ("dirty", dirty, 0.7))
    }


def stand_in_l_curve(monkeypatch):
    calls = []

    def l_curve(model, priors, data, regularizer, weights, others=(), **options):
        curve = object()
        calls.append(
            {"model": model, "priors": priors, "data": data, "regularizer": regularizer, "weights": weights,
             "others": tuple(others), "options": options, "curve": curve}
        )
        return curve

    monkeypatch.setattr(ve, "l_curve", l_curve)
    return calls


def as_scene(brightness, scale, star):
    image = Image.from_brightness(brightness, scale, floor=1e-30)
    return System(star=PointSource(), env=image) if star else image


def check_scene(model, star, source):
    """The fitted scene starts from ``source`` resampled onto the draw's grid."""
    if star:
        assert isinstance(model, System) and isinstance(model.star, PointSource)
        image = model.env
    else:
        image = model
    assert isinstance(image, Image)
    assert image.pixel_scale_mas == pytest.approx(P_DRAW, rel=1e-12)
    pixels = resample_ref(np.asarray(source.brightness), source.pixel_scale_mas, N_DRAW, P_DRAW)
    scatter = assert_same_shape(image.brightness, pixels)
    if star:
        assert float(image.flux) == pytest.approx(float(source.flux), rel=1e-12)
    return scatter


BLOCK = np.zeros((N_DRAW, N_DRAW))
BLOCK[4:8, 4:8] = 1.0 / 16
# per unit weight, with beam = pixel scale, on BLOCK
FAMILIES = {
    "tv": (vi.TV, (14 + math.sqrt(2)) / 16, 0.02),  # 16 x and 16 y steps of 1/16, one pixel has both
    "tsv": (vi.TSV, 16 * (1.0 / 16) ** 2, 1e-6),
    "maxent": (vi.MaxEntropy, math.log(N_DRAW**2 / 16), 1e-6),
    "starlet": (vi.StarletL1, None, None),
}


@pytest.mark.validates("virgil.ensemble.run_group", roots=["mathematics"], headline="scene_scatter")
@pytest.mark.parametrize("star", [True, False])
@pytest.mark.parametrize("family", list(FAMILIES))
def test_c1_what_run_group_fits(monkeypatch, family, star):
    calls = stand_in_l_curve(monkeypatch)
    starts = hand_references()
    start = STARTS[(list(FAMILIES).index(family) + star) % 3]
    data = object()
    draw = ve.Draw(0, family, N_DRAW, P_DRAW, start, (30.0, 3.0, 0.3))
    group = ve.run_group(data, draw, star=star, starts=starts, method="adam", max_steps=7)
    assert len(calls) == 1
    call = calls[0]
    assert group.draw is draw and group.curve is call["curve"]
    assert call["data"] is data
    assert sorted(call["weights"]) == sorted(draw.weights)
    assert call["options"]["method"] == "adam" and call["options"]["max_steps"] == 7

    # R1: the family the draw asks for
    regularizer = call["regularizer"]
    kind, want, rtol = FAMILIES[family]
    assert type(regularizer) is kind
    assert regularizer.path == ("env" if star else None)
    if want is not None:
        value = float(regularizer.value(as_scene(BLOCK, P_DRAW, star))) / float(regularizer.weight)
        assert value == pytest.approx(want, rel=rtol)

    # R2: without a star the image is centred by a prior one pixel wide
    if star:
        assert call["others"] == ()
    else:
        assert len(call["others"]) == 1 and type(call["others"][0]) is vi.Centroid
        centroid = call["others"][0]
        corner = np.zeros((N_DRAW, N_DRAW))
        corner[9, 2] = 1.0  # +3.5 pixels East, -3.5 North
        value = float(centroid.value(as_scene(corner, P_DRAW, False)))
        record("centroid_value", value)
        assert value == pytest.approx(12.25, rel=1e-6)
        assert float(centroid.value(as_scene(BLOCK, P_DRAW, False))) <= 1e-12

    # R3: the scene and its priors
    record("scene_scatter", check_scene(call["model"], star, starts[start]))
    keys = set(call["priors"])
    assert any(key.endswith("log_brightness") for key in keys), keys
    assert ("env.flux" in keys) is star, keys
    assert not any(key.endswith("flux") for key in keys - {"env.flux"}), keys


@pytest.mark.validates("virgil.ensemble.run_group", roots=["self-consistency"])
@pytest.mark.parametrize(
    "name,start,aperture,given",
    [("offset", "flat", None, None), ("offset", "moments", 6.0, None), ("lone", "dirty", None, {"moments": None})],
)
def test_c2_run_group_makes_its_own_start(monkeypatch, observed, name, start, aperture, given):
    data, _, _, star = observed[name]
    calls = stand_in_l_curve(monkeypatch)
    draw = ve.Draw(0, "tsv", N_DRAW, P_DRAW, start, (3.0,))
    spec = None if aperture is None else ve.EnsembleSpec(aperture_mas=aperture)
    ve.run_group(data, draw, star=star, starts=given, spec=spec)
    source = ve.reference_starts(data, star, (start,), aperture)[start]
    check_scene(calls[0]["model"], star, source)


# --------------------------------------------------------------------------- D. combine

P = 1.0
NPIX = 9
SELECT = {"mean_rtol": 1e12, "min_kept": 1, "mad_cut": 1e9}  # only the cut under test can drop a member


def truth_image():
    return 0.7 * blob(NPIX, P, 0.0, 0.0, 1.5) + 0.3 * blob(NPIX, P, 2.0, -1.0, 0.8)


def make_dataset(seed, sigma, index=slice(None), copies=1):
    """V² of the truth (star plus image of flux 0.6): ``(OIData, index, copies, v2, sigma)``."""
    rng = np.random.default_rng(SEED + 10 * seed)
    v2 = np.tile(np.abs(star_vis(truth_image(), P, 0.6, index)) ** 2, copies)
    v2 = v2 + sigma * rng.standard_normal(v2.size)
    record_ = {"u": np.tile(U[index], copies), "v": np.tile(V[index], copies), "wavel": np.tile(WAVEL[index], copies),
               "vis": v2, "d_vis": np.full(v2.size, sigma), "vis_mode": "v2"}
    return OIData(record_), index, copies, v2, sigma


def chi2_ref(datasets, vis_of):
    """Chi² per point on each dataset; ``vis_of(index)`` gives the model's visibilities."""
    return tuple(
        float(np.mean(((np.tile(np.abs(vis_of(index)) ** 2, copies) - v2) / sigma) ** 2))
        for _, index, copies, v2, sigma in datasets
    )


def member(image, flux, chi2_red, ndata=None, scale=P):
    ndata = ndata or [100] * len(chi2_red)
    env = Image.from_brightness(image, scale, floor=1e-30, flux=flux)
    result = FitResult(
        model=System(star=PointSource(), env=env), values={},
        info={"chi2": [c * n for c, n in zip(chi2_red, ndata)], "ndata": list(ndata)},
    )
    return {"image": image / image.sum(), "scale": scale, "flux": flux, "result": result}


def gp_group(index, members, scale=P):
    npix = members[0]["image"].shape[0]
    fits = tuple(ve.GPFit("iso", 1.0 + k, 1.0, -float(k), m["result"]) for k, m in enumerate(members))
    return ve.Group(ve.Draw(index, "gp", npix, scale, "flat", ()), None, fits)


def good(k, ndata=None, chi2_red=(1.0,)):
    """A member of its own shape and flux, so that leaving it in or out shows in the mean."""
    image = blob(NPIX, P, -2.0 + 1.3 * k, 1.5 - k, 1.0 + 0.15 * k)
    return member(image, 0.3 + 0.25 * k, chi2_red, ndata)


def bad(chi2_red, ndata=None):
    image = np.zeros((NPIX, NPIX))
    image[0, 0] = 1.0
    return member(image + 1e-9, 5.0, chi2_red, ndata)


def check_average(ens, datasets, kept, npix=NPIX, scale=P):
    """Mean, spread, exact model and chi² are those of ``kept`` alone."""
    f = np.array([m["flux"] / (1 + m["flux"]) for m in kept])
    stack = np.stack(
        [fi * resample_ref(m["image"], m["scale"], npix, scale) for fi, m in zip(f, kept)]
    )
    mean, share = stack.mean(axis=0), f.mean()
    assert mean.sum() == pytest.approx(share, rel=1e-12)  # nothing fell off the common grid
    got = np.asarray(ens.mean.brightness)
    assert got.shape == (npix, npix) and ens.mean.pixel_scale_mas == pytest.approx(scale, rel=1e-12)
    want = np.maximum(mean, 1e-6 * mean.max())  # `Image.from_brightness`'s documented floor, then unit sum
    want = want / want.sum()
    mean_error = float(np.max(np.abs(got - want)) / np.max(want))
    assert mean_error <= 3e-6, mean_error
    want_std = stack.std(axis=0) / share
    std_error = float(np.max(np.abs(np.asarray(ens.std) - want_std)) / np.max(mean / share))
    assert std_error <= 1e-9, std_error
    assert float(ens.mean.flux) == pytest.approx(share / (1 - share), rel=1e-9)

    def vis_of(index):
        return np.mean([star_vis(m["image"], m["scale"], m["flux"], index) for m in kept], axis=0)

    got_vis = np.asarray(ens.model.model(U, V, WAVEL))
    assert np.max(np.abs(got_vis - vis_of(slice(None)))) <= 1e-10
    assert ens.chi2_red == pytest.approx(chi2_ref(datasets, vis_of), rel=1e-8)
    return max(mean_error, std_error)


def check_members(got, members):
    """Each ``Member``'s chi² per point is its fit's, dataset by dataset; a GP member carries its ``GPFit``."""
    assert len(got) == len(members)
    for one, made in zip(got, members):
        info = made["result"].info
        want = [c / n for c, n in zip(info["chi2"], info["ndata"])]
        assert one.result is made["result"]
        assert one.chi2_red == pytest.approx(want, rel=1e-12, nan_ok=True)


def run_case(datasets, members, reasons, **settings):
    """One GP group of ``members``; ``reasons[k]`` is why member k is dropped, or None."""
    ens = ve.combine(
        [d[0] for d in datasets], [gp_group(0, members)], spec=ve.EnsembleSpec(**{**SELECT, **settings}), star=True
    )
    assert [m.reason for m in ens.members] == reasons
    assert [m.kept for m in ens.members] == [r is None for r in reasons]
    check_members(ens.members, members)
    assert all(m.gp is not None and m.gp.result is m.result for m in ens.members)
    record("max_image_error", check_average(ens, datasets, [m for m, r in zip(members, reasons) if r is None]))
    return ens


def l_curve_group(index, corner):
    """Eleven weights half a decade apart. chi² rises for weights above ``corner`` (an index) and the penalty below it,
    by the same factor per step: a right angle there and straight legs elsewhere. The weakest weight, far outside any
    window, has a quarter of the chi²."""
    n = 11
    weights = 10.0 ** (0.5 * np.arange(n - 1, -1, -1))
    chi2 = np.array([100.0 * 4.0 ** max(corner - i, 0) for i in range(n)])
    chi2[-1] = 25.0
    penalty = np.array([4.0 ** max(i - corner, 0) for i in range(n)])
    members = [
        member(blob(NPIX, P, -3.0 + 0.6 * i, 2.0 - 0.3 * i - index, 1.2), 0.2 + 0.05 * i, (chi2[i] / 100,))
        for i in range(n)
    ]
    curve = vi.LCurve(weights, chi2, (chi2 / 100)[:, None], penalty, [m["result"] for m in members])
    return ve.Group(ve.Draw(index, "tsv", NPIX, P, "flat", tuple(weights)), curve), members, weights


@pytest.mark.validates("virgil.ensemble.combine", roots=["mathematics"], headline="max_image_error")
@pytest.mark.parametrize("window_dex", [0.5, 1.0, 2.0])
def test_d1_l_curve_window(window_dex):
    datasets = [make_dataset(1, 0.01)]
    groups, members, reasons, weights = [], [], [], []
    for index, corner in enumerate((3, 5)):
        group, made, w = l_curve_group(index, corner)
        groups.append(group)
        members += made
        weights += list(w)
        last = corner + round(2 * window_dex)  # half-decade steps
        reasons += [None if corner <= i <= last else "window" for i in range(len(w))]
    gp = [good(0), good(3)]
    groups.append(gp_group(2, gp))
    members += gp
    reasons += [None, None]
    ens = ve.combine(datasets[0][0], groups, spec=ve.EnsembleSpec(window_dex=window_dex, **SELECT), star=True)
    assert [m.reason for m in ens.members] == reasons
    check_members(ens.members, members)
    assert all(m.gp is None for m in ens.members[:-2])
    assert all(m.gp is not None and m.gp.result is m.result for m in ens.members[-2:])
    assert [m.weight for m in ens.members[:-2]] == weights and all(math.isnan(m.weight) for m in ens.members[-2:])
    record("max_image_error", check_average(ens, datasets, [m for m, r in zip(members, reasons) if r is None]))


@pytest.mark.validates("virgil.ensemble.combine", roots=["mathematics"], headline="max_image_error")
def test_d2_diverged_members():
    datasets = [make_dataset(1, 0.01), make_dataset(2, 0.02)]
    members = [
        good(0, chi2_red=(1.0, 1.0)),
        bad((0.1, float("nan"))),  # would set the best on the first dataset
        good(1, chi2_red=(1.05, 1.02)),
        bad((float("inf"), 1.0)),
        good(2, chi2_red=(1.1, 1.1)),
    ]
    run_case(datasets, members, [None, "diverged", None, "diverged", None])


@pytest.mark.validates("virgil.ensemble.combine", roots=["mathematics"], headline="max_image_error")
@pytest.mark.parametrize("ratio", [None, 3.0])
def test_d3_chi2_ratio_on_every_dataset(ratio):
    datasets = [make_dataset(1, 0.01), make_dataset(2, 0.02)]
    nd = [100, 10]
    members = [
        good(0, nd, (1.0, 1.0)),
        good(1, nd, (1.0, 2.1)),  # total 1.1: only the second dataset is bad
        good(2, nd, (2.1, 1.0)),
        good(3, nd, (1.99, 1.99)),
        good(4, nd, (2.01, 2.01)),
    ]
    if ratio is None:
        run_case(datasets, members, [None, "chi2", "chi2", None, "chi2"])
    else:
        run_case(datasets, members, [None] * 5, chi2_ratio=ratio)


@pytest.mark.validates("virgil.ensemble.combine", roots=["self-consistency"], headline="max_image_error")
def test_d12_chi2_ratio_is_against_each_datasets_own_minimum():
    """The reading as coded; the documentation also allows "the best member's values", which would keep all three."""
    datasets = [make_dataset(1, 0.01), make_dataset(2, 0.02)]
    nd = [100, 100]
    members = [
        good(0, nd, (1.0, 1.0)),  # the best total, yet over twice the first dataset's minimum
        good(1, nd, (0.45, 1.9)),
        good(2, nd, (0.85, 1.95)),
    ]
    run_case(datasets, members, ["chi2", None, None], chi2_ratio=2.0)


@pytest.mark.validates("virgil.ensemble.combine", roots=["mathematics"], headline="max_image_error")
@pytest.mark.parametrize("cut", [5.0, 3.0])
def test_d4_outliers_in_total_chi2(cut):
    # median 1.03, median absolute deviation 0.02: the limits are 1.03 + cut * 1.4826 * 0.02
    totals = [1.02, 1.19, 0.75, 1.04, 1.17, 1.01, 1.03]
    limit = 1.03 + cut * 1.4826 * 0.02
    # 100 and 50 points: (t - d/2, t + d) pools to t, while the plain mean and the first entry order otherwise
    tilt = [0.0, -0.7, 0.0, 0.0, 0.0, 0.7, 0.0]
    nd = [100, 50]
    members = [good(k % 4, nd, (t - d / 2, t + d)) for k, (t, d) in enumerate(zip(totals, tilt))]
    members += [bad((30.0, 30.0), nd)] * 3  # refused by the chi² cut, so not in the median
    reasons = ["outlier" if t > limit else None for t in totals] + ["chi2"] * 3
    assert reasons.count("outlier") == (1 if cut == 5.0 else 2)
    settings = {"mad_cut": cut} if cut != 5.0 else {"mad_cut": ve.EnsembleSpec().mad_cut}
    assert ve.EnsembleSpec().mad_cut == 5.0
    datasets = [make_dataset(1, 0.01), make_dataset(2, 0.02)]
    ens = run_case(datasets, members, reasons, chi2_ratio=4.0, **settings)
    best = members[2]  # the lowest total starts the mean
    want = chi2_ref(datasets, lambda i: star_vis(best["image"], P, best["flux"], i))
    assert ens.trace[0] == pytest.approx(want, rel=1e-8)


@pytest.mark.validates("virgil.ensemble.combine", roots=["mathematics"], headline="max_image_error")
def test_d6_common_grid_is_that_of_the_survivors():
    datasets = [make_dataset(1, 0.01)]
    members = [
        member(blob(9, 1.9, 1.9, -1.9, 2.2), 0.3, (1.0,), scale=1.9),  # field 17.1 mas: 11.4 pixels of 1.5
        member(blob(8, 1.5, -1.0, 1.0, 1.2), 0.8, (1.1,), scale=1.5),  # field 12 mas
        member(blob(6, 1.5, 0.5, 0.5, 1.0), 0.5, (1.2,), scale=1.5),  # field 9 mas
        member(blob(40, 0.5, 0.0, 0.0, 1.0), 2.0, (5.0,), scale=0.5),  # finer and wider, but rejected
    ]
    groups = [gp_group(k, [m], m["scale"]) for k, m in enumerate(members)]
    ens = ve.combine(datasets[0][0], groups, spec=ve.EnsembleSpec(**SELECT), star=True)
    assert [m.reason for m in ens.members] == [None, None, None, "chi2"]
    record("max_image_error", check_average(ens, datasets, members[:3], npix=12, scale=1.5))


@pytest.mark.validates("virgil.ensemble.combine", roots=["self-consistency"], headline="max_image_error")
def test_d13_a_member_refused_by_the_running_mean_still_sets_the_grid():
    """`combine`'s docstring: "resample the survivors to a common grid", which comes before the running mean."""
    datasets = [make_dataset(1, 0.01)]
    corner = np.zeros((24, 24))
    corner[0, 0] = 1.0
    members = [
        member(truth_image(), 0.6, (1.0,)),  # field 9 mas
        member(corner + 1e-9, 0.6, (1.1,), scale=0.5),  # field 12 mas, finer, and nothing like the data
    ]
    groups = [gp_group(k, [m], m["scale"]) for k, m in enumerate(members)]
    ens = ve.combine(datasets[0][0], groups, spec=ve.EnsembleSpec(**{**SELECT, "mean_rtol": 0.1}), star=True)
    assert [m.reason for m in ens.members] == [None, "mean"]
    record("max_image_error", check_average(ens, datasets, members[:1], npix=24, scale=0.5))


def perturbed(eps):
    """The truth moved a fraction ``eps`` towards another image; flux 0.6 throughout."""
    other = 0.5 * truth_image() + 0.5 * blob(NPIX, P, -2.0, 2.0, 1.0)
    return (1 - eps) * truth_image() + eps * other


def eps_for(datasets, which, excess):
    """The fraction at which dataset ``which`` has chi² per point ``(1 + excess)`` times the truth's."""

    def chi2(eps):
        return chi2_ref([datasets[which]], lambda index: star_vis(perturbed(eps), P, 0.6, index))[0]

    target = chi2(0.0) * (1 + excess)
    return brentq(lambda e: chi2(e) - target, 0.0, 1.0, xtol=1e-14)


def greedy(datasets, members, totals, rtols):
    """The documented running mean: ``(reasons, trace)``."""

    def chi2_of(chosen):
        return chi2_ref(datasets, lambda i: np.mean([star_vis(members[k]["image"], P, 0.6, i) for k in chosen], axis=0))

    order = np.argsort(totals)
    chosen = [int(order[0])]
    trace = [chi2_of(chosen)]
    bound = [b * (1 + r + 1e-9) for b, r in zip(trace[0], rtols)]
    reasons = [None] * len(members)
    for k in (int(k) for k in order[1:]):
        candidate = chi2_of(chosen + [k])
        if all(c <= b for c, b in zip(candidate, bound)):
            chosen.append(k)
            trace.append(candidate)
        else:
            reasons[k] = "mean"
    return reasons, trace


def running_mean_members():
    datasets = [make_dataset(3, 0.01)]
    r = math.sqrt(2.0 / U.size)
    a1, a2 = eps_for(datasets, 0, 0.6 * r), eps_for(datasets, 0, 1.4 * r)
    e1 = 2 * a1  # the mean of (0, e1) sits at a1
    e2 = 3 * a2 - e1  # the mean of (0, e1, e2) sits at a2
    assert 0 < e2 <= 1
    corner = np.zeros((NPIX, NPIX))
    corner[0, 0] = 1.0
    images = [truth_image(), perturbed(e1), perturbed(e2), truth_image(), corner + 1e-9]
    totals = [1.00, 1.01, 1.02, 1.03, 1.04]
    members = [member(image, 0.6, (t,), [U.size]) for image, t in zip(images, totals)]
    return datasets, members, totals, r


@pytest.mark.validates("virgil.ensemble.combine", roots=["mathematics"], headline="max_image_error")
@pytest.mark.parametrize("factor", [None, 2.0, 0.0])
def test_d7_running_mean_against_the_best(factor):
    datasets, members, totals, r = running_mean_members()
    rtol = r if factor is None else factor * r
    want, trace = greedy(datasets, members, totals, [rtol])
    if factor is None:
        assert want == [None, None, "mean", None, "mean"]
        # within rtol of the running mean, so a compounding rule would take the third
        third = greedy(datasets, members[:3], totals[:3], [2 * r])[1]
        assert third[2][0] <= trace[1][0] * (1 + r)
    elif factor == 2.0:
        assert want == [None, None, None, None, "mean"]
    order = [4, 2, 0, 3, 1]  # not the order of chi²
    spec = ve.EnsembleSpec(mean_rtol=None if factor is None else rtol, min_kept=1, mad_cut=1e9)
    ens = ve.combine(datasets[0][0], [gp_group(0, [members[k] for k in order])], spec=spec, star=True)
    assert [m.reason for m in ens.members] == [want[k] for k in order]
    assert len(ens.trace) == len(trace)
    for got, expected in zip(ens.trace, trace):
        assert got == pytest.approx(expected, rel=1e-8)
    kept = [members[k] for k in order if want[k] is None]
    record("max_image_error", check_average(ens, datasets, kept))


@pytest.mark.validates("virgil.ensemble.combine", roots=["mathematics"], headline="max_image_error")
@pytest.mark.parametrize("excess", [0.6, 1.5])
def test_d8_every_dataset_is_judged(excess):
    baseline = np.hypot(QE, QN)
    long = np.sort(np.argsort(baseline)[-18:])
    datasets = [make_dataset(4, 1.0, copies=10), make_dataset(5, 0.01, long)]
    rtols = [math.sqrt(2.0 / d[3].size) for d in datasets]
    eps = 2 * eps_for(datasets, 1, excess * rtols[1])
    assert 0 < eps <= 1
    ndata = [d[3].size for d in datasets]
    members = [member(truth_image(), 0.6, (1.0, 1.0), ndata), member(perturbed(eps), 0.6, (1.01, 1.01), ndata)]

    def mean_vis(index):
        return (star_vis(truth_image(), P, 0.6, index) + star_vis(perturbed(eps), P, 0.6, index)) / 2

    best = chi2_ref(datasets, lambda i: star_vis(truth_image(), P, 0.6, i))
    both = chi2_ref(datasets, mean_vis)
    pooled = [sum(c * n for c, n in zip(x, ndata)) / sum(ndata) for x in (best, both)]
    assert both[0] <= best[0] * (1 + rtols[0])
    assert pooled[1] <= pooled[0] * (1 + math.sqrt(2.0 / sum(ndata))), "the total alone would pass it"
    assert both[1] > best[1] * (1 + max(rtols[0], math.sqrt(2.0 / sum(ndata)))), "a tolerance from another N would refuse it"
    spec = ve.EnsembleSpec(min_kept=1)
    ens = ve.combine([d[0] for d in datasets], [gp_group(0, members)], spec=spec, star=True)
    kept = members if excess < 1 else members[:1]
    assert [m.reason for m in ens.members] == [None, None if excess < 1 else "mean"]
    record("max_image_error", check_average(ens, datasets, kept))


@pytest.mark.validates("virgil.ensemble.combine", roots=["self-consistency"])
def test_d9_min_kept_warns():
    datasets, members, _, _ = running_mean_members()
    with pytest.warns(UserWarning, match="min_kept"):
        ens = ve.combine(datasets[0][0], [gp_group(0, [members[0], members[4]])], spec=ve.EnsembleSpec(min_kept=2))
    assert len(ens.kept) == 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ens = ve.combine(datasets[0][0], [gp_group(0, members)], spec=ve.EnsembleSpec(min_kept=3, mad_cut=1e9))
    assert len(ens.kept) == 3
    assert not [w for w in caught if "min_kept" in str(w.message)]


def lone(image, chi2_red):
    """A member without a star."""
    model = Image.from_brightness(image, P, floor=1e-30)
    return FitResult(model=model, values={}, info={"chi2": [chi2_red * U.size], "ndata": [U.size]})


@pytest.mark.validates("virgil.ensemble.combine", roots=["mathematics"], headline="max_image_error")
def test_d10_without_a_star_members_are_recentred_on_the_best():
    n = 25
    sigmas = (1.0, 1.3, 0.8)
    places = ((0.0, 0.0), (1.0, -1.0), (-1.0, 2.0))  # East, North: whole pixels, so shifting smooths nothing
    images = [blob(n, P, east, north, s) for (east, north), s in zip(places, sigmas)]
    totals = (1.02, 1.00, 1.01)  # the second is the best, at (1, -1)
    centred = [blob(n, P, *places[1], s) for s in sigmas]
    rng = np.random.default_rng(SEED + 60)
    vis = pixel_vis(images[1], P)
    v2 = np.abs(vis) ** 2 + 0.01 * rng.standard_normal(vis.size)
    phase = np.angle(vis) + 0.01 * rng.standard_normal(vis.size)  # phases: no 180° ambiguity to consider
    data = OIData(
        {"u": U, "v": V, "wavel": WAVEL, "vis": v2, "d_vis": np.full(U.size, 0.01), "vis_mode": "v2",
         "phi": phase, "d_phi": np.full(U.size, 0.01)}
    )
    fits = tuple(ve.GPFit("iso", 1.0 + k, 1.0, 0.0, lone(b, t)) for k, (b, t) in enumerate(zip(images, totals)))
    group = ve.Group(ve.Draw(0, "gp", n, P, "flat", ()), None, fits)
    ens = ve.combine(data, [group], spec=ve.EnsembleSpec(max_shift_mas=5.0, **SELECT), star=False)
    assert [m.reason for m in ens.members] == [None, None, None]
    stack = np.stack(centred)
    mean = stack.mean(axis=0)
    floored = np.maximum(mean, 1e-6 * mean.max())  # ``Image.from_brightness``'s default floor
    got = np.asarray(ens.mean.brightness)
    assert got.shape == mean.shape
    mean_error = float(np.max(np.abs(got - floored / floored.sum())) / mean.max())
    assert mean_error <= 1e-9, mean_error
    std_error = float(np.max(np.abs(np.asarray(ens.std) - stack.std(axis=0))) / mean.max())
    assert std_error <= 1e-9, std_error
    record("max_image_error", max(mean_error, std_error))
    want = np.mean([pixel_vis(b, P) for b in centred], axis=0)
    vis_error = float(np.max(np.abs(np.asarray(ens.model.model(U, V, WAVEL)) - want)))
    assert vis_error <= 1e-10, vis_error
