"""virgil's imaging tools against the same operations in eht-imaging.

eht-imaging 1.3.2 (GPL-3, https://achael.github.io/eht-imaging) runs in its own environment
(``scripts/setup_external.sh ehtim``) through ``external_bridge/ehtim_worker.py``, whose tasks used here are
first checked against plain sums. Conventions, from eht-imaging's docstrings (also on
``docs/method/ehtim.md``):

* ``Image``: row 0 is North and column 0 East (``centroid`` returns (x East, y North) in radians).
* ``Image.blur_gauss([fwhm_maj, fwhm_min, theta])`` in radians: theta is the position angle of the major
  axis, North to East.
* ``Obsdata.fit_beam(weighting='uniform')`` returns (fwhm_maj, fwhm_min, theta) in radians of the
  Gaussian with the dirty beam's quadratic expansion, fitted with SciPy's Powell method.
* ``Obsdata.dirtyimage`` and ``dirtybeam`` take V with the transform exp(+2 pi i (u x + v y)), the
  complex conjugate of the OIFITS visibility, and are normalised to a unit-sum dirty beam, so the image
  in virgil's units (one for a lone point source) is dirtyimage / (the beam's central pixel), on an odd number of pixels: on an even one no pixel lies on
  the origin.
* ``Image.find_shift`` returns the circular cross-correlation of the two images, each less its mean and
  over its standard deviation; its zero-shift element over the number of pixels is Pearson's r
  (``compare_images`` reports the same element, at the best shift, as ``nxcorr``).

Tolerances are set before comparing. Both codes work in float64, so direct sums agree to 1e-10 or
better. The exception is ``fit_beam``: Powell's method stops at its default relative tolerance of 1e-4,
so 1e-3 in the FWHMs and 0.1 deg in the position angle. Each comparison has a wrong mapping that must
miss by at least 100 times its tolerance.
"""

import numpy as np
import pytest
from virgil import imaging, metrics
from virgil import models as vm
from virgil.oidata import OIData

from crosscheck import array
from evidence.plugin import record
from external_bridge import _subprocess as sp

pytestmark = [pytest.mark.external, pytest.mark.x64]

MAS = np.pi / 180 / 3600 / 1000

def ehtim(task):
    """The results of one task of eht-imaging's worker."""
    return sp.run("ehtim", "ehtim_worker.py", task)["results"]


# ------------------------------------------------------------ (u, v) coverage

UTS = np.array([[-9.925, -20.335, 0.0], [14.887, 30.502, 0.0], [44.915, 66.183, 0.0], [103.306, 43.999, 0.0]])


def coverage(stations, hour_angles, wavelengths, dec):
    """u, v (m) and wavelength (m) of every baseline, epoch and channel."""
    u, v, w = [], [], []
    for ha in hour_angles:
        uu, vv = array.snapshot_uv(stations, ha, dec, -24.6276)
        for wl in wavelengths:
            u += list(uu)
            v += list(vv)
            w += [wl] * len(uu)
    return np.array(u), np.array(v), np.array(w)


COVERAGES = (
    coverage(UTS, np.linspace(-3, 3, 5), (1.6e-6, 1.9e-6, 2.3e-6), -50.0),
    coverage(UTS[[0, 1, 3]], (-1.0, 0.0, 2.5), (3.4e-6, 3.8e-6), -10.0),
)


def oidata(u, v, w, vis, flag=None):
    """virgil's data holding complex visibilities as V^2 and absolute phases, with ``flag``ged samples."""
    return OIData({
        "u": u, "v": v, "wavel": w, "vis": np.abs(vis) ** 2, "d_vis": np.full(u.shape, 0.01),
        "phi": np.angle(vis), "d_phi": np.full(u.shape, 0.01), "i_cps1": None, "i_cps2": None, "i_cps3": None,
        "v2_flag": True, "cp_flag": False, "vis_flag": flag, "phi_flag": flag,
    })


def blobs(shape, rng, n=4):
    """A few random Gaussian blobs on a small positive floor: an image with no symmetry."""
    y, x = np.indices(shape, dtype=float)
    out = 0.01 * rng.random(shape)
    for _ in range(n):
        cy, cx = rng.uniform(0.2, 0.8, 2) * shape
        out += rng.uniform(0.3, 1.0) * np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / rng.uniform(1.0, 3.0) ** 2)
    return out


def bordered(shape, rng, n=3):
    """``blobs`` with two pixels of zeros all round, which a quarter turn cannot push off the grid."""
    return np.pad(blobs((shape[0] - 4, shape[1] - 4), rng, n), 2)


def angle_diff(a, b):
    return abs((a - b + 90.0) % 180.0 - 90.0)


# ------------------------------------------------------------ the worker, against plain sums


def grid(shape, pixel):
    """East and North (mas) of every pixel of an image with row 0 North and column 0 East."""
    north, east = (0.5 * (n - 1) - np.arange(n) for n in shape)
    return np.meshgrid(east * pixel, north * pixel)


@pytest.mark.validates("external_bridge.ehtim_worker", roots=["mathematics"], kind="reference", headline="max_rel_dfwhm")
def test_worker_beam_is_the_ellipse_of_the_uv_second_moments():
    """The dirty beam is mean cos 2 pi (u x + v y) = 1 - 2 pi^2 x' M x + ..., M the mean of (u, v)(u, v)'; a
    Gaussian of covariance C is 1 - x' C^-1 x / 2, so C = (4 pi^2 M)^-1 and the FWHMs are sqrt(8 ln 2 eig C)."""
    cases = [((u / w), (v / w)) for u, v, w in COVERAGES]
    theirs = ehtim({"task": "beam", "cases": [{"u": u.tolist(), "v": v.tolist()} for u, v in cases]})
    width, angle = 0.0, 0.0
    for (u, v), (major, minor, theta) in zip(cases, theirs):
        m = np.array([[np.mean(u * u), np.mean(u * v)], [np.mean(u * v), np.mean(v * v)]])
        values, vectors = np.linalg.eigh(np.linalg.inv(4 * np.pi**2 * m))  # ascending: the major axis is the last
        want = np.sqrt(8 * np.log(2) * values)
        width = np.max([width, abs(minor / want[0] - 1.0), abs(major / want[1] - 1.0)])
        angle = np.maximum(angle, angle_diff(np.rad2deg(theta), np.rad2deg(np.arctan2(vectors[0, 1], vectors[1, 1]))))
    record("max_rel_dfwhm", width)
    record("max_abs_dpa_deg", angle)
    assert width < 1e-3 and angle < 0.1, (width, angle)


@pytest.mark.validates("external_bridge.ehtim_worker", roots=["mathematics"], kind="reference", headline="max_rel_to_peak")
def test_worker_blur_and_dirty_image_are_direct_sums():
    """Blur: every pixel's flux spread by a unit-sum Gaussian, pair of pixels by pair (the beams are narrow, so
    that its normalisation on the grid is that on the plane). Dirty image: the mean over samples of
    Re V exp(-2 pi i (u x + v y)), V in eht-imaging's convention, which is 1 for a unit point source at the origin.
    An even grid is refused by both tasks: eht-imaging has no pixel at the origin there."""
    pixel, shape = 0.4, (21, 27)
    image = blobs(shape, np.random.default_rng(11))
    east, north = grid(shape, pixel)
    de, dn = east[..., None, None] - east, north[..., None, None] - north
    beams, want = [(1.1, 0.7, 33.0), (1.2, 0.8, 118.0)], []
    for major, minor, pa in beams:
        s, c = np.sin(np.deg2rad(pa)), np.cos(np.deg2rad(pa))
        kernel = np.exp(-4 * np.log(2) * (((de * s + dn * c) / major) ** 2 + ((de * c - dn * s) / minor) ** 2))
        want.append(np.einsum("ijkl,kl->ij", kernel, image) / kernel[10, 13].sum())
    task = {"task": "blur", "image": image.tolist(), "psize": pixel * MAS,
            "beams": [[a * MAS, b * MAS, np.deg2rad(t)] for a, b, t in beams]}
    blurred = np.max(np.abs(np.array(ehtim(task)) - want)) / np.max(want)

    rng = np.random.default_rng(12)
    npix, (u, v, w) = 17, COVERAGES[0]
    u, v = u / w, v / w
    vis = np.exp(2j * np.pi * MAS * (u * 1.1 - v * 0.6)) + 0.1 * (rng.standard_normal(u.size) + 1j * rng.standard_normal(u.size))
    east, north = grid((npix, npix), pixel)
    direct = np.mean(np.real(vis * np.exp(-2j * np.pi * MAS * (u * east[..., None] + v * north[..., None]))), axis=-1)
    task = {"task": "dirty", "npix": npix, "psize": pixel * MAS,
            "cases": [{"u": u.tolist(), "v": v.tolist(), "re": vis.real.tolist(), "im": vis.imag.tolist()}]}
    dirty = np.max(np.abs(np.array(ehtim(task)[0]) - direct)) / np.max(np.abs(direct))
    record("max_rel_to_peak", np.maximum(blurred, dirty))
    assert blurred < 1e-10 and dirty < 1e-10, (blurred, dirty)
    for even in ({**task, "npix": 16}, {"task": "blur", "image": image[:, 1:].tolist(), "psize": MAS, "beams": [[MAS, MAS, 0.0]]}):
        with pytest.raises(RuntimeError, match="odd"):
            ehtim(even)


@pytest.mark.validates("external_bridge.ehtim_worker", roots=["mathematics"], kind="reference", headline="max_abs_error")
def test_worker_rotation_centroid_and_correlation_are_direct_sums():
    """Quarter turns move pixels without interpolation: North to East is ``np.rot90`` with East in column 0.
    The centroid is sum F x / sum F, in pixels here. The correlations are Pearson's r, as the images stand
    and the largest over every circular shift; images of another size, or without a turn, are refused."""
    rng = np.random.default_rng(13)
    square = bordered((16, 16), rng)
    square[4, 5] += 4.0
    wide = blobs((13, 18), rng)
    turns = [np.pi / 2, -np.pi / 2]
    turned = [np.rot90(square, 1), np.rot90(square, -1)]
    error = np.max(np.abs(np.array(ehtim({"task": "rotate", "images": [square.tolist()] * 2, "turns": turns})) - turned))

    got = ehtim({"task": "centroid", "psize": MAS, "images": [a.tolist() for a in (square, square, wide)],
                 "turns": [*turns, 0.0]})
    for theirs, im in zip(got, (*turned, wide)):
        want = np.array([np.sum(im * x) for x in grid(im.shape, 1.0)]) / im.sum()
        error = np.maximum(error, np.max(np.abs(np.array(theirs) / MAS - want)))

    others = [np.roll(square, (2, -3), (0, 1)) + 0.1 * rng.random(square.shape), 3.0 * square[::-1] + 0.2]
    for theirs, other in zip(ehtim({"task": "ncc", "image": square.tolist(), "others": [o.tolist() for o in others]}), others):
        r = [np.corrcoef(square.ravel(), np.roll(other, (i, j), (0, 1)).ravel())[0, 1] for i in range(16) for j in range(16)]
        error = np.max([error, abs(theirs[0] - r[0]), abs(theirs[1] - np.max(r))])
    record("max_abs_error", error)
    assert error < 1e-10, error
    with pytest.raises(RuntimeError, match="one size"):
        ehtim({"task": "ncc", "image": square.tolist(), "others": [square[1:, 1:].tolist()]})
    for name in ("rotate", "centroid"):
        with pytest.raises(RuntimeError, match="shorter"):
            ehtim({"task": name, "psize": MAS, "images": [square.tolist()] * 2, "turns": turns[:1]})


# ------------------------------------------------------------ the comparisons


@pytest.mark.validates("virgil.imaging.beam", roots=["ehtim"], headline="max_rel_dfwhm")
def test_beam_against_fit_beam():
    """Two elongated coverages, the longest third of each one's baselines flagged. eht-imaging's Obsdata
    has no flags, so it is given the unflagged samples only. Controls: eht-imaging given every sample
    (flagged ones counted), and its position angle mirrored (East for West)."""
    flags = []
    for u, v, w in COVERAGES:
        baseline = np.hypot(u, v) / w
        flags.append(baseline > np.quantile(baseline, 0.67))
    cases = [{"u": (u / w)[~f].tolist(), "v": (v / w)[~f].tolist()} for (u, v, w), f in zip(COVERAGES, flags)]
    every = [{"u": (u / w).tolist(), "v": (v / w).tolist()} for u, v, w in COVERAGES]
    theirs = ehtim({"task": "beam", "cases": cases + every})
    width, angle, mirrored, counted = 0.0, 0.0, np.inf, np.inf
    for (u, v, w), f, (major, minor, theta), (major_all, minor_all, _) in zip(COVERAGES, flags, theirs, theirs[2:]):
        b = imaging.beam(oidata(u, v, w, np.ones(u.shape, complex), f))
        width = np.max([width, abs(b.major_mas / (major / MAS) - 1.0), abs(b.minor_mas / (minor / MAS) - 1.0)])
        angle = np.maximum(angle, angle_diff(b.pa_deg, np.rad2deg(theta)))
        mirrored = np.minimum(mirrored, angle_diff(b.pa_deg, -np.rad2deg(theta)))
        counted = np.minimum(counted, np.maximum(abs(b.major_mas / (major_all / MAS) - 1.0),
                                                 abs(b.minor_mas / (minor_all / MAS) - 1.0)))
        assert b.major_mas > 1.1 * b.minor_mas  # elongated, or the angle tests nothing
    record("max_rel_dfwhm", width)
    record("max_abs_dpa_deg", angle)
    record("control_min_abs_dpa_deg", mirrored)
    record("control_flagged_counted_rel_dfwhm", counted)
    assert width < 1e-3 and angle < 0.1, (width, angle)
    assert mirrored > 10.0 and counted > 0.1


@pytest.mark.validates("virgil.imaging.convolve_beam", roots=["ehtim"], headline="max_rel_to_peak")
def test_convolve_beam_against_blur_gauss():
    """A non-square image with odd sides and one with even sides, and three beams. virgil centres its
    kernel on a pixel; ``blur_gauss`` does so only for odd sides, so an even-sided image is given to it
    with a row and a column of zeros appended (virgil takes the flux beyond the edge to be zero) and the
    result cropped. Controls: the position angle mirrored, and the FWHMs read as standard deviations."""
    pixel = 0.4
    beams = [(3.1, 1.4, 33.0), (2.0, 0.9, 118.0), (4.5, 4.0, 171.0)]
    wrong = [(a, b, -t) for a, b, t in beams] + [(2.3548 * a, 2.3548 * b, t) for a, b, t in beams]
    diff, control = 0.0, np.inf
    for shape in ((31, 41), (30, 40)):
        image = blobs(shape, np.random.default_rng(2))
        padded = np.pad(image, [(0, 1 - n % 2) for n in shape])
        theirs = np.array(ehtim({"task": "blur", "image": padded.tolist(), "psize": pixel * MAS,
                                 "beams": [[a * MAS, b * MAS, np.deg2rad(t)] for a, b, t in beams + wrong]}))
        theirs = theirs[:, : shape[0], : shape[1]]
        ours = [np.asarray(imaging.convolve_beam(image, pixel, imaging.Beam(*b))) for b in beams]
        worst = [np.max([np.max(np.abs(a - t)) / np.max(t) for a, t in zip(ours, theirs[i : i + 3])]) for i in (0, 3, 6)]
        diff, control = np.max([diff, worst[0]]), np.min([control, worst[1], worst[2]])
    record("max_rel_to_peak", diff)
    record("control_min_rel", control)
    assert diff < 1e-10, diff
    assert control > 1e-3


@pytest.mark.validates("virgil.imaging.dirty_image", roots=["ehtim"], headline="max_rel_to_peak")
def test_dirty_image_against_dirtyimage():
    """Noisy complex visibilities of a scene with no point symmetry, on both coverages. Control: the OIFITS
    visibilities handed to eht-imaging unconjugated."""
    rng = np.random.default_rng(3)
    npix, pixel = 33, 0.7
    cases, wrong, ours = [], [], []
    for u, v, w in COVERAGES:
        uu, vv = u / w * MAS, v / w * MAS  # cycles / mas
        vis = sum(f * np.exp(-2j * np.pi * (uu * x + vv * y) - (s * np.hypot(uu, vv)) ** 2)
                  for f, x, y, s in ((1.0, 0.0, 0.0, 0.3), (0.5, 3.0, 1.5, 0.8), (0.3, -1.0, -4.0, 0.0))) / 1.8
        vis = vis + 0.02 * (rng.standard_normal(u.shape) + 1j * rng.standard_normal(u.shape))
        ours.append(np.asarray(imaging.dirty_image(oidata(u, v, w, vis), npix, pixel)))
        case = {"u": (u / w).tolist(), "v": (v / w).tolist(), "re": vis.real.tolist()}
        cases.append({**case, "im": (-vis.imag).tolist()})
        wrong.append({**case, "im": vis.imag.tolist()})
    theirs = np.array(ehtim({"task": "dirty", "npix": npix, "psize": pixel * MAS, "cases": cases + wrong}))

    def worst(them):
        return np.max([np.max(np.abs(a - t)) / np.max(np.abs(t)) for a, t in zip(ours, them)])

    diff = record("max_rel_to_peak", worst(theirs[:2]))
    control = record("control_unconjugated_rel", worst(theirs[2:]))
    assert diff < 1e-10, diff
    assert control > 0.1


@pytest.mark.validates("virgil.imaging.Centroid", roots=["ehtim"], headline="max_abs_dcentroid_mas")
def test_centroid_against_image_centroid():
    """LinearImages with an offset origin, one non-square and North up, one square with its grid turned
    (``rotation_deg=90``, grid "up" due East): eht-imaging's centroid of the same pixels, turned by its own
    ``rotate`` (counterclockwise, so North to East; only a quarter turn, which needs no interpolation),
    plus the offset, and the penalty |c / sigma|^2 / 2 computed from it. The pixels do not sum to one, so the
    division by the total flux is tested, and both parametrizations are used. Controls: eht-imaging given
    the image mirrored East-West, and turned the other way; the total fluxes are far from one."""
    pixel, offset, sigma = 0.3, np.array([0.7, -1.2]), 1.7
    image = blobs((17, 22), np.random.default_rng(4), 3)
    image[2, 3] += 4.0  # an off-centre spike, so that mirroring moves the centroid
    square = bordered((18, 18), np.random.default_rng(8))
    square[4, 5] += 4.0
    cases = [(image, 0.0), (square, 90.0), (image[:, ::-1], 0.0), (square, -90.0)]
    theirs = np.array(ehtim({"task": "centroid", "psize": pixel * MAS, "images": [a.tolist() for a, _ in cases],
                             "turns": [np.deg2rad(t) for _, t in cases]})) / MAS + offset
    prior = imaging.Centroid(sigma)
    diff, value, control = 0.0, 0.0, np.inf
    for (pixels, turn), right, wrong in zip(cases[:2], theirs[:2], theirs[2:]):
        assert abs(pixels.sum() - 1.0) > 1.0
        for parametrization, values in (("linear", pixels), ("sqrt", np.sqrt(pixels))):
            model = vm.LinearImage(values, pixel, dra=offset[0], ddec=offset[1], rotation_deg=turn,
                                   parametrization=parametrization)
            ours = np.asarray(prior.centroid(model))
            diff = np.maximum(diff, np.max(np.abs(ours - right)))
            value = np.maximum(value, abs(float(prior.value(model)) / (0.5 * np.sum((right / sigma) ** 2)) - 1.0))
            control = np.minimum(control, np.max(np.abs(ours - wrong)))
    record("max_abs_dcentroid_mas", diff)
    record("rel_dvalue", value)
    record("control_abs_dcentroid_mas", control)
    assert diff < 1e-10 and value < 1e-10, (diff, value)
    assert control > 0.1


@pytest.mark.validates("virgil.metrics.ncc", roots=["ehtim"], headline="max_abs_dr")
def test_ncc_against_find_shift_at_zero_shift():
    """A square image against itself shifted, noisy, rescaled and offset. Control: eht-imaging's
    correlation at its best shift, which is a different number for the shifted image."""
    rng = np.random.default_rng(6)
    image = blobs((24, 24), rng, 5)
    others = [np.roll(image, (2, -3), (0, 1)), image + 0.1 * rng.random(image.shape), 3.0 * image[::-1] + 0.2,
              blobs((24, 24), rng, 5)]
    theirs = np.array(ehtim({"task": "ncc", "image": image.tolist(), "others": [o.tolist() for o in others]}))
    ours = np.array([float(metrics.ncc(image, o)) for o in others])
    diff = record("max_abs_dr", np.max(np.abs(ours - theirs[:, 0])))
    control = record("control_abs_dr_best_shift", abs(ours[0] - theirs[0, 1]))
    assert diff < 1e-10, diff
    assert control > 0.1


@pytest.mark.validates("virgil.models.LinearImage", roots=["ehtim"], headline="max_abs_dvis")
def test_linear_image_visibilities_against_ehtim_transform():
    """eht-imaging's direct transform with point pixels (evaluated at (-u, -v), its transform being the
    conjugate of OIFITS's) times the offset's phase, in both parametrizations, for (a) a lone non-square
    image off centre and (b) a square one with a support mask and its grid turned (``rotation_deg=90``),
    of total flux 0.45 in a System with a point source of flux 1. For (b) eht-imaging is given the pixels
    with those outside the mask zeroed and turned by its own ``rotate`` (a quarter turn only). Controls:
    the image mirrored, square-root pixels passed off as fluxes, the System weight taken as 1, the support
    ignored, and the grid turned the other way."""
    rng = np.random.default_rng(7)
    image, pixel, offset = blobs((19, 26), rng), 0.35, (0.8, -0.45)
    square = bordered((18, 18), rng, 4)
    mask = np.ones(square.shape, bool)
    mask[:, 11:] = False
    square *= 0.45 / square[mask].sum()
    uv = rng.uniform(-1.3e8, 1.3e8, (60, 2))
    shift = np.exp(-2j * np.pi * MAS * (uv @ np.array(offset)))

    def transform(im):
        """eht-imaging's sum over pixels, not normalised: its value at zero spacing is the total flux."""
        out = sp.run("ehtim", "ehtim_worker.py",
                     {"task": "ft", "image": np.asarray(im).tolist(), "pdim": pixel * MAS, "uv": (-uv).tolist()})
        return (np.array(out["re"]) + 1j * np.array(out["im"])) * shift

    def turned(im, turn):
        return np.array(ehtim({"task": "rotate", "images": [im.tolist()], "turns": [np.deg2rad(turn)]})[0])

    def lone(pixels, parametrization):
        model = vm.LinearImage(pixels, pixel, dra=offset[0], ddec=offset[1], parametrization=parametrization)
        return np.asarray(model.model(uv[:, 0], uv[:, 1], 1.0))

    def in_system(pixels, parametrization):
        model = vm.LinearImage(pixels, pixel, support=mask, dra=offset[0], ddec=offset[1], rotation_deg=90.0,
                               parametrization=parametrization)
        scene = vm.System(image=model, star=vm.PointSource(1.0, 0.0, 0.0))
        return np.asarray(scene.model(uv[:, 0], uv[:, 1], 1.0))

    direct, mirrored = transform(image / image.sum()), transform(image[:, ::-1] / image.sum())
    linear, root = lone(image, "linear"), lone(np.sqrt(image), "sqrt")

    def with_star(im, weight=None):
        v, total = transform(im), im.sum()
        if weight is not None:
            v, total = v * weight / total, weight
        return (v + 1.0) / (total + 1.0)

    right = with_star(turned(square * mask, 90.0))
    system, system_root = in_system(square, "linear"), in_system(np.sqrt(square), "sqrt")
    diff = record("max_abs_dvis", np.max([np.max(np.abs(a - b)) for a, b in (
        (linear, direct), (root, direct), (system, right), (system_root, right))]))
    controls = {
        "control_mirrored_dvis": np.max(np.abs(linear - mirrored)),
        "control_sqrt_as_flux_dvis": np.max(np.abs(lone(np.sqrt(image), "linear") - direct)),
        "control_weight_one_dvis": np.max(np.abs(system - with_star(turned(square * mask, 90.0), 1.0))),
        "control_no_support_dvis": np.max(np.abs(system - with_star(turned(square, 90.0)))),
        "control_turned_other_way_dvis": np.max(np.abs(system - with_star(turned(square * mask, -90.0)))),
    }
    control = np.min([record(name, value) for name, value in controls.items()])
    assert diff < 1e-10, diff
    assert control > 1e-2
