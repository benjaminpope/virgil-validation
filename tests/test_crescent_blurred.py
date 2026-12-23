"""``virgil.models.Crescent`` and ``virgil.models.Blurred`` against a blind reference (design/trust_specs/tc7_crescent_blurred.md).

The expected values come from ``_crescent_reference.py``, written from the TC7 reference spec alone: quadrature of the documented
brightness over each disk, and of the Gaussian. virgil's convention (docs/conventions.md) is V = ∫I exp[−2πi(u x + v y)]/∫I, x
East, y North, u and v in cycles per radian (metres over wavelength), so the reference needs no change of sign; an offset adds
the factor exp[−2πi (u·dra + v·ddec)]. Every input is fixed: no random draws.

Each check takes the function or model under test as an argument, so that the controls can put a wrong version in its place and
require the same check to fail.
"""

import ast
import pathlib
import warnings

import numpy as np
import pytest
from scipy.special import j1, roots_legendre
from scipy.stats import ncx2

import _crescent_reference as reference
from evidence.plugin import record
from virgil.models import Blurred, Crescent, Image, LinearImage, PointSource, Rotated, System, UniformDisk

pytestmark = pytest.mark.x64

ROOT = ["mathematics"]
CRESCENT, BLURRED = "virgil.models.Crescent", "virgil.models.Blurred"
MAS = np.pi / (180 * 3600 * 1000)  # radians per milliarcsecond
SIGMA_PER_FWHM = 1 / (2 * np.sqrt(2 * np.log(2)))

R = 10.0  # mas, the outer radius of every crescent in the visibility checks
Z = np.array([0.0, 0.5, 2.0, 3.8317, 5.5, 7.0156, 10.0, 17.0, 25.0])  # 2 pi |q| R; the disk's second null is at 7.0156
AZIMUTHS = 0.2 + 2 * np.pi * np.arange(7) / 7  # radians
WAVELENGTHS = np.where(np.arange(7) % 2, 2.2e-6, 1.65e-6)  # metres, alternating across the azimuths
Q = Z[:, None] / (2 * np.pi * R * MAS)  # cycles per radian
U = Q * np.cos(AZIMUTHS) * WAVELENGTHS  # metres
V = Q * np.sin(AZIMUTHS) * WAVELENGTHS

CASES = {
    "ring": dict(r_in=6.0, ecc=0.0, fade=0.0, pa=50.0),
    "filled": dict(r_in=0.0, ecc=0.7, fade=0.6, pa=30.0),
    "ecc1": dict(r_in=4.0, ecc=1.0, fade=0.3, pa=75.0),
    "fade1": dict(r_in=5.0, ecc=0.4, fade=1.0, pa=255.0),
    "pa035": dict(r_in=5.0, ecc=0.6, fade=0.7, pa=35.0),
    "pa125": dict(r_in=5.0, ecc=0.6, fade=0.7, pa=125.0),
    "pa215": dict(r_in=5.0, ecc=0.6, fade=0.7, pa=215.0),
    "pa305": dict(r_in=5.0, ecc=0.6, fade=0.7, pa=305.0),
    "offset": dict(r_in=4.0, ecc=0.5, fade=0.5, pa=160.0, flux=2.5, dra=7.0, ddec=-12.0),
}
QUADRANTS = ("pa035", "pa125", "pa215", "pa305")


def crescent(case):
    return Crescent(r_out=R, **CASES[case])


def offset_factor(qu, qv, dra, ddec):
    """exp[-2 pi i q.d] for an offset of (dra, ddec) mas."""
    return np.exp(-2j * np.pi * MAS * (qu * dra + qv * ddec))


def shape_of(case):
    """The reference's arguments (R, r, e, f, a)."""
    c = CASES[case]
    return R, c["r_in"], c["ecc"], c["fade"], c["pa"]


def expected_crescent(case):
    qu, qv = U / WAVELENGTHS, V / WAVELENGTHS
    want = reference.visibility(qu, qv, *shape_of(case))
    return want * offset_factor(qu, qv, CASES[case].get("dra", 0.0), CASES[case].get("ddec", 0.0))


def close(got, want, tol):
    """Assert ``|got - want| <= tol`` everywhere; return the largest error."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, f"shape {got.shape}, not {want.shape}"
    error = np.abs(got - want)
    assert np.all(error <= tol), f"largest error {np.max(error):.3g}, tolerance {tol:.3g}"
    return float(np.max(error))


# ------------------------------------------------------------- reference


def quadrature(qu, qv, R, r, e, f, a, *, hole=-1.0, slash=1.0, width=2.0, own_slash=False, sense=1.0, shift_of_r_out=False):
    """V of a crescent by polar quadrature, with one thing changeable at a time, for the wrong versions.

    Unchanged: the hole's centre is at ``-e (R - r) n`` and the brightness is ``1 - f/2 + f (p.n)/(2R)`` on both disks, p from
    the outer disk's centre. ``hole=+1`` puts the hole towards n; ``slash=-1`` reverses the slash; ``width=1`` divides it by R
    and not 2R; ``own_slash`` measures the hole's slash from the hole's centre; ``sense=-1`` reads the position angle towards
    West; ``shift_of_r_out`` displaces the hole by ``e R``.
    """
    n = np.array([np.sin(np.deg2rad(sense * a)), np.cos(np.deg2rad(sense * a))])
    centre = hole * e * (R if shift_of_r_out else R - r) * n
    nodes, weights = roots_legendre(48)
    theta = 2 * np.pi * np.arange(96) / 96
    total, flux = 0.0, 0.0
    for radius, at, sign in ((R, np.zeros(2), 1.0), (r, centre, -1.0)):
        s = 0.5 * radius * (nodes + 1)
        x = (at[0] + np.outer(s, np.cos(theta))).ravel()
        y = (at[1] + np.outer(s, np.sin(theta))).ravel()
        area = np.repeat(0.5 * radius * weights * s, theta.size) * 2 * np.pi / theta.size
        origin = at if own_slash and sign < 0 else np.zeros(2)
        along = (x - origin[0]) * n[0] + (y - origin[1]) * n[1]
        b = sign * area * (1 - f / 2 + slash * f * along / (width * R))
        phase = MAS * (np.outer(np.ravel(qu), x) + np.outer(np.ravel(qv), y))
        total = total + np.exp(-2j * np.pi * phase) @ b
        flux += b.sum()
    return (total / flux).reshape(np.shape(qu))


@pytest.mark.validates(CRESCENT, BLURRED, roots=ROOT, kind="reference")
def test_the_reference_matches_closed_forms_and_imports_only_numpy_and_scipy():
    """The reference against closed forms at fixed inputs, and its imports: it stands outside ``src/crosscheck``, which is all
    that ``test_independence.py`` looks at. The test's own quadrature, unchanged, must agree with it, so that each wrong
    version differs from the truth only by its one change."""
    imported = set()
    for node in ast.walk(ast.parse(pathlib.Path(reference.__file__).read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or ".").split(".")[0])
    assert imported == {"numpy", "scipy"}
    q, z = Q[1:, 0], Z[1:]
    airy = 2 * j1(z) / z
    close(reference.visibility(q, 0 * q, R, 0.0, 0.0, 0.0, 0.0), airy, 1e-10)
    inner = 0.6
    ring = (airy - inner**2 * 2 * j1(inner * z) / (inner * z)) / (1 - inner**2)
    close(reference.visibility(0 * q, q, R, inner * R, 0.0, 0.0, 0.0), ring, 1e-10)
    gaussian = np.exp(-((np.pi * 4.0 * MAS * q) ** 2) / (4 * np.log(2)))
    close(reference.gaussian_visibility_quad(q, 0 * q, 4.0), gaussian, 1e-10)
    qu, qv = U / WAVELENGTHS, V / WAVELENGTHS
    for case in CASES:
        close(quadrature(qu, qv, *shape_of(case)), reference.visibility(qu, qv, *shape_of(case)), 1e-9)


# ------------------------------------------------------------- Crescent


def check_crescent(visibility, case):
    """Complex visibilities against the blind quadrature. The reference is good to 1e-10 or better and float64 to about 1e-13."""
    return close(visibility(U, V, WAVELENGTHS), expected_crescent(case), 1e-8)


@pytest.mark.validates(CRESCENT, roots=ROOT)
@pytest.mark.parametrize("case", CASES)
def test_crescent_visibilities_match_the_quadrature_of_its_brightness(case):
    record(f"tc7 crescent {case} max |dV|", check_crescent(crescent(case).model, case))


@pytest.mark.validates(CRESCENT, roots=ROOT)
@pytest.mark.parametrize("case", CASES)
def test_crescent_is_one_at_zero_baseline(case):
    close(crescent(case).model(np.zeros(2), np.zeros(2), 1.65e-6), np.ones(2), 1e-12)


WRONG_CRESCENTS = {
    "hole-towards-the-bright-side": dict(hole=1.0),
    "slash-of-the-wrong-sign": dict(slash=-1.0),
    "slash-over-R": dict(width=1.0),
    "hole-slash-from-its-own-centre": dict(own_slash=True),
    "pa-north-to-west": dict(sense=-1.0),
    "shift-of-e-R": dict(shift_of_r_out=True),
}


@pytest.mark.validates(CRESCENT, roots=ROOT, kind="control")
@pytest.mark.parametrize("case", QUADRANTS)
@pytest.mark.parametrize("wrong", WRONG_CRESCENTS)
def test_the_visibility_check_rejects_a_wrong_crescent(wrong, case):
    def visibility(u, v, wavel):
        return quadrature(u / wavel, v / wavel, *shape_of(case), **WRONG_CRESCENTS[wrong])

    with pytest.raises(AssertionError, match="largest error"):
        check_crescent(visibility, case)
    difference = np.max(np.abs(visibility(U, V, WAVELENGTHS) - expected_crescent(case)))
    record(f"tc7 control {wrong} {case} max |dV|", float(difference))
    assert difference > 1e-2


def expected_centroid(case):
    east, north = reference.centroid(*shape_of(case))
    return np.array([east + CASES[case].get("dra", 0.0), north + CASES[case].get("ddec", 0.0)])


def bright_side(case):
    pa = np.deg2rad(CASES[case]["pa"])
    return np.sign([np.sin(pa), np.cos(pa)])


@pytest.mark.validates(CRESCENT, roots=ROOT)
@pytest.mark.parametrize("case", (*QUADRANTS, "offset"))
def test_crescent_first_order_phase_gives_the_centroid(case):
    """At z = 1e-3 the phase is -2 pi q.c, to a relative order z^2."""
    q, wavel = 1e-3 / (2 * np.pi * R * MAS), 1.65e-6
    phase = np.angle(np.asarray(crescent(case).model(np.array([q, 0.0]) * wavel, np.array([0.0, q]) * wavel, wavel)))
    centroid = -phase / (2 * np.pi * q * MAS)
    close(centroid, expected_centroid(case), 1e-4)
    if case in QUADRANTS:
        np.testing.assert_array_equal(np.sign(centroid), bright_side(case))


@pytest.mark.validates(CRESCENT, roots=ROOT)
@pytest.mark.parametrize("case", QUADRANTS)
def test_crescent_render_is_brightest_towards_pa(case):
    """The centroid of the drawn image, East and North, with no visibility phase in it: row 0 is North and column 0 East
    (docs/conventions.md). 0.05 mas is about a pixel."""
    npix, fov = 512, 25.0
    image = np.asarray(crescent(case).render(npix=npix, fov_mas=fov))
    offsets = ((npix - 1) / 2 - np.arange(npix)) * fov / npix  # East along columns, North along rows
    centroid = np.array([np.sum(image * offsets[None, :]), np.sum(image * offsets[:, None])])
    np.testing.assert_array_equal(np.sign(centroid), bright_side(case))
    record(f"tc7 render centroid {case} error (mas)", close(centroid, expected_centroid(case), 0.05))


REFUSED = [
    ("r_in", R),
    ("r_in", 12.0),
    ("r_in", -0.5),
    ("ecc", -1e-3),
    ("ecc", 1.001),
    ("fade", -1e-3),
    ("fade", 1.001),
]


@pytest.mark.validates(CRESCENT, roots=ROOT)
@pytest.mark.parametrize("name,value", REFUSED)
def test_crescent_refuses_shapes_outside_its_documented_ranges(name, value):
    good = dict(r_out=R, r_in=4.0, ecc=0.5, fade=0.5, pa=10.0)
    with pytest.raises(ValueError):
        Crescent(**{**good, name: value})
    valid = Crescent(**good)
    assert bool(valid.is_physical())
    assert not bool(valid.set(name, np.asarray(value)).is_physical())


# ------------------------------------------------------------- Blurred


SOURCES = {
    "disk": lambda: UniformDisk(diam=8.0),
    "offset-disk": lambda: UniformDisk(diam=5.0, dra=6.0, ddec=-4.0),
    "offset-crescent": lambda: Crescent(r_out=8.0, r_in=4.0, ecc=0.6, fade=0.5, pa=125.0, dra=-3.0, ddec=2.0),
    "system": lambda: System(star=PointSource(), disk=UniformDisk(diam=6.0, flux=0.5, dra=4.0, ddec=3.0)),
}
FWHMS = (0.3, 1.5, 4.0)


def taper(u, v, wavel, fwhm):
    """The transform of the unit-flux Gaussian of FWHM ``fwhm`` mas, by the reference's quadrature."""
    return reference.gaussian_visibility_quad(u / wavel, v / wavel, fwhm)


def check_blur(visibility, source, fwhm):
    """The blurred visibilities are the source's own times the Gaussian's transform."""
    want = np.asarray(source.model(U, V, WAVELENGTHS)) * taper(U, V, WAVELENGTHS, fwhm)
    return close(visibility(U, V, WAVELENGTHS), want, 1e-8)


@pytest.mark.validates(BLURRED, roots=ROOT)
@pytest.mark.parametrize("fwhm", FWHMS)
@pytest.mark.parametrize("name", SOURCES)
def test_blurred_is_the_source_times_the_gaussian(name, fwhm):
    source = SOURCES[name]()
    record(f"tc7 blurred {name} {fwhm} max |dV|", check_blur(Blurred(source, fwhm).model, source, fwhm))


@pytest.mark.validates(BLURRED, roots=ROOT)
@pytest.mark.parametrize("fwhm", FWHMS)
def test_blurred_wrappers_of_wrappers(fwhm):
    source = SOURCES["offset-disk"]()
    turned = Rotated(source, 40.0)
    check_blur(Blurred(turned, fwhm).model, turned, fwhm)
    check_blur(Rotated(Blurred(source, fwhm), 40.0).model, turned, fwhm)
    twice = Blurred(Blurred(source, 2.0), fwhm)
    want = np.asarray(source.model(U, V, WAVELENGTHS)) * taper(U, V, WAVELENGTHS, 2.0) * taper(U, V, WAVELENGTHS, fwhm)
    close(twice.model(U, V, WAVELENGTHS), want, 1e-8)


@pytest.mark.validates(BLURRED, roots=ROOT)
def test_blurred_zero_width_changes_nothing_and_two_widths_add_in_quadrature():
    source = SOURCES["offset-crescent"]()
    close(Blurred(source, 0.0).model(U, V, WAVELENGTHS), source.model(U, V, WAVELENGTHS), 1e-14)
    twice = Blurred(Blurred(source, 1.5), 4.0).model(U, V, WAVELENGTHS)
    close(twice, Blurred(source, np.hypot(1.5, 4.0)).model(U, V, WAVELENGTHS), 1e-12)


def check_blurred_point(visibility, fwhm, dra, ddec):
    """A blurred point source in closed form, with no virgil value on the expected side."""
    qu, qv = U / WAVELENGTHS, V / WAVELENGTHS
    gaussian = np.exp(-((np.pi * fwhm * MAS) ** 2) * (qu**2 + qv**2) / (4 * np.log(2)))
    return close(visibility(U, V, WAVELENGTHS), gaussian * offset_factor(qu, qv, dra, ddec), 1e-12)


@pytest.mark.validates(BLURRED, roots=ROOT)
@pytest.mark.parametrize("fwhm", FWHMS)
@pytest.mark.parametrize("dra,ddec", [(0.0, 0.0), (7.0, -3.0)])
def test_blurred_point_source_is_a_gaussian(dra, ddec, fwhm):
    check_blurred_point(Blurred(PointSource(dra=dra, ddec=ddec), fwhm).model, fwhm, dra, ddec)


def wrong_blur(wrong, source, fwhm, dra, ddec):
    def visibility(u, v, wavel):
        values = np.asarray(source.model(u, v, wavel))
        if wrong == "fwhm-as-standard-deviation":
            return values * taper(u, v, wavel, fwhm / SIGMA_PER_FWHM)
        if wrong == "taper-twice":
            return values * taper(u, v, wavel, fwhm) ** 2
        return values * taper(u, v, wavel, fwhm) * offset_factor(u / wavel, v / wavel, dra, ddec)

    return visibility


WRONG_BLURS = ("fwhm-as-standard-deviation", "taper-twice", "gaussian-on-the-source-offset")


@pytest.mark.validates(BLURRED, roots=ROOT, kind="control")
@pytest.mark.parametrize("wrong", WRONG_BLURS)
def test_the_visibility_checks_reject_a_wrong_blur(wrong):
    source = SOURCES["offset-disk"]()
    with pytest.raises(AssertionError, match="largest error"):
        check_blur(wrong_blur(wrong, source, 1.5, 6.0, -4.0), source, 1.5)
    point = PointSource(dra=7.0, ddec=-3.0)
    with pytest.raises(AssertionError, match="largest error"):
        check_blurred_point(wrong_blur(wrong, point, 1.5, 7.0, -3.0), 1.5, 7.0, -3.0)


RADIUS, WIDTH, NPIX, FOV = 3.0, 4.0, 800, 40.0
CENTRES = [(0.0, 0.0), (6.0, -4.0)]


def check_render(model, dra, ddec):
    """``model.render`` against the exact continuum convolution of the disk, away from the edges of the field.

    The blurred disk at p is P(|p + sigma Z| < R) / (pi R^2), a noncentral chi-squared with two degrees of freedom. The drawn
    disk's hard edge is good to about a pixel h, averaged by the Gaussian over about sigma: tolerance h / sigma of the peak.
    """
    h, sigma = FOV / NPIX, WIDTH * SIGMA_PER_FWHM
    offsets = ((NPIX - 1) / 2 - np.arange(NPIX)) * h  # East along columns, North along rows
    inside = np.abs(offsets) < FOV / 2 - 3 * WIDTH
    east, north = np.meshgrid(offsets[inside], offsets[inside])
    rho2 = (east - dra) ** 2 + (north - ddec) ** 2
    want = ncx2.cdf(RADIUS**2 / sigma**2, 2, rho2 / sigma**2) / (np.pi * RADIUS**2)
    got = np.asarray(model.render(npix=NPIX, fov_mas=FOV))[np.ix_(inside, inside)] / h**2
    return close(got, want, h / sigma * want.max()) / want.max()


@pytest.mark.validates(BLURRED, roots=ROOT)
@pytest.mark.parametrize("dra,ddec", CENTRES)
def test_blurred_render_is_the_direct_convolution(dra, ddec):
    model = Blurred(UniformDisk(diam=2 * RADIUS, dra=dra, ddec=ddec), WIDTH)
    record(f"tc7 render ({dra}, {ddec}) error over peak", check_render(model, dra, ddec))


@pytest.mark.validates(BLURRED, roots=ROOT, kind="control")
@pytest.mark.parametrize("dra,ddec", CENTRES)
def test_the_render_check_rejects_a_wrong_width(dra, ddec):
    """The FWHM read as a standard deviation, and the taper applied twice (virgil's own blur, done twice)."""
    disk = UniformDisk(diam=2 * RADIUS, dra=dra, ddec=ddec)
    for wrong in (Blurred(disk, WIDTH / SIGMA_PER_FWHM), Blurred(Blurred(disk, WIDTH), WIDTH)):
        with pytest.raises(AssertionError, match="largest error"):
            check_render(wrong, dra, ddec)


def pixel_images():
    return {
        "Image": lambda **kw: Image(np.zeros((32, 32)), pixel_scale_mas=2.0, **kw),
        "LinearImage": lambda **kw: LinearImage(np.full((8, 8), 0.01), pixel_scale_mas=2.0, **kw),
    }


@pytest.mark.validates(BLURRED, roots=ROOT)
@pytest.mark.parametrize("kind", ["Image", "LinearImage"])
def test_blurred_warns_only_when_the_image_is_blurred_already(kind):
    build = pixel_images()[kind]
    for source in (build(blur_fwhm_mas=1.0), System(star=PointSource(), image=build(blur_fwhm_mas=1.0))):
        with pytest.warns(UserWarning, match="blur_fwhm_mas"):
            Blurred(source, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Blurred(build(), 1.0)


@pytest.mark.validates(BLURRED, roots=ROOT)
def test_blurred_refuses_a_negative_width():
    with pytest.raises(ValueError):
        Blurred(PointSource(), -0.1)
