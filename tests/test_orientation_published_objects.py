"""Two on-sky orientations of virgil against published objects outside our group.

``winding_sense`` of ``ArchimedeanSpiral``: AFGL 3068, whose arm Mauron & Huggins 2006 (arXiv:astro-ph/0602623, sect.
4.3.4) fit as radius against angle counter-clockwise from West, and Kim et al. 2017 (arXiv:1704.00449, Fig. 2) draw the
same way.

``near_side`` of the three flared disks: PDS 70, from the redshifted end of the CO disk (Keppler et al. 2019,
arXiv:1902.07639, Fig. 5 and sect. 3.2), the clockwise motion of planet b (Keppler et al. 2018, arXiv:1806.11568, Table 5
and sect. 5.1; its 2018 epoch from Mueller et al. 2018, arXiv:1806.11567, Table C.1) and, separately, the measured offset of the disk's centre from the star (Hashimoto et al. 2012,
arXiv:1208.2075, sect. 3.1 and Table 1).

The papers supply the near side. virgil's documentation supplies what ``pa`` means (the near side is at pa + 90 deg), so
PDS 70 is entered with its redshifted end as ``pa``. The PDS 70 checks show the code obeys that label and moves the raised
ring away from the bright side. They do not test the label: with the code and the entered ``pa`` both reversed they would
all still pass, so it stays a definition (ledger D24). The same holds for the spiral: "positive ``pitch`` is
counter-clockwise" is virgil's documentation, and with the code and the entered sign both reversed every check would still
pass (ledger D26).

Roots: ``mathematics``, because the published numbers enter through formulas transcribed here, except the comparison with
the ring offset that Hashimoto et al. measured, which is ``literature``.

Numbers and tolerances are fixed in ``design/trust_specs/tc23_orientation.md``.
"""

import jax
import numpy as np
import pytest
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

import virgil.models as vm

from crosscheck import sky
from evidence.plugin import record

pytestmark = pytest.mark.x64


def _angle_apart(a_deg, b_deg):
    return abs((a_deg - b_deg + 180.0) % 360.0 - 180.0)


def _position_angle(east, north):
    return float(np.rad2deg(np.arctan2(east, north)) % 360.0)


def _render(model, npix, fov_mas):
    """virgil's image (row 0 North, column 0 East, as ``render`` documents) and its East and North axes in mas."""
    image = np.asarray(model.render(npix=npix, fov_mas=fov_mas))
    offsets = (0.5 * (npix - 1) - np.arange(npix)) * (fov_mas / npix)
    return image, offsets


def _along_ray(image, fov_mas, pa_deg, radii):
    """Brightness at ``radii`` (mas) from the centre towards position angle ``pa_deg``."""
    n = image.shape[0]
    scale = fov_mas / n
    centre = 0.5 * (n - 1)
    east = radii * np.sin(np.deg2rad(pa_deg))
    north = radii * np.cos(np.deg2rad(pa_deg))
    return map_coordinates(image, [centre - north / scale, centre - east / scale], order=3)


# ---------------------------------------------------------------------------
# AFGL 3068: the winding sense of ArchimedeanSpiral
# ---------------------------------------------------------------------------

# r = A phi + C in arcsec, phi in radians counter-clockwise from West; r_max is how far the paper follows the arm.
PUBLISHED = {
    "mauron_huggins_2006": {"a": 0.364, "c": 0.38, "r_max": 12.0},
    "kim_2017": {"a": 9.0 / (8.0 * np.pi), "c": 0.5, "r_max": 10.0},
}
TOL_ARM_MAS = 150.0  # the +-0.15 arcsec of Mauron & Huggins' image centre
WIDTH_MAS = 500.0  # their arm width, "below about 0.5 arcsec"
IMAGE_TURNS = 3.0
IMAGE_NPIX, IMAGE_FOV_MAS = 320, 16000.0


def _published_locus(a, c, r_max, n=20000, zero="west", east_west_exchanged=False):
    """The published line as East and North offsets (mas), with its arc-length weights.

    North is up and East is left, so West is to the right and counter-clockwise runs West, North, East, South:
    East = -r cos(phi), North = r sin(phi). The keywords give the two wrong readings used as controls.
    """
    phi = np.linspace(-c / a, (r_max - c) / a, n)
    r = a * phi + c
    if zero == "west":
        east, north = -r * np.cos(phi), r * np.sin(phi)
    else:  # counter-clockwise from North: phi is the position angle itself
        east, north = r * np.sin(phi), r * np.cos(phi)
    if east_west_exchanged:
        east = -east
    ds = np.hypot(r, a)
    ds[[0, -1]] *= 0.5
    return 1000.0 * east, 1000.0 * north, ds / ds.sum()


def _virgil_arm(a, c, turns, pitch_sign=1.0, pa_deg=None, **kwargs):
    """virgil's arm from the published line: it starts at r = 0, where phi = -C/A and the position angle is 270 + phi."""
    if pa_deg is None:
        pa_deg = (270.0 + np.rad2deg(-c / a)) % 360.0
    return vm.ArchimedeanSpiral(
        pitch=pitch_sign * 2000.0 * np.pi * a, turns=turns, width=WIDTH_MAS, pa=pa_deg, **kwargs
    )


def _distance_to_polyline(points, line):
    """Distance from each point to the polyline: the nearer of the two segments that meet at its nearest node."""
    nearest = cKDTree(line).query(points)[1]
    distances = []
    for start in (np.clip(nearest - 1, 0, len(line) - 2), np.clip(nearest, 0, len(line) - 2)):
        a, step = line[start], line[start + 1] - line[start]
        along = np.clip(((points - a) * step).sum(1) / (step * step).sum(1), 0.0, 1.0)
        distances.append(np.linalg.norm(points - a - along[:, None] * step, axis=1))
    return np.minimum(*distances)


def _largest_distance(model, east, north):
    """Largest distance (mas) from virgil's curve to the locus or from the locus to the curve."""
    x, y, _ = model.curve()
    curve = np.column_stack([np.asarray(x), np.asarray(y)])
    locus = np.column_stack([east, north])
    return float(max(_distance_to_polyline(curve, locus).max(), _distance_to_polyline(locus, curve).max()))


def _photocentre_from_phase(visibility):
    """(East, North) of the flux centre in mas, from the phase at 100 cycles per radian."""
    wavel = 1.0e-6
    u = np.array([1.0e-4, 0.0])
    v = np.array([0.0, 1.0e-4])
    phase = np.angle(np.asarray(visibility(u, v, wavel)))
    return -phase / (2.0 * np.pi * (1.0e-4 / wavel) * sky.MAS)


@pytest.mark.validates(
    "virgil.models.ArchimedeanSpiral",
    roots=["mathematics"],
    headline="max_distance_mas",
)
@pytest.mark.parametrize("paper", sorted(PUBLISHED))
def test_afgl3068_curve_follows_the_published_arm(paper):
    fit = PUBLISHED[paper]
    turns = fit["r_max"] / (2.0 * np.pi * fit["a"])
    east, north, _ = _published_locus(**fit)
    distance = _largest_distance(_virgil_arm(fit["a"], fit["c"], turns, nodes=6000), east, north)
    record("max_distance_mas", distance)
    assert distance <= TOL_ARM_MAS


@pytest.mark.validates(
    "virgil.models.ArchimedeanSpiral",
    roots=["mathematics"],
    headline="max_radius_error_mas",
)
@pytest.mark.parametrize("paper", sorted(PUBLISHED))
def test_afgl3068_rendered_arm_is_where_it_was_published(paper):
    """Flux-weighted radius of each winding in virgil's image, on rays every 15 deg."""
    a, c = PUBLISHED[paper]["a"], PUBLISHED[paper]["c"]
    r_end = IMAGE_TURNS * 2.0 * np.pi * a  # arcsec
    image, _ = _render(_virgil_arm(a, c, IMAGE_TURNS), IMAGE_NPIX, IMAGE_FOV_MAS)
    radii = np.arange(200.0, 1000.0 * r_end + 500.0, 5.0)
    errors = []
    for pa_deg in np.arange(0.0, 360.0, 15.0):
        profile = _along_ray(image, IMAGE_FOV_MAS, pa_deg, radii)
        bright = profile > 0.3 * profile[radii >= 1000.0].max()
        peaks = radii[1:-1][
            (profile[1:-1] > profile[:-2]) & (profile[1:-1] >= profile[2:]) & bright[1:-1]
        ]
        phi0 = np.deg2rad((pa_deg - 270.0) % 360.0)
        for turn in range(-1, 6):
            published = 1000.0 * (a * (phi0 + 2.0 * np.pi * turn) + c)
            if not 1000.0 <= published <= 1000.0 * r_end - 500.0:
                continue
            assert peaks.size, f"no arm on the ray at PA {pa_deg}"
            peak = peaks[np.argmin(np.abs(peaks - published))]
            window = np.abs(radii - peak) <= 500.0
            flux = np.clip(profile[window], 0.0, None)
            errors.append(abs(float((radii[window] * flux).sum() / flux.sum()) - published))
    record("n_windings_checked", len(errors))
    record("max_radius_error_mas", max(errors))
    assert len(errors) >= 48  # two windings or more on each of the 24 rays
    assert max(errors) <= TOL_ARM_MAS


@pytest.mark.validates(
    "virgil.models.ArchimedeanSpiral",
    roots=["mathematics"],
    headline="photocentre_error_mas",
)
@pytest.mark.parametrize("paper", sorted(PUBLISHED))
def test_afgl3068_fourier_model_photocentre(paper):
    """The photocentre of virgil's visibilities, and the negative pitch that must miss it."""
    a, c = PUBLISHED[paper]["a"], PUBLISHED[paper]["c"]
    east, north, weight = _published_locus(a, c, IMAGE_TURNS * 2.0 * np.pi * a)
    cloud = sky.Cloud(east, north, weight)
    expected = np.array([(weight * east).sum(), (weight * north).sum()])
    helper = _photocentre_from_phase(lambda u, v, w: sky.visibility(cloud, u, v, w))
    assert np.hypot(*(helper - expected)) < 1.0  # the phase estimate itself

    got = _photocentre_from_phase(_virgil_arm(a, c, IMAGE_TURNS).model)
    mirrored = _photocentre_from_phase(_virgil_arm(a, c, IMAGE_TURNS, pitch_sign=-1.0).model)
    record("photocentre_error_mas", float(np.hypot(*(got - expected))))
    record("control_negative_pitch_error_mas", float(np.hypot(*(mirrored - expected))))
    assert np.hypot(*(got - expected)) <= TOL_ARM_MAS
    assert np.hypot(*(mirrored - expected)) > TOL_ARM_MAS


@pytest.mark.validates(
    "virgil.models.ArchimedeanSpiral",
    roots=["mathematics"],
    kind="control",
    headline="smallest_wrong_distance_mas",
)
@pytest.mark.parametrize("paper", sorted(PUBLISHED))
def test_control_afgl3068_wrong_readings_are_rejected(paper):
    fit = PUBLISHED[paper]
    a, c = fit["a"], fit["c"]
    turns = fit["r_max"] / (2.0 * np.pi * a)
    east, north, _ = _published_locus(**fit)

    negative = min(
        _largest_distance(_virgil_arm(a, c, turns, pitch_sign=-1.0, pa_deg=pa, nodes=4000), east, north)
        for pa in np.arange(0.0, 360.0, 5.0)
    )
    arm = _virgil_arm(a, c, turns, nodes=6000)
    # The North control only shows that the two readings of phi differ; it is not evidence for either.
    from_north = _largest_distance(arm, *_published_locus(**fit, zero="north")[:2])
    exchanged = _largest_distance(arm, *_published_locus(**fit, east_west_exchanged=True)[:2])

    record("negative_pitch_best_pa_mas", negative)
    record("angle_from_north_mas", from_north)
    record("east_west_exchanged_mas", exchanged)
    record("smallest_wrong_distance_mas", min(negative, from_north, exchanged))
    assert negative > TOL_ARM_MAS
    assert from_north > TOL_ARM_MAS
    assert exchanged > TOL_ARM_MAS


# ---------------------------------------------------------------------------
# PDS 70: the near side of the flared disks
# ---------------------------------------------------------------------------

PA_REDSHIFTED_DEG, INC_DEG = 160.4, 51.7  # Keppler et al. 2019, CO
PA_HASHIMOTO_DEG, INC_HASHIMOTO_DEG = 158.6, 49.7  # Hashimoto et al. 2012
OFFSET_PA_MEASURED_DEG = 87.9  # their ellipse centre minus the star, 44 +- 3 mas
TOL_PA_DEG = 1.0  # 0.5 mas, a fifteenth of a pixel, at the ring shift's 31 mas; virgil is given pa exactly

# Planet b's position angle (year, deg, error): Keppler et al. 2018, Table 5, and the 2018 epoch from Mueller et al.
# 2018 (arXiv:1806.11567), Table C.1, which repeats the earlier rows.
PLANET_B = np.array(
    [
        (2012.246, 162.2, 3.7),
        (2015.336, 154.5, 1.2),
        (2015.336, 154.9, 1.1),
        (2015.413, 153.4, 1.8),
        (2015.413, 153.5, 1.8),
        (2016.368, 152.2, 2.3),
        (2016.368, 151.5, 1.6),
        (2016.418, 150.6, 7.1),
        (2018.148, 147.0, 2.4),
        (2018.148, 146.8, 2.4),
    ]
)

# Radius and width of the order of the observed ring; h/r = 13/100 and flaring 1.25 from Keppler et al. 2018, Table 3.
RING = {"radius": 500.0, "fwhm": 150.0, "flaring": 1.25, "npix": 256, "pixel_scale_mas": 8.0}
ASPECT = 0.13
FOV_MAS = RING["npix"] * RING["pixel_scale_mas"]

CLASSES = ["FlaredDiskHG", "FlaredDiskGaussian", "FlaredDiskPowerLaw"]
# Parameters that make each phase function flat (no scattering assumption), and ones that make it forward-peaked.
ISOTROPIC = {"FlaredDiskHG": {"g": 0.0}, "FlaredDiskGaussian": {"sigma_theta": 1.0e6}, "FlaredDiskPowerLaw": {"n": 0.0}}
FORWARD = {"FlaredDiskHG": {"g": 0.5}, "FlaredDiskGaussian": {"sigma_theta": 60.0}, "FlaredDiskPowerLaw": {"n": 3.0}}


def _near_side_pa(redshifted_pa_deg, inc_deg, clockwise):
    """Near side from the receding end of the major axis and the sense of rotation on the sky.

    Axes (North, East, towards us) are right-handed. The orbit normal (angular momentum) points away from us for
    clockwise motion (position angle decreasing). Its sky projection is perpendicular to the major axis: of the two
    choices, keep the one for which gas on the line of nodes at ``redshifted_pa_deg`` recedes. The near side is the
    direction on the sky in which the plane with that normal comes towards us.
    """
    inc = np.deg2rad(inc_deg)
    node = np.deg2rad(redshifted_pa_deg)
    position = np.array([np.cos(node), np.sin(node), 0.0])
    towards_us = -np.cos(inc) if clockwise else np.cos(inc)
    for tilt_pa in (redshifted_pa_deg + 90.0, redshifted_pa_deg - 90.0):
        tilt = np.deg2rad(tilt_pa)
        normal = np.array([np.sin(inc) * np.cos(tilt), np.sin(inc) * np.sin(tilt), towards_us])
        if np.cross(normal, position)[2] < 0.0:  # receding
            sky_direction = np.array([np.cos(tilt), np.sin(tilt)])
            depth = -(normal[:2] @ sky_direction) / normal[2]  # normal . point = 0
            return (tilt_pa if depth > 0.0 else tilt_pa + 180.0) % 360.0
    raise AssertionError("neither tilt makes the redshifted end recede")


def _planet_epochs():
    """One (year, position angle, error) per epoch. The two filters of an epoch are taken at the same time and share their
    calibration, so their errors are taken as fully correlated: averaging them does not shrink the error."""
    epochs = []
    for year in np.unique(PLANET_B[:, 0]):
        _, pa, error = PLANET_B[PLANET_B[:, 0] == year].T
        weight = error**-2 / np.sum(error**-2)
        epochs.append((year, weight @ pa, weight @ error))
    return np.array(epochs)


def _ellipse_offset(cls, pa_deg, inc_deg):
    """(East, North) in mas from the star to the centre of the ellipse through the ring's brightness maxima.

    Hashimoto et al.'s procedure: the peak of the radial profile every 5 deg, then an ellipse fit. Isotropic scattering,
    so only the geometry of the raised surface moves the ring.
    """
    disk = getattr(vm, cls)(**ISOTROPIC[cls], **RING, pa=pa_deg, inc=inc_deg, aspect=ASPECT)
    image, _ = _render(disk, RING["npix"], FOV_MAS)
    radii = np.arange(150.0, 900.0, 1.0)
    points = []
    for ray_pa in np.arange(0.0, 360.0, 5.0):
        peak = radii[np.argmax(_along_ray(image, FOV_MAS, ray_pa, radii))]
        assert radii[0] < peak < radii[-1]
        points.append((peak * np.sin(np.deg2rad(ray_pa)), peak * np.cos(np.deg2rad(ray_pa))))
    x, y = np.array(points).T / RING["radius"]
    conic = np.linalg.lstsq(np.column_stack([x * x, x * y, y * y, x, y]), np.ones(x.size), rcond=None)[0]
    a, b, c, d, e = conic
    centre = np.linalg.solve([[2.0 * a, b], [b, 2.0 * c]], [-d, -e])
    centre = centre * RING["radius"]
    assert np.hypot(*centre) > RING["pixel_scale_mas"]  # a flat ring gives a tiny offset with a random direction
    return centre


def _forward_scattering_pa(cls, pa_deg):
    """Position angle of the photocentre of a flat disk with forward scattering."""
    disk = getattr(vm, cls)(**FORWARD[cls], **RING, pa=pa_deg, inc=INC_DEG, aspect=0.0)
    image, offsets = _render(disk, RING["npix"], FOV_MAS)
    east = float((image * offsets[None, :]).sum() / image.sum())
    north = float((image * offsets[:, None]).sum() / image.sum())
    assert np.hypot(east, north) > RING["pixel_scale_mas"]
    return _position_angle(east, north)


@pytest.fixture(scope="module")
def near_side_pa():
    """The observed near side of PDS 70, after checking that planet b does move clockwise."""
    year, pa, error = _planet_epochs().T
    assert len(year) == 6
    (slope, _), covariance = np.polyfit(year - 2015.0, pa, 1, w=1.0 / error, cov="unscaled")
    assert -slope / np.sqrt(covariance[0, 0]) > 3.0
    near = _near_side_pa(PA_REDSHIFTED_DEG, INC_DEG, clockwise=bool(slope < 0))
    assert _angle_apart(near, 250.4) < 1e-9
    assert _angle_apart(_near_side_pa(PA_REDSHIFTED_DEG, INC_DEG, clockwise=False), 70.4) < 1e-9
    yield near
    jax.clear_caches()


@pytest.mark.validates(
    "virgil.models.FlaredDiskHG", "virgil.models.FlaredDiskGaussian", "virgil.models.FlaredDiskPowerLaw",
    roots=["mathematics"],
    headline="max_offset_pa_error_deg",
)
def test_pds70_raised_surface_shifts_the_ring_to_the_far_side(near_side_pa):
    far_side = (near_side_pa + 180.0) % 360.0
    errors, sizes = [], []
    for cls in CLASSES:
        east, north = _ellipse_offset(cls, PA_REDSHIFTED_DEG, INC_DEG)
        errors.append(_angle_apart(_position_angle(east, north), far_side))
        sizes.append(float(np.hypot(east, north)))
    record("max_offset_pa_error_deg", max(errors))
    record("min_offset_mas", min(sizes))
    assert min(sizes) > RING["pixel_scale_mas"]
    assert max(errors) <= TOL_PA_DEG


@pytest.mark.validates(
    "virgil.models.FlaredDiskHG", "virgil.models.FlaredDiskGaussian", "virgil.models.FlaredDiskPowerLaw",
    roots=["mathematics"],
    headline="max_photocentre_pa_error_deg",
)
def test_pds70_forward_scattering_brightens_the_near_side(near_side_pa):
    errors = [_angle_apart(_forward_scattering_pa(cls, PA_REDSHIFTED_DEG), near_side_pa) for cls in CLASSES]
    record("max_photocentre_pa_error_deg", max(errors))
    assert max(errors) <= TOL_PA_DEG


def _visibility_flux_centre_against(visibility, near_pa_deg):
    """(across, along) in mas of the flux centre from the phases, relative to the line from the star towards ``near_pa_deg``."""
    east, north = _photocentre_from_phase(visibility)
    towards = np.array([np.sin(np.deg2rad(near_pa_deg)), np.cos(np.deg2rad(near_pa_deg))])
    return float(abs(east * towards[1] - north * towards[0])), float(east * towards[0] + north * towards[1])


def _on_near_side(across, along):
    return across <= RING["pixel_scale_mas"] and along > RING["pixel_scale_mas"]


@pytest.mark.validates(
    "virgil.models.FlaredDiskHG", "virgil.models.FlaredDiskGaussian", "virgil.models.FlaredDiskPowerLaw",
    roots=["mathematics"],
    headline="max_visibility_across_mas",
)
def test_pds70_visibilities_put_the_bright_side_on_the_near_side(near_side_pa):
    """``model()``, with V = sum I exp(-2 pi i (u E + v N) / lambda), u East and v North."""
    # the convention itself, on a point placed at the near side
    spot = sky.point(100.0 * np.sin(np.deg2rad(near_side_pa)), 100.0 * np.cos(np.deg2rad(near_side_pa)))
    across, along = _visibility_flux_centre_against(lambda u, v, w: sky.visibility(spot, u, v, w), near_side_pa)
    assert across < 0.01 and abs(along - 100.0) < 0.01

    acrosses, alongs = [], []
    for cls in CLASSES:
        disk = getattr(vm, cls)(**FORWARD[cls], **RING, pa=PA_REDSHIFTED_DEG, inc=INC_DEG, aspect=0.0)
        across, along = _visibility_flux_centre_against(disk.model, near_side_pa)
        assert _on_near_side(across, along), (cls, across, along)
        acrosses.append(across)
        alongs.append(along)
    record("max_visibility_across_mas", max(acrosses))
    record("min_visibility_along_mas", min(alongs))


@pytest.mark.validates(
    "virgil.models.FlaredDiskHG", "virgil.models.FlaredDiskGaussian", "virgil.models.FlaredDiskPowerLaw",
    roots=["mathematics"],
    kind="control",
    headline="max_mirrored_along_mas",
)
def test_control_pds70_mirrored_visibility_signs_are_rejected(near_side_pa):
    """The other sign in the exponent (the conjugate), and East mirrored (u -> -u)."""
    alongs = []
    for cls in CLASSES:
        disk = getattr(vm, cls)(**FORWARD[cls], **RING, pa=PA_REDSHIFTED_DEG, inc=INC_DEG, aspect=0.0)
        for mirrored in (
            lambda u, v, w: np.conj(np.asarray(disk.model(u, v, w))),
            lambda u, v, w: disk.model(-u, v, w),
        ):
            across, along = _visibility_flux_centre_against(mirrored, near_side_pa)
            assert not _on_near_side(across, along), (cls, across, along)
            alongs.append(along)
    record("max_mirrored_along_mas", max(alongs))


@pytest.mark.validates(
    "virgil.models.FlaredDiskHG", "virgil.models.FlaredDiskGaussian", "virgil.models.FlaredDiskPowerLaw",
    roots=["literature"],
    headline="max_angle_to_measured_offset_deg",
)
def test_pds70_ring_offset_is_on_the_side_hashimoto_measured(near_side_pa):
    """Only the side: their offset is 19 deg off the minor axis, and virgil uses sin(i) where a surface has tan(i).

    Their ellipse has a major axis but no direction along it; the gas and planet b give the direction."""
    ends = [end for end in (PA_HASHIMOTO_DEG, PA_HASHIMOTO_DEG + 180.0) if _angle_apart(end + 90.0, near_side_pa) < 90.0]
    assert len(ends) == 1
    apart = []
    for cls in CLASSES:
        east, north = _ellipse_offset(cls, ends[0], INC_HASHIMOTO_DEG)
        apart.append(_angle_apart(_position_angle(east, north), OFFSET_PA_MEASURED_DEG))
    record("max_angle_to_measured_offset_deg", max(apart))
    assert max(apart) < 90.0


@pytest.mark.validates(
    "virgil.models.FlaredDiskHG", "virgil.models.FlaredDiskGaussian", "virgil.models.FlaredDiskPowerLaw",
    roots=["mathematics"],
    kind="control",
    headline="min_control_angle_deg",
)
def test_control_pds70_blueshifted_end_as_pa_is_rejected(near_side_pa):
    far_side = (near_side_pa + 180.0) % 360.0
    angles = []
    for cls in CLASSES:
        offset = _position_angle(*_ellipse_offset(cls, PA_REDSHIFTED_DEG + 180.0, INC_DEG))
        bright = _forward_scattering_pa(cls, PA_REDSHIFTED_DEG + 180.0)
        measured = _position_angle(*_ellipse_offset(cls, PA_HASHIMOTO_DEG + 180.0, INC_HASHIMOTO_DEG))
        angles += [
            _angle_apart(offset, far_side),
            _angle_apart(bright, near_side_pa),
            _angle_apart(measured, OFFSET_PA_MEASURED_DEG),
        ]
    record("min_control_angle_deg", min(angles))
    assert min(angles) > 90.0
