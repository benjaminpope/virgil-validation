"""``crosscheck.ring_extraction`` on images made here (``design/trust_specs/tc12_ring_extraction.md``)."""

from __future__ import annotations

import functools

import numpy as np
import pytest

from crosscheck.ring_extraction import ring_features, ring_image
from evidence.plugin import record

NODE = "crosscheck.ring_extraction"
PS = 225.0 / 64
SMOOTH = PS**2 / 4  # variance added by pixel averaging and bilinear sampling
FWHM = 2 * np.sqrt(2 * np.log(2))

RINGS = [  # radius, sigma, a, pa, (East, North)
    (21.0, 4.0, 0.6, 35.0, (3.0, -2.0)),
    (20.0, 3.0, 0.3, 130.0, (-6.0, 4.0)),
    (22.5, 5.0, 0.8, 215.0, (-5.0, 8.0)),
    (18.0, 4.0, 0.5, 300.0, (7.0, 1.5)),
    (24.0, 4.0, 0.4, 350.0, (-2.0, -7.0)),
]
OLD_RINGS = [
    (21.0, 4.0, 0.6, 200.0, (3.0, -2.0)),
    (20.0, 3.0, 0.3, 165.0, (0.0, 0.0)),
    (22.5, 5.0, 0.8, 30.0, (-5.0, 8.0)),
]


def pixel_mean(n, ps, brightness, sub=8):
    """Mean of ``brightness(east, north)`` over ``sub`` x ``sub`` midpoints of each pixel; row 0 North, column 0 East."""
    axis = ((n - 1) / 2 - np.arange(n)) * ps
    offsets = [((k + 0.5) / sub - 0.5) * ps for k in range(sub)]
    total = np.zeros((n, n))
    for d_north in offsets:
        for d_east in offsets:
            east, north = np.meshgrid(axis - d_east, axis - d_north)
            total += brightness(east, north)
    return total / sub**2


def ring(radius, sigma, a=0.0, pa=0.0, centre=(0.0, 0.0)):
    def brightness(east, north):
        e, n = east - centre[0], north - centre[1]
        r = np.sqrt(e**2 + n**2)
        theta = np.arctan2(e, n)
        return np.exp(-((r - radius) ** 2) / (2 * sigma**2)) * (1 + a * np.cos(theta - np.deg2rad(pa)))

    return brightness


def dangle(a, b):
    return abs((a - b + 180) % 360 - 180)


def offset(found, truth):
    return float(np.hypot(found[0] - truth[0], found[1] - truth[1]))


@functools.lru_cache(maxsize=None)
def features(i, n=64):
    """Features of ring ``i`` on ``n`` pixels across the same field (64 pixels of ``PS``)."""
    radius, sigma, a, pa, centre = RINGS[i]
    ps = PS * 64 / n
    return ring_features(pixel_mean(n, ps, ring(radius, sigma, a, pa, centre)), ps)


def sigma_e(sigma):
    return np.sqrt(sigma**2 + SMOOTH)


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="max_image_abs_err")
@pytest.mark.parametrize("n,params", [(64, p) for p in OLD_RINGS] + [(50, RINGS[1]), (41, RINGS[3])])
def test_ring_image_is_the_documented_ring(n, params):
    radius, sigma, a, pa, centre = params
    got = ring_image(n, PS, radius, sigma, a=a, pa=pa, centre=centre)
    want = pixel_mean(n, PS, ring(radius, sigma, a, pa, centre))
    assert got.shape == (n, n) and np.all(np.isfinite(got))
    assert record("max_image_abs_err", float(np.max(np.abs(got - want)))) <= 1e-12


def check_lengths_and_asymmetry(f, i):
    """Diameter, asymmetry and centre; length tolerances in the 64-pixel grid's pixels ``PS``."""
    radius, _, a, _, centre = RINGS[i]
    assert record("diameter_error_px", abs(f["diameter"] - 2 * radius) / PS) <= 0.25
    assert record("asymmetry_error", abs(f["asymmetry"] - a / 2)) <= 0.01
    assert record("centre_error_px", offset(f["centre"], centre) / PS) <= 0.25


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="pa_error_deg")
@pytest.mark.parametrize("i", range(len(RINGS)))
def test_ring_features_recover_the_ring_on_128_pixels(i):
    f = features(i, 128)
    check_lengths_and_asymmetry(f, i)
    assert record("pa_error_deg", dangle(f["pa"], RINGS[i][3])) <= 1.0


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="diameter_error_px")
@pytest.mark.parametrize("i", range(len(RINGS)))
def test_ring_features_recover_the_ring_on_64_pixels(i):
    f = features(i)
    check_lengths_and_asymmetry(f, i)
    # pa is recorded, not asserted: ring 1 misses the 1 deg limit at this pixel size (1.65 deg),
    # so this test does not claim that accuracy.
    record("pa_error_deg", dangle(f["pa"], RINGS[i][3]))


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="pa_error_ratio")
def test_pa_error_of_ring_1_converges_with_pixel_size():
    pa = RINGS[1][3]
    fine, coarse = dangle(features(1, 128)["pa"], pa), dangle(features(1)["pa"], pa)
    record("pa_error_128_deg", fine)
    assert record("pa_error_ratio", fine / coarse) < 0.25


@pytest.mark.validates(NODE, roots=["mathematics"], kind="control")
@pytest.mark.parametrize("i", range(len(RINGS)))
def test_wrong_readings_of_the_ring_are_rejected(i):
    radius, _, a, pa, (east, north) = RINGS[i]
    f = features(i)
    for name, wrong_pa, wrong_centre in (
        ("North-South flip", 180 - pa, (east, -north)),
        ("East-West flip", -pa, (-east, north)),
    ):
        assert dangle(f["pa"], wrong_pa) > 1.0, name
        assert offset(f["centre"], wrong_centre) > 0.25 * PS, name
    assert abs(f["diameter"] - radius) > 0.25 * PS
    assert abs(f["asymmetry"] - a) > 0.01
    assert offset(f["centre"], (north, east)) > 0.25 * PS


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="width_error_px")
def test_width_subtracts_the_floor_at_twice_the_radius():
    base = ring(21.0, 5.0)
    f = ring_features(pixel_mean(64, PS, lambda e, n: base(e, n) + 0.5), PS)
    record("floor", f["floor"])
    assert abs(f["floor"] - 0.5) <= 0.01
    assert record("width_error_px", abs(f["width"] - FWHM * sigma_e(5.0)) / PS) <= 1.0


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="central_fraction_error")
def test_width_and_central_fraction_of_a_ring_on_an_inner_floor():
    base = ring(21.0, 3.0)
    f = ring_features(pixel_mean(64, PS, lambda e, n: base(e, n) + 0.1 * (np.hypot(e, n) < 12.0)), PS)
    assert record("width_error_px", abs(f["width"] - FWHM * sigma_e(3.0)) / PS) <= 1.0
    assert record("central_fraction_error", abs(f["central_fraction"] - 0.1 * sigma_e(3.0) / 3.0)) <= 0.02


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="central_fraction_error")
@pytest.mark.parametrize("fc_radius", [0.2, 0.4])
def test_central_fraction_uses_a_disk_scaled_by_the_ring_radius(fc_radius):
    base, b, rho = ring(21.0, 3.0), 0.4, 13.0
    image = pixel_mean(64, PS, lambda e, n: base(e, n) + b * np.clip(1 - (e**2 + n**2) / rho**2, 0, None))
    d = fc_radius * 21.0
    want = b * (1 - (d**2 + PS**2) / (2 * rho**2)) * sigma_e(3.0) / 3.0
    f = ring_features(image, PS, fc_radius=fc_radius)
    assert record("central_fraction_error", abs(f["central_fraction"] - want)) <= 0.02


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="diameter_std_error_px")
def test_diameter_std_of_an_elliptical_ring():
    radius, sigma, ecc, phi = 21.0, 4.0, 0.1, np.deg2rad(25.0)

    def brightness(east, north):
        r_pk = radius * (1 + ecc * np.cos(2 * (np.arctan2(east, north) - phi)))
        return np.exp(-((np.hypot(east, north) - r_pk) ** 2) / (2 * sigma**2))

    f = ring_features(pixel_mean(64, PS, brightness), PS)
    assert record("diameter_error_px", abs(f["diameter"] - 2 * radius) / PS) <= 0.25
    assert record("diameter_std_error_px", abs(f["diameter_std"] - np.sqrt(2) * radius * ecc) / PS) <= 0.25


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="pa_std_error_deg")
def test_pa_std_of_a_twisted_ring():
    radius, sigma, a, pa0, kappa = 21.0, 5.0, 0.3, 70.0, np.deg2rad(0.8)

    def brightness(east, north):
        u = np.hypot(east, north) - radius
        phase = np.arctan2(east, north) - np.deg2rad(pa0) - kappa * u**2
        return np.exp(-(u**2) / (2 * sigma**2)) * (1 + a * np.cos(phase))

    s2 = sigma**2 * SMOOTH / (sigma**2 + SMOOTH)
    kappa_e = kappa * (sigma**2 / (sigma**2 + SMOOTH)) ** 2 / (1 + 4 * kappa**2 * s2**2)
    half = 0.5 * FWHM * sigma_e(sigma)
    u = half * (2 * (np.arange(100000) + 0.5) / 100000 - 1)
    want = np.degrees(np.sqrt(-2 * np.log(np.abs(np.mean(np.exp(1j * kappa_e * u**2))))))
    f = ring_features(pixel_mean(64, PS, brightness), PS)
    record("pa_std_expected_deg", float(want))
    assert record("pa_std_error_deg", abs(f["pa_std"] - want)) <= 1.5


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="max_scaled_length_err_px")
def test_pixel_scale_only_scales_the_lengths():
    radius, sigma, a, pa, centre = RINGS[0]
    f = features(0)
    g = ring_features(pixel_mean(64, PS, ring(radius, sigma, a, pa, centre)), 1000 * PS)
    lengths = [abs(g[k] / 1000 - f[k]) for k in ("diameter", "diameter_std", "width", "width_std")]
    lengths.append(offset([c / 1000 for c in g["centre"]], f["centre"]))
    assert record("max_scaled_length_err_px", max(lengths) / PS) <= 2e-3
    assert dangle(g["pa"], f["pa"]) <= 0.02
    assert abs(g["pa_std"] - f["pa_std"]) <= 0.02
    for k in ("asymmetry", "central_fraction"):
        assert abs(g[k] - f[k]) <= 1e-3


PEDESTAL = (20.0, 4.0, 0.6, 130.0, (3.0, -2.0))  # radius, sigma, a, pa, (East, North)
PEDESTAL_LEVEL, PEDESTAL_RADIUS = 0.5, 60.0


@functools.lru_cache(maxsize=None)
def pedestal_features():
    """An asymmetric ring on a uniform disk about its centre, wider than twice the ring radius."""
    centre = PEDESTAL[4]
    base = ring(*PEDESTAL)

    def brightness(east, north):
        inside = np.hypot(east - centre[0], north - centre[1]) < PEDESTAL_RADIUS
        return base(east, north) + PEDESTAL_LEVEL * inside

    return ring_features(pixel_mean(64, PS, brightness), PS)


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="asymmetry_error")
def test_asymmetric_ring_on_a_pedestal():
    radius, sigma, a, _, _ = PEDESTAL
    b, se = PEDESTAL_LEVEL, sigma_e(sigma)
    width = FWHM * se
    u = width * ((np.arange(100000) + 0.5) / 100000 - 0.5)
    s = sigma / se * np.exp(-(u**2) / (2 * se**2))
    floor = b + sigma / se * np.exp(-(radius**2) / (2 * se**2))
    asymmetry = a / 2 * np.mean(s / (s + b))
    f = pedestal_features()
    record("asymmetry_expected", float(asymmetry))
    assert record("floor_error", abs(f["floor"] - floor)) <= 0.01
    assert record("width_error_px", abs(f["width"] - width) / PS) <= 1.0
    assert record("asymmetry_error", abs(f["asymmetry"] - asymmetry)) <= 0.01


@pytest.mark.validates(NODE, roots=["mathematics"], kind="control")
def test_wrong_floor_and_floor_subtracted_asymmetry_are_rejected():
    f = pedestal_features()
    assert abs(f["asymmetry"] - PEDESTAL[2] / 2) > 0.01, "asymmetry of I - I_floor"
    assert abs(f["floor"]) > 0.01, "floor read outside the source"
