"""Tests for the survivors of the October 2026 hand-written mutation run (VR-1, V07).

Each test pins a behaviour that a mutant of virgil changed without any test
noticing (the mutant ids are in the comments; see
``trust/releases/VR-1/october_survivors.md``). Every expected value comes from
a file written here and read back independently with astropy, from a
definition, or from an identity; none is virgil's own output.

The behaviours are those virgil documents: ``docs/oifits_files.md`` (the
OIFITS reader), ``docs/conventions.md`` (``vis_mode``, phases in radians) and
the docstrings of ``vlti_oidata`` and ``Image``; the file format is OIFITS2
(Duvert et al. 2017, A&A 597, A8).
"""

import warnings

import numpy as np
import pytest
from astropy.io import fits

import virgil.coverage as vcov
import virgil.models as vm
from virgil import imaging
from crosscheck import oifits_writer, simulate, sky
from virgil.likelihood import model_loglike
from virgil.oidata import OIData
from virgil.oifits import read_oifits

pytestmark = pytest.mark.x64

STATIONS = np.array([[0, 0, 0], [10, 0, 0], [3, 8, 0]], float)
WAVELENGTH = 2.2e-6
PAIRS = ((0, 1), (1, 2), (0, 2))


def _uv(a, b):
    return STATIONS[b][:2] - STATIONS[a][:2]


def _write(path, *, with_t3=True, phi_deg=5.0):
    pairs = list(PAIRS)
    u = np.array([_uv(*p)[0] for p in pairs])
    v = np.array([_uv(*p)[1] for p in pairs])
    n = len(pairs)
    vis2 = dict(vis2=np.full((n, 1), 0.9), err=np.full((n, 1), 0.01), u=u, v=v, sta=np.array(pairs))
    t3 = None
    if with_t3:
        u1, v1 = _uv(0, 1)
        u2, v2 = _uv(1, 2)
        t3 = dict(phi=np.array([[phi_deg]]), err=np.array([[1.0]]), u1=[u1], v1=[v1], u2=[u2], v2=[v2],
                  sta=np.array([[0, 1, 2]]))
    oifits_writer.write(path, wavelengths=[WAVELENGTH], stations_xyz=STATIONS, vis2=vis2, t3=t3)


def _edit(path, extname, fn):
    with fits.open(path, mode="update") as hdus:
        fn(hdus[extname])
        hdus.flush()


# ---------------------------------------------------------------- read_oifits


@pytest.mark.validates("virgil.oifits.read_oifits", roots=["standards"], kind="check")  # M09
def test_a_phase_column_without_a_unit_is_read_as_degrees(tmp_path):
    """Duvert et al. (2017) fix T3PHI in degrees; virgil documents "degrees if it is missing"."""
    path = tmp_path / "nounit.fits"
    _write(path, phi_deg=5.0)

    def strip_unit(hdu):
        for name in ("T3PHI", "T3PHIERR"):
            del hdu.header[f"TUNIT{hdu.columns.names.index(name) + 1}"]

    _edit(path, "OI_T3", strip_unit)
    with fits.open(path) as raw:  # the unit is really gone, read by astropy on its own
        assert raw["OI_T3"].columns["T3PHI"].unit is None and raw["OI_T3"].columns["T3PHIERR"].unit is None
        stored = float(raw["OI_T3"].data["T3PHI"].ravel()[0])
    assert stored == 5.0
    rec = read_oifits(str(path))
    np.testing.assert_allclose(np.asarray(rec["phi"]), np.deg2rad(stored), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(rec["d_phi"]), np.deg2rad(1.0), rtol=1e-12)  # the error is in degrees too


@pytest.mark.validates("virgil.oifits.read_oifits", roots=["mathematics"], kind="check")  # M09, the radians branch
def test_a_phase_column_in_radians_is_left_alone(tmp_path):
    """A unit of rad is outside OIFITS2 (degrees only); the reader's documented extension
    (docs/oifits_files.md: converted "from the column's TUNIT") leaves such a value unchanged."""
    path = tmp_path / "rad.fits"
    _write(path, phi_deg=0.3)

    def to_radians(hdu):
        for name in ("T3PHI", "T3PHIERR"):
            hdu.header[f"TUNIT{hdu.columns.names.index(name) + 1}"] = "rad"

    _edit(path, "OI_T3", to_radians)
    rec = read_oifits(str(path))
    np.testing.assert_allclose(np.asarray(rec["phi"]), 0.3, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(rec["d_phi"]), 1.0, rtol=1e-12)


@pytest.mark.validates("virgil.oifits.read_oifits", roots=["standards"], kind="check")  # M83
def test_non_finite_values_and_errors_are_flagged_without_a_flag_bit(tmp_path):
    """Samples are flagged when their FLAG is set or their value or uncertainty is not finite"."""
    path = tmp_path / "nan.fits"
    _write(path, with_t3=False)

    def poison(hdu):
        hdu.data["VIS2DATA"][1] = np.nan  # a NaN value, FLAG still False
        hdu.data["VIS2ERR"][2] = np.inf  # an infinite error, FLAG still False

    _edit(path, "OI_VIS2", poison)
    with fits.open(path) as raw:
        assert not raw["OI_VIS2"].data["FLAG"].any()
        assert np.isnan(raw["OI_VIS2"].data["VIS2DATA"][1])
    rec = read_oifits(str(path))
    assert np.asarray(rec["vis_flag"]).tolist() == [False, True, True]
    data = OIData(str(path))
    assert np.asarray(data.vis).size == 1  # flagged samples are left out of the data vector
    assert np.all(np.isfinite(np.asarray(data.vis))) and np.all(np.isfinite(np.asarray(data.d_vis)))


@pytest.mark.validates("virgil.oifits.read_oifits", roots=["standards"], kind="check")  # M91
def test_row_times_in_seconds_are_compared_in_seconds_when_grouping_frames(tmp_path):
    """Rows of one INSNAME and MJD whose TIME differs by a second are one exposure;
    rows two minutes apart are two. TIME is in seconds (OIFITS2), so a wrong
    seconds-to-days factor splits the first pair."""
    close, far = tmp_path / "close.fits", tmp_path / "far.fits"
    for path, times in ((close, [0.0, 1.0, 0.5]), (far, [0.0, 120.0, 240.0])):
        _write(path, with_t3=False)
        _edit(path, "OI_VIS2", lambda hdu, t=times: hdu.data.__setitem__("TIME", np.array(t)))
        with fits.open(path) as raw:
            assert raw["OI_VIS2"].columns["TIME"].unit == "s"
            assert np.allclose(raw["OI_VIS2"].data["TIME"], times)
    assert len(set(np.asarray(read_oifits(str(close))["frame"]).tolist())) == 1
    assert len(set(np.asarray(read_oifits(str(far))["frame"]).tolist())) == 3


# ------------------------------------------------- closure-phase leg matching (M108, M109)

WL32 = float(np.float32(WAVELENGTH))  # the file stores EFF_WAVE as float32 (OIFITS2 format E)
BINARY = (30.0, -20.0, 0.4)  # dra, ddec (mas), flux ratio: asymmetric, so every leg's sign matters


def _vis_binary(a, b):
    u, v = _uv(a, b)
    dra, ddec, flux = BINARY
    return (sky.vis_point(u, v, WL32) + flux * sky.vis_point(u, v, WL32, dra, ddec)) / (1 + flux)


def _expected_binary():
    v2 = [abs(_vis_binary(*pair)) ** 2 for pair in PAIRS]
    return np.array(v2 + [np.angle(_vis_binary(0, 1) * _vis_binary(1, 2) * _vis_binary(2, 0))])


def _sorted_baselines(data):
    return sorted(zip(np.round(np.asarray(data.u), 6), np.round(np.asarray(data.v), 6)))


@pytest.mark.validates("virgil.oifits.read_oifits", "virgil.oidata.OIData", roots=["standards"], kind="check")  # M108
def test_legs_under_another_insname_with_equal_wavelengths_reuse_the_visibility_rows(tmp_path):
    """OIFITS2 gives each table its own INSNAME; with identical OI_WAVELENGTH tables the legs are
    the same baselines as the visibilities, so three baselines (not six samples), each read correctly."""
    path = tmp_path / "other.fits"
    _write(path)
    with fits.open(path, mode="update") as hdus:
        table = hdus["OI_WAVELENGTH"].copy()
        table.header["INSNAME"] = "OTHER"
        hdus.append(table)
        hdus["OI_T3"].header["INSNAME"] = "OTHER"
        hdus.flush()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # legs counted as unmatched would warn
        data = OIData(str(path))
    expected = sorted((round(float(_uv(a, b)[0]), 6), round(float(_uv(a, b)[1]), 6)) for a, b in PAIRS)
    assert _sorted_baselines(data) == expected
    np.testing.assert_allclose(np.asarray(data.model(vm.BinaryModelCartesian(*BINARY))), _expected_binary(), atol=1e-10)


@pytest.mark.validates("virgil.oifits.read_oifits", "virgil.oidata.OIData", roots=["standards"], kind="check")  # M109
def test_a_reversed_visibility_baseline_matches_its_triangle_leg(tmp_path):
    """A visibility stored as baseline (2, 0) is the conjugate of the triangle's leg (0, 2): the reader
    finds it (no unmatched-leg warning) and so links its row to the triangle's frame, even when that
    row's TIME is 20 s later (beyond the 8.64 s matching tolerance, within twice INT_TIME = 30 s)."""
    path = tmp_path / "reversed.fits"
    pairs = ((0, 1), (1, 2), (2, 0))
    u = np.array([_uv(*p)[0] for p in pairs])
    v = np.array([_uv(*p)[1] for p in pairs])
    vis2 = dict(vis2=np.full((3, 1), 0.9), err=np.full((3, 1), 0.01), u=u, v=v, sta=np.array(pairs))
    u1, v1 = _uv(0, 1)
    u2, v2 = _uv(1, 2)
    t3 = dict(phi=np.array([[5.0]]), err=np.array([[1.0]]), u1=[u1], v1=[v1], u2=[u2], v2=[v2],
              sta=np.array([[0, 1, 2]]))
    oifits_writer.write(path, wavelengths=[WAVELENGTH], stations_xyz=STATIONS, vis2=vis2, t3=t3)

    def offset(hdu):
        hdu.data["INT_TIME"] = 30.0
        if hdu.name == "OI_VIS2":
            hdu.data["TIME"][2] = 20.0  # the reversed (2, 0) row

    _edit(path, "OI_VIS2", offset)
    _edit(path, "OI_T3", offset)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a reversed leg counted as unmatched would warn
        data = OIData(str(path))
    assert len(set(np.asarray(data.frame).tolist())) == 1  # the reversed row joined the triangle's frame
    np.testing.assert_allclose(np.asarray(data.model(vm.BinaryModelCartesian(*BINARY)))[3],
                               _expected_binary()[3], atol=1e-10)


# --------------------------------------------------------------------- OIData

V2 = np.array([0.81, 0.49])
DV2 = np.array([0.04, 0.05])


def _v2_record(**extra):
    return {
        "u": np.array([20.0, 35.0]), "v": np.array([10.0, -15.0]), "wavel": np.full(2, 2.2e-6),
        "vis": V2.copy(), "d_vis": DV2.copy(), "v2_flag": True,
        "phi": np.zeros(0), "d_phi": np.zeros(0),
        "i_cps1": np.zeros(0, dtype=int), "i_cps2": np.zeros(0, dtype=int), "i_cps3": np.zeros(0, dtype=int),
        "cp_flag": False, **extra,
    }


@pytest.mark.validates("virgil.oidata.OIData", roots=["mathematics"], kind="check")  # M71
def test_v2_data_in_amplitude_mode_are_the_square_root():
    """docs/conventions.md: ``vis_mode="amp"`` compares |V|; data given as V^2 are converted."""
    data = OIData(_v2_record(vis_mode="amp"))
    np.testing.assert_allclose(np.asarray(data.vis), np.sqrt(V2), rtol=1e-14)


@pytest.mark.validates("virgil.oidata.OIData", roots=["mathematics"], kind="check")  # M72
def test_v2_errors_in_amplitude_mode_propagate_linearly():
    """sigma_|V| = |d sqrt(f)/df| sigma_V2 = sigma_V2 / (2 |V|) (conventions.md: first-order propagation)."""
    data = OIData(_v2_record(vis_mode="amp"))
    np.testing.assert_allclose(np.asarray(data.d_vis), DV2 / (2.0 * np.sqrt(V2)), rtol=1e-14)


@pytest.mark.validates("virgil.oidata.OIData", roots=["mathematics"], kind="check")  # M73
def test_amplitude_errors_in_v2_mode_carry_the_factor_two():
    """OIData maps the point value |V| = A +- s to V^2 = A^2 with the uncertainty sqrt(4 A^2 s^2 + 2 s^4)
    (docs/conventions.md; the variance of X^2 for Gaussian X, kept positive as A -> 0), which tends to the
    first-order 2 A s for s << A."""
    amp, sig = np.array([0.9, 0.5]), np.array([0.05, 0.08])
    data = OIData(_v2_record(vis=amp, d_vis=sig, v2_flag=False, vis_mode="v2"))
    np.testing.assert_allclose(np.asarray(data.vis), amp**2, rtol=1e-14)
    # docs/conventions.md: the exact sigma sqrt(4 V^2 + 2 sigma^2) for a Gaussian amplitude; a missing factor 2
    # or a missing 2 sigma^2 term fails at these (not tiny) errors
    np.testing.assert_allclose(np.asarray(data.d_vis), sig * np.sqrt(4.0 * amp**2 + 2.0 * sig**2), rtol=1e-14)


@pytest.mark.validates("virgil.oidata.OIData", roots=["mathematics"], kind="check")  # M61
def test_absolute_phases_are_arg_v_not_its_conjugate():
    """conventions.md: absolute phases (``cp_flag=False``) are arg V of each sample, V from the
    model's own sky position (crosscheck.sky: V = sum f exp(-2 pi i (u dra + v ddec)))."""
    rec = _v2_record()
    rec["phi"], rec["d_phi"] = np.zeros(2), np.full(2, 0.01)
    data = OIData(rec)
    scene = vm.BinaryModelCartesian(dra=12.0, ddec=-8.0, flux=0.3)
    cvis = sky.visibility(sky.mix([sky.point(0.0, 0.0), sky.point(12.0, -8.0)], [1.0, 0.3]),
                          rec["u"], rec["v"], rec["wavel"])
    assert np.max(np.abs(np.angle(cvis))) > 0.2  # an asymmetric binary: arg V and arg V* differ
    model = np.asarray(data.model(scene))
    np.testing.assert_allclose(model[:2], np.abs(cvis) ** 2, rtol=1e-12)
    np.testing.assert_allclose(model[2:], np.angle(cvis), atol=1e-12)


def _zero_residual_loglike(sigma_v2, sigma_cp_deg):
    model = vm.System(star=vm.UniformDisk(1.4), comp=vm.PointSource(0.05, 6.0, -4.0))
    data = vcov.vlti_oidata(sigma_v2=sigma_v2, sigma_cp_deg=sigma_cp_deg).with_model(model)
    n_cp = np.asarray(data.phi).size * 3 // 4  # four UTs: 4 triangles, 3 independent, per frame and channel
    assert n_cp == data.n_independent - np.asarray(data.vis).size
    return float(model_loglike(model, data)), np.asarray(data.vis).size, n_cp


@pytest.mark.validates("virgil.oidata.OIData.cp_noise", "virgil.likelihood.model_loglike", roots=["mathematics"], kind="check")  # M69
def test_the_closure_phase_normalisation_scales_with_one_power_of_sigma_per_independent_phase():
    """With zero residuals the log-likelihood of independent Gaussians is -sum log(sigma_eff) + const,
    so doubling every error lowers it by n log 2 for n independent observables (four telescopes: the
    closure phases are correlated, three independent per frame). Doubling sigma_cp must cost
    n_cp log 2 exactly; the normalisation built from sigma instead of sigma^2 costs half."""
    base, n_vis, n_cp = _zero_residual_loglike(0.01, 1.0)
    wider_cp, _, _ = _zero_residual_loglike(0.01, 2.0)
    wider_v2, _, _ = _zero_residual_loglike(0.02, 1.0)
    assert n_cp > 0 and n_vis > 0
    # the value itself: independent Gaussians (sigma_v2 = 0.01, sigma_cp = 1 deg), the closure phases of the
    # four-telescope groups with the pseudo-determinant factor (4/3) per group of three (Kammerer et al. 2020)
    expected = (-n_vis * np.log(0.01) - n_cp * np.log(np.deg2rad(1.0)) - 0.5 * n_cp * np.log(4.0 / 3.0)
                - 0.5 * (n_vis + n_cp) * np.log(2.0 * np.pi))
    np.testing.assert_allclose(base, expected, rtol=1e-6)  # the log-likelihood is float32
    np.testing.assert_allclose(base - wider_cp, n_cp * np.log(2.0), rtol=1e-6)
    np.testing.assert_allclose(base - wider_v2, n_vis * np.log(2.0), rtol=1e-6)


# --------------------------------------------------------------- vlti_oidata


@pytest.mark.validates("virgil.coverage.vlti_oidata", roots=["mathematics"], kind="check")  # M10
def test_vlti_closure_phase_errors_given_in_degrees_are_stored_in_radians():
    """vlti_oidata documents ``sigma_cp_deg`` in degrees; phases are radians inside virgil."""
    data = vcov.vlti_oidata(sigma_cp_deg=3.0, sigma_v2=0.02)
    np.testing.assert_allclose(np.asarray(data.d_phi), np.deg2rad(3.0), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(data.d_vis), 0.02, rtol=1e-14)


# ---------------------------------------------------------------------- Image


@pytest.mark.validates("virgil.models.Image", "virgil.models.Image.from_model", roots=["mathematics"], kind="check")  # M27
def test_a_northern_pixel_is_resampled_to_the_northern_rows():
    """Image: row 0 is North, column 0 East, centre at (dra, ddec). One pixel 3 mas North and 2 mas West
    of the centre, rendered (``render``) and pixelised (``from_model``) on a finer grid, so the pixels
    are resampled, lands 3 mas North and 2 mas West of the centre, where row 0 is the most positive
    ddec and column 0 the most positive dra."""
    image = np.full((9, 9), -30.0)
    image[1, 6] = 0.0  # row 1 is 3 pixels North of the centre row 4; column 6 is 2 pixels West of column 4
    model = vm.Image(image, 1.0)
    npix, fov = 90, 45.0
    pixel = fov / npix
    out = np.asarray(model.render(npix, fov))
    rows, cols = np.indices(out.shape)
    row_c = float((rows * out).sum() / out.sum())
    col_c = float((cols * out).sum() / out.sum())
    ddec = ((npix - 1) / 2 - row_c) * pixel  # North positive
    dra = ((npix - 1) / 2 - col_c) * pixel  # column 0 most positive dra
    assert ddec == pytest.approx(3.0, abs=1e-9)  # the resampling kernel is symmetric about the pixel
    assert dra == pytest.approx(-2.0, abs=1e-9)
    # anchored outside virgil's docstrings: the phase of a point at (dra, ddec) = (-2, 3) mas,
    # V = exp(-2 pi i (u dra + v ddec)) (crosscheck.sky); a mirrored Image fails by tenths of a radian
    resampled = vm.Image.from_model(model, npix, pixel, floor=1e-30)
    u, v, wavel = np.array([20.0, 35.0, -10.0]), np.array([10.0, -15.0, 30.0]), np.full(3, 2.2e-6)
    np.testing.assert_allclose(np.angle(np.asarray(resampled.model(u, v, wavel))),
                               np.angle(sky.visibility(sky.point(-2.0, 3.0), u, v, wavel)), atol=1e-6)


# ----------------------------------------------------------------------- CLEAN (M111)

UTS = np.array([[-9.925, -20.335], [14.887, 30.502], [44.915, 66.183], [103.306, 43.999]])


def _binary_vis(u, v, w):
    return (sky.vis_point(u, v, w) + 0.3 * sky.vis_point(u, v, w, 4.0, 1.0)) / 1.3


@pytest.mark.validates("virgil.imaging.clean", roots=["mathematics"], kind="check")  # M111, finding F12
def test_clean_is_finite_and_descends_on_an_even_grid_with_four_telescopes(tmp_path):
    """Four telescopes (correlated closure phases) on a 34-pixel grid, one of the even sizes whose gradient
    was NaN before the dead pixels were dropped from the search. CLEAN must give a finite chi2 at every
    iteration, and, taking each step because it lowers chi2, that chi2 must fall."""
    path = tmp_path / "four_uts.fits"
    simulate.observe(path, _binary_vis, UTS, hour_angles_h=np.linspace(-3, 3, 7), wavelengths=np.array([1.65e-6]),
                     dec_deg=-30.0, sigma_v2=0.01, sigma_cp_deg=1.0)
    chi2 = np.ravel(imaging.clean(OIData(str(path)), 34, 0.4, max_iterations=3).chi2_red)
    assert chi2.size > 1 and np.all(np.isfinite(chi2))
    assert np.all(np.diff(chi2) < 0.0)


# ----------------------------------------------------------------- KeplerOrbit

ORBIT = (400.0, 120.0, 0.3, 60.0, 40.0, 110.0, 25.0)  # period, dt_peri, ecc, inc, omega, Omega (deg), a_mas


@pytest.mark.parametrize("omega", [40.0, 200.0], ids=["omega40", "omega200"])
@pytest.mark.validates("virgil.orbits.KeplerOrbit", roots=["mathematics"], kind="check")  # M95
def test_the_jaxoplanet_bridge_carries_the_primarys_omega_and_its_own_positions(omega):
    """``to_jaxoplanet`` documents that jaxoplanet's omega is the primary's, i.e. the secondary's plus
    180 deg; jaxoplanet's own ``relative_position`` (an external package) times the documented factor and
    axes (dra, ddec, dz) = (Y, X, -Z) * scale must be the textbook position of the secondary
    (crosscheck.orbits, two-body formulae), and ``from_jaxoplanet`` must undo the shift."""
    # no importorskip on purpose: without virgil-astro[orbits] this must error, not skip and hide
    from crosscheck import orbits as ref
    from virgil.orbits import KeplerOrbit

    period, dt_peri, ecc, inc, _, node, a_mas = ORBIT
    orbit = KeplerOrbit(period, dt_peri, ecc, inc, omega, node, a_mas, t_ref=60037.0)  # not a multiple of the period
    body, scale = orbit.to_jaxoplanet()
    shifted = (np.rad2deg(float(body.omega_peri)) - (omega + 180.0) + 180.0) % 360.0 - 180.0
    assert abs(shifted) < 1e-9

    t = np.array([0.0, 50.0, 130.0, 300.0])
    x, y, z = (np.asarray(c) * float(scale) for c in body.relative_position(t))
    want_ra, want_dec = ref.position(t, period, dt_peri, ecc, inc, omega, node, a_mas)
    np.testing.assert_allclose(y, want_ra, atol=1e-9)
    np.testing.assert_allclose(x, want_dec, atol=1e-9)
    f = ref.true_anomaly(np.mod(2 * np.pi * (t - dt_peri) / period + np.pi, 2 * np.pi) - np.pi, ecc)
    np.testing.assert_allclose(-z, ref.depth(f, ecc, inc, omega, a_mas), atol=1e-9)

    back = KeplerOrbit.from_jaxoplanet(body, a_mas, t_ref=60037.0)
    assert float(back.t_ref) == 60037.0
    assert (float(back.omega) - omega + 180.0) % 360.0 - 180.0 == pytest.approx(0.0, abs=1e-9)
    assert float(back.Omega) == pytest.approx(node, abs=1e-9)
    assert float(back.inc) == pytest.approx(inc, abs=1e-9)
    assert float(back.period) == pytest.approx(period, rel=1e-12)
    assert float(back.ecc) == pytest.approx(ecc, abs=1e-9)
    assert (float(back.dt_peri) - dt_peri + period / 2) % period - period / 2 == pytest.approx(0.0, abs=1e-9)
    ra2, dec2, dz2 = (np.asarray(c) for c in back.relative(60037.0 + t))  # every element at once, through mjd
    np.testing.assert_allclose(ra2, want_ra, atol=1e-9)
    np.testing.assert_allclose(dec2, want_dec, atol=1e-9)
    np.testing.assert_allclose(dz2, ref.depth(f, ecc, inc, omega, a_mas), atol=1e-9)
