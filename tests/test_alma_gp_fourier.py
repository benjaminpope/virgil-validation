"""The Fourier-latent field of the DSHARP multipole GP (``virgil_bridge.alma_gp.FourierField``; virgil-paper ``reports/dsharp-gp-multipole-plan.md`` WP1, gate GA).

Its covariance equals ``LowOrderField``'s (``scripts/postagb_imaging.py``, the zeroed-latent form of the same cap) to 1e-10, it has no power above
``m_max``, and its image through the Toeplitz chi^2 equals the direct chi^2 in value and gradient. CPU, toy sizes."""

import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("virgil.radio_toeplitz")
fields = pytest.importorskip("virgil.fields")
if not hasattr(fields, "MultipoleField"):
    pytest.skip("virgil has no MultipoleField", allow_module_level=True)

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import virgil_bridge.alma as va  # noqa: E402
import virgil_bridge.alma_gp as vg  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
try:  # LowOrderField needs virgil-vlti (the postagb extra), as tests/test_postagb_polar_cap.py
    import postagb_imaging as P  # noqa: E402
except ImportError:
    P = None

N_R, R_MAX, L_R = 10, 60.0, 9.0
GEOM = dict(r_min_mas=0.0, length_r=L_R, inc=40.0, pa=30.0)


def _jacobian(make, shape):
    """``d polar_values / d latent`` (flattened) of the field ``make(zeros)``: the latent is swapped in with ``eqx.tree_at`` (virgil's own route)."""
    field = make(np.zeros(shape))
    put = lambda x: eqx.tree_at(lambda f: f.latent, field, x.reshape(shape)).polar_values().ravel()  # noqa: E731
    return np.asarray(jax.jacfwd(put)(jnp.zeros(int(np.prod(shape)))), float)


@pytest.mark.skipif(P is None, reason="needs scripts/postagb_imaging.py (virgil-vlti, the postagb extra)")
@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard", headline="fourier_cov_vs_low_order_max_abs")
@pytest.mark.parametrize("m_max,length_theta", [(2, 1.0), (4, 0.5), (6, 1.0)])
def test_the_fourier_field_has_the_covariance_of_the_low_order_field(m_max, length_theta):
    """At sigma_0 = sigma_az = sigma the polar covariance ``J J^T`` of the Fourier field ((n_r, 2 m_max + 1) latents) equals that of ``LowOrderField``
    ((n_r, 128) latents with the orders above the cap removed) at the same n_theta, radial grid, lengths and sigma, to 1e-10 of its diagonal: the two are
    one prior. With sigma_az != sigma_0 the m = 0 part keeps sigma_0's share and the rest scales by (sigma_az / sigma_0)^2."""
    n_th, sigma = vg.FOURIER["n_theta"], 1.7
    low = lambda x: P.LowOrderField(x, image_shape=(24, 24), r_max_mas=R_MAX, m_max=m_max, sigma=sigma, length_theta=length_theta, **GEOM)  # noqa: E731
    four = lambda x, s0=sigma, saz=sigma: vg.fourier_field(x, (24, 24), R_MAX, m_max=m_max, sigma0=s0, sigma_az=saz, length_theta=length_theta, **GEOM)  # noqa: E731
    j_low = _jacobian(low, (N_R, n_th))
    j_four = _jacobian(four, (N_R, 2 * m_max + 1))
    c_low, c_four = j_low @ j_low.T, j_four @ j_four.T
    err = float(np.max(np.abs(c_four - c_low)) / np.max(np.diag(c_low)))
    assert err < 1e-10, err
    assert np.allclose(np.diag(c_four).reshape(N_R, n_th).mean(axis=1) / sigma**2, np.diag(c_four).reshape(N_R, n_th)[:, 0] / sigma**2)  # stationary in azimuth
    # two amplitudes: the m = 0 block of the covariance keeps sigma_0, the m >= 1 block scales with sigma_az^2
    j_split = _jacobian(lambda x: four(x, sigma, 0.5 * sigma), (N_R, 2 * m_max + 1))
    j_m0 = _jacobian(lambda x: four(x, sigma, 0.0), (N_R, 2 * m_max + 1))
    c_m0 = j_m0 @ j_m0.T
    assert np.allclose(j_split @ j_split.T, c_m0 + 0.25 * (c_four - c_m0), rtol=0, atol=1e-12 * np.max(np.diag(c_four)))
    from evidence.plugin import record

    record("fourier_cov_vs_low_order_max_abs", err)


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
@pytest.mark.parametrize("m_max", [0, 2, 4, 6])
def test_the_fourier_field_has_no_power_above_its_cap(m_max):
    """A random draw of the polar field has, along every ring, no Fourier power above ``m_max`` (to rounding) and power in every order up to it."""
    lat = np.random.default_rng(3).standard_normal((N_R, 2 * m_max + 1))
    eta = np.asarray(vg.fourier_field(lat, (24, 24), R_MAX, m_max=m_max, sigma0=1.3, sigma_az=0.7, **GEOM).polar_values())
    n_th = eta.shape[1]
    assert n_th == vg.FOURIER["n_theta"] == 128
    spec = np.abs(np.fft.rfft(eta, axis=1))
    assert np.all(spec[:, m_max + 1:] < 1e-12 * spec.max())
    assert np.all(spec[:, : m_max + 1].max(axis=0) > 1e-3 * spec.max())


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_the_fourier_field_rejects_a_latent_of_the_wrong_shape_and_a_cap_above_nyquist():
    with pytest.raises(ValueError, match="2 m_max"):
        vg.fourier_field(np.zeros((N_R, 4)), (24, 24), R_MAX, m_max=2, **GEOM)
    with pytest.raises(ValueError, match="m_max must be"):
        vg.fourier_field(np.zeros((N_R, 129)), (24, 24), R_MAX, m_max=64, **GEOM)


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_the_per_disc_settings_follow_bens_decisions():
    """m_max per disc (Ben, 2026-12-02: IM Lup 4, HD 163296 6, the others 2), n_theta 128, half-beam radial nodes; IM Lup's n_r at r_max 2.4 arcsec is
    about 110 (the plan's decision text)."""
    assert {k: d["m_max"] for k, d in vg.GP_DISCS.items()} == dict(imlup=4, hd163296=6, as209=2, hltau_b6=2, rulup=2)
    assert vg.FOURIER["n_theta"] == 128 and vg.FOURIER["nodes_per_beam"] == 2.0
    n_r, r_max = vg.radial_nodes(2400.0, vg.GP_DISCS["imlup"]["beam_mas"])
    assert 105 <= n_r <= 115 and r_max >= 2400.0
    assert np.isclose(r_max / (n_r - 1), 0.5 * vg.beam_mean_mas(vg.GP_DISCS["imlup"]["beam_mas"]))
    assert n_r * (2 * 4 + 1) < 1100  # about 990 latents (plan)


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_the_envelope_mean_is_floored_bounded_and_sets_r_max():
    """The envelope's mean is ``log(envelope + floor)`` (so the far field sits at log(floor)); its scale radius may not be below two beams (the post-AGB
    delta-core guard); r_max is 1.2 times where it meets the floor."""
    beam = (40.0, 40.0)
    r = np.linspace(0.0, 3000.0, 151)
    lm = np.asarray(vg.envelope_log_mean(r, 1.0, 300.0, 0.8, 1e-4, beam_mas=beam))
    assert np.all(np.isfinite(lm)) and np.isclose(lm[-1], np.log(1e-4), atol=1e-3) and np.all(np.diff(lm) <= 1e-12)
    for small in (70.0, np.float64(70.0), jnp.asarray(70.0)):  # a concrete jax scalar (as an m = 0 fit hands back) is refused too
        with pytest.raises(ValueError, match="below 2"):
            vg.envelope_log_mean(r, 1.0, small, 0.8, 1e-4, beam_mas=beam)
    rm = vg.envelope_r_max(1.0, 300.0, 0.8, 1e-4)
    assert np.isclose(float(vg.envelope(rm / 1.2, 1.0, 300.0, 0.8, 0.0)), 1e-4, rtol=1e-8)
    assert np.isclose(vg.natural_noise(np.full(400, 4.0)), 1.0 / 40.0)


# ------------------------------------------------- the field's image through the Toeplitz chi^2 against the direct chi^2

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from test_alma_maxent import synthetic_dir  # noqa: E402

NPIX = 64
SCENE = dict(r_max_mas=140.0, m_max=4, inc=47.5, pa=144.5, length_r=25.0)


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    return synthetic_dir(tmp_path_factory.mktemp("gpf"), n=1000, n_obs=2, per_obs=2)


@pytest.mark.validates("virgil.radio_toeplitz.ToeplitzVisData", roots=["self-consistency"], headline="fourier_toeplitz_grad_rel_diff_max")
def test_the_fourier_field_through_the_toeplitz_chi2_equals_the_direct_chi2(syn):
    """``Image(FourierField)`` at a random latent with gains, offsets and per-ddid scales off their defaults: the Toeplitz loss equals the direct one to
    1e-8 relative and every gradient leaf (latent, sigma_0, sigma_az, length_r, flux, gains, offsets, scales) to 1e-8 of its own largest component."""
    from virgil import CalibrationNuisance

    data = va.load_dir(syn)
    nuis = CalibrationNuisance(data, ref_obs=0, alpha=False, blur_fwhm_mas=None)
    n_r = vg.radial_nodes(SCENE["r_max_mas"], (20.0, 20.0))[0]
    scene = vg.fourier_scene(NPIX, 5.0, **SCENE)
    direct = data.term(scene, nuis)
    toep, info = va.toeplitz_term(data, scene, nuis, npix=NPIX, pixel_mas=5.0, mask=None, max_offset_mas=float(va.TOEPLITZ_OFFSET_BOUND_MAS))
    assert info["engine"] == "toeplitz"
    rng = np.random.default_rng(5)
    v = {k: jnp.asarray(x, float) for k, x in nuis.defaults().items()}
    v.update({"field.latent": jnp.asarray(rng.normal(size=(n_r, 9))), "field.sigma0": jnp.asarray(1.2), "field.sigma_az": jnp.asarray(0.4),
              "field.length_r": jnp.asarray(25.0), "cal.flux": jnp.asarray(0.2)})
    v["cal.gain"] = v["cal.gain"] * (1.0 + 0.03 * rng.normal(size=v["cal.gain"].shape))
    v["cal.offset"] = jnp.asarray(rng.uniform(-4, 4, size=v["cal.offset"].shape))
    v["cal.sigma"] = v["cal.sigma"] * (1.0 + 0.1 * rng.uniform(size=v["cal.sigma"].shape))
    with va.ft_eps(1e-12):
        ld, gd = eqx.filter_value_and_grad(lambda x: vg.term_loss(direct, x))(v)
        lt, gt = eqx.filter_value_and_grad(lambda x: vg.term_loss(toep, x))(v)
    rel = float(abs(ld - lt) / abs(ld))
    worst = {k: float(jnp.max(jnp.abs(gt[k] - gd[k])) / jnp.max(jnp.abs(gd[k]))) for k in gd if float(jnp.max(jnp.abs(gd[k]))) > 0}
    assert rel < 1e-8, (float(ld), float(lt))
    assert all(r < 1e-8 for r in worst.values()), worst
    assert {"field.latent", "field.sigma0", "field.sigma_az", "field.length_r", "cal.flux"} <= set(worst)  # the comparison is not of zeros
    from evidence.plugin import record

    record("fourier_toeplitz_loss_rel_diff", rel)
    record("fourier_toeplitz_grad_rel_diff_max", max(worst.values()))
