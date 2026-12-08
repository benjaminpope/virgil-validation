"""The DSHARP multipole GP as an optimisation problem (``virgil_bridge.alma_gp_fit``; virgil-paper ``reports/dsharp-gp-multipole-plan.md`` WP2-3, gate GA).

Gate GA on a 64^2 toy: loss and gradient of ``GPObjective`` against the direct chi^2 of ``Image(FourierField)`` to 1e-8; the Laplace evidence of the
dense Gauss-Newton matrix against virgil's ``imaging.log_evidence`` (direct chi^2, the same model) to 1e-6 nats. Also: the blocked dense build, the
exact Hessian, GN-CG-LM in the ``alma_optim.run`` harness, the certificate and its controls, posterior draws and one compile across cells."""

import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("virgil.radio_toeplitz")
fields = pytest.importorskip("virgil.fields")
if not hasattr(fields, "MultipoleField"):
    pytest.skip("virgil has no MultipoleField", allow_module_level=True)

import equinox as eqx  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import virgil_bridge.alma as va  # noqa: E402
import virgil_bridge.alma_gp as vg  # noqa: E402
import virgil_bridge.alma_gp_fit as gf  # noqa: E402
import virgil_bridge.alma_optim as ao  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from test_alma_maxent import synthetic_dir  # noqa: E402

NPIX, PIX, FLUX = 64, 5.0, 0.15
BEAM = (20.0, 20.0)
R_MAX = 140.0
M_MAX = 2
HYPER = dict(sigma0=1.0, sigma_az=0.3, length_r=20.0)
GEOM = dict(inc=47.5, pa=144.5)


def _field():
    n_r, r_max = vg.radial_nodes(R_MAX, BEAM)
    return dict(npix=NPIX, pixel_mas=PIX, r_max_mas=r_max, n_r=n_r, m_max=M_MAX, **GEOM)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return va.load_dir(synthetic_dir(tmp_path_factory.mktemp("gpfit"), n=600, n_obs=2, per_obs=2))  # 2400 visibilities


def _held(nuis, rng):
    v = {k: np.asarray(x, float) for k, x in nuis.defaults().items()}
    v["cal.gain"] = v["cal.gain"] * (1.0 + 0.03 * rng.normal(size=v["cal.gain"].shape))
    v["cal.offset"] = rng.uniform(-4, 4, size=v["cal.offset"].shape)
    v["cal.sigma"] = v["cal.sigma"] * (1.0 + 0.1 * rng.uniform(size=v["cal.sigma"].shape))
    return {k: v[k] for k in ("cal.gain", "cal.offset", "cal.sigma") if k in v}


def _objective(data, chi2, held=None, **kw):
    term, nuis = gf.pixel_problem(data, npix=NPIX, pixel_mas=PIX, flux=FLUX, chi2=chi2)
    return gf.GPObjective(term, nuis, _field(), HYPER, flux=FLUX, held=held, **kw), nuis


@pytest.fixture(scope="module")
def direct(data):
    with va.ft_eps(1e-12):
        return _objective(data, "direct")[0]


@pytest.fixture(scope="module")
def fitted(direct):
    """The MAP of the toy by GN-CG-LM in the ``alma_optim.run`` harness, then dense Gauss-Newton steps."""
    with va.ft_eps(1e-12):
        res = ao.run("gn_cg_lm", direct, np.zeros(direct.n), budget_s=60.0, max_steps=200)
        z, _ = gf.gn_dense(direct, res.f, rounds=10, decrement_tol=1e-14)
    return res, z


def _rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(np.asarray(b))))


@pytest.mark.validates("virgil.radio_toeplitz.ToeplitzVisData", roots=["self-consistency"], headline="gp_objective_grad_rel_diff_max")
def test_ga_the_objective_equals_the_direct_chi2_of_the_field_image_in_value_and_gradient(data):
    """Gate GA (loss and gradient): with gains, offsets and scales held off their defaults, ``GPObjective`` through the Toeplitz chi^2 and through the direct
    chi^2 of a pixel image both equal ``1/2 chi2 + 1/2 |z|^2`` of ``Image(FourierField)`` through virgil's direct chi^2 (``fourier_scene``, the model virgil
    fits), in value and latent gradient to 1e-8 relative."""
    from virgil import CalibrationNuisance

    rng = np.random.default_rng(7)
    nuis0 = CalibrationNuisance(data, ref_obs=0, alpha=False, blur_fwhm_mas=None)
    held = _held(nuis0, rng)
    f = _field()
    z = 0.7 * rng.normal(size=(f["n_r"], 2 * M_MAX + 1))
    with va.ft_eps(1e-12):
        toep, _ = _objective(data, "toeplitz", held=held)
        dirx, _ = _objective(data, "direct", held=held)
        lt, gt = toep.value_grad(z)
        ld, gd = dirx.value_grad(z)
        scene = vg.fourier_scene(NPIX, PIX, r_max_mas=f["r_max_mas"], m_max=M_MAX, length_r=HYPER["length_r"], **GEOM)
        term = data.term(scene, nuis0)
        vals = {k: jnp.asarray(x, float) for k, x in nuis0.defaults().items()}
        vals.update({k: jnp.asarray(x) for k, x in held.items()})
        vals.update({"field.latent": jnp.asarray(z), "field.sigma0": jnp.asarray(HYPER["sigma0"]), "field.sigma_az": jnp.asarray(HYPER["sigma_az"]),
                     "cal.flux": jnp.asarray(FLUX)})
        lv, gv = eqx.filter_value_and_grad(lambda x: 0.5 * gf._chi2(term, x) + 0.5 * jnp.sum(x["field.latent"] ** 2))(vals)
    lv, gv = float(lv), np.asarray(gv["field.latent"]).ravel()
    errs = dict(loss_toeplitz=abs(lt - lv) / abs(lv), loss_direct=abs(ld - lv) / abs(lv), grad_toeplitz=_rel(gt, gv), grad_direct=_rel(gd, gv))
    assert all(e < 1e-8 for e in errs.values()), errs
    assert np.max(np.abs(gv - z.ravel())) > 1e-3 * np.max(np.abs(gv))  # the data gradient is not negligible: the comparison is not of the prior alone
    from evidence.plugin import record

    record("gp_objective_loss_rel_diff_max", max(errs["loss_toeplitz"], errs["loss_direct"]))
    record("gp_objective_grad_rel_diff_max", max(errs["grad_toeplitz"], errs["grad_direct"]))


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_the_dense_gauss_newton_matrix_is_the_same_in_any_block_and_matches_its_products(direct):
    """``dense_gn`` built one, eight or all directions at a time is one matrix (to 1e-12), symmetric, ``>= I``, and its product with a random vector
    equals the matrix-free ``gn``; the exact Hessian's product equals a central difference of the gradient."""
    rng = np.random.default_rng(2)
    z = 0.5 * rng.normal(size=direct.n)
    with va.ft_eps(1e-12):
        g1, g8, gall = (direct.dense_gn(z, block=b) for b in (1, 8, direct.n))
        v = rng.normal(size=direct.n)
        gv = direct.gn(z, v)
        H = direct.dense_hessian(z)
        raw_g, raw_h = direct.dense_gn(z, symmetrise=False), direct.dense_hessian(z, symmetrise=False)
        h = 1e-5
        fd = (direct.value_grad(z + h * v)[1] - direct.value_grad(z - h * v)[1]) / (2 * h)
    assert _rel(g1, gall) < 1e-12 and _rel(g8, gall) < 1e-12
    for raw in (raw_g, raw_h):  # the rows as built, before _rows takes their symmetric part
        assert np.max(np.abs(raw - raw.T)) <= 1e-12 * np.max(np.abs(raw)), np.max(np.abs(raw - raw.T))
    assert np.linalg.eigvalsh(gall)[0] > 1.0 - 1e-9 and np.max(np.abs(gall - np.eye(direct.n))) > 1.0  # I + A'TA, and the data part is not tiny
    assert _rel(gall @ v, gv) < 1e-12
    assert _rel(H @ v, fd) < 1e-6
    assert _rel(H, gall) > 1e-8  # the softmax's second-order term: the exact Hessian is not the Gauss-Newton matrix


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_gn_cg_lm_in_the_run_harness_reaches_a_certified_point(direct, fitted):
    """GN-CG-LM through ``alma_optim.run`` (own stop off) brings the toy to the certificate's gradient and decrement; the dense finish then has an exact
    positive-definite Hessian. Gate GC's latent test is recorded, not asserted (a toy's latent rms says nothing about a disc)."""
    res, z = fitted
    assert res.reason in ("budget", "stalled", "capped") and res.steps > 3 and res.hvps > 0
    with va.ft_eps(1e-12):
        rec_run = gf.certify(direct, res.f)
        rec = gf.certify(direct, z)
        rec0 = gf.certify(direct, np.zeros(direct.n))
    assert rec_run["tests"]["gradient"] and rec_run["tests"]["decrement"], rec_run
    assert rec["tests"]["gradient"] and rec["tests"]["decrement"] and rec["tests"]["hessian_pd"], rec
    assert not rec0["tests"]["gradient"] and not rec0["tests"]["decrement"]  # control: the cold start is not certified
    from evidence.plugin import record

    record("gp_toy_decrement", rec["decrement"])
    record("gp_toy_latent_rms", rec["latent_rms"])


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_the_certificate_fails_a_saddle_and_a_failing_nuisance_decrement_but_only_reports_latent_rms():
    """Controls on stand-in objectives: a stationary point whose exact Hessian has a negative eigenvalue fails ``hessian_pd``; latents of rms 2 are recorded but not gated; a nuisance decrement above the threshold fails the nuisance test; all pass otherwise."""

    class Stub:
        def __init__(self, eig):
            self.H = np.diag(eig)

        def value_grad(self, z):
            return 0.0, np.zeros(len(z))

        def chi2(self, z):
            return 0.0

        def dense_gn(self, z, block=None):
            return np.eye(len(z)) * 2.0

        def dense_hessian(self, z, block=None):
            return self.H

    z = np.ones(4)
    ok = gf.certify(Stub([1.0, 2.0, 3.0, 4.0]), z)
    assert ok["certified"], ok
    assert not gf.certify(Stub([-0.1, 2.0, 3.0, 4.0]), z)["tests"]["hessian_pd"]
    big = gf.certify(Stub([1.0, 2.0, 3.0, 4.0]), 2.0 * z)
    assert "latent_rms" not in big["tests"] and "latent_rms" not in gf.GP_CERT and big["latent_rms"] == 2.0 and big["certified"]
    bad = gf.certify(Stub([1.0, 2.0, 3.0, 4.0]), z, nuisance=lambda: (1e-3, 6))
    assert not bad["tests"]["nuisance"] and not bad["certified"]


class _Quadratic:
    """Stand-in objective ``J = 1/2 (z - z0)' G (z - z0)``: gradient ``G (z - z0)``, exact Gauss-Newton matrix ``G``."""

    def __init__(self, G, z0):
        self.G, self.z0 = G, z0

    def value_grad(self, z):
        d = z - self.z0
        return 0.5 * float(d @ self.G @ d), self.G @ d

    def chi2(self, z):
        return 0.0

    def dense_gn(self, z, block=None):
        return self.G

    def dense_hessian(self, z, block=None):
        return self.G


def _spd(n, seed=3):
    A = np.random.default_rng(seed).normal(size=(n, n))
    return np.eye(n) + A @ A.T


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_the_scaled_gradient_does_not_move_when_sigma0_scales_the_curvature_and_the_absolute_gradient_does():
    """Scaling sigma0 by 8 multiplies the data curvature by 64 and shrinks a fixed-sigma offset of the latents by 8: the scaled gradient ``g_s`` of the same
    offset in posterior sigmas is unchanged to rounding, while ``grad_inf`` (the retired test) grows by 8."""
    G = _spd(6)
    z0 = np.arange(6.0)
    d = 1e-3 * np.random.default_rng(4).normal(size=6) / np.sqrt(np.diag(np.linalg.inv(G)))  # an offset of order 1e-3 posterior sigma in every latent
    base = gf.certify(_Quadratic(G, z0), z0 + d)
    big = gf.certify(_Quadratic(64.0 * G, z0), z0 + d / 8.0)
    assert big["grad_scaled"] == pytest.approx(base["grad_scaled"], rel=1e-12)
    assert big["grad_inf"] == pytest.approx(8.0 * base["grad_inf"], rel=1e-12)
    assert base["grad_scaled"] <= np.sqrt(2.0 * base["decrement"]) * (1 + 1e-12)  # Cauchy-Schwarz, the bound the regate script uses


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_a_fit_one_percent_of_a_posterior_sigma_off_along_one_latent_fails_the_gradient_test():
    """0.01 posterior sigma along one latent leaves ``g_s >= 0.01 > 2e-3`` (at that latent ``g_i / sqrt(G_ii) = 0.01 sqrt(G_ii Ginv_ii) >= 0.01``) and fails the certificate;
    0.0005 sigma passes; both at sigma0 scales 1 and 8. (The decrement test also fails the 0.01 fit; the next test isolates the gradient test.)"""
    for scale in (1.0, 64.0):
        G = scale * _spd(6)
        z0 = np.zeros(6)
        sig = np.sqrt(np.diag(np.linalg.inv(G)))
        for k in (0, 5):
            e = np.zeros(6)
            e[k] = 1.0
            bad = gf.certify(_Quadratic(G, z0), 0.01 * sig[k] * e)
            good = gf.certify(_Quadratic(G, z0), 0.0005 * sig[k] * e)
            assert bad["grad_scaled"] >= 0.01 and not bad["tests"]["gradient"] and not bad["certified"], bad
            assert good["tests"]["gradient"], good


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_the_gradient_test_alone_fails_a_fit_in_the_window_where_the_decrement_passes_and_pins_the_threshold():
    """Diagonal ``G``, one latent offset by ``3e-3 / sqrt(G_kk)``: ``g_s = 3e-3`` and ``dec = 4.5e-6``, so the decrement test passes (< 1e-5) and only the gradient test (g_s < 2e-3)
    rejects. An offset of ``1e-3 / sqrt(G_kk)`` (``g_s = 1e-3``) passes. Both at two curvature scales; a threshold of 5e-3 or the wrong comparison direction fails this."""
    for scale in (1.0, 64.0):
        G = np.diag(scale * np.array([1.0, 3.0, 10.0, 40.0]))
        for k in (0, 3):
            e = np.zeros(4)
            e[k] = 1.0
            out = gf.certify(_Quadratic(G, np.zeros(4)), 3e-3 / np.sqrt(G[k, k]) * e)
            ok = gf.certify(_Quadratic(G, np.zeros(4)), 1e-3 / np.sqrt(G[k, k]) * e)
            assert out["grad_scaled"] == pytest.approx(3e-3, rel=1e-12) and out["decrement"] == pytest.approx(4.5e-6, rel=1e-9)
            assert out["tests"]["decrement"] and not out["tests"]["gradient"] and not out["certified"], out
            assert ok["tests"]["gradient"] and ok["certified"], ok


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_the_converged_tiny_fit_passes_the_scaled_gradient_test_and_reports_both_gradients(direct, fitted):
    """The converged toy has ``g_s`` below the threshold and within the decrement's Cauchy-Schwarz bound; the record keeps ``grad_inf`` too."""
    _, z = fitted
    with va.ft_eps(1e-12):
        rec = gf.certify(direct, z)
    assert rec["tests"]["gradient"] and rec["grad_scaled"] < gf.GP_CERT["grad_scaled"], rec
    assert rec["grad_scaled"] <= np.sqrt(2.0 * rec["decrement"]) * (1 + 1e-9) and rec["grad_inf"] > 0.0


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard", headline="gp_evidence_abs_diff_vs_log_evidence_algorithm")
def test_ga_the_dense_laplace_evidence_equals_log_evidence_on_virgils_direct_radio_residuals(data, direct, fitted):
    """Gate GA (evidence): at the toy's MAP, ``laplace`` (Cholesky of the blocked dense ``G``, built through the pixel image) equals the Laplace evidence of
    ``imaging.log_evidence``, ``-1/2 chi2 - L - 1/2 |z|^2 - 1/2 sum log(1 + s^2)`` with ``s`` the singular values of the whitened-residual Jacobian, computed
    on virgil's own direct radio residuals of the same ``Image(FourierField)`` (``ComplexVisData.term``; forward-mode Jacobian in the latents), to 1e-6 nats.
    virgil's ``log_evidence`` cannot take these data itself (F34, next test), so this is a self-consistency guard of the bridge, not a check of ``log_evidence``. ``L`` is the residuals' log normaliser, a data-only constant ``laplace`` leaves out."""
    import jax
    from virgil import CalibrationNuisance

    _, z = fitted
    f = _field()
    nuis = CalibrationNuisance(data, ref_obs=0, alpha=False, blur_fwhm_mas=None)
    scene = vg.fourier_scene(NPIX, PIX, r_max_mas=f["r_max_mas"], m_max=M_MAX, length_r=HYPER["length_r"], **GEOM)
    term = data.term(scene, nuis)
    vals = {k: jnp.asarray(x, float) for k, x in nuis.defaults().items()}
    vals.update({"field.sigma0": jnp.asarray(HYPER["sigma0"]), "field.sigma_az": jnp.asarray(HYPER["sigma_az"]), "cal.flux": jnp.asarray(FLUX)})
    shape = (f["n_r"], 2 * M_MAX + 1)

    def resid(x):
        return term.residuals_and_log_norm({**vals, "field.latent": x.reshape(shape)})

    with va.ft_eps(1e-12):
        lap = gf.laplace(direct, z)
        zj = jnp.asarray(z)
        r, log_norm = resid(zj)
        jac = np.asarray(jax.jacfwd(lambda x: resid(x)[0])(zj), float)
    r = np.asarray(r, float)
    s = np.linalg.svd(jac, compute_uv=False)
    ref = -0.5 * float(r @ r) - float(log_norm) - 0.5 * float(z @ z) - 0.5 * float(np.sum(np.log1p(s**2)))
    diff = abs(lap["log_z"] - float(log_norm) - ref)
    assert jac.shape == (r.size, direct.n) and r.size == 2 * 2400
    assert diff < 1e-6, (lap["log_z"], ref, float(log_norm))
    assert abs(lap["n_eff"] - float(np.sum(s**2 / (1 + s**2)))) < 1e-8
    assert 0 < lap["n_eff"] < direct.n and lap["logdet"] > 1.0  # the data constrain some directions, not all
    from evidence.plugin import record

    record("gp_evidence_abs_diff_vs_log_evidence_algorithm", diff)
    record("gp_evidence_toy_log_z", lap["log_z"])


@pytest.mark.xfail(strict=True, raises=(AttributeError, TypeError, ValueError, NotImplementedError),
                   reason="F34: imaging.log_evidence takes only OIData; ComplexVisData fails (AttributeError n_residuals at c2be827)")
@pytest.mark.validates("virgil.imaging.log_evidence", roots=["mathematics"], kind="finding")
def test_f34_log_evidence_takes_radio_visibilities(data):
    """virgil's ``log_evidence`` documents ``OIData`` (visibility amplitudes or V^2 and phases) and fails on ``ComplexVisData``, so gate GA's guard above
    applies its algorithm to the radio residuals instead. Any refusal keeps this an expected failure; when the call succeeds (XPASS fails the strict
    xfail), virgil takes radio data: call it directly in gate GA and move the ``mathematics`` claim there."""
    from virgil import Image
    from virgil.imaging import log_evidence

    f = _field()
    field = vg.fourier_field(np.zeros((f["n_r"], 2 * M_MAX + 1)), (NPIX, NPIX), f["r_max_mas"], m_max=M_MAX, length_r=HYPER["length_r"], **GEOM)
    assert log_evidence(Image(field, pixel_scale_mas=PIX, flux=FLUX), data, path=None) is not None


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_posterior_draws_have_the_inverse_gauss_newton_covariance_and_bands_are_ordered(direct, fitted):
    """``posterior_samples`` maps unit normals ``e`` to ``z + chol'^-1 e``, so draws of the identity rows have covariance ``G^-1`` exactly (to 1e-10);
    image bands are ordered and the median of 40 draws is near the MAP image."""
    _, z = fitted

    class Eye:
        def __init__(self, n):
            self.n = n

        def standard_normal(self, shape):
            assert shape == (self.n, self.n)
            return np.eye(self.n)

    with va.ft_eps(1e-12):
        lap = gf.laplace(direct, z)
        G = lap["chol"] @ lap["chol"].T
        d = gf.posterior_samples(z, lap["chol"], direct.n, rng=Eye(direct.n)) - z[None, :]
        bands = gf.posterior_bands(direct, gf.posterior_samples(z, lap["chol"], 40, rng=1))
        img = direct.render(z)
    assert _rel(d.T @ d, np.linalg.inv(G)) < 1e-10
    assert bands.shape == (5, NPIX, NPIX) and np.all(np.diff(bands, axis=0) >= 0)
    assert np.max(np.abs(bands[2] - img)) < 0.2 * img.max()


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_one_compile_serves_every_hyperparameter_cell(direct):
    """The hyperparameters are arguments of the compiled functions: evaluating three cells compiles the value-and-gradient, product and block-row
    functions once each (plan section 3.3, the GB memory guard)."""
    z = np.zeros(direct.n)
    v = np.ones(direct.n)
    sizes = []
    with va.ft_eps(1e-12):
        for s0, lr in ((0.5, 10.0), (1.0, 20.0), (2.0, 40.0)):
            direct.set_hyper(sigma0=s0, sigma_az=0.3, length_r=lr)
            direct.value_grad(z)
            direct.gn(z, v)
            direct.dense_gn(z)
            sizes.append((direct._vg._cache_size(), direct._gn._cache_size(), direct._gn_rows._cache_size()))
        direct.set_hyper(**HYPER)
    assert sizes[0] == sizes[-1], sizes


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_latent_group_rms_splits_the_m0_column_from_each_harmonic_pair():
    """Layout ``(n_r, 1 + 2 m_max)`` row-major: column 0 is m = 0, columns (1, 2) are m = 1, (3, 4) are m = 2; ``certify`` records them when given ``m_max``."""
    L = np.zeros((5, 5))
    L[:, 0], L[:, 1:3], L[:, 3:5] = 3.0, 1.0, 0.5
    d = gf.latent_group_rms(L.ravel(), 2)
    assert d["c0"] == 3.0 and np.allclose(d["harmonics"], [1.0, 0.5])
    assert gf.latent_group_rms(np.ones(5), 0) == dict(c0=1.0, harmonics=[])

    class Stub:
        def value_grad(self, z):
            return 0.0, np.zeros(len(z))

        def chi2(self, z):
            return 0.0

        def dense_gn(self, z, block=None):
            return np.eye(len(z)) * 2.0

        def dense_hessian(self, z, block=None):
            return np.eye(len(z))

    rec = gf.certify(Stub(), L.ravel(), m_max=2)
    assert rec["latent_diagnostics"] == d and "latent_diagnostics" not in gf.certify(Stub(), L.ravel())
