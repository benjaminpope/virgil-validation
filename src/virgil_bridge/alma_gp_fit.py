"""The DSHARP multipole GP as an optimisation problem: objective, Gauss-Newton products, dense matrices, certificate, Laplace evidence and posterior.

virgil-paper ``reports/dsharp-gp-multipole-plan.md`` (approved 2026-12-02), WP2 and WP3. The image is ``F softmax(eta(z))`` with ``eta`` the
``alma_gp.FourierField`` of the whitened latents ``z`` (n_r x (2 m_max + 1), flattened); the objective is ::

    J(z) = 1/2 chi2(f(z)) + 1/2 |z|^2,        f(z) = F * brightness(z)  (pixel flux, Jy)

with the data term the explicit Toeplitz chi^2 (or the direct one, the toy oracle's) of a pixel image (``pixel_problem``, a ``LinearImage`` of the
fluxes themselves), nuisances (gains, offsets, error scales) and the flux ``F`` **held** (plan decision 4; the flux and geometry come from the m = 0 stage).
The data term is exactly quadratic in ``f`` with Hessian ``T``, so with ``A = df/dz`` the Gauss-Newton matrix is ``G = I + A' T A``: one Gauss-Newton product
is a forward product through the image map, a product with ``T`` and a reverse product back (``GPObjective.gn``).

``G`` has 400-1,240 rows per disc, so it is built dense (``dense_gn``), a block of directions at a time (the pattern of vv#314's nuisance Hessian,
``alma_certify.VirgilObjective.nuisance_gh``: one vmap over all directions asks for a buffer per direction). Everything that the plan's section 4 asks of
the stop test, the evidence and the posterior is then exact linear algebra on it:

* ``certify``: the GP certificate, fixed before any run (plan section 4): ``|grad J|_inf < 1e-4``; Gauss-Newton decrement ``1/2 g' G^-1 g < 1e-5`` by
  Cholesky (not CG); the smallest eigenvalue of the **exact** dense Hessian ``> 0`` (the GP's problem is not convex, so a zero gradient alone does not
  show a minimum); the nuisance decrement at the GP image (when an objective for it is given). The rms of ``z`` (pooled and by Fourier group) is recorded, not gated: it was a 0.7-1.3 band until
  2026-12-03 (below).
* ``laplace``: ``ln Z = -1/2 chi2 - 1/2 |z|^2 - 1/2 ln det G`` (the data normaliser is constant with the weights fixed), by a Cholesky of ``G``;
  the toy oracle (gate GA, ``tests/test_alma_gp_fit.py``) is ``imaging.log_evidence``'s algorithm (SVD of the residual Jacobian) on virgil's direct
  radio residuals of the same ``Image(FourierField)``: virgil's ``log_evidence`` itself takes only ``OIData`` (amplitudes and phases), not
  ``ComplexVisData`` (at the CI pin and at virgil main 6f3e0d6), which a guard test pins.
* ``posterior_samples`` / ``posterior_bands``: draws of ``z ~ N(z*, G^-1)``, the Laplace posterior of ``log_evidence`` and virgil's
  ``laplace_samples``, and quantile bands of any function of the image.

The optimiser is ``alma_optim``'s ``gn_cg_lm`` (Gauss-Newton-CG with Levenberg damping) in the ``alma_optim.run`` harness, then ``gn_dense`` (dense
Gauss-Newton steps) to finish.
"""

import numpy as np
from scipy import linalg

from . import alma_gp as vg

# The GP certificate (plan section 4), fixed before any run, except one change made after the IM Lup pilot (job 22212997): on 2026-12-03 Ben chose to drop the
# pooled latent_rms band (0.7, 1.3) from the gate (it is now a reported diagnostic). The pooled rms mixes the data-pulled m = 0 column (rms 1.63 at the pilot)
# with prior-shrunk harmonics (0.17-0.71), so it is not a calibration test. Of the calibration checks only the GD injections (known truth) can fail; the
# sigma0 evidence grid ranks cells of one model and cannot. Recorded as a "yes" row in the plan's "Change log" (virgil-paper, reports/dsharp-gp-multipole-plan.md, 2026-12-03).
# 2026-12-08 (Ben, option 1 of the ALMA final-round post-mortem): the absolute test grad_inf < 1e-4 is replaced by the scale-aware g_s = max_i |g_i| / sqrt(G_ii) < 2e-3
# (each latent's own Newton step in units of its conditional posterior sigma, independent of sigma0, m_max and the number of visibilities). grad_inf measured the float floor,
# which grows with sigma0 and data size, and failed 13 converged full-size fits; by Cauchy-Schwarz g_s <= sqrt(2 decrement), so the decrement test already bounds it.
GP_CERT = dict(grad_scaled=2e-3, decrement=1e-5)
BLOCK = 8  # directions per block of a dense build (plan section 4: blocks of 8 are at most 27 GB on an A100 by #314's estimate; the pilot probe measures 1, 4, 8)
BANDS = (2.5, 16.0, 50.0, 84.0, 97.5)  # percentiles: the 68% and 95% bands and the median


def pixel_problem(data, *, npix, pixel_mas, flux=1.0, chi2="toeplitz", ref_obs=0, gains=True, offsets=True, max_offset_mas=20.0, mask=None):
    """``(term, nuis)``: the chi^2 of a pixel-flux image ``values["pixels"]`` (Jy per pixel, ``LinearImage`` with ``parametrization="linear"``: the model is
    linear in the fluxes) on ``data``, through the explicit Toeplitz chi^2 (``alma.toeplitz_term``, offsets spread over ``+/- max_offset_mas``) or the direct
    one, on the points of ``mask`` (default all: a held-out fold's train or test set). Gains and offsets are sites of the nuisance (to be held at given values); error scales are held too; the flux is the pixels' sum (``fit_flux=False``)."""
    from virgil import LinearImage
    from virgil.radio import CalibrationNuisance

    from . import alma as va

    if chi2 not in va.CHI2_ENGINES:
        raise ValueError(f"chi2 must be one of {va.CHI2_ENGINES}, not {chi2!r}")
    shift = -pixel_mas / 2.0

    def scene(values):
        return LinearImage(values["pixels"], pixel_mas, dra=shift, ddec=shift, ft="nufft", parametrization="linear", reference_flux=float(flux))  # reference_flux scales regularisers only (none here)

    nuis = CalibrationNuisance(data, ref_obs=ref_obs, alpha=False, gains=gains, offsets=offsets, fit_flux=False)
    if chi2 == "toeplitz":
        term, _ = va.toeplitz_term(data, scene, nuis, npix=npix, pixel_mas=pixel_mas, mask=None if mask is None else np.asarray(mask, bool), max_offset_mas=float(max_offset_mas))
    else:
        term = data.term(scene, nuis, mask=None if mask is None else np.asarray(mask, bool))
    return term, nuis


def _chi2(term, values):
    if hasattr(term, "chi2_and_log_norm"):
        return term.chi2_and_log_norm(values)[0]
    r, _ = term.residuals_and_log_norm(values)
    return (r**2).sum()


class GPObjective:
    """``J(z) = 1/2 chi2(f(z)) + 1/2 |z|^2`` over the flattened whitened latents ``z`` of a ``FourierField``, nuisances and flux held.

    ``term`` and ``nuis`` are a pixel problem's (``pixel_problem``); ``held`` overrides the nuisance defaults (``cal.gain``, ``cal.offset``, ``cal.sigma``);
    ``field`` holds the field's fixed settings (``npix``, ``pixel_mas``, ``r_max_mas``, ``n_r``, ``m_max``, ``inc``, ``pa``, optional ``dra``, ``ddec``,
    ``length_theta``, ``nu``, ``n_theta``, ``radial_mean``) and ``hyper`` its hyperparameters (``sigma0``, ``sigma_az``, ``length_r``), which are arguments
    of the compiled functions, so ``set_hyper`` changes the cell without a recompile.

    The ``alma_optim`` interface: ``n``, ``value_grad(z)``; ``linearise(z)`` then ``hvp(v)`` is the Gauss-Newton product ``G v`` at that point (prior
    included, unlike the MaxEnt objectives, whose ``hvp`` is the data curvature alone); ``theta`` is empty (no nuisance step in ``run``)."""

    theta = np.zeros(0)
    weight = 0.0

    def __init__(self, term, nuis, field, hyper, *, flux, held=None, block=BLOCK):
        import jax
        import jax.numpy as jnp

        if not jax.config.jax_enable_x64:
            raise RuntimeError("float64 is required: set jax_enable_x64 before building the objective")
        self.term, self.field, self.flux, self.block = term, dict(field), float(flux), int(block)
        self.shape = (int(field["n_r"]), 2 * int(field["m_max"]) + 1)
        self.n = int(np.prod(self.shape))
        self.npix = int(field["npix"])
        fixed = {k: jnp.asarray(v, float) for k, v in nuis.defaults().items() if k != "pixels"}
        fixed.update({k: jnp.asarray(v, float) for k, v in (held or {}).items()})
        self.held = fixed
        self.set_hyper(**hyper)
        npix, pixel_mas, shift = self.npix, float(field["pixel_mas"]), -float(field["pixel_mas"]) / 2.0
        opt = {k: field[k] for k in ("dra", "ddec", "length_theta", "nu", "n_theta", "radial_mean") if k in field}
        base = vg.fourier_field(np.zeros(self.shape), (npix, npix), float(field["r_max_mas"]), m_max=int(field["m_max"]), inc=float(field["inc"]),
                                pa=float(field["pa"]), length_r=float(hyper["length_r"]), **opt)
        from virgil import Image

        import equinox as eqx

        flux = self.flux

        def image(z, h):
            fld = eqx.tree_at(lambda f: (f.latent, f.sigma0, f.sigma_az, f.length_r), base, (z.reshape(self.shape), h["sigma0"], h["sigma_az"], h["length_r"]))
            return flux * Image(fld, pixel_scale_mas=pixel_mas, dra=shift, ddec=shift).brightness.ravel()

        def data_half(f):
            return 0.5 * _chi2(term, {**fixed, "pixels": f.reshape(npix, npix)})

        def objective(z, h):
            return data_half(image(z, h)) + 0.5 * jnp.dot(z, z)

        def data_hvp(f, u):
            return jax.jvp(jax.grad(data_half), (f,), (u,))[1]

        def gn(z, h, v):
            f, jv = jax.jvp(lambda x: image(x, h), (z,), (v,))
            _, back = jax.vjp(lambda x: image(x, h), z)
            return back(data_hvp(f, jv))[0] + v

        grad = jax.grad(objective)

        def hess(z, h, v):
            return jax.jvp(lambda x: grad(x, h), (z,), (v,))[1]

        self._image = jax.jit(image)
        self._data_half = jax.jit(data_half)
        self._vg = jax.jit(jax.value_and_grad(objective))
        self._gn = jax.jit(gn)
        self._gn_rows = jax.jit(lambda z, h, V: jax.vmap(lambda v: gn(z, h, v))(V))  # a block of rows of G (forward over reverse, one vmap per block)
        self._hess_rows = jax.jit(lambda z, h, V: jax.vmap(lambda v: hess(z, h, v))(V))
        self._z = None

    # ------------------------------------------------------------ settings and values

    def set_hyper(self, sigma0, sigma_az, length_r):
        import jax.numpy as jnp

        self.hyper = dict(sigma0=jnp.asarray(float(sigma0)), sigma_az=jnp.asarray(float(sigma_az)), length_r=jnp.asarray(float(length_r)))
        self._z = None

    def _j(self, z):
        import jax.numpy as jnp

        z = np.asarray(z, float).ravel()
        if z.size != self.n:
            raise ValueError(f"z has {z.size} entries, the field {self.n}")
        return jnp.asarray(z)

    def render(self, z):
        """The pixel fluxes ``f(z)`` (Jy per pixel), shape ``(npix, npix)``, rows North first as ``LinearImage``."""
        return np.asarray(self._image(self._j(z), self.hyper), float).reshape(self.npix, self.npix)

    def chi2(self, z):
        return 2.0 * float(self._data_half(self._image(self._j(z), self.hyper)))

    def value_grad(self, z):
        v, g = self._vg(self._j(z), self.hyper)
        return float(v), np.asarray(g, float)

    def data_vg(self, z):  # the harness's name; the objective here has no separate regulariser
        return self.value_grad(z)

    def linearise(self, z):
        self._z = self._j(z)

    def hvp(self, v):
        """``G v`` at the point of the last ``linearise``."""
        if self._z is None:
            raise RuntimeError("linearise(z) first")
        return np.asarray(self._gn(self._z, self.hyper, self._j(v)), float)

    def gn(self, z, v):
        return np.asarray(self._gn(self._j(z), self.hyper, self._j(v)), float)

    def _rows(self, fn, z, block, symmetrise=True):
        import jax.numpy as jnp

        zj, n, c = self._j(z), self.n, max(1, int(block or self.block))
        rows = []
        for a in range(0, n, c):
            m = min(c, n - a)
            e = np.zeros((m, n))
            e[np.arange(m), a + np.arange(m)] = 1.0
            rows.append(np.asarray(fn(zj, self.hyper, jnp.asarray(e)), float))
        out = np.concatenate(rows, axis=0)
        return 0.5 * (out + out.T) if symmetrise else out  # symmetric to rounding: take its symmetric part (the tests check the raw rows)

    def dense_gn(self, z, block=None, symmetrise=True):
        """``G = I + A' T A`` at ``z``, ``(n, n)``, built ``block`` directions at a time (default ``self.block``); ``symmetrise=False`` returns the raw rows."""
        return self._rows(self._gn_rows, z, block, symmetrise)

    def dense_hessian(self, z, block=None, symmetrise=True):
        """The exact Hessian of ``J`` at ``z`` (``G`` plus the second-order term of the softmax image map), built in blocks; ``symmetrise`` as ``dense_gn``."""
        return self._rows(self._hess_rows, z, block, symmetrise)


def gn_dense(obj, z, *, rounds=20, decrement_tol=0.0, block=None):
    """Dense Gauss-Newton steps from ``z`` (the plan's finish after GN-CG): ``d = -G^-1 g`` by Cholesky, Armijo backtracking; stops when the decrement
    ``1/2 g' G^-1 g`` is at or below ``decrement_tol``, the step makes no progress, or after ``rounds``. Returns ``(z, rounds used)``."""
    z = np.asarray(z, float).ravel().copy()
    J, g = obj.value_grad(z)
    for k in range(int(rounds)):
        cf = linalg.cho_factor(obj.dense_gn(z, block), lower=True)
        d = -linalg.cho_solve(cf, g)
        dec = -0.5 * float(g @ d)
        if dec <= decrement_tol:
            return z, k
        alpha = 1.0
        for _ in range(40):
            Jn, gn = obj.value_grad(z + alpha * d)
            if Jn <= J - 1e-4 * alpha * 2.0 * dec + 1e-15 * abs(J):
                break
            alpha *= 0.5
        else:
            return z, k
        z, J, g = z + alpha * d, Jn, gn
    return z, int(rounds)


def latent_group_rms(z, m_max):
    """RMS of the whitened latents by Fourier group: ``dict(c0=rms of column 0 (m = 0), harmonics=[rms of the (cos, sin) pair of m] for m = 1..m_max)``. ``z``
    is the flat row-major ``(n_r, 1 + 2 m_max)`` latent array of ``alma_gp.FourierField``."""
    L = np.asarray(z, float).reshape(-1, 2 * int(m_max) + 1)
    return dict(c0=float(np.sqrt(np.mean(L[:, 0] ** 2))),
                harmonics=[float(np.sqrt(np.mean(L[:, 1 + 2 * (m - 1) : 3 + 2 * (m - 1)] ** 2))) for m in range(1, int(m_max) + 1)])


def certify(obj, z, *, nuisance=None, block=None, cert=GP_CERT, m_max=None):
    """The GP certificate of the plan's section 4 at ``z`` (whitened latents): a record with the statistics and ``tests`` (booleans), ``certified`` all of
    them. ``nuisance`` (optional) is ``(D, n)`` or a callable returning it: the nuisance decrement at the GP image (``alma_certify.nuisance_decrement`` of a
    ``VirgilObjective`` with the gains and offsets free, evaluated at ``obj.render(z)``); it passes below the same decrement threshold. ``latent_rms`` (pooled) is recorded, not gated; with ``m_max`` the record also has
    ``latent_diagnostics`` (``latent_group_rms``): the pooled rms mixes the data-pulled m = 0 column with prior-shrunk harmonics."""
    z = np.asarray(z, float).ravel()
    J, g = obj.value_grad(z)
    G = obj.dense_gn(z, block)
    try:
        cf = linalg.cho_factor(G, lower=True)
        dec = 0.5 * float(g @ linalg.cho_solve(cf, g))
    except (np.linalg.LinAlgError, linalg.LinAlgError):
        dec = float("inf")  # G = I + A'TA is positive definite; a failed factor is a numerical fault, so the test fails
    H = obj.dense_hessian(z, block)
    eig_min = float(linalg.eigvalsh(H, subset_by_index=[0, 0])[0])
    g_scaled = float(np.max(np.abs(g) / np.sqrt(np.diag(G))))
    rms = float(np.sqrt(np.mean(z**2)))
    Dn, nn = (nuisance() if callable(nuisance) else nuisance) if nuisance is not None else (0.0, 0)
    rec = dict(J=J, chi2=obj.chi2(z), grad_inf=float(np.max(np.abs(g))), grad_scaled=g_scaled, decrement=dec, hessian_eig_min=eig_min, latent_rms=rms, nuisance_decrement=float(Dn),
               n_nuisance=int(nn), n_latent=int(z.size), cert=dict(cert))
    rec["tests"] = dict(
        gradient=g_scaled < cert["grad_scaled"],
        decrement=dec < cert["decrement"],
        hessian_pd=eig_min > 0.0,
        nuisance=bool(Dn < cert["decrement"]) if nn else True,
    )
    if m_max is not None:
        rec["latent_diagnostics"] = latent_group_rms(z, m_max)
    rec["certified"] = bool(all(rec["tests"].values()) and np.isfinite(J))
    return rec


def laplace(obj, z, *, G=None, block=None):
    """The Laplace evidence at ``z`` (the MAP): ``log_z = -1/2 chi2 - 1/2 |z|^2 - 1/2 ln det G`` with its parts, ``n_eff = n - tr G^-1`` (MacKay's number of
    well-determined directions, ``sum s^2 / (1 + s^2)``) and the Cholesky factor ``chol`` of ``G`` (lower) for ``posterior_samples``. The data normaliser
    is constant with the weights fixed and is left out, as is the constant the Toeplitz chi^2 drops: compare cells of one disc and engine."""
    z = np.asarray(z, float).ravel()
    G = obj.dense_gn(z, block) if G is None else G
    L = np.linalg.cholesky(G)  # lower, with the upper triangle zero (scipy 1.18's linalg.cholesky(lower=True) left it unzeroed here, so draws were wrong)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    chi2, z2 = obj.chi2(z), float(z @ z)
    Linv = linalg.solve_triangular(L, np.eye(len(z)), lower=True)
    n_eff = float(len(z) - np.sum(Linv**2))
    return dict(log_z=-0.5 * chi2 - 0.5 * z2 - 0.5 * logdet, chi2=chi2, z2=z2, logdet=logdet, n_eff=n_eff, chol=L)


def posterior_samples(z, chol, n, rng=None):
    """``n`` draws of the latents from ``N(z, G^-1)``, ``G = chol chol'`` (``laplace``'s): ``z + chol'^-1 e`` with ``e`` standard normal. Shape ``(n, len(z))``."""
    rng = rng if hasattr(rng, "standard_normal") else np.random.default_rng(rng)
    e = rng.standard_normal((int(n), len(z)))
    return np.asarray(z, float).ravel()[None, :] + linalg.solve_triangular(chol, e.T, lower=True, trans="T").T


def posterior_bands(obj, samples, fn=None, q=BANDS):
    """Percentiles ``q`` (default 2.5, 16, 50, 84, 97.5) over the draws of ``fn(image)`` (default the image itself, Jy per pixel), shape ``(len(q), ...)``.
    ``fn`` is, e.g., a deprojected radial profile, so the bands are of the quantity shown, not propagated from pixel bands."""
    fn = (lambda img: img) if fn is None else fn
    vals = np.stack([np.asarray(fn(obj.render(s)), float) for s in samples])
    return np.percentile(vals, q, axis=0)
