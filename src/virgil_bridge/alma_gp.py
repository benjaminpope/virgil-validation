"""IM Lup as a Gaussian-process image: virgil's ``MultipoleField`` on the MPoL grid, with config R's nuisances.

The brightness is the softmax of a Matern field on a polar grid in the disc frame (``virgil.fields.MultipoleField``, provisional): smooth over
``length_r`` along a radius and ``length_theta * r`` along a ring, so it cannot make chains of dots or isolated dead pixels. Its whitened latents
have a standard-normal prior, which is the regulariser: no taper and no entropy. The geometry is fixed at DSHARP's (Huang et al. 2018, ApJ 869,
L42, "DSHARP II": i = 47.5 deg, PA = 144.5 deg) and the centre at the phase centre. GP imaging of radio interferometer data: Junklewitz et al. 2016
(RESOLVE, A&A 586, A76), Arras et al. 2019 (A&A 627, A134) and 2022 (Nat. Astron. 6, 259); the kernel and its JAX implementation follow Edenhofer et al.
2024 (NIFTy.re, JOSS 9, 6593), as ``virgil.fields``. All five checked on ADS, 2026-10-27.

The problem has the shape of ``alma.build_problem``'s (``scene``, ``nuis``, ``priors``, ``init``, ``terms``, ``model``), so ``alma.run_fit``,
``alma.score`` and ``alma.residual_dirty_images`` take it unchanged. The sites are ``field.latent`` (n_r, n_theta), ``field.sigma`` and the
nuisances' ``cal.*``; the nuisances have no taper (``blur_fwhm_mas=None``), since the field sets the resolution.
"""

import types

import numpy as np

from .alma import CHI2_ENGINES, TOEPLITZ_OFFSET_BOUND_MAS, nuisance_sites, require_blur_fwhm, toeplitz_term

GP = dict(npix=1028, pixel_mas=5.0, r_max_mas=2400.0, n_r=160, n_theta=256, inc_deg=47.5, pa_deg=144.5, nu=1.5, sigma_range=(0.05, 5.0), mean_floor=1e-3)
NODE_PER_LENGTH = 2.0  # the polar grid keeps at least this many nodes per correlation length (radially) when its size is automatic
OUTER_ARCSEC = 1.8  # the flux beyond this radius is reported: the disc is inside it
HELD_SITES = ("cal.gain", "cal.offset", "cal.sigma")


def auto_grid(r_max_mas, length_r, length_theta):
    """``(n_r, n_theta)`` of the polar grid for the wider hyperparameter grid (length_r down to 10 mas, length_theta down to 0.1 rad, r_max beyond 2.4 arcsec): the default 160 x 256 at r_max
    2.4 arcsec (15 mas spacing), scaled with ``r_max_mas``, and never coarser than ``NODE_PER_LENGTH`` nodes per ``length_r`` radially or per ``length_theta`` azimuthally."""
    n_r = max(int(round(GP["n_r"] * r_max_mas / GP["r_max_mas"])), int(np.ceil(NODE_PER_LENGTH * r_max_mas / length_r)))
    n_theta = max(GP["n_theta"], int(np.ceil(2 * np.pi * NODE_PER_LENGTH / length_theta)))
    return n_r, n_theta


def field_scene(npix, pixel_mas, *, r_max_mas=GP["r_max_mas"], inc=GP["inc_deg"], pa=GP["pa_deg"], length_r, length_theta, sigma=1.0, nu=GP["nu"], mean=None,
                mean_floor=GP["mean_floor"]):
    """``scene(values)``: ``Image(MultipoleField(values["field.latent"], ...))`` on the MPoL grid (``alma.grid_scene``'s half-pixel map), the field centred
    on the Image's. ``values["field.sigma"]`` (if present) replaces ``sigma``; the flux is ``cal.flux``. ``mean`` is a template of the image's shape."""
    from virgil import Image
    from virgil.fields import MultipoleField

    shift = -pixel_mas / 2.0

    def scene(values):
        field = MultipoleField(values["field.latent"], image_shape=(npix, npix), r_max_mas=r_max_mas, sigma=values.get("field.sigma", sigma), length_r=length_r,
                               length_theta=length_theta, inc=inc, pa=pa, nu=nu, mean=mean, mean_floor=mean_floor)
        return Image(field, pixel_scale_mas=pixel_mas, dra=shift, ddec=shift, ft="nufft")

    return scene


def _held_class():
    import equinox as eqx

    class HeldSites(eqx.Module):
        """A scalar-chi^2 likelihood term with some sites held: it is called with the fitted values and the held ones, which are not parameters of the fit
        (the nuisances of stage 1). Everything ``virgil.fit`` asks of a term is the wrapped term's."""

        term: object
        held: dict

        def chi2_and_log_norm(self, values):
            return self.term.chi2_and_log_norm({**self.held, **values})

        def derived(self, values):
            return self.term.derived({**self.held, **values})

        @property
        def has_log_norm(self):
            return self.term.has_log_norm

        @property
        def n_data(self):
            return self.term.n_data

        @property
        def chi2_constant(self):
            return self.term.chi2_constant

        @property
        def log_norm_constant(self):
            return self.term.log_norm_constant

        @property
        def loss_constant(self):
            return self.term.loss_constant

    return HeldSites


def build_gp_problem(data, *, length_r, length_theta, npix=GP["npix"], pixel_mas=GP["pixel_mas"], n_r=GP["n_r"], n_theta=GP["n_theta"], r_max_mas=GP["r_max_mas"],
                     inc=GP["inc_deg"], pa=GP["pa_deg"], nu=GP["nu"], mean=None, mean_floor=GP["mean_floor"], sigma=1.0, sigma_range=GP["sigma_range"], ref_obs=0,
                     offset_bound_mas=TOEPLITZ_OFFSET_BOUND_MAS, use=None, mask=None, chi2="toeplitz"):
    """The GP fit problem on ``data`` (``alma.build_problem``'s namespace): free sites ``field.latent`` (standard normal), ``field.sigma`` (log-uniform over
    ``sigma_range``, ``multipole_field_priors``), ``cal.flux`` and the per-observation gains, offsets and per-ddid error scales (``ref_obs`` has gain 1 and offset 0).
    ``length_r`` (mas) and ``length_theta`` (rad) are fixed hyperparameters; ``hold_nuisances`` fixes the nuisances. ``mean`` (an (npix, npix) template, peak > 0) sets the
    field's mean (the log of the template, floored at ``mean_floor`` of its peak). ``chi2`` is ``toeplitz`` (default) or ``direct``; ``use`` and ``mask`` as ``build_problem``."""
    import jax.numpy as jnp
    import numpyro.distributions as dist
    from virgil import CalibrationNuisance
    from virgil.fields import multipole_field_priors

    require_blur_fwhm()

    if chi2 not in CHI2_ENGINES:
        raise ValueError(f"chi2 must be one of {CHI2_ENGINES}, not {chi2!r}")
    use = data if use is None else use
    nuis = CalibrationNuisance(data, ref_obs=ref_obs, alpha=False, blur_fwhm_mas=None)
    scene = field_scene(npix, pixel_mas, r_max_mas=r_max_mas, inc=inc, pa=pa, length_r=length_r, length_theta=length_theta, sigma=sigma, nu=nu, mean=mean, mean_floor=mean_floor)
    m = None if mask is None else np.asarray(mask, bool)
    if chi2 == "toeplitz":
        term, chi2_info = toeplitz_term(use, scene, nuis, npix=npix, pixel_mas=pixel_mas, mask=m, max_offset_mas=float(offset_bound_mas))
    else:
        term, chi2_info = use.term(scene, nuis, mask=m), dict(engine="direct")
    priors, init, bound = nuisance_sites(nuis, data, offset_bound_mas=offset_bound_mas, ref_obs=ref_obs)
    sig = multipole_field_priors(path="field", sigma=sigma_range)["field.sigma"]
    priors = {**priors, "field.latent": dist.Normal(np.zeros((n_r, n_theta)), 1.0), "field.sigma": sig}
    init = {**init, "field.latent": jnp.zeros((n_r, n_theta)), "field.sigma": jnp.asarray(float(np.clip(sigma, *sigma_range)))}
    return types.SimpleNamespace(config="G", npix=npix, pixel_mas=pixel_mas, scene=scene, nuis=nuis, priors=priors, init=init, terms=[term], regs=[], model=lambda **values: scene(values),
                                 length_r=float(length_r), length_theta=float(length_theta), n_r=n_r, n_theta=n_theta, r_max_mas=float(r_max_mas), inc=float(inc), pa=float(pa),
                                 held=False, offset_bound_mas=float(bound.max()), offset_bound_obs=bound, offset_bound_requested=float(offset_bound_mas), chi2_info=chi2_info)


def hold_nuisances(prob, held):
    """``prob`` with the gains, offsets and error scales held at ``held`` (a dict with ``cal.gain``, ``cal.offset`` and ``cal.sigma``, e.g. a previous fit's values): they are no
    parameters, so the fit moves the field, its sigma and the flux. The Toeplitz precompute of ``prob`` is shared, not rebuilt."""
    import jax.numpy as jnp

    missing = [k for k in HELD_SITES if k not in held]
    if missing:
        raise ValueError(f"held nuisances lack {missing}")
    term = _held_class()(prob.terms[0], {k: jnp.asarray(held[k], float) for k in HELD_SITES})
    keep = lambda d: {k: v for k, v in d.items() if not k.startswith("cal.") or k == "cal.flux"}  # noqa: E731
    return types.SimpleNamespace(**{**vars(prob), "terms": [term], "priors": keep(prob.priors), "init": keep(prob.init), "held": True})


def term_loss(term, values):
    """-ln L of a data term at ``values`` up to its constants: 0.5 chi^2 plus the log normalisation, from either engine's own API."""
    import jax.numpy as jnp

    if hasattr(term, "chi2_and_log_norm"):
        chi2, log_norm = term.chi2_and_log_norm(values)
        return 0.5 * chi2 + log_norm
    r, log_norm = term.residuals_and_log_norm(values)
    return 0.5 * jnp.sum(r**2) + log_norm


def eval_seconds(prob, values, repeats=5):
    """Wall seconds of one value-and-gradient evaluation of the data term at ``values`` (compiled once, then the mean of ``repeats``)."""
    import time

    import equinox as eqx
    import jax

    vg = eqx.filter_jit(eqx.filter_value_and_grad(lambda x: term_loss(prob.terms[0], x)))
    v = {k: values[k] for k in prob.init}
    jax.block_until_ready(vg(v))
    t = time.time()
    for _ in range(repeats):
        jax.block_until_ready(vg(v))
    return (time.time() - t) / repeats


def image_of(prob, values):
    """The sky image in Jy/arcsec^2 (rows North first, as ``alma.image_of``) of the fitted ``values``: ``cal.flux`` times the unit-sum brightness over the pixel area."""
    return float(values["cal.flux"]) * np.asarray(prob.scene(values).brightness, float) / (prob.pixel_mas / 1000.0) ** 2


def flux_beyond(image, pixel_mas, radius_arcsec=OUTER_ARCSEC):
    """The flux (Jy) of ``image`` (Jy/arcsec^2) beyond ``radius_arcsec`` of the phase-centre cell."""
    from crosscheck.alma_maxent import phase_centre_cell

    n = image.shape[0]
    r0, c0 = phase_centre_cell(n)
    rr, cc = np.meshgrid(np.arange(n) - r0, np.arange(n) - c0, indexing="ij")
    return float(image[np.hypot(rr, cc) * pixel_mas / 1000.0 > radius_arcsec].sum() * (pixel_mas / 1000.0) ** 2)


def restored_clean(clean_dir, npix=GP["npix"], pixel_mas=GP["pixel_mas"]):
    """``(image, beam, info)``: the restored CLEAN image of ``alma_imlup_clean.py run`` (``image.fits``, Jy/beam) in Jy/arcsec^2 on the ``npix`` x ``pixel_mas`` grid, rows
    North first (``alma_start.regrid``: bilinear and flux-preserving within the field); ``beam`` is ``(bmaj_mas, bmin_mas, pa_deg)`` of its header."""
    import pathlib

    from crosscheck import alma_maxent as cx

    from .alma_start import clean_centre, regrid

    img, _, hdr = cx.read_fits(pathlib.Path(clean_dir) / "image.fits")
    beam = cx.beam_of(hdr)
    if img.shape[0] != img.shape[1] or img.shape[0] % 2 == 0:
        raise ValueError(f"the restored CLEAN image must be odd and square, not {img.shape}")
    px = abs(float(hdr["CDELT1"])) * 3.6e6
    sb = img[::-1] / cx.beam_area_arcsec2(beam[0], beam[1])  # Jy/beam -> Jy/arcsec^2, row 0 North
    out, info = regrid(sb, px, pixel_mas, npix, clean_centre(img.shape[0]))
    return out, beam, dict(info, clean_dir=str(clean_dir), beam_mas_deg=beam, src_pixel_mas=px)


# ---------------------------------------------------------------- the DSHARP multipole GP (Fourier latents)
#
# virgil-paper ``reports/dsharp-gp-multipole-plan.md`` (approved 2026-12-02), WP1. The latents are the real Fourier coefficients of
# orders m <= m_max at each radial node, not an (n_r, n_theta) array with the high orders zeroed (``LowOrderField`` of
# ``scripts/postagb_imaging.py``): about 400-1,240 genuine latents per disc, so the Gauss-Newton matrix is small and dense
# (``alma_gp_fit``). The covariance of the field equals ``LowOrderField``'s at the same cap when sigma_0 = sigma_az
# (``tests/test_alma_gp_fourier.py``).

FOURIER = dict(n_theta=128, nu=1.5, length_theta=1.0, sigma_az=0.3, nodes_per_beam=2.0, floor_noise=0.1, r_max_factor=1.2, min_scale_beams=2.0)
# Per disc: the headline cap m_max and its check arm (Ben, 2026-12-02: HD 163296 at m <= 6, since its 52-55 au crescent keeps only
# 0.74-0.76 of its contrast at m <= 3; the others keep the plan's section 3.2 caps), and the released CLEAN beam (bmaj, bmin; mas) read
# from the FITS headers on 2026-12-02 (plan section 3.2). Keys as ``crosscheck.dsharp.TARGETS``.
GP_DISCS = {
    "imlup": dict(m_max=4, m_check=8, beam_mas=(44.0, 43.5)),
    "hd163296": dict(m_max=6, m_check=12, beam_mas=(47.8, 38.3)),
    "as209": dict(m_max=2, m_check=4, beam_mas=(38.2, 36.2)),
    "hltau_b6": dict(m_max=2, m_check=4, beam_mas=(35.1, 21.8)),
    "rulup": dict(m_max=2, m_check=4, beam_mas=(24.7, 24.4)),
}


def beam_mean_mas(beam_mas):
    """The geometric-mean beam ``sqrt(bmaj * bmin)`` (mas): the unit of the radial lengths and node spacing."""
    return float(np.sqrt(float(beam_mas[0]) * float(beam_mas[1])))


def radial_nodes(r_max_mas, beam_mas, nodes_per_beam=FOURIER["nodes_per_beam"]):
    """``(n_r, r_max)``: radial nodes at ``beam / nodes_per_beam`` spacing (half-beam by default, Ben 2026-12-02) from r = 0, with the grid's outer
    radius rounded up to a whole number of spacings, so the spacing is exactly the stated fraction of the beam."""
    spacing = beam_mean_mas(beam_mas) / float(nodes_per_beam)
    n_r = int(np.ceil(float(r_max_mas) / spacing - 1e-9)) + 1
    return n_r, (n_r - 1) * spacing


def azimuthal_spectrum(m_max, length_theta, nu):
    """Prior variance of orders ``m = 0..m_max`` (unnormalised): the periodic Matérn spectrum virgil documents for ``MultipoleKernel`` and the
    ``MultipoleField`` azimuthal filter, ``S(m) = [1 + (m l)^2 / (2 nu)]^(-nu - 1/2)``, Gaussian ``exp(-(m l)^2 / 2)`` for ``nu`` = inf."""
    import jax.numpy as jnp

    x = (jnp.arange(int(m_max) + 1, dtype=float) * length_theta) ** 2
    return jnp.exp(-0.5 * x) if np.isinf(nu) else (1.0 + x / (2.0 * nu)) ** (-nu - 0.5)


def fourier_scales(m_max, sigma0, sigma_az, length_theta, nu):
    """Standard deviation of each latent column ``[c_0, a_1, b_1, ..., a_M, b_M]`` (the field is ``c_0 + sum_m a_m cos(m theta) + b_m sin(m theta)``
    per radial node, before the radial factor). The orders keep the capped spectrum's shares ``S(m) / P`` with ``P = S(0) + 2 sum_{m>=1} S(m)``, so at
    ``sigma0 = sigma_az = sigma`` the variance per node is ``sigma^2``, as ``LowOrderField``'s; ``sigma0`` scales the radial profile (m = 0) and
    ``sigma_az`` the orders m >= 1."""
    import jax.numpy as jnp

    s = azimuthal_spectrum(m_max, length_theta, nu)
    total = s[0] + 2.0 * jnp.sum(s[1:])
    amp = jnp.sqrt(2.0 * s[1:] / total)
    return jnp.concatenate([jnp.atleast_1d(sigma0 * jnp.sqrt(s[0] / total)), sigma_az * jnp.repeat(amp, 2)])


def fourier_basis(m_max, n_theta):
    """``(2 m_max + 1, n_theta)``: rows ``1, cos(m theta_j), sin(m theta_j)`` at the azimuths ``theta_j = 2 pi j / n_theta`` of ``virgil.fields.polar_interpolate``."""
    theta = 2.0 * np.pi * np.arange(int(n_theta)) / int(n_theta)
    rows = [np.ones_like(theta)]
    for m in range(1, int(m_max) + 1):
        rows += [np.cos(m * theta), np.sin(m * theta)]
    return np.array(rows)


def envelope(r_mas, peak, r_c_mas, gamma, r_soft_mas):
    """The axisymmetric envelope of the field's mean (plan section 3.1; convergence plan section 7.2, G1): a tapered power law
    ``peak (s / r_c)^(-gamma) exp(-(s / r_c)^(2 - gamma))``, with ``s = sqrt(r^2 + r_soft^2)`` so that it is finite at the centre (Lynden-Bell and Pringle 1974's
    self-similar profile, the usual form for discs). ``gamma < 2``."""
    import jax.numpy as jnp

    s = jnp.sqrt(jnp.asarray(r_mas, float) ** 2 + float(r_soft_mas) ** 2) / r_c_mas
    return peak * s ** (-gamma) * jnp.exp(-(s ** (2.0 - gamma)))


def envelope_log_mean(r_nodes_mas, peak, r_c_mas, gamma, floor, *, beam_mas, min_scale_beams=FOURIER["min_scale_beams"]):
    """The field's mean at the radial nodes: ``log(envelope + floor)`` (any units, the same for both; the softmax drops the scale). ``floor`` is
    ``FOURIER['floor_noise']`` (0.1) times the natural-weight image noise (``natural_noise``) in the envelope's units, so the far field cannot dive.
    Guard from post-AGB (``~/data/postagb-diagnosis/meanfit-readout.md``): a fitted mean collapsed to a delta core, so ``r_c`` below
    ``min_scale_beams`` (2) beams is refused."""
    import jax
    import jax.numpy as jnp

    if not isinstance(r_c_mas, jax.core.Tracer) and float(r_c_mas) < min_scale_beams * beam_mean_mas(beam_mas):
        raise ValueError(f"envelope scale radius {float(r_c_mas):.1f} mas is below {min_scale_beams} beams ({min_scale_beams * beam_mean_mas(beam_mas):.1f} mas)")
    r = jnp.asarray(r_nodes_mas, float)
    spacing = float(r[1] - r[0]) if r.size > 1 else 1.0
    return jnp.log(envelope(r, peak, r_c_mas, gamma, 0.5 * spacing) + floor)


def envelope_r_max(peak, r_c_mas, gamma, floor, *, factor=FOURIER["r_max_factor"], r_hi_mas=1e5):
    """``factor`` (1.2) times the radius where the envelope falls to ``floor`` (plan section 3.1): the outer radius of the polar grid. Bisection on the
    envelope's decreasing tail."""
    f = lambda r: float(envelope(r, peak, r_c_mas, gamma, 0.0)) - floor  # noqa: E731
    lo, hi = float(r_c_mas), float(r_hi_mas)
    if f(hi) > 0:
        raise ValueError("the envelope does not reach its floor inside r_hi_mas")
    if f(lo) <= 0:
        lo = 1e-6 * float(r_c_mas)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return factor * 0.5 * (lo + hi)


def natural_noise(weights, beam_area_arcsec2=None):
    """Natural-weight image noise from the weights alone: ``1 / sqrt(sum w)`` Jy/beam for visibilities whose real and imaginary parts each have
    variance ``1 / w`` (each visibility and its Hermitian conjugate are one measurement); in Jy/arcsec^2 when ``beam_area_arcsec2`` is given."""
    w = np.concatenate([np.ravel(x) for x in weights]) if isinstance(weights, (list, tuple)) else np.ravel(weights)
    s = 1.0 / np.sqrt(float(np.sum(w)))
    return s if beam_area_arcsec2 is None else s / float(beam_area_arcsec2)


def _fourier_field_class():
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from virgil.fields import MultipoleField, _radial_factor

    class FourierField(MultipoleField):
        """A ``MultipoleField`` whose latents are Fourier coefficients: ``latent`` has shape ``(n_r, 2 m_max + 1)``, columns ``[c_0, a_1, b_1, ...]``,
        whitened (standard-normal prior). The polar field is ``L_r (latent * scales) B + mean``: ``L_r`` virgil's radial Matérn factor
        (``virgil.fields._radial_factor``, the factor ``MultipoleField`` uses, so the radial covariance is the same function), ``scales`` from
        ``fourier_scales`` (sigma_0 on m = 0, sigma_az on m >= 1), ``B`` the real Fourier rows at ``n_theta`` (128) azimuths and ``mean`` a per-node
        axisymmetric envelope (``envelope_log_mean``). There is no power above ``m_max`` by construction. Everything else (the bilinear map onto the
        pixels, the fade beyond ``r_max_mas``, the geometry, the softmax in ``Image``) is ``MultipoleField``'s; the inherited ``sigma`` is unused (1).
        ``sigma0``, ``sigma_az``, ``length_r`` and ``length_theta`` are array leaves, so one compiled function serves every hyperparameter cell."""

        sigma0: object
        sigma_az: object
        radial_mean: object
        m_max: int = eqx.field(static=True)
        n_theta: int = eqx.field(static=True)

        def __init__(self, latent, image_shape, r_max_mas, *, m_max, sigma0=1.0, sigma_az=FOURIER["sigma_az"], n_theta=FOURIER["n_theta"],
                     radial_mean=None, length_theta=FOURIER["length_theta"], nu=FOURIER["nu"], **kwargs):
            latent = latent if isinstance(latent, jax.Array) else jnp.asarray(latent, float)
            if latent.ndim != 2 or latent.shape[1] != 2 * int(m_max) + 1:
                raise ValueError(f"latent must have shape (n_r, 2 m_max + 1) = (n_r, {2 * int(m_max) + 1}), not {latent.shape}")
            if not 0 <= int(m_max) < int(n_theta) // 2:
                raise ValueError(f"m_max must be in [0, n_theta/2) = [0, {int(n_theta) // 2}), not {m_max}")
            # MultipoleField takes an (n_r, n_theta) array of at least 2 x 2 and converts it with NumPy: give it a placeholder of the radial size, then the latents
            super().__init__(np.zeros((latent.shape[0], 2)), image_shape, r_max_mas, length_theta=length_theta, nu=nu, nu_theta=nu, **kwargs)
            self.latent = latent
            self.m_max, self.n_theta = int(m_max), int(n_theta)
            self.sigma0, self.sigma_az = jnp.asarray(sigma0, float), jnp.asarray(sigma_az, float)
            self.radial_mean = jnp.zeros(latent.shape[0]) if radial_mean is None else jnp.asarray(radial_mean, float)

        def radial_nodes(self):
            return self.r_min_mas + self.spacing * jnp.arange(self.latent.shape[0])

        def coefficients(self):
            """``(n_r, 2 m_max + 1)``: the Fourier coefficients of the log-brightness about the mean, ``L_r (latent * scales)``, with order m scaled by
            ``tanh(r / length_r)^m`` when the grid starts at r = 0: ``MultipoleField``'s documented regularity at the origin (a smooth field has
            ``a_m(r) ~ r^m`` there; only m = 0 survives at r = 0), so the two priors stay one."""
            nodes = self.radial_nodes()
            scales = fourier_scales(self.m_max, self.sigma0, self.sigma_az, self.length_theta, self.nu_theta)
            c = jnp.matmul(_radial_factor(nodes, self.length_r, self.nu), self.latent * scales, precision=jax.lax.Precision.HIGHEST)  # not TF32 on A100
            if self.r_min_mas == 0:
                order = jnp.asarray(np.concatenate([[0], np.repeat(np.arange(1, self.m_max + 1), 2)]))
                c = c * jnp.tanh(nodes / self.length_r)[:, None] ** order[None, :]
            return c

        def polar_values(self):
            basis = jnp.asarray(fourier_basis(self.m_max, self.n_theta))
            return jnp.matmul(self.coefficients(), basis, precision=jax.lax.Precision.HIGHEST) + self.radial_mean[:, None]

        def with_geometry(self, inc, pa, dra, ddec):
            raise NotImplementedError("FourierField's geometry is held (fitted in the m = 0 stage): build a new field")

    return FourierField


def fourier_field(latent, image_shape, r_max_mas, *, m_max, **kwargs):
    """A ``FourierField`` (built on first use, as virgil is imported lazily here)."""
    global FourierField
    if "FourierField" not in globals():
        FourierField = _fourier_field_class()
    return FourierField(latent, image_shape, r_max_mas, m_max=m_max, **kwargs)


def fourier_scene(npix, pixel_mas, *, r_max_mas, m_max, inc, pa, length_r, length_theta=FOURIER["length_theta"], nu=FOURIER["nu"], n_theta=FOURIER["n_theta"],
                  radial_mean=None, dra=0.0, ddec=0.0, ft="nufft"):
    """``scene(values)``: ``Image(FourierField(values["field.latent"], ...), flux=values["cal.flux"] or 1)`` on the MPoL grid (``field_scene``'s half-pixel map). The
    hyperparameters ``field.sigma0``, ``field.sigma_az`` and ``field.length_r`` come from ``values`` when present (array leaves), else ``length_r`` and 1, 0.3."""
    from virgil import Image

    shift = -pixel_mas / 2.0

    def scene(values):
        field = fourier_field(values["field.latent"], (npix, npix), r_max_mas, m_max=m_max, sigma0=values.get("field.sigma0", 1.0),
                              sigma_az=values.get("field.sigma_az", FOURIER["sigma_az"]), n_theta=n_theta, radial_mean=radial_mean,
                              length_r=values.get("field.length_r", length_r), length_theta=length_theta, nu=nu, inc=inc, pa=pa, dra=dra, ddec=ddec)
        return Image(field, pixel_scale_mas=pixel_mas, dra=shift, ddec=shift, ft=ft, flux=values.get("cal.flux", 1.0))

    return scene
