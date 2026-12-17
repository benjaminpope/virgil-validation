"""The DSHARP multipole-field GP driver (WP4 of virgil-paper ``reports/dsharp-gp-multipole-plan.md``, approved 2026-12-02; Ben's decisions of that date apply).

    dsharp_gp.py MODE --disc KEY --data DIR --probe probe.json --out DIR [--stage stage.json] [--held values.npz] [--info info.json] [options]

``--data`` holds ``ddid_NN.npz`` (the vv format), ``--probe`` is ``dsharp_fit.py probe``'s ``probe.json`` (weight rescale, pre-alignment, reference
observation: ``dsharp_fit.prepared_arrays``, so the GP sees the data the MaxEnt fits saw). Everything is Toeplitz chi^2, float64, one disc at a time.

Modes (one line each)
---------------------
``probe``       gate GB: peak memory and seconds per Gauss-Newton product and per dense build at block sizes 1, 4, 8 (``--blocks``), on the headline arm at z = 0.
``pilot``       the certified fit at the central cell (sigma_0 = 1, l_r = 1 beam): certificate, two perturbed restarts, latent rms, t_g, evidence, posterior bands; gate GC.
``cells``       the exact Laplace evidence on the 15 cells (sigma_0 in 0.25, 0.5, 1, 2, 4 x l_r in 1/2, 1, 2 beams, plus the central cell when a custom grid lacks it; every cell cold); ``--heldout`` adds
                the held-out chi^2 of tuning folds 1-3 (the pilot's cross-check, 45 more fits); the pick and whether it sits on the grid's edge ("bound by prior").
``inject``      injection-recovery (plan section 5) through ``alma_synth``'s injection API (PR #316: ``injection_suite``, ``injection_image``, ``make_data``,
                ``perturbed_files``, ``score_injection``): each recipe x seed on the disc's own sampling and rescaled weights, fitted at the central cell
                (``--selector``: all cells, scoring the evidence pick's rank by ``rank_fraction``); scores and gate GD.
``production``  the chosen cell (``--cells-json`` pick, or ``--cell SIGMA0 BEAMS``): certified fit, restarts, evidence, posterior samples, images and bands.

Choices fixed by Ben (2026-12-02): m_max per disc ``alma_gp.GP_DISCS`` (``--arm headline``; ``check`` the doubled arm, ``m0`` the pure profile); radial nodes at half-beam
spacing (``alma_gp.radial_nodes``); nuisances **held** (``--held``: a MaxEnt fit's ``values.npz`` with ``cal.gain``, ``cal.offset``, optionally ``cal.sigma``; absent: virgil's
defaults and a warning); geometry and envelope **held** from ``--stage`` (see below), l_theta pinned at 1 rad, sigma_az at 0.3 (``--sigma-az``). The compiled
objective is built once per (disc, arm, data): ``set_hyper`` changes the cell without a recompile; ``release_memory`` runs between arms and before an
injection's fresh data (the Toeplitz term holds the data as constants, so each injection must build its own).

``stage.json`` (the m = 0 stage's result, held in every mode; ``--stage``): ``inc_deg``, ``pa_deg``, optional ``dra_mas``, ``ddec_mas`` (the disc centre East and North of the
phase centre, mas: the field evaluates at ``pixel offset - dra``; the profiles and the envelope fit are taken about it), ``flux_jy``, optional ``beam_pa_deg``, ``r_max_mas`` (the radial
nodes end here, rounded up to a whole half-beam; absent: where the envelope meets its floor) and ``edge_mas`` (the disc edge: for the ``c0_z2_outside_edge`` diagnostic and, absent an
``r_max_mas``, the range of the envelope fit), and ``envelope = {peak, r_c_mas, gamma, fit_r_max_mas, fit_floor}`` (``alma_gp.envelope``, peak in Jy/arcsec^2). ``dsharp_gp_stage.py`` builds all of this from the released CLEAN
image (the prior mean is that image's own deprojected profile, not a MaxEnt fit's). Absent: geometry from ``GEOMETRY`` (IM Lup, HD 163296: DSHARP
II and the plan's values), the flux from the shortest baselines (``ds.auto_flux``), the envelope fitted (``fit_envelope``) to the deprojected profile of ``--ref-image``
(an ``.npy`` in Jy/arcsec^2, rows North first, e.g. a MaxEnt ``image_base.npy``); with neither, or for a disc without default geometry, the run stops. The m = 0
stage's own geometry *fit* is not in this driver: ``stage.json`` is where its result goes. The resolved stage is written to ``OUT/stage.json``.

Output format (read by WP8, virgil-paper ``make.py --gp KEY=DIR``). Every mode writes ``timing.json`` (wall seconds and device peak bytes per stage) and ``result.json``
(mode, disc, arm, gates, provenance, arguments). Fitting modes write, in ``OUT``:

* ``image.fits``: the MAP image in Jy/arcsec^2 on the 1028^2 x 5 mas grid at the phase centre of ``--info`` (``crosscheck.alma_maxent.write_fits``: row 0 North
  in the array, as ``dsharp_fit.py``'s ``image.fits``); always written, with header keywords ``CERTIFIED`` (T/F: the certificate passed; 9 characters, so a HIERARCH card) and ``RESTARTS`` (T/F: every perturbed restart agrees; the other half of gates GC and GE), so a fit that misses the
  gate keeps its image for inspection. A consumer must require both. ``pilot`` and ``production`` only.
* ``posterior.npz``: Laplace posterior bands of the deprojected profile at beam-half spacing. ``levels`` (2.5, 16, 50, 84, 97.5 percent), ``radii_mas`` (n_r),
  ``profile_map`` (n_r), ``profile_bands`` (5, n_r), Jy/arcsec^2, the azimuthal mean over the disc plane of the (unsmoothed) image about the disc centre in
  ``stage``'s geometry; ``harmonic_amp_map`` (n_r, m_max) and ``harmonic_amp_bands`` (5, n_r, m_max): ``2 |c_m| / c_0``, m = 1..m_max. ``n_samples`` draws
  of ``z ~ N(z*, G^-1)``. (m_max = 0 arms have zero-width harmonic arrays.)
* ``certificate.json``: ``alma_gp_fit.certify``'s record (statistics, ``tests``, ``certified``) plus ``restarts`` (rms of the beam-convolved difference over peak
  for each perturbed start, ``agree`` below 1e-3), ``latent_rms`` (a diagnostic, not gated: pooled rms of the latents) and ``latent_diagnostics`` (rms of the m = 0 column ``c0``, of each harmonic pair m = 1..m_max ``harmonics``, ``z2_over_n_eff``, ``z2_by_block``, ``latent_rms_by_block`` and, with the
  stage's ``edge_mas``, ``c0_z2_inside_edge`` / ``c0_z2_outside_edge``: all reported, none gated; the same blocks are in each ``cells.json`` row).
* ``evidence.json``: ``alma_gp_fit.laplace``'s ``log_z``, ``chi2``, ``z2``, ``logdet``, ``n_eff`` at the fit's cell, and the cell (``sigma0``, ``sigma_az``, ``length_r_mas``,
  ``length_r_beams``).
* ``values.npz``: ``z`` (n_r, 2 m_max + 1), ``g`` (the gradient of the loss at ``z``, flat) and ``diag_G`` (diagonal of the Gauss-Newton ``G``), so the scaled gradient ``max |g| / sqrt(diag_G)`` can be re-evaluated offline, ``sigma0``, ``sigma_az``, ``length_r``, ``radial_mean``, ``r_max_mas``, ``flux_jy``, ``inc``, ``pa``, ``dra_mas``, ``ddec_mas``, ``edge_mas``.
* ``cells.json`` (``cells``): ``cells`` (a row per cell: ``sigma0``, ``length_r_beams``, ``log_z``, ``chi2``, ``n_eff``, ``latent_rms``, ``t_g_s``, ``grad_inf``, ``grad_scaled`` (the certificate's scaled gradient, from the G of the cell's evidence), optional
  ``heldout_chi2`` summed over tuning folds), ``pick`` (index of the largest finite ``log_z``), ``pick_status``, ``pick_converged``, ``central_index``, ``fallback_cell``, ``pick_cell``, ``at_grid_edge`` (axes on which the pick is an extreme: report "bound by
  prior"), ``heldout_pick``; ``cells_z.npz`` holds each cell's MAP latents as ``z_<index>``.
* ``probe.json`` (``probe``): ``peak_bytes`` and seconds at each block size, the dense build's time, the Gauss-Newton product's time, and gate ``GB``
  (peak <= 60 GB at block 4 and a dense build <= 600 s). ``pilot``'s ``result.json`` holds gate ``GC``: certificate, restarts agree, t_g <= 1800 s (latent rms is reported, not gated).
* ``inject.json`` (``inject``) and ``inject/<recipe>_s<seed>.json``: ``score_injection``'s scores per run, the evidence pick and rank when ``--selector``, and gate ``GD``.

Exit codes: 4 when the probe's gate GB or the pilot's GC fails or a production fit is not certified (so an ``afterok`` chain stops), else 0. ``--target`` is an alias of
``--disc`` and ``--time-limit`` of ``--budget-s`` (``dsharp_fit.py``'s names).
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import dsharp_fit as df  # noqa: E402
from crosscheck import dsharp as ds  # noqa: E402

MODES = ("probe", "pilot", "cells", "inject", "production")
ARMS = ("headline", "check", "m0")
SIGMA0_GRID, LENGTH_BEAMS_GRID = (0.25, 0.5, 1.0, 2.0, 4.0), (0.5, 1.0, 2.0)  # final-round plan section 9.3: 15 cells, so neither outcome need land on an edge; the central one is the pilot's
CENTRE = (1.0, 1.0)
GEOMETRY = {"imlup": (47.5, 144.5), "hd163296": (46.7, 133.3)}  # (inc, PA) deg: DSHARP II; the plan's HD 163296 values. Others come from --stage
BOX_MAS = df.BOX_MAS
BLOCKS = (1, 4, 8)
GB = dict(peak_bytes=60e9, block=4, dense_s=600.0)  # gate GB (plan section 7)
GC = dict(t_g_s=1800.0, restart_rel=1e-3)  # gate GC
EDGE_FACTOR, EDGE_SIGMA = 1.2, 3.0  # r_max = 1.2 x the radius where the deprojected CLEAN profile falls to 3 x its own noise rms (final-round plan section 9.3)
GD = dict(resid_sigma=3.0, null_amp=0.02, cover68=(0.5, 0.85), rank_best=3, rank_seeds=2)  # gate GD
LEVELS = (2.5, 16.0, 50.0, 84.0, 97.5)
N_SAMPLES = 200
RESTART_SIGMA = 0.3
HELD_FOLDS = df.TUNING_FOLDS
SEEDS = (0, 1, 2)


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------------- bookkeeping
class Timer:
    """Wall seconds and device peak bytes per stage, written as ``timing.json``."""

    def __init__(self):
        self.rows, self.t0 = {}, time.time()

    def stage(self, name):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.t = time.time()

            def __exit__(self, *exc):
                timer.rows[name] = dict(wall_s=time.time() - self.t, peak_bytes=peak_bytes())

        return _Ctx()

    def write(self, out):
        (out / "timing.json").write_text(json.dumps(df.jsonable(dict(total_s=time.time() - self.t0, stages=self.rows)), indent=1))


def peak_bytes():
    """Peak device memory in use (GPU ``peak_bytes_in_use``; never reset, so a later stage's figure includes the earlier ones'), else the process's peak RSS."""
    try:
        import jax

        stats = jax.devices()[0].memory_stats()
        if stats and "peak_bytes_in_use" in stats:
            return int(stats["peak_bytes_in_use"])
    except Exception:  # noqa: BLE001 - a CPU backend or an old jaxlib has no stats
        pass
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def write_json(path, obj):
    pathlib.Path(path).write_text(json.dumps(df.jsonable(obj), indent=1))


# ---------------------------------------------------------------------------------------------------- the stage: geometry, flux, envelope
def _centre(npix, centre):
    from crosscheck.alma_maxent import phase_centre_cell

    return phase_centre_cell(npix) if centre is None else centre


def field_offsets(npix, pixel_mas, dra_mas, ddec_mas, centre=None):
    """``(dra, ddec)`` to give ``MultipoleField``: it measures them from the array midpoint ``(npix - 1) / 2`` (virgil's ``pixel_offsets``), while the stage's are East and North of
    the phase-centre cell, so add the midpoint's offset from that cell (half a pixel East and North on an even grid)."""
    r0, c0 = _centre(npix, centre)
    return float(dra_mas) + (0.5 * (npix - 1) - c0) * pixel_mas, float(ddec_mas) + (0.5 * (npix - 1) - r0) * pixel_mas


def disc_frame(npix, pixel_mas, inc_deg, pa_deg, dra_mas=0.0, ddec_mas=0.0, centre=None):
    """Deprojected radius (mas) and disc-plane angle (rad, from the major axis) of each cell of the repository's layout (row 0 North, column 0 East), about the
    disc centre ``(dra_mas, ddec_mas)`` East and North of the phase centre (the field's convention: ``MultipoleField`` evaluates at ``pixel offset - dra``).
    ``centre`` is the phase-centre ``(row, column)`` (default ``phase_centre_cell(npix)``)."""
    r0, c0 = _centre(npix, centre)
    rr, cc = np.meshgrid(np.arange(npix), np.arange(npix), indexing="ij")
    north, east = (r0 - rr) * pixel_mas - ddec_mas, (c0 - cc) * pixel_mas - dra_mas
    pa, inc = np.deg2rad(pa_deg), np.deg2rad(inc_deg)
    major = east * np.sin(pa) + north * np.cos(pa)
    minor = (east * np.cos(pa) - north * np.sin(pa)) / np.cos(inc)
    return np.hypot(major, minor), np.arctan2(minor, major)


def polar_sample(image, pixel_mas, inc_deg, pa_deg, r_mas, n_theta=128, dra_mas=0.0, ddec_mas=0.0, centre=None):
    """``image`` (row 0 North) sampled bilinearly on the disc-plane polar grid ``r_mas`` x ``n_theta`` angles from the major axis, about the disc centre
    ``(dra_mas, ddec_mas)`` East and North of the phase centre; shape ``(len(r_mas), n_theta)``."""
    from scipy import ndimage

    image = np.asarray(image, float)
    r0, c0 = _centre(image.shape[0], centre)
    th = 2 * np.pi * np.arange(n_theta) / n_theta
    rr, tt = np.meshgrid(np.asarray(r_mas, float), th, indexing="ij")
    major, minor_sky = rr * np.cos(tt), rr * np.sin(tt) * np.cos(np.deg2rad(inc_deg))
    pa = np.deg2rad(pa_deg)
    east = major * np.sin(pa) + minor_sky * np.cos(pa) + dra_mas
    north = major * np.cos(pa) - minor_sky * np.sin(pa) + ddec_mas
    return ndimage.map_coordinates(image, [r0 - north / pixel_mas, c0 - east / pixel_mas], order=1, mode="constant")


def half_beam_radii(r_max_mas, beam_mas):
    """The profile's radii: every half mean-beam, from a quarter beam to ``r_max_mas``."""
    from virgil_bridge import alma_gp as vg

    step = vg.beam_mean_mas(beam_mas) / 2.0
    return np.arange(0.5 * step, float(r_max_mas), step)


def harmonic_amplitude(polar, m_max):
    """``2 |c_m| / c_0`` for m = 1..``m_max`` of each row of ``polar``; shape ``(n_r, m_max)``."""
    c = np.fft.rfft(np.asarray(polar, float), axis=1) / polar.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * np.abs(c[:, 1 : m_max + 1]) / np.abs(c[:, :1])


def disc_edge(image, pixel_mas, inc_deg, pa_deg, beam_mas, *, dra_mas=0.0, ddec_mas=0.0, centre=None, sigma=EDGE_SIGMA, hold_beams=2.0, noise_from=0.75):
    """``(edge_mas, noise)``: where the deprojected, azimuthally averaged profile of ``image`` (Jy/arcsec^2, about the disc centre) falls to ``sigma`` times *its own* rms: the
    profile is sampled every half-beam out to 0.8 of the image's half-width (less the centre offset), its noise level is the median and robust rms (1.4826 MAD) of the
    outermost ``1 - noise_from`` of those radii (far beyond any disc), and the edge is the first radius past the profile's peak from which it stays below ``median + sigma rms``
    for ``hold_beams``. The pixel rms would be the wrong yardstick: the average over an annulus of many beams reaches well below it, and the outer IM Lup disc does too.
    ``noise`` is ``dict(median, rms, threshold)``."""
    image = np.asarray(image, float)
    limit = 0.8 * 0.5 * image.shape[0] * pixel_mas - float(np.hypot(dra_mas, ddec_mas))
    r = half_beam_radii(limit, beam_mas)
    prof = polar_sample(image, pixel_mas, inc_deg, pa_deg, r, dra_mas=dra_mas, ddec_mas=ddec_mas, centre=centre).mean(axis=1)
    far = prof[int(noise_from * len(r)) :]
    if len(far) < 3:
        raise ValueError(f"only {len(far)} radii in the noise region (need 3): the image is too small for the beam to find a disc edge")
    med = float(np.median(far))
    rms = float(1.4826 * np.median(np.abs(far - med)))
    if not rms > 0.0:
        raise ValueError("the profile has no noise in its outer region (rms 0): not a CLEAN image")
    thr = med + sigma * rms
    hold = max(2, int(round(2.0 * hold_beams)))
    below = prof < thr
    for i in range(int(np.argmax(prof)), int(noise_from * len(r))):
        if below[i : i + hold].all():
            return float(r[max(i - 1, 0)]), dict(median=med, rms=rms, threshold=thr)
    raise ValueError(f"the profile never falls below {sigma:g} x its noise rms ({rms:.3g}) before the noise region: no disc edge")


def pixel_rms(image, pixel_mas, centre=None, outer=0.8):
    """Robust rms (1.4826 MAD about the median) of the pixels beyond ``outer`` of the image's half-width: the CLEAN image's pixel noise (Jy/arcsec^2)."""
    image = np.asarray(image, float)
    r0, c0 = _centre(image.shape[0], centre)
    rr, cc = np.indices(image.shape)
    v = image[(np.hypot(rr - r0, cc - c0) * pixel_mas > outer * 0.5 * image.shape[0] * pixel_mas) & np.isfinite(image)]
    if v.size < 100:
        raise ValueError("too few pixels beyond the disc to estimate the image rms")
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def fit_envelope(image, pixel_mas, inc_deg, pa_deg, beam_mas, *, r_max_mas=None, dra_mas=0.0, ddec_mas=0.0, centre=None, floor=0.0):
    """``(peak, r_c_mas, gamma)`` of ``alma_gp.envelope`` fitted to the deprojected profile of ``image`` (Jy/arcsec^2) about the disc centre ``(dra_mas, ddec_mas)``, by least
    squares in the logarithm over the radii to ``r_max_mas`` (default 0.45 of the image's width). ``r_c`` is bounded below at 2 beams (the guard of plan section 3.1: a mean
    fitted without a bound collapsed to a delta core on post-AGB data) and ``gamma`` in [-1, 1.9].

    ``floor = 0`` (the pilot's fit): the radii where the profile exceeds 1e-3 of its peak, from one start. ``floor > 0`` (the CLEAN-profile mean, plan section 9.3): *all* radii, in
    the model the field uses, ``log(envelope + floor)`` against ``log(max(profile, 0) + floor)``, from nine starts and the best kept; with ``r_max_mas`` the grid's outer radius the
    fit sees the disc's cliff and the floor beyond it, so the mean does not run on past the edge and pin the outer nodes."""
    from scipy.optimize import least_squares

    from virgil_bridge import alma_gp as vg

    beam = vg.beam_mean_mas(beam_mas)
    r_max = float(r_max_mas or 0.45 * image.shape[0] * pixel_mas)
    r = half_beam_radii(r_max, beam_mas)
    prof = polar_sample(image, pixel_mas, inc_deg, pa_deg, r, dra_mas=dra_mas, ddec_mas=ddec_mas, centre=centre).mean(axis=1)
    if floor > 0:
        lp = np.log(np.maximum(prof, 0.0) + floor)
    else:
        keep = prof > 1e-3 * prof.max()
        if keep.sum() < 4:
            raise ValueError("the reference image's profile has fewer than 4 radii above 1e-3 of its peak: no envelope to fit")
        r, lp = r[keep], np.log(prof[keep])

    def resid(p):
        return np.log(np.asarray(vg.envelope(r, np.exp(p[0]), p[1], p[2], 0.5 * beam)) + floor) - lp

    lo, hi = [np.log(prof.max()) - 5.0, 2.0 * beam, -1.0], [np.log(prof.max()) + 5.0, 10.0 * r_max, 1.9]
    starts = [(0.3, 0.5)] if floor <= 0 else [(f, g) for f in (0.15, 0.3, 0.6) for g in (0.0, 0.5, 1.0)]
    best = None
    for frac, gamma0 in starts:
        sol = least_squares(resid, [np.log(prof.max()), np.clip(frac * r_max, 2.0 * beam * 1.01, 10.0 * r_max), gamma0], bounds=(lo, hi))
        best = sol if best is None or sol.cost < best.cost else best
    return float(np.exp(best.x[0])), float(best.x[1]), float(best.x[2])


def mean_excess(profile, radial_mean, nodes_mas, length_r_mas, edge_mas, *, nu=1.5, scale0=1.0):
    """Whitened distance of a log-profile from the prior mean: ``z = L_r^-1 (ln profile - radial_mean - c)`` at the radial nodes, with ``L_r`` the radial Matern factor of the
    field (``virgil.fields._radial_factor``) and ``c`` the median offset inside ``edge_mas`` (the softmax drops a constant). Returns ``z`` (n_r), ``z2_inside`` and
    ``z2_outside`` (sums of ``z^2`` at the nodes inside and beyond the edge) and ``n_outside``. A prior mean that matches the disc gives ``z2_outside`` near zero; a mean
    that runs on beyond the edge pins the outer nodes at several sigma (plan section 9.3). Caveats: it uses the private ``virgil.fields._radial_factor``, so it is a
    self-consistency check of the driver's grid and mean against the field's own prior, not an independent one; and the field's m = 0 latent is ``z = L^-1 d / s_0`` with ``s_0 = fourier_scales(m_max, sigma0, ...)[0]``
    (``0.6 sigma0`` at ``m_max = 4``): pass it as ``scale0`` to report the field's own latent norms (the default 1 whitens with the radial factor alone)."""
    import jax

    jax.config.update("jax_enable_x64", True)  # as the driver's Context: the factor's jitter depends on the working precision
    import jax.numpy as jnp
    from virgil.fields import _radial_factor

    nodes = np.asarray(nodes_mas, float)
    d = np.log(np.maximum(np.asarray(profile, float), 1e-300)) - np.asarray(radial_mean, float)
    inside = nodes <= edge_mas
    d = d - np.median(d[inside])
    L = np.asarray(_radial_factor(jnp.asarray(nodes), float(length_r_mas), nu))
    z = np.linalg.solve(L, d) / float(scale0)
    return dict(z=z, z2_inside=float(np.sum(z[inside] ** 2)), z2_outside=float(np.sum(z[~inside] ** 2)), n_outside=int((~inside).sum()))


def resolve_stage(args, data, beam_mas):
    """The held stage (see the module docstring): geometry, flux and envelope, from ``--stage`` and the defaults. Raises ``SystemExit`` when something cannot be had."""
    st = json.loads(pathlib.Path(args.stage).read_text()) if args.stage else {}
    if "inc_deg" not in st:
        if args.disc not in GEOMETRY:
            raise SystemExit(f"{args.disc}: no default geometry; pass --stage with inc_deg and pa_deg (the m = 0 stage's result)")
        st["inc_deg"], st["pa_deg"] = GEOMETRY[args.disc]
        say(f"warning: no --stage geometry: {args.disc}'s published inc {st['inc_deg']}, PA {st['pa_deg']}")
    st.setdefault("dra_mas", 0.0), st.setdefault("ddec_mas", 0.0), st.setdefault("beam_pa_deg", 0.0)
    if "flux_jy" not in st:
        st["flux_jy"] = ds.auto_flux(np.asarray(data.u), np.asarray(data.v), np.asarray(data.vis), np.asarray(data.weight))
    if "envelope" not in st:
        if not args.ref_image:
            raise SystemExit("no envelope: pass --stage with `envelope` or --ref-image (a Jy/arcsec^2 .npy, rows North first) to fit one")
        ref = np.load(args.ref_image)
        r_fit = st.get("r_max_mas") or (EDGE_FACTOR * st["edge_mas"] if st.get("edge_mas") else None)  # as the stage builder: fit out to the grid's end, in the field's floor model, so the mean does not run on past the disc
        from virgil_bridge import alma_gp as vg

        floor = vg.FOURIER["floor_noise"] * pixel_rms(ref, ds_pixel(args)) if r_fit else 0.0
        peak, r_c, gamma = fit_envelope(ref, ds_pixel(args), st["inc_deg"], st["pa_deg"], beam_mas, r_max_mas=r_fit, dra_mas=st["dra_mas"], ddec_mas=st["ddec_mas"], floor=floor)
        st["envelope"] = dict(peak=peak, r_c_mas=r_c, gamma=gamma, fit_r_max_mas=r_fit, fit_floor=floor, fitted_to=str(args.ref_image))
    return st


def ds_pixel(args):
    t = ds.target(args.disc)
    return args.pixel_mas or t["pixel_mas"]


# ---------------------------------------------------------------------------------------------------- the context: one disc, one arm
class Context:
    """What a disc's runs share: prepared data, held nuisances, the stage and the grid. ``objective()`` builds a ``GPObjective`` (one compile) for ``m_max``."""

    def __init__(self, args, zs=None):
        import jax

        jax.config.update("jax_enable_x64", True)
        import virgil_bridge.alma as va
        from virgil_bridge import alma_gp as vg

        self.args, self.va, self.vg = args, va, vg
        probe = json.loads(pathlib.Path(args.probe).read_text())
        if probe.get("gate", {}).get("G1") is not True:
            raise SystemExit(f"{args.disc}: the probe's gate G1 did not pass: stop and return to Ben")
        if probe["offset_plan"]["drop"]:
            raise SystemExit(f"{args.disc}: the probe's offsets leave the Toeplitz box: the disc is dropped")
        self.probe, self.zs = probe, df.load_arrays(args.data) if zs is None else zs
        self.prepared = df.prepared_arrays(self.zs, probe)
        self.data = va.load_npz(self.prepared)
        spec = vg.GP_DISCS[args.disc]
        self.beam_mas = tuple(spec["beam_mas"])
        self.beam_mean = vg.beam_mean_mas(self.beam_mas)
        t = ds.target(args.disc)
        self.npix, self.pixel_mas = args.npix or t["npix"], ds_pixel(args)
        self.m_max = int(args.m_max) if args.m_max is not None else dict(headline=spec["m_max"], check=spec["m_check"], m0=0)[args.arm]
        self.stage = resolve_stage(args, self.data, self.beam_mas)
        self.ref_obs = int(probe["ref_obs"])
        self.flux = float(self.stage["flux_jy"])
        self.set_grid(self.stage["inc_deg"], self.stage["pa_deg"])
        self.held = self.load_held()
        self.n_compiles = 0

    def set_grid(self, inc, pa):
        """The envelope's floor, outer radius and the radial grid (half-beam nodes). Geometry is held at ``inc``, ``pa`` (the injections' ``geo`` arm moves it)."""
        env, vg = self.stage["envelope"], self.vg
        area = ds.beam_area_arcsec2(*self.beam_mas)
        self.floor = vg.FOURIER["floor_noise"] * vg.natural_noise(np.asarray(self.data.weight), area)
        # the stage's envelope was fitted in a floor model from the CLEAN image's pixel noise; the field uses this one, from the data's weights. They should agree to a factor of a
        # few, else the mean's tail differs from the one the fit assumed (reported in stage.json as ``floor_ratio``, and warned on)
        self.floor_ratio = float(self.floor / env["fit_floor"]) if env.get("fit_floor") else None
        if self.floor_ratio is not None and not 0.5 <= self.floor_ratio <= 2.0:
            print(f"warning: the field's floor ({self.floor:.3g}) is {self.floor_ratio:.2g} x the floor the stage's envelope was fitted with ({env['fit_floor']:.3g}); the mean's tail may not match", flush=True)
        # r_max: the stage's ``r_max_mas`` (the disc edge, from the CLEAN profile) when given, else where the envelope meets its floor (the pilot's rule, which ran the nodes
        # out to 2.58 arcsec on a disc that ends near 1.85 and pinned them at -2 to -3 sigma)
        r_want = float(self.stage["r_max_mas"]) if self.stage.get("r_max_mas") else vg.envelope_r_max(env["peak"], env["r_c_mas"], env["gamma"], self.floor)
        self.dra, self.ddec = float(self.stage["dra_mas"]), float(self.stage["ddec_mas"])  # mutable like inc, pa: ``inject`` zeroes them (its truths sit at the phase centre)
        offset = float(np.hypot(self.dra, self.ddec))
        r_max = min(r_want, 0.5 * self.npix * self.pixel_mas - offset)  # the polar grid must fit on the pixel grid about the disc centre
        self.n_r, self.r_max = vg.radial_nodes(r_max, self.beam_mas)
        nodes = np.linspace(0.0, self.r_max, self.n_r)
        self.radial_mean = np.asarray(vg.envelope_log_mean(nodes, env["peak"], env["r_c_mas"], env["gamma"], self.floor, beam_mas=self.beam_mas))
        self.inc, self.pa = float(inc), float(pa)
        self.nodes = nodes
        self.edge_mas = float(self.stage["edge_mas"]) if self.stage.get("edge_mas") else None

    def load_held(self):
        if not self.args.held:
            say("warning: no --held: nuisances at virgil's defaults (gains 1, offsets 0)")
            return None
        z = np.load(self.args.held)
        return {k: np.asarray(z[k], float) for k in ("cal.gain", "cal.offset", "cal.sigma") if k in z}

    def field(self, m_max=None):
        return dict(npix=self.npix, pixel_mas=self.pixel_mas, r_max_mas=self.r_max, n_r=self.n_r, m_max=self.m_max if m_max is None else int(m_max), inc=self.inc, pa=self.pa,
                    dra=field_offsets(self.npix, self.pixel_mas, self.dra, self.ddec)[0], ddec=field_offsets(self.npix, self.pixel_mas, self.dra, self.ddec)[1],
                    radial_mean=self.radial_mean)

    def hyper(self, sigma0, length_beams):
        return dict(sigma0=float(sigma0), sigma_az=float(self.args.sigma_az), length_r=float(length_beams) * self.beam_mean)

    def objective(self, data=None, mask=None, m_max=None, cell=CENTRE):
        """``(obj, nuis, term)`` for ``data`` (default the prepared data), optionally on the points of ``mask``. One compile of each jitted function per call."""
        from virgil_bridge import alma_gp_fit as gf

        data = self.data if data is None else data
        term, nuis = gf.pixel_problem(data, npix=self.npix, pixel_mas=self.pixel_mas, flux=self.flux, chi2="toeplitz", ref_obs=self.ref_obs, max_offset_mas=BOX_MAS, mask=mask)
        obj = gf.GPObjective(term, nuis, self.field(m_max), self.hyper(*cell), flux=self.flux, held=self.held, block=self.args.block)
        self.n_compiles += 1
        return obj, nuis, term

    def to_jy_arcsec2(self, pixels):
        return np.asarray(pixels, float) / (self.pixel_mas / 1000.0) ** 2

    def beam3(self):
        return (self.beam_mas[0], self.beam_mas[1], float(self.stage["beam_pa_deg"]))


# ---------------------------------------------------------------------------------------------------- fitting
def fit_cell(obj, z0, args):
    """GN-CG-LM in the ``alma_optim.run`` harness, then dense Gauss-Newton steps to the certificate's decrement. Returns ``(z, info)`` with ``t_g_s``."""
    from virgil_bridge import alma_gp_fit as gf
    from virgil_bridge import alma_optim as ao

    t0 = time.time()
    res = ao.run("gn_cg_lm", obj, np.asarray(z0, float).ravel(), budget_s=args.budget_s, max_steps=args.max_steps)
    z, rounds = gf.gn_dense(obj, res.f, rounds=args.dense_rounds, decrement_tol=args.decrement_tol)
    return z, dict(t_g_s=time.time() - t0, stop=res.reason, steps=res.steps, hvps=res.hvps, dense_rounds=rounds, cg_wall_s=res.wall)


def evaluate(obj, z):
    """The evidence at ``z`` (``alma_gp_fit.laplace`` on the dense Gauss-Newton matrix) and the record's numbers; returns ``(record, lap)`` with the Cholesky factor in ``lap``."""
    from virgil_bridge import alma_gp_fit as gf

    lap = gf.laplace(obj, z)
    return {k: float(lap[k]) for k in ("log_z", "chi2", "z2", "logdet", "n_eff")}, lap


def restarts(ctx, obj, z_map, args):
    """Two perturbed starts, z ~ N(0, 0.3^2) (convergence plan 7.3), fitted as the MAP was: the rms of the beam-convolved difference from the MAP image over its peak
    (``agree`` below ``GC['restart_rel']``)."""
    from virgil_bridge import alma_synth

    ref = alma_synth.smooth(ctx.to_jy_arcsec2(obj.render(z_map)), ctx.pixel_mas, ctx.beam3(), 1.0)
    out = []
    for seed in range(int(args.restarts)):
        z0 = RESTART_SIGMA * np.random.default_rng(1000 + seed).standard_normal(obj.n)
        z, info = fit_cell(obj, z0, args)
        img = alma_synth.smooth(ctx.to_jy_arcsec2(obj.render(z)), ctx.pixel_mas, ctx.beam3(), 1.0)
        rel = float(np.sqrt(np.mean((img - ref) ** 2)) / ref.max())
        out.append(dict(seed=seed, rel_rms_over_peak=rel, agree=bool(rel < GC["restart_rel"]), t_g_s=info["t_g_s"], stop=info["stop"]))
    return out


def posterior_products(ctx, obj, z, lap, args):
    """Posterior bands of the deprojected profile and of the harmonic amplitudes (``posterior.npz`` arrays); the draws are ``z* + chol'^-1 e``."""
    from virgil_bridge import alma_gp_fit as gf

    radii = half_beam_radii(ctx.r_max, ctx.beam_mas)
    m = ctx.m_max
    n_r = len(radii)

    def fn(pixels):
        polar = polar_sample(ctx.to_jy_arcsec2(pixels), ctx.pixel_mas, ctx.inc, ctx.pa, radii, dra_mas=ctx.stage["dra_mas"], ddec_mas=ctx.stage["ddec_mas"])
        return np.concatenate([polar.mean(axis=1), harmonic_amplitude(polar, m).ravel()])

    samples = gf.posterior_samples(z, lap["chol"], args.n_samples, rng=args.seed)
    bands = gf.posterior_bands(obj, samples, fn, q=LEVELS)
    best = fn(obj.render(z))
    return dict(levels=np.array(LEVELS), radii_mas=radii, profile_map=best[:n_r], profile_bands=bands[:, :n_r], harmonic_amp_map=best[n_r:].reshape(n_r, m),
                harmonic_amp_bands=bands[:, n_r:].reshape(len(LEVELS), n_r, m), n_samples=np.array(int(args.n_samples)))


def write_products(ctx, obj, z, ev, lap, cert, out, args, *, image=True):
    """The files of the module docstring for one fit. ``image.fits`` (with ``CERTIFIED`` = ``cert['certified']``) whenever ``image``, certified or not."""
    z = np.asarray(z, float).reshape(obj.shape)
    h = obj.hyper
    g = np.asarray(obj.value_grad(z.ravel())[1], float)
    diag_G = np.sum(np.asarray(lap["chol"]) ** 2, axis=1)  # G = chol chol', so diag G is the row sums of squares
    np.savez(out / "values.npz", z=z, g=g, diag_G=diag_G, sigma0=float(h["sigma0"]), sigma_az=float(h["sigma_az"]), length_r=float(h["length_r"]), radial_mean=ctx.radial_mean, r_max_mas=ctx.r_max,
             flux_jy=ctx.flux, inc=ctx.inc, pa=ctx.pa, dra_mas=ctx.stage["dra_mas"], ddec_mas=ctx.stage["ddec_mas"], edge_mas=ctx.edge_mas or np.nan)
    write_json(out / "evidence.json", dict(ev, sigma0=float(h["sigma0"]), sigma_az=float(h["sigma_az"]), length_r_mas=float(h["length_r"]), length_r_beams=float(h["length_r"]) / ctx.beam_mean))
    write_json(out / "certificate.json", cert)
    if image:
        from crosscheck import alma_maxent as cx

        ra = dec = 0.0
        if args.info:
            pc = json.loads(pathlib.Path(args.info).read_text())["phase_centre"]
            ra, dec = pc["ra_deg"], pc["dec_deg"]
        cx.write_fits(out / "image.fits", ctx.to_jy_arcsec2(obj.render(z)), ctx.pixel_mas, ra, dec, OBJECT=ds.target(args.disc)["name"], CERTIFIED=bool(cert["certified"]), RESTARTS=bool(cert.get("restarts")) and all(r["agree"] for r in cert["restarts"]), ORIGIN=f"virgil GP multipole {args.mode} m_max {ctx.m_max}")
    if args.n_samples > 0:
        np.savez(out / "posterior.npz", **posterior_products(ctx, obj, z.ravel(), lap, args))


def latent_blocks(ctx, z, ev):
    """Diagnostics of the whitened latents ``z`` (reported, never gated): ``z2_over_n_eff`` (``|z|^2`` over the Laplace evidence's effective number of constrained latents:
    near 1 when the prior scale fits), ``z2_by_block`` (``|z|^2`` of the m = 0 column ``c0`` and of each harmonic pair), ``latent_rms_by_block`` (``c0``, ``harmonics``: the
    rms of the same blocks) and, with the stage's ``edge_mas``, ``c0_z2_inside_edge`` / ``c0_z2_outside_edge`` / ``c0_n_outside_edge`` (the m = 0 latents' ``|z|^2`` at the radial nodes
    inside and beyond the disc edge: a prior mean that is wrong at the edge pins the outer nodes, plan section 9.3)."""
    L = np.asarray(z, float).reshape(ctx.n_r, 2 * ctx.m_max + 1)
    pairs = [L[:, 1 + 2 * (m - 1) : 3 + 2 * (m - 1)] for m in range(1, ctx.m_max + 1)]
    out = dict(z2_over_n_eff=float(ev["z2"] / ev["n_eff"]) if ev["n_eff"] > 0 else float("nan"),
               z2_by_block=dict(c0=float(np.sum(L[:, 0] ** 2)), harmonics=[float(np.sum(p**2)) for p in pairs]),
               latent_rms_by_block=dict(c0=float(np.sqrt(np.mean(L[:, 0] ** 2))), harmonics=[float(np.sqrt(np.mean(p**2))) for p in pairs]))
    if ctx.edge_mas:
        out_edge = ctx.nodes > ctx.edge_mas
        out.update(c0_z2_inside_edge=float(np.sum(L[~out_edge, 0] ** 2)), c0_z2_outside_edge=float(np.sum(L[out_edge, 0] ** 2)), c0_n_outside_edge=int(out_edge.sum()))
    return out


def certified_fit(ctx, obj, cell, args, tm, tag):
    """Fit at ``cell`` from z = 0 and certify; returns ``(z, info, ev, lap, cert)``."""
    from virgil_bridge import alma_gp_fit as gf

    obj.set_hyper(**ctx.hyper(*cell))
    with tm.stage(f"{tag}_fit"):
        z, info = fit_cell(obj, np.zeros(obj.n), args)
    with tm.stage(f"{tag}_evidence"):
        ev, lap = evaluate(obj, z)
    with tm.stage(f"{tag}_certify"):
        cert = gf.certify(obj, z, m_max=ctx.m_max)
    cert.setdefault("latent_diagnostics", {}).update(latent_blocks(ctx, z, ev))
    cert["fit"] = info
    return z, info, ev, lap, cert


# ---------------------------------------------------------------------------------------------------- modes
def run_probe(ctx, out, tm):
    """Gate GB. ``peak_bytes`` is the process's high-water mark after each block size, ascending, so each includes the smaller ones."""
    import jax.numpy as jnp

    obj, _, _ = ctx.objective()
    z = np.zeros(obj.n)
    rec = dict(n_latent=obj.n, n_r=ctx.n_r, m_max=ctx.m_max, r_max_mas=ctx.r_max, n_vis=int(len(ctx.data.u)), blocks={})
    obj.linearise(z)
    v = np.random.default_rng(0).standard_normal(obj.n)
    obj.hvp(v)  # compile
    t = time.time()
    for _ in range(5):
        obj.hvp(v)
    rec["gn_product_s"] = (time.time() - t) / 5
    for b in sorted({int(b) for b in ctx.args.blocks}):
        b = min(b, obj.n)
        e = jnp.asarray(np.eye(obj.n)[:b])
        np.asarray(obj._gn_rows(jnp.asarray(z), obj.hyper, e))  # compile at this block size
        t = time.time()
        np.asarray(obj._gn_rows(jnp.asarray(z), obj.hyper, e))
        per_block = time.time() - t
        rec["blocks"][str(b)] = dict(block_s=per_block, dense_estimate_s=per_block * int(np.ceil(obj.n / b)), peak_bytes=peak_bytes())
    t = time.time()
    with tm.stage("dense_build"):
        obj.dense_gn(z, block=GB["block"])
    rec["dense_build_s"], rec["dense_block"] = time.time() - t, GB["block"]
    rec["peak_bytes_dense"] = peak_bytes()
    gate = dict(peak=rec["peak_bytes_dense"] <= GB["peak_bytes"], dense=rec["dense_build_s"] <= GB["dense_s"])
    gate["GB"] = all(gate.values())
    rec["gate"], rec["thresholds"] = gate, dict(GB)
    say("GB: " + ", ".join(f"{k} {'PASS' if x else 'FAIL'}" for k, x in gate.items()) + f" (peak {rec['peak_bytes_dense'] / 1e9:.2f} GB, dense {rec['dense_build_s']:.0f} s, product {rec['gn_product_s'] * 1e3:.0f} ms)")
    write_json(out / "probe.json", rec)
    return dict(gate=gate, probe=rec)


def run_pilot(ctx, out, tm):
    """Gate GC: certificate, restarts agree, t_g (latent rms is reported, not gated), at the central cell."""
    obj, _, _ = ctx.objective()
    z, info, ev, lap, cert = certified_fit(ctx, obj, CENTRE, ctx.args, tm, "pilot")
    with tm.stage("restarts"):
        rs = restarts(ctx, obj, z, ctx.args) if ctx.args.restarts else []
    cert["restarts"] = rs
    gate = dict(certificate=bool(cert["certified"]), restarts=bool(rs) and all(r["agree"] for r in rs), t_g=info["t_g_s"] <= GC["t_g_s"])
    gate["GC"] = all(gate.values())
    ld = cert["latent_diagnostics"]
    say("GC: " + ", ".join(f"{k} {'PASS' if x else 'FAIL'}" for k, x in gate.items()) + f" (t_g {info['t_g_s']:.0f} s, latent rms {cert['latent_rms']:.3f} [c0 {ld['c0']:.2f}, harmonics {', '.join(f'{h:.2f}' for h in ld['harmonics'])}; z2/n_eff {ld['z2_over_n_eff']:.2f}; reported, not gated], log Z {ev['log_z']:.2f})")
    with tm.stage("products"):
        write_products(ctx, obj, z, ev, lap, cert, out, ctx.args)
    return dict(gate=gate, evidence=ev, certificate=cert)


def central_fit_cells(ctx, grid, args, tm, mask=None, data=None):
    """Every cell of ``grid`` cold on one objective (one compile). Returns ``(rows, zs)``; each row has the cell, evidence, chi2, latent rms and fit time."""
    obj, _, _ = ctx.objective(data=data, mask=mask)
    rows, zs = [], []
    for i, (s0, lb) in enumerate(grid):
        obj.set_hyper(**ctx.hyper(s0, lb))
        with tm.stage(f"cell{i}"):
            z, info = fit_cell(obj, np.zeros(obj.n), args)
            ev, lap = evaluate(obj, z)
        _, g = obj.value_grad(z)
        g_scaled = float(np.max(np.abs(g) / np.sqrt(np.sum(lap["chol"] ** 2, axis=1))))  # alma_gp_fit.certify's g_s, from the G the evidence just built
        del lap
        rows.append(dict(index=i, sigma0=s0, length_r_beams=lb, latent_rms=float(np.sqrt(np.mean(z**2))), grad_inf=float(np.max(np.abs(g))), grad_scaled=g_scaled, t_g_s=info["t_g_s"], stop=info["stop"], **ev,
                         **latent_blocks(ctx, z, ev)))
        zs.append(z)
        say(f"  cell {i} (sigma0 {s0:g}, l_r {lb:g} beam): log Z {ev['log_z']:.2f}, chi2 {ev['chi2']:.1f}, {info['t_g_s']:.0f} s")
    return rows, zs, obj


def grid_of(args):
    """The cells of ``--sigma0-grid`` x ``--length-grid``, plus the central cell (the fallback image's) at the end when the grid does not hold it."""
    grid = [(s0, lb) for s0 in args.sigma0_grid for lb in args.length_grid]
    return grid if CENTRE in grid else grid + [CENTRE]


def choose_pick(rows, grid):
    """``(index, status)``: the cell of the largest finite ``log_z`` (``"evidence"``), else the central cell (``"fallback_central"``: no cell has a usable evidence)."""
    ok = [i for i, r in enumerate(rows) if np.isfinite(r["log_z"])]
    if ok:
        return max(ok, key=lambda i: rows[i]["log_z"]), "evidence"
    return grid.index(CENTRE), "fallback_central"


def edge_axes(grid_vals, pick):
    """The axes of the pick that sit at an extreme of a grid with more than one value."""
    out = []
    for name, vals, v in (("sigma0", sorted(set(grid_vals[0])), pick[0]), ("length_r", sorted(set(grid_vals[1])), pick[1])):
        if len(vals) > 1 and (v <= vals[0] or v >= vals[-1]):  # <=, >=: a pick outside the grid (the appended central cell) is at its edge too
            out.append(name)
    return out


def heldout_scores(ctx, grid, args, tm):
    """The held-out chi^2 of each cell on tuning folds 1-3 (fold ``j`` out of the others', fold 0 never enters): sum over ``j`` per cell. One objective per fold."""
    from virgil_bridge import alma_gp_fit as gf

    folds, _ = ctx.va.make_folds(ctx.data, k=df.K_FOLDS)
    total, per_fold = np.zeros(len(grid)), {}
    for j in HELD_FOLDS:
        train = np.isin(folds, [f for f in HELD_FOLDS if f != j])
        test_term, _ = gf.pixel_problem(ctx.data, npix=ctx.npix, pixel_mas=ctx.pixel_mas, flux=ctx.flux, chi2="toeplitz", ref_obs=ctx.ref_obs, max_offset_mas=BOX_MAS, mask=folds == j)
        obj, _, _ = ctx.objective(mask=train)
        scores = []
        for i, (s0, lb) in enumerate(grid):
            obj.set_hyper(**ctx.hyper(s0, lb))
            with tm.stage(f"heldout{j}_cell{i}"):
                z, _ = fit_cell(obj, np.zeros(obj.n), args)
            scores.append(float(gf._chi2(test_term, {**obj.held, "pixels": obj.render(z)})))
        per_fold[j] = scores
        total += np.array(scores)
        del obj, test_term
        df.release_memory()
    return total, per_fold, folds


def run_cells(ctx, out, tm):
    from virgil_bridge import alma_gp_fit as gf

    grid = grid_of(ctx.args)  # pick_converged: the certificate's own (scaled) gradient test, strict <, a report not a gate
    rows, zs, obj = central_fit_cells(ctx, grid, ctx.args, tm)
    pick, status = choose_pick(rows, grid)
    res = dict(cells=rows, pick=pick, pick_status=status, pick_converged=bool(rows[pick]["grad_scaled"] < gf.GP_CERT["grad_scaled"]), pick_cell=dict(sigma0=grid[pick][0], length_r_beams=grid[pick][1]),
               central_index=grid.index(CENTRE), fallback_cell=dict(sigma0=CENTRE[0], length_r_beams=CENTRE[1]),
               grid=dict(sigma0=list(ctx.args.sigma0_grid), length_r_beams=list(ctx.args.length_grid)),
               at_grid_edge=edge_axes((list(ctx.args.sigma0_grid), list(ctx.args.length_grid)), grid[pick]), n_compiles=ctx.n_compiles, sigma_az=ctx.args.sigma_az)
    np.savez(out / "cells_z.npz", **{f"z_{i}": z for i, z in enumerate(zs)})
    del obj
    df.release_memory()
    if ctx.args.heldout:
        total, per_fold, _ = heldout_scores(ctx, grid, ctx.args, tm)
        for r, t in zip(rows, total):
            r["heldout_chi2"] = float(t)
        res.update(heldout_pick=int(np.argmin(total)), heldout_by_fold={str(j): v for j, v in per_fold.items()})
    write_json(out / "cells.json", res)
    say(f"evidence pick ({status}): cell {pick} {res['pick_cell']}" +(f", on the grid edge in {res['at_grid_edge']}: bound by prior" if res["at_grid_edge"] else ""))
    return res


def pick_cell(args):
    if args.cell:
        return float(args.cell[0]), float(args.cell[1])
    path = pathlib.Path(args.cells_json or pathlib.Path(args.out) / "cells.json")
    if not path.exists():
        raise SystemExit(f"production needs --cell SIGMA0 BEAMS or a cells.json ({path} does not exist): run `cells` first")
    c = json.loads(path.read_text())["pick_cell"]
    return float(c["sigma0"]), float(c["length_r_beams"])


def run_production(ctx, out, tm):
    cell = pick_cell(ctx.args)
    obj, _, _ = ctx.objective(cell=cell)
    z, info, ev, lap, cert = certified_fit(ctx, obj, cell, ctx.args, tm, "production")
    with tm.stage("restarts"):
        cert["restarts"] = restarts(ctx, obj, z, ctx.args) if ctx.args.restarts else []
    with tm.stage("products"):
        write_products(ctx, obj, z, ev, lap, cert, out, ctx.args)
    ok = bool(cert["certified"]) and bool(cert["restarts"]) and all(r["agree"] for r in cert["restarts"])  # no restart run is not a pass
    say(f"production at sigma0 {cell[0]:g}, l_r {cell[1]:g} beam: certified {cert['certified']}, restarts agree {ok}, log Z {ev['log_z']:.2f}, t_g {info['t_g_s']:.0f} s")
    return dict(cell=dict(sigma0=cell[0], length_r_beams=cell[1]), evidence=ev, certificate=cert, certified=ok, gate=dict(GE=ok))


# ---------------------------------------------------------------------------------------------------- injection-recovery
def synth_api():
    """``virgil_bridge.alma_synth`` with the WP5 injection API (PR #316); a clear stop when the checkout does not have it yet."""
    from virgil_bridge import alma_synth as s

    missing = [n for n in ("injection_suite", "injection_image", "perturbed_files", "score_injection", "beam_polar", "beam_radii", "rank_fraction") if not hasattr(s, n)]
    if missing:
        raise SystemExit(f"alma_synth lacks the injection API ({', '.join(missing)}): PR #316 (WP5) is not in this checkout")
    return s


def injection_nuisances(files_n, seed, offsets):
    """The truth's gains and pointing offsets for the ``geo`` arm: +-5% and +-2 mas (``alma_synth.HELD_OFFSETS``), signs from ``seed``, keyed by ddid."""
    rng = np.random.default_rng([int(seed), 77])
    gains = {k: 1.0 + offsets["gain_frac"] * float(rng.choice([-1.0, 1.0])) for k in range(files_n)}
    shifts = {k: tuple(offsets["offset_mas"] * rng.choice([-1.0, 1.0], size=2)) for k in range(files_n)}
    return gains, shifts


def inject_one(ctx, synth, name, recipe, seed, out, args, tm):
    from virgil_bridge import alma_gp_fit as gf

    area = (ctx.pixel_mas / 1000.0) ** 2
    truth = synth.injection_image(ctx.npix, ctx.pixel_mas, recipe)
    truth = truth * ctx.flux / (truth.sum() * area)  # Jy/arcsec^2 with the disc's flux
    prep = out / "inject" / "prepared"
    prep.mkdir(parents=True, exist_ok=True)
    files = []
    for z in ctx.prepared:  # the rescaled weights the real fit sees; synthetic visibilities are drawn with them
        f = prep / f"ddid_{int(z['ddid']):02d}.npz"
        if not f.exists():
            np.savez(f, **z)
        files.append(f)
    d = out / "inject" / f"{name}_s{seed}"
    held = recipe.get("held_offsets")
    if held:
        gains, shifts = injection_nuisances(max(int(np.load(f)["ddid"]) for f in files) + 1, seed, held)
        synth.perturbed_files(files, d, truth, ctx.pixel_mas, gains=gains, offsets_mas=shifts, seed=seed)
    else:
        synth.make_data(files, d, truth, ctx.pixel_mas, seed=seed)
    data = ctx.va.load_npz(df.load_arrays(d))
    inc0, pa0, held0, dra0, ddec0 = ctx.inc, ctx.pa, ctx.held, ctx.dra, ctx.ddec
    ctx.dra = ctx.ddec = 0.0  # the injected truths are centred on the phase centre; an off-centre polar grid would leak m = 1 power into gate GD's null arm
    ctx.held = None  # the synthetic data has gain 1 and no offset (or the geo arm's own): the real disc's MaxEnt calibration does not apply; the fit holds the nominal defaults
    truth_geom = (recipe["inc_deg"], recipe["pa_deg"])  # scores and bands are in the truth's frame; ctx.inc/pa (the field's) may be deliberately wrong
    ctx.inc, ctx.pa = (recipe["inc_deg"] + (held["inc_deg"] if held else 0.0), recipe["pa_deg"] + (held["pa_deg"] if held else 0.0))
    try:
        grid = grid_of(args) if args.selector else [CENTRE]
        rows, zs, obj = central_fit_cells(ctx, grid, args, tm, data=data)
        centre = grid.index(CENTRE) if CENTRE in grid else 0
        pick = choose_pick(rows, grid)[0] if args.selector else centre
        z = zs[pick]
        obj.set_hyper(**ctx.hyper(*grid[pick]))
        _, lap = evaluate(obj, z)
        beam = ctx.beam3()
        radii = synth.beam_radii(ctx.r_max, ctx.beam_mean)
        samples = gf.posterior_samples(z, lap["chol"], args.n_samples, rng=seed)
        prof = lambda pixels: synth.beam_polar(ctx.to_jy_arcsec2(pixels), ctx.pixel_mas, beam, truth_geom, radii).mean(axis=1)  # noqa: E731
        q = gf.posterior_bands(obj, samples, prof, q=LEVELS)
        bands = {lv: q[i] for i, lv in enumerate(LEVELS)}
        image = ctx.to_jy_arcsec2(obj.render(z))
        score = synth.score_injection(image, truth, ctx.pixel_mas, beam, truth_geom, r_max_mas=ctx.r_max, m_max=ctx.m_max, bands=bands, gap=recipe.get("gap"))
        rec = dict(recipe=name, seed=int(seed), arm=recipe.get("arm"), m_max=ctx.m_max, cell=dict(sigma0=grid[pick][0], length_r_beams=grid[pick][1]), score=score, log_z=rows[pick]["log_z"],
                   t_g_s=rows[pick]["t_g_s"])
        if args.selector:
            errs = []
            for zc, (s0, lb) in zip(zs, grid):
                obj.set_hyper(**ctx.hyper(s0, lb))
                si = synth.score_injection(ctx.to_jy_arcsec2(obj.render(zc)), truth, ctx.pixel_mas, beam, truth_geom, r_max_mas=ctx.r_max, m_max=ctx.m_max)
                errs.append(si["rms_over_peak"])
            rec.update(cell_errors=errs, rank_fraction=synth.rank_fraction(errs, pick), cells=rows)
    finally:
        ctx.inc, ctx.pa, ctx.held, ctx.dra, ctx.ddec = inc0, pa0, held0, dra0, ddec0
    del obj, data
    df.release_memory()
    write_json(out / "inject" / f"{name}_s{seed}.json", rec)
    return rec


def gate_gd(recs):
    """Gate GD from injection records (plan section 7): profile residual below 3 sigma in every run; the null arm's false m > 0 amplitude below 2% in every null run;
    68% coverage within 0.5-0.85 for each recipe (its mean over seeds); and (``--selector`` runs) the evidence pick in the best 3 cells (of the grid fitted) on at
    least 2 of 3 seeds, a seed counting when the pick is in the best 3 for every recipe. A criterion with no record, or the selector with fewer than 3 seeds, is ``None``."""
    sc = lambda r, k: r["score"].get(k)  # noqa: E731
    resid = [sc(r, "profile_residual_max_sigma") for r in recs if sc(r, "profile_residual_max_sigma") is not None]
    nulls = [sc(r, "false_amp_max") for r in recs if r["arm"] == "null"]
    cov = {}
    for r in recs:
        if r["score"].get("coverage"):
            cov.setdefault(r["recipe"], []).append(r["score"]["coverage"]["68"])
    sel = {}
    for r in recs:
        if "rank_fraction" in r:
            n = len(r["cells"])
            sel.setdefault(r["seed"], []).append(r["rank_fraction"] <= GD["rank_best"] / n + 1e-9)
    selector = None if len(sel) < 3 else bool(sum(all(v) for v in sel.values()) >= GD["rank_seeds"])
    g = dict(profile=None if not resid else bool(max(resid) < GD["resid_sigma"]), null=None if not nulls else bool(max(nulls) < GD["null_amp"]),
             coverage=None if not cov else bool(all(GD["cover68"][0] <= float(np.mean(v)) <= GD["cover68"][1] for v in cov.values())), selector=selector)
    g["GD"] = None if any(v is None for v in g.values()) else all(g.values())
    return g


def run_inject(ctx, out, tm):
    synth = synth_api()
    suite = synth.injection_suite(ctx.beam_mean)
    names = ctx.args.recipes or list(suite)
    unknown = [n for n in names if n not in suite]
    if unknown:
        raise SystemExit(f"unknown recipes {unknown}; the suite has {sorted(suite)}")
    recs = []
    for name in names:
        m_max = 4 if suite[name].get("arm") == "null" and ctx.args.m_max is None else None  # the null arm is fitted with m <= 4 whatever the disc's cap
        for seed in ctx.args.seeds:
            old = ctx.m_max
            ctx.m_max = old if m_max is None else m_max
            try:
                recs.append(inject_one(ctx, synth, name, suite[name], seed, out, ctx.args, tm))
            finally:
                ctx.m_max = old
            say(f"  injected {name} seed {seed}: rms/peak {recs[-1]['score']['rms_over_peak']:.4f}")
    gate = gate_gd(recs)
    say("GD: " + ", ".join(f"{k} {v}" for k, v in gate.items()))
    write_json(out / "inject.json", dict(runs=recs, gate=gate))
    return dict(gate=gate, n_runs=len(recs))


RUNNERS = dict(probe=run_probe, pilot=run_pilot, cells=run_cells, inject=run_inject, production=run_production)


# ---------------------------------------------------------------------------------------------------- main
def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=MODES)
    p.add_argument("--disc", "--target", dest="disc", required=True, choices=sorted(set(ds.CAMPAIGN) - {"hltau_b7"}))
    p.add_argument("--data", required=True)
    p.add_argument("--probe", required=True, help="dsharp_fit.py probe's probe.json")
    p.add_argument("--out", required=True)
    p.add_argument("--stage", default=None, help="stage.json: the m = 0 stage's geometry, flux and envelope (module docstring)")
    p.add_argument("--held", default=None, help="values.npz holding cal.gain, cal.offset (cal.sigma): the held nuisances")
    p.add_argument("--info", default=None, help="dsharp_ms_info.py's JSON: the phase centre of image.fits")
    p.add_argument("--ref-image", default=None, help="Jy/arcsec^2 .npy (rows North first) to fit the envelope to when --stage has none")
    p.add_argument("--arm", choices=ARMS, default="headline")
    p.add_argument("--m-max", type=int, default=None, help="override the disc's m_max")
    p.add_argument("--npix", type=int, default=None)
    p.add_argument("--pixel-mas", type=float, default=None)
    p.add_argument("--sigma-az", type=float, default=0.3)
    p.add_argument("--sigma0-grid", type=float, nargs="+", default=list(SIGMA0_GRID))
    p.add_argument("--length-grid", type=float, nargs="+", default=list(LENGTH_BEAMS_GRID), help="l_r grid in mean beams")
    p.add_argument("--cell", type=float, nargs=2, metavar=("SIGMA0", "BEAMS"), default=None, help="production: the cell, instead of --cells-json's pick")
    p.add_argument("--cells-json", default=None)
    p.add_argument("--heldout", action="store_true", help="cells: also the held-out chi^2 of tuning folds 1-3")
    p.add_argument("--recipes", nargs="*", default=None, help="inject: recipe names (default the whole suite)")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--selector", action="store_true", help="inject: fit every cell and score the evidence pick's rank")
    p.add_argument("--restarts", type=int, default=2)
    p.add_argument("--n-samples", type=int, default=N_SAMPLES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--block", type=int, default=4, help="directions per block of a dense build")
    p.add_argument("--blocks", type=int, nargs="+", default=list(BLOCKS), help="probe: the block sizes timed")
    p.add_argument("--budget-s", "--time-limit", type=float, default=3600.0, help="GN-CG-LM wall budget per fit")
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--dense-rounds", type=int, default=20)
    p.add_argument("--decrement-tol", type=float, default=1e-6, help="the dense finish stops below this Gauss-Newton decrement (the certificate's is 1e-5)")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tm = Timer()
    ctx = Context(args)
    write_json(out / "stage.json", dict(ctx.stage, disc=args.disc, m_max=ctx.m_max, n_r=ctx.n_r, r_max_mas=ctx.r_max, floor=ctx.floor, floor_ratio=ctx.floor_ratio, beam_mas=ctx.beam_mas))
    say(f"{args.disc}: mode {args.mode}, arm {args.arm}, m_max {ctx.m_max}, n_r {ctx.n_r} (r_max {ctx.r_max:.0f} mas), {ctx.n_r * (2 * ctx.m_max + 1)} latents, {len(ctx.data.u):,} points")
    res = RUNNERS[args.mode](ctx, out, tm)
    res = dict(dict(mode=args.mode, disc=args.disc, arm=args.arm, m_max=ctx.m_max, n_latent=ctx.n_r * (2 * ctx.m_max + 1), n_compiles=ctx.n_compiles, provenance=df.provenance(), args=vars(args)), **res)
    tm.write(out)
    write_json(out / "result.json", res)
    return res


def exit_code(res):
    gate = res.get("gate", {})
    if (res["mode"] == "probe" and not gate.get("GB")) or (res["mode"] == "pilot" and not gate.get("GC")) or (res["mode"] == "production" and not gate.get("GE")):
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(exit_code(main()))
