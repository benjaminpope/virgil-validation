"""Synthetic truth for the IM Lup arms (Track A of ``design/alma_imlup_p3.md``): a smooth, dot-free image observed at the real uv and weights, and the scores of a reconstruction against it.

The truth is a supplied image (the default recipe: the classic-MEM arm's base image blurred to 15 mas, renormalised to 0.25 Jy), so it has no dots by construction. That recipe takes the truth from a candidate arm, which favours that arm in the NRMSE contest: ``alma_imlup_synth.py make`` records the origin in ``synth_make.json`` and ``synth.json`` (``truth_origin``), and an independent truth (the CLEAN model, an analytic ring) is the cross-check: pass criterion 3 on both. The data are its model
visibilities at the real (u, v) and weights with Gaussian noise of variance ``1 / w`` per component (the quoted weights, ``s = 1``) and no gains, offsets or error scales. A reconstruction is
scored by NRMSE of the images smoothed to a fraction of the CLEAN beam, by ``dots_report`` on its base image and by its flux, so a method that makes dots from smooth data shows it.
"""

import hashlib
import pathlib

import numpy as np

from .alma import CHUNK, MPOL, build_problem, dots_report, ft_eps, load_npz, model_chunks, tapered_image
from .alma_start import CRITERIA, GateRefused, truth_source_sha, truth_spec

TRUTH_BLUR_MAS, TRUTH_FLUX_JY = 15.0, 0.25
BEAM_FRACTIONS = (0.5, 1.0)


def truth_image(base, pixel_mas, blur_mas=TRUTH_BLUR_MAS, flux=TRUTH_FLUX_JY):
    """``base`` (Jy/arcsec^2, row 0 North) blurred to ``blur_mas`` (FFT Gaussian, clipped at 0) and scaled to total flux ``flux`` (Jy)."""
    from crosscheck.alma_maxent import convolve

    img = np.maximum(convolve(np.asarray(base, float), pixel_mas, blur_mas), 0.0) if blur_mas else np.maximum(np.asarray(base, float), 0.0)
    return img * flux / (img.sum() * (pixel_mas / 1000.0) ** 2)


def sha256_file(path):
    """sha256 hex of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def exponential_scale(enclosed=0.95):
    """``x = R / R_c`` at which a 2D exponential disk ``exp(-r / R_c)`` holds the fraction ``enclosed`` of its flux: ``1 - (1 + x) exp(-x) = enclosed``, by bisection."""
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if 1 - (1 + mid) * np.exp(-mid) < enclosed else (lo, mid)
    return 0.5 * (lo + hi)


def ring_gap_image(npix, pixel_mas, recipe):
    """The parametric IM Lup ring-and-gap disk of ``CRITERIA['synth']['truths']['ring_gap']`` (Jy/arcsec^2 up to scale, row 0 North, phase-centre cell ``phase_centre_cell(npix)``): an exponential holding ``dust_radius_enclosed_flux``
    of its flux within ``dust_radius_au``, a Gaussian gap (``gap_depth`` at ``gap_r_mas``, FWHM ``gap_fwhm_au``) and a Gaussian ring (``ring_contrast`` at ``ring_r_mas``, FWHM ``ring_fwhm_au``), in the deprojected radius of the disk
    (``inc_deg``, major axis at ``pa_deg`` East of North). Widths convert at ``distance_pc``."""
    from crosscheck.alma_maxent import phase_centre_cell

    r0, c0 = phase_centre_cell(npix)
    rr, cc = np.meshgrid(np.arange(npix), np.arange(npix), indexing="ij")
    north, east = (r0 - rr) * pixel_mas, (c0 - cc) * pixel_mas  # row 0 North, column 0 East
    pa, inc = np.deg2rad(recipe["pa_deg"]), np.deg2rad(recipe["inc_deg"])
    major = east * np.sin(pa) + north * np.cos(pa)
    minor = (east * np.cos(pa) - north * np.sin(pa)) / np.cos(inc)
    r = np.hypot(major, minor)
    mas_per_au = 1000.0 / recipe["distance_pc"]
    g = lambda r_c, fwhm_au: np.exp(-0.5 * ((r - r_c) / (fwhm_au * mas_per_au / (2 * np.sqrt(2 * np.log(2))))) ** 2)  # noqa: E731
    r_c = recipe["dust_radius_au"] * mas_per_au / exponential_scale(recipe["dust_radius_enclosed_flux"])
    return np.exp(-r / r_c) * (1 - recipe["gap_depth"] * g(recipe["gap_r_mas"], recipe["gap_fwhm_au"])) * (1 + recipe["ring_contrast"] * g(recipe["ring_r_mas"], recipe["ring_fwhm_au"]))


def registered_truth(truth_id, *, npix=None, pixel_mas=None, file=None, clean_dir=None):
    """``(truth, source_sha256, spec)`` of a truth registered in ``CRITERIA`` (a development truth is refused), at the registered blur and flux: the parametric ``ring_gap``; ``mpol_export`` from ``file`` (the export.npz, whose
    sha256 must be the registered one; array ``image``); ``clean_model`` from ``clean_dir`` (``model.fits``, registered sha256). ``npix`` and ``pixel_mas`` default to the registered grid and must equal it."""
    syn = CRITERIA["synth"]
    spec = truth_spec(truth_id)
    npix, pixel_mas = npix or syn["npix"], pixel_mas or syn["pixel_mas"]
    if (npix, pixel_mas) != (syn["npix"], syn["pixel_mas"]):
        raise GateRefused(f"registered truths are on the {syn['npix']} x {syn['pixel_mas']} mas grid, not {npix} x {pixel_mas}")
    want = truth_source_sha(spec)
    if spec["kind"] == "parametric":
        base, sha = ring_gap_image(npix, pixel_mas, spec["recipe"]), want
    elif spec["kind"] == "image":
        if file is None:
            raise GateRefused(f"truth {truth_id!r} needs its file (--truth-file)")
        sha = sha256_file(file)
        if sha != want:
            raise GateRefused(f"{file}: sha256 {sha} is not the registered {want}")
        base = np.asarray(np.load(file)["image"], float)
    else:
        from .alma_start import read_clean, regrid

        if clean_dir is None:
            raise GateRefused(f"truth {truth_id!r} needs --clean-dir")
        sha = sha256_file(pathlib.Path(clean_dir) / "model.fits")
        if want is None or sha != want:
            raise GateRefused(f"{clean_dir}/model.fits: sha256 {sha} is not a registered pin ({want}): pin it in CRITERIA before the synth run")
        model, px_s, _, _ = read_clean(clean_dir)
        from crosscheck.alma_maxent import convolve
        from .alma_start import clean_centre

        sb = convolve(model / (px_s / 1000.0) ** 2, px_s, spec["blur_mas"])
        base, _ = regrid(sb, px_s, pixel_mas, npix, clean_centre(model.shape[0]))
    blur = 0.0 if spec["kind"] == "clean" else spec["blur_mas"]  # the CLEAN model was blurred at its own pixel before regridding
    if base.shape != (npix, npix):
        raise GateRefused(f"truth {truth_id!r} is {base.shape}, not {npix} x {npix}")
    return truth_image(base, pixel_mas, blur, syn["flux_jy"]), sha, spec


def model_visibilities(data, truth, pixel_mas, *, chunk_size=CHUNK, eps=1e-12):
    """The model visibilities of ``truth`` (Jy/arcsec^2) at ``data``'s points: virgil's NUFFT on config R's grid, no blur and no nuisances."""
    import jax.numpy as jnp

    truth = np.asarray(truth, float)
    prob = build_problem(data, "R", lam=0.0, npix=truth.shape[0], pixel_mas=pixel_mas, blur_mas=0.0, image_only=True)
    jv = {k: jnp.asarray(v) for k, v in prob.init.items()}
    jv["log_brightness"] = jnp.asarray(np.log(np.maximum(truth, 1e-12 * truth.max())))
    jv["cal.flux"] = jnp.asarray(truth.sum() * (pixel_mas / 1000.0) ** 2)  # softmax normalises the pixels, so cal.flux sets the total
    out = np.zeros(len(data.u), complex)
    with ft_eps(eps):
        for idx, _, m in model_chunks(data, np.ones(len(data.u), bool), prob.scene, jv, prob.nuis, chunk_size):
            out[idx] = m
    return out


def noisy(model, weight, rng):
    """``model`` plus complex Gaussian noise of variance ``1 / weight`` per component."""
    sd = 1.0 / np.sqrt(np.asarray(weight, float))
    return model + sd * (rng.normal(size=len(model)) + 1j * rng.normal(size=len(model)))


def make_data(files, out_dir, truth, pixel_mas, *, seed=0, chunk_size=CHUNK, noise=True, gain=1.0):
    """Write the synthetic ``ddid_NN.npz`` of each of ``files`` (the real ones) to ``out_dir``: the same columns, ``vis`` replaced by ``gain`` times the model of ``truth`` plus noise from the weights (a ddid's
    generator is ``default_rng([seed, ddid])``). Returns the list of paths written."""
    import pathlib

    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for f in files:
        z = dict(np.load(f))
        d = load_npz([z])
        vis = gain * model_visibilities(d, truth, pixel_mas, chunk_size=chunk_size)
        if noise:
            vis = noisy(vis, z["weight"], np.random.default_rng([int(seed), int(z["ddid"])]))
        z.pop("re", None), z.pop("im", None)
        z["vis"] = vis
        path = out_dir / pathlib.Path(f).name
        np.savez(path, **z)
        written.append(path)
    return written


def smooth(image, pixel_mas, beam, fraction):
    """``image`` convolved with the elliptical Gaussian ``beam = (bmaj_mas, bmin_mas, pa_deg)`` scaled by ``fraction``."""
    from crosscheck.alma_maxent import convolve

    return convolve(image, pixel_mas, fraction * beam[0], fraction * beam[1], beam[2])


def score_image(image, truth, pixel_mas, beam, *, fractions=BEAM_FRACTIONS, taper_mas=MPOL["taper_mas"]):
    """The scores of a reconstruction ``image`` (Jy/arcsec^2, rows North first) against ``truth``, as ``dict`` for ``synth.json``:

    - ``nrmse``: ``{fraction: |S(image) - S(truth)| / |S(truth)|}`` with S the smoothing to that fraction of ``beam`` (``(bmaj, bmin)`` mas and PA deg; 0.5 and 1.0 of the CLEAN beam);
    - ``flux_jy``, ``flux_error`` (relative to the truth's flux);
    - ``dots``: ``dots_report`` of the base image against its ``taper_mas`` blur, with ``n_eff_ratio`` and ``base_dead_in_disk_1e4`` copied to the top level, which are the pass block's inputs."""
    image, truth = np.asarray(image, float), np.asarray(truth, float)
    area = (pixel_mas / 1000.0) ** 2
    nrmse = {}
    for f in fractions:
        st = smooth(truth, pixel_mas, beam, f)
        nrmse[f"{f:g}"] = float(np.linalg.norm(smooth(image, pixel_mas, beam, f) - st) / np.linalg.norm(st))
    dots = dots_report(image, tapered_image(image, pixel_mas, taper_mas), pixel_mas, taper_mas=taper_mas)
    flux, flux_t = float(image.sum() * area), float(truth.sum() * area)
    return dict(nrmse=nrmse, flux_jy=flux, truth_flux_jy=flux_t, flux_error=flux / flux_t - 1.0, n_eff_ratio=dots["n_eff_ratio"], base_dead_in_disk_1e4=dots["base_dead_in_disk_1e4"], dots=dots,
                beam_mas_deg=list(beam), pixel_mas=pixel_mas)


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# Injection-recovery for the DSHARP GP multipole fits (plan section 5 of ``dsharp-gp-multipole-plan.md``): truths on IM Lup's sampling, and scores
# measured at the beam in the disc's deprojected polar frame. The angle theta is measured in the disc plane from the major axis (``pa_deg`` East of
# North) towards the minor axis, as in ``ring_gap_image``.

GAP_WIDTHS_BEAMS = (0.5, 1.0, 2.0)
GAP_DEPTHS = (10.0, 100.0)  # the gap floor is 1 / depth of the continuum
ASYM_AMPLITUDE = 0.1  # 2 |c_m| / c_0 of the m = 1 arc and the m = 2 spiral at their centres
HELD_OFFSETS = dict(inc_deg=2.0, pa_deg=2.0, gain_frac=0.05, offset_mas=2.0)  # the held-geometry and held-nuisance arm
COVERAGE_LEVELS = {"68": (16, 84), "95": (2.5, 97.5)}


def _fwhm_sd(fwhm):
    return fwhm / (2 * np.sqrt(2 * np.log(2)))


def disc_coords(npix, pixel_mas, inc_deg, pa_deg):
    """Deprojected radius (mas) and disc-plane angle (rad, from the major axis) of each cell, in ``ring_gap_image``'s layout and convention."""
    from crosscheck.alma_maxent import phase_centre_cell

    r0, c0 = phase_centre_cell(npix)
    rr, cc = np.meshgrid(np.arange(npix), np.arange(npix), indexing="ij")
    north, east = (r0 - rr) * pixel_mas, (c0 - cc) * pixel_mas
    pa, inc = np.deg2rad(pa_deg), np.deg2rad(inc_deg)
    major = east * np.sin(pa) + north * np.cos(pa)
    minor = (east * np.cos(pa) - north * np.sin(pa)) / np.cos(inc)
    return np.hypot(major, minor), np.arctan2(minor, major)


def injection_image(npix, pixel_mas, recipe):
    """An injection truth (Jy/arcsec^2 up to scale, ``ring_gap_image``'s layout) from ``recipe``, every length in mas:

    ``I = exp(-r / r_c_mas) prod_gaps [1 - (1 - 1/depth) G(r; r, fwhm)] prod_rings [1 + contrast G(r; r, fwhm)] prod_modes [1 + amp G(r; r, fwhm) cos(m (theta - phi(r)))]``,

    times ``r < edge_mas`` when ``edge_mas`` is set (a sharp outer edge). ``gaps`` are ``(r_mas, fwhm_mas, depth)``, ``rings`` ``(r_mas, fwhm_mas, contrast)``,
    ``modes`` dicts with ``m``, ``amp``, ``r_mas``, ``fwhm_mas``, ``phase_deg`` and optional ``pitch_deg``: ``phi(r) = phase + ln(r / r_mas) / tan(pitch)`` (a
    logarithmic spiral; a fixed phase without it). At a mode's centre, and with no other mode of the same m, ``2 |c_m| / c_0 = amp``."""
    r, th = disc_coords(npix, pixel_mas, recipe["inc_deg"], recipe["pa_deg"])
    g = lambda rc, fwhm: np.exp(-0.5 * ((r - rc) / _fwhm_sd(fwhm)) ** 2)  # noqa: E731
    img = np.exp(-r / recipe["r_c_mas"])
    for rc, fwhm, depth in recipe.get("gaps", ()):
        img = img * (1 - (1 - 1 / depth) * g(rc, fwhm))
    for rc, fwhm, contrast in recipe.get("rings", ()):
        img = img * (1 + contrast * g(rc, fwhm))
    for md in recipe.get("modes", ()):
        phi = np.deg2rad(md["phase_deg"])
        if md.get("pitch_deg"):
            phi = phi + np.log(np.maximum(r, 1e-9 * md["r_mas"]) / md["r_mas"]) / np.tan(np.deg2rad(md["pitch_deg"]))
        img = img * (1 + md["amp"] * g(md["r_mas"], md["fwhm_mas"]) * np.cos(md["m"] * (th - phi)))
    if recipe.get("edge_mas"):
        img = np.where(r < recipe["edge_mas"], img, 0.0)
    return img


def injection_suite(beam_mas, base=None):
    """The named injection recipes of plan section 5 for a disc whose mean beam is ``beam_mas``, built on IM Lup's registered ``ring_gap`` recipe (``base``;
    geometry, ring, gap radius, exponential scale and outer radius):

    - ``axi_w{0.5,1,2}_d{10,100}``: the ring and one gap of FWHM ½, 1 and 2 beams, 10x and 100x deep;
    - ``asym``: ``axi_w1_d10`` plus a 10 % m = 1 arc on the ring and a 10 % m = 2 logarithmic spiral (pitch 15 deg) centred at 0.6 of the gap radius, interior to the gap;
    - ``null``: ``axi_w1_d10``, to be fitted with m <= 4 (its false m > 0 amplitude is the floor of any real-data claim);
    - ``edge``: ``axi_w1_d10`` cut sharply at the dust radius (the ringing control);
    - ``geo``: ``axi_w1_d10``, to be fitted with the geometry, gains and offsets held off the truth by ``HELD_OFFSETS`` (in ``recipe['held_offsets']``).

    Each recipe carries ``arm`` (the plan's row) and ``gap`` (``(r_mas, fwhm_mas, depth)`` of its gap) for the scores."""
    if base is None:
        from .alma_start import truth_spec

        base = truth_spec("ring_gap")["recipe"]
    mas_per_au = 1000.0 / base["distance_pc"]
    common = dict(inc_deg=base["inc_deg"], pa_deg=base["pa_deg"], r_c_mas=base["dust_radius_au"] * mas_per_au / exponential_scale(base["dust_radius_enclosed_flux"]),
                  rings=[(base["ring_r_mas"], base["ring_fwhm_au"] * mas_per_au, base["ring_contrast"])])
    out = {}
    for w in GAP_WIDTHS_BEAMS:
        for d in GAP_DEPTHS:
            gap = (base["gap_r_mas"], w * beam_mas, d)
            out[f"axi_w{w:g}_d{d:g}"] = dict(common, gaps=[gap], gap=gap, arm="axisymmetric")
    ref = out["axi_w1_d10"]
    modes = [dict(m=1, amp=ASYM_AMPLITUDE, r_mas=base["ring_r_mas"], fwhm_mas=2 * base["ring_fwhm_au"] * mas_per_au, phase_deg=30.0),
             dict(m=2, amp=ASYM_AMPLITUDE, r_mas=0.6 * base["gap_r_mas"], fwhm_mas=0.4 * base["gap_r_mas"], phase_deg=0.0, pitch_deg=15.0)]
    out["asym"] = dict(ref, modes=modes, arm="asymmetric")
    out["null"] = dict(ref, arm="null")
    out["edge"] = dict(ref, edge_mas=base["dust_radius_au"] * mas_per_au, arm="edge")
    out["geo"] = dict(ref, held_offsets=dict(HELD_OFFSETS), arm="geometry")
    return out


def shift_image(image, pixel_mas, east_mas, north_mas):
    """``image`` moved ``east_mas`` East and ``north_mas`` North on the sky (row 0 North, column 0 East), by the Fourier shift theorem (periodic; exact for a band-limited image).
    Used for a per-observation pointing offset, so no visibility sign convention enters."""
    from scipy import ndimage

    spec = ndimage.fourier_shift(np.fft.fft2(np.asarray(image, float)), (-north_mas / pixel_mas, -east_mas / pixel_mas))
    return np.fft.ifft2(spec).real


def perturbed_files(files, out_dir, truth, pixel_mas, *, gains, offsets_mas, seed=0, chunk_size=CHUNK, noise=True):
    """``make_data`` with a per-observation gain and pointing offset in the truth: ddid ``k``'s model is ``gains[k]`` times the visibilities of ``truth``
    moved by ``offsets_mas[k] = (east, north)``. Missing ddids take gain 1 and no offset. The fit then holds the nominal nuisances (the ``geo`` arm)."""
    written = []
    for f in files:
        k = int(np.load(f)["ddid"])
        east, north = offsets_mas.get(k, (0.0, 0.0))
        moved = shift_image(truth, pixel_mas, east, north) if (east or north) else truth
        (path,) = make_data([f], out_dir, moved, pixel_mas, seed=seed, chunk_size=chunk_size, noise=noise, gain=gains.get(k, 1.0))
        written.append(path)
    return written


def disc_polar(image, pixel_mas, inc_deg, pa_deg, r_mas, n_theta=128):
    """``image`` sampled (bilinear) on the deprojected polar grid ``r_mas`` x ``n_theta`` angles from the major axis, shape ``(len(r_mas), n_theta)``."""
    from crosscheck.alma_maxent import phase_centre_cell
    from scipy import ndimage

    image = np.asarray(image, float)
    r0, c0 = phase_centre_cell(image.shape[0])
    th = 2 * np.pi * np.arange(n_theta) / n_theta
    rr, tt = np.meshgrid(np.asarray(r_mas, float), th, indexing="ij")
    major, minor_sky = rr * np.cos(tt), rr * np.sin(tt) * np.cos(np.deg2rad(inc_deg))
    pa = np.deg2rad(pa_deg)
    east, north = major * np.sin(pa) + minor_sky * np.cos(pa), major * np.cos(pa) - minor_sky * np.sin(pa)
    return ndimage.map_coordinates(image, [r0 - north / pixel_mas, c0 - east / pixel_mas], order=1, mode="constant")


def harmonics(polar, m_max):
    """``(amplitude, phase)`` of the azimuthal harmonics m = 1..m_max of each row of ``polar``: ``2 |c_m| / c_0`` (the ``prior-test-readout`` definition) and
    ``phi_m`` with ``c_m = |c_m| exp(-i m phi_m)``, so ``1 + a cos(m (theta - phi))`` reads ``(a, phi)``. Shapes ``(n_r, m_max)``."""
    c = np.fft.rfft(np.asarray(polar, float), axis=1) / polar.shape[1]
    cm = c[:, 1 : m_max + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        amp = 2 * np.abs(cm) / np.abs(c[:, :1])
    return amp, np.mod(-np.angle(cm) / np.arange(1, m_max + 1), 2 * np.pi / np.arange(1, m_max + 1))


def beam_radii(r_max_mas, beam_mas, per_beam=2.0):
    """Radii at ``per_beam`` points per mean beam, from half a step to ``r_max_mas`` (the profile's sampling at beam resolution)."""
    step = beam_mas / per_beam
    return np.arange(0.5 * step, r_max_mas, step)


def beam_polar(image, pixel_mas, beam, geom, r_mas, n_theta=128):
    """``disc_polar`` of ``image`` smoothed to the full ``beam = (bmaj, bmin, pa_deg)``; ``geom = (inc_deg, pa_deg)``."""
    return disc_polar(smooth(np.asarray(image, float), pixel_mas, beam, 1.0), pixel_mas, *geom, r_mas, n_theta)


def gap_measure(r, profile, gap_r_mas, half_window_mas):
    """``(depth, width_mas)`` of the gap nearest ``gap_r_mas`` in ``profile(r)``: the continuum is the straight line between the profile's maxima within
    ``half_window_mas`` inside and outside the gap; depth is continuum / profile at the minimum, and width the full width of the deficit
    ``1 - profile / continuum`` at half its peak (linear interpolation, contiguous). Biased by a neighbouring ring, so compare a recovery with the truth
    measured the same way (``gap_ratios``)."""
    r, p = np.asarray(r, float), np.asarray(profile, float)
    win = np.abs(r - gap_r_mas) <= half_window_mas
    idx = np.flatnonzero(win)
    i_min = idx[np.argmin(p[idx])]
    left, right = idx[idx < i_min], idx[idx > i_min]
    if not len(left) or not len(right):
        return float("nan"), float("nan")
    il, ir = left[np.argmax(p[left])], right[np.argmax(p[right])]
    cont = p[il] + (p[ir] - p[il]) * (r - r[il]) / (r[ir] - r[il])
    d = 1 - p / cont
    half = 0.5 * d[i_min]

    def edge(step):
        i = i_min
        while il < i + step < ir and d[i + step] >= half:
            i += step
        j = i + step
        return r[i] + (r[j] - r[i]) * (d[i] - half) / (d[i] - d[j]) if d[j] < half else r[i]

    return float(cont[i_min] / p[i_min]), float(edge(1) - edge(-1))


def gap_ratios(r, profile, truth_profile, gap_r_mas, half_window_mas):
    """Recovered over true gap depth and width, both measured by ``gap_measure``."""
    (d, w), (dt, wt) = gap_measure(r, profile, gap_r_mas, half_window_mas), gap_measure(r, truth_profile, gap_r_mas, half_window_mas)
    return dict(depth=d, depth_truth=dt, depth_ratio=d / dt, width_mas=w, width_truth_mas=wt, width_ratio=w / wt)


def coverage(truth_profile, bands, levels=COVERAGE_LEVELS):
    """Fraction of ``truth_profile`` points inside each central band: ``bands`` maps a percentile (2.5, 16, 84, 97.5) to a profile over the same radii."""
    t = np.asarray(truth_profile, float)
    return {k: float(np.mean((t >= np.asarray(bands[lo])) & (t <= np.asarray(bands[hi])))) for k, (lo, hi) in levels.items()}


def rank_fraction(errors, pick):
    """Rank of cell ``pick`` by ``errors`` against the truth (1 = closest), divided by the number of cells (``postagb_imaging.py calibrate``'s ``rank_fraction``)."""
    order = np.argsort(np.asarray(errors, float), kind="stable")
    return float((int(np.flatnonzero(order == pick)[0]) + 1) / len(order))


def score_injection(image, truth, pixel_mas, beam, geom, *, r_max_mas, m_max=4, bands=None, gap=None, n_theta=128):
    """The section 5 scores of a reconstruction ``image`` against ``truth`` (both Jy/arcsec^2), at the full ``beam`` in the disc frame ``geom = (inc_deg, pa_deg)``:

    - ``profile_*``: deprojected azimuthal-mean profiles at ``beam_radii``; with ``bands`` (posterior profile percentiles over the same radii, as
      ``coverage`` takes them) also ``profile_residual_sigma`` (``(profile - truth) / sd``, sd half the 16-84 % width; its largest modulus is
      ``profile_residual_max_sigma``) and ``coverage``;
    - ``harmonic_amp`` / ``harmonic_amp_truth``: ``2 |c_m| / c_0`` for m = 1..``m_max`` at each radius, and ``false_amp_max``, the largest
      ``2 |c_m - c_m^truth| / c_0^truth`` where the truth's profile is above 1e-3 of its peak (the null arm's number). A sky-plane beam on an inclined disc
      puts m = 2 into the beam-smoothed truth itself; the complex difference removes it at every phase, where a difference of amplitudes would
      under-read a false pattern anti-aligned with it;
    - ``gap``: ``gap_ratios`` about ``gap = (r_mas, fwhm_mas, depth)``, in a window of three gap widths or two beams, whichever is larger;
    - ``rms_over_peak``: rms of the beam-smoothed difference over the beam-smoothed truth's peak; ``nrmse`` and flux as ``score_image``."""
    bm = float(np.sqrt(beam[0] * beam[1]))
    r = beam_radii(r_max_mas, bm)
    pi, pt = beam_polar(image, pixel_mas, beam, geom, r, n_theta), beam_polar(truth, pixel_mas, beam, geom, r, n_theta)
    prof, prof_t = pi.mean(axis=1), pt.mean(axis=1)
    amp, _ = harmonics(pi, m_max)
    amp_t, _ = harmonics(pt, m_max)
    image, truth = np.asarray(image, float), np.asarray(truth, float)
    si, st = smooth(image, pixel_mas, beam, 1.0), smooth(truth, pixel_mas, beam, 1.0)
    ci, ct = (np.fft.rfft(p, axis=1)[:, : m_max + 1] / p.shape[1] for p in (pi, pt))
    false = 2 * np.abs(ci[:, 1:] - ct[:, 1:]) / np.abs(ct[:, :1])
    bright = (prof_t > 1e-3 * prof_t.max())[:, None]
    nrmse = {}
    for f in BEAM_FRACTIONS:
        sf = smooth(truth, pixel_mas, beam, f)
        nrmse[f"{f:g}"] = float(np.linalg.norm(smooth(image, pixel_mas, beam, f) - sf) / np.linalg.norm(sf))
    out = dict(radii_mas=r.tolist(), profile=prof.tolist(), profile_truth=prof_t.tolist(), harmonic_amp=amp.tolist(), harmonic_amp_truth=amp_t.tolist(),
               false_amp_max=float(np.max(np.where(bright, false, 0.0))), rms_over_peak=float(np.sqrt(np.mean((si - st) ** 2)) / st.max()),
               nrmse=nrmse, flux_error=float(image.sum() / truth.sum() - 1.0))
    if bands is not None:
        sd = 0.5 * (np.asarray(bands[84]) - np.asarray(bands[16]))
        res = (prof - prof_t) / sd
        out |= dict(profile_residual_sigma=res.tolist(), profile_residual_max_sigma=float(np.max(np.abs(res))), coverage=coverage(prof_t, bands))
    if gap is not None:
        out["gap"] = gap_ratios(r, prof, prof_t, gap[0], max(3 * gap[1], 2 * bm))
    return out
