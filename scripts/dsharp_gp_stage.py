"""Build the DSHARP GP driver's ``stage.json`` for a disc from its released CLEAN image (final-round plan ``reports/alma-final-round-plan.md`` sections 9.3 and 9.5, PR 6 and V1).

    dsharp_gp_stage.py --out DIR [--disc KEY ...] [--ref-root ~/data/dsharp/ref] [--check-sign]

writes ``DIR/<disc>/stage.json`` for each disc (default all five: IM Lup, HD 163296, AS 209, RU Lup, HL Tau Band 6). The GP's prior mean was the 0542235 MaxEnt fit's tapered power
law, which ran to 2.58 arcsec on a disc that ends near 1.85 and pinned the outer nodes at -2 to -3 sigma; here everything comes from the *released CLEAN image*, which is independent
of our fits:

* ``inc_deg``, ``pa_deg``: the published tables (``GEOMETRY`` below), held, not fitted.
* ``dra_mas``, ``ddec_mas``: the disc centre East and North of the image's phase centre, the centroid of the pixels above half the peak within 0.3 arcsec (figures/dsharp/make.py's
  ``disc_centre``). The sign is the field's: ``MultipoleField`` evaluates at ``pixel offset - dra`` with East to lower column index, so a disc East of the phase centre has ``dra > 0``.
  ``check_sign`` renders the field at z = 0 for the four sign choices and reports which matches the CLEAN image (it must be the stage's own).
* ``edge_mas``: the radius (about the disc centre) where the deprojected, azimuthally averaged profile falls to 3 x *its own* noise rms (``dsharp_gp.disc_edge``);
  ``r_max_mas`` = 1.2 x that, the radius at which the polar nodes end.
* ``envelope``: ``alma_gp.envelope`` fitted to the same deprojected profile out to ``r_max_mas``, in the field's own model ``log(envelope + floor)`` with the floor 0.1 x the
  image noise, or ``--floor DISC=VALUE`` (recorded as ``fit_floor`` / ``fit_floor_source``) (``dsharp_gp.fit_envelope``, peak in Jy/arcsec^2). Fitting only inside the edge leaves a mean that runs on past it: the 20% of nodes between the edge and
  ``r_max`` are then pinned at -2 sigma and below (tested on a toy disc); seeing the cliff and the floor beyond it, the fit does not.
* ``flux_jy`` is left out (the driver takes it from the shortest baselines of the data; ``--clean-flux`` writes the CLEAN image's flux inside the edge instead, a rougher number); the
  CLEAN flux is recorded as ``clean_flux_jy`` either way.
"""

import argparse
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import dsharp_gp as dg  # noqa: E402

# (inc, PA) deg, held: Huang et al. 2018 (DSHARP II, ApJ 869, L42) Table 1 for IM Lup, AS 209, HD 163296, RU Lup; ALMA Partnership 2015 (ApJ 808, L3) for HL Tau. Same values as
# virgil-paper figures/dsharp/make.py ROWS and the plan's section 9.4 table.
GEOMETRY = {
    "imlup": dict(inc_deg=47.5, pa_deg=144.5, source="Huang et al. 2018 (DSHARP II) Table 1"),
    "hd163296": dict(inc_deg=46.7, pa_deg=133.3, source="Huang et al. 2018 (DSHARP II) Table 1"),
    "as209": dict(inc_deg=35.0, pa_deg=85.8, source="Huang et al. 2018 (DSHARP II) Table 1"),
    "rulup": dict(inc_deg=18.8, pa_deg=121.0, source="Huang et al. 2018 (DSHARP II) Table 1"),
    "hltau_b6": dict(inc_deg=46.7, pa_deg=138.0, source="ALMA Partnership et al. 2015 (HL Tau)"),
}
CLEAN_IMAGES = {
    "imlup": "imlup/IMLup_continuum.fits", "hd163296": "hd163296/HD163296_continuum.fits", "as209": "as209/AS209_continuum.fits",
    "rulup": "rulup/RULup_continuum.fits", "hltau_b6": "hltau_b6/HLTau_B6cont_mscale_ap.image.fits",
}
CENTRE_R_MAS, CENTRE_FRAC = 300.0, 0.5  # the disc centre: centroid above half the peak within 0.3 arcsec of the phase centre (make.py)


def read_clean(path):
    """``(image, pixel_mas, centre, beam_mas, beam_pa_deg)``: a released CLEAN FITS in Jy/arcsec^2 with row 0 North, ``centre`` the phase-centre (row, column), 0-based."""
    from astropy.io import fits

    with fits.open(path) as hdul:
        h = hdul[0].header
        data = np.squeeze(np.asarray(hdul[0].data, float))
    if data.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D continuum image, got {data.shape}")
    if not (h["CDELT1"] < 0 < h["CDELT2"]):
        raise ValueError(f"{path}: expected East to the left (CDELT1 < 0) and North up (CDELT2 > 0)")
    if str(h.get("BUNIT", "")).upper() != "JY/BEAM":
        raise ValueError(f"{path}: BUNIT {h.get('BUNIT')!r}, expected Jy/beam")
    bmaj, bmin = 3.6e6 * h["BMAJ"], 3.6e6 * h["BMIN"]  # mas
    arcsec2 = np.pi / (4.0 * np.log(2.0)) * (bmaj / 1e3) * (bmin / 1e3)
    ny = data.shape[0]
    centre = (ny - 1 - (h["CRPIX2"] - 1.0), h["CRPIX1"] - 1.0)  # the row axis is flipped to North first
    return data[::-1] / arcsec2, 3.6e6 * abs(h["CDELT1"]), centre, (bmaj, bmin), float(h.get("BPA", 0.0))


def disc_centre_offset(image, pixel_mas, centre, r_mas=CENTRE_R_MAS, frac=CENTRE_FRAC):
    """``(dra_mas, ddec_mas)``: the centroid of the pixels of ``image`` (row 0 North) above ``frac`` of the peak within ``r_mas`` of the phase centre, East and North of it."""
    rr, cc = np.indices(image.shape)
    r0, c0 = centre
    near = np.hypot(rr - r0, cc - c0) * pixel_mas <= r_mas
    a = np.where(near & np.isfinite(image), image, 0.0)
    w = np.where(a >= frac * a.max(), a, 0.0)
    row, col = float((w * rr).sum() / w.sum()), float((w * cc).sum() / w.sum())
    return (c0 - col) * pixel_mas, (r0 - row) * pixel_mas  # columns run West, rows South


def build_stage(key, image, pixel_mas, centre, beam_mas, beam_pa_deg=0.0, *, geometry=None, source=None, clean_flux=False, floor=None):
    """The disc's stage dict from its CLEAN ``image`` (see the module docstring). ``geometry`` is ``(inc_deg, pa_deg)``, default ``GEOMETRY[key]``. ``floor`` (Jy/arcsec^2,
    default None: 0.1 x the image noise) overrides the envelope fit's floor, e.g. the field's own measured floor."""
    from virgil_bridge import alma_gp as vg

    g = GEOMETRY.get(key, {})
    inc, pa = geometry if geometry else (g["inc_deg"], g["pa_deg"])
    dra, ddec = disc_centre_offset(image, pixel_mas, centre)
    edge, noise = dg.disc_edge(image, pixel_mas, inc, pa, beam_mas, dra_mas=dra, ddec_mas=ddec, centre=centre)
    r_max = dg.EDGE_FACTOR * edge
    floor_source = "given" if floor is not None else "0.1 x pixel rms"
    floor = float(floor) if floor is not None else vg.FOURIER["floor_noise"] * dg.pixel_rms(image, pixel_mas, centre)  # 0.1 x the image noise, in the units of the profile: the driver's floor from the data's weights is of this order
    peak, r_c, gamma = dg.fit_envelope(image, pixel_mas, inc, pa, beam_mas, r_max_mas=r_max, dra_mas=dra, ddec_mas=ddec, centre=centre, floor=floor)
    r_deproj = dg.disc_frame(image.shape[0], pixel_mas, inc, pa, dra, ddec, centre)[0]
    flux = float(np.nansum(np.where(r_deproj <= edge, image, 0.0)) * (pixel_mas / 1e3) ** 2)
    st = dict(disc=key, inc_deg=float(inc), pa_deg=float(pa), dra_mas=float(dra), ddec_mas=float(ddec), beam_pa_deg=float(beam_pa_deg),
              edge_mas=edge, r_max_mas=r_max, envelope=dict(peak=peak, r_c_mas=r_c, gamma=gamma, fit_r_max_mas=r_max, fit_floor=floor, fit_floor_source=floor_source, fitted_to="released CLEAN image profile"),
              clean_flux_jy=flux, profile_noise_jy_arcsec2=noise, beam_mas=[float(beam_mas[0]), float(beam_mas[1])], geometry_source=source or g.get("source", "given"),
              provenance=dict(edge_sigma=dg.EDGE_SIGMA, edge_factor=dg.EDGE_FACTOR, centre_rule=f"centroid above {CENTRE_FRAC} of the peak within {CENTRE_R_MAS:g} mas",
                              offset_convention="dra East, ddec North of the phase centre; the field evaluates at pixel offset - dra"))
    if clean_flux:
        st["flux_jy"] = flux
    vg.beam_mean_mas(beam_mas)  # a bad beam fails here, not in the job
    return st


def render_field(stage, pixel_mas=5.0, npix=514, dra=None, ddec=None):
    """The GP field's image at z = 0 for ``stage`` (the prior mean only: the softmax of the envelope's log mean about the stage's disc centre), Jy/arcsec^2 per cell with row 0 North,
    on ``npix`` x ``npix`` cells of ``pixel_mas`` with the phase centre at ``phase_centre_cell`` (the driver's own layout and field, CPU)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from virgil import Image
    from virgil_bridge import alma_gp as vg

    beam = tuple(stage["beam_mas"])
    env = stage["envelope"]
    r_max = min(stage["r_max_mas"], 0.5 * npix * pixel_mas - float(np.hypot(stage["dra_mas"], stage["ddec_mas"])))
    n_r, r_max = vg.radial_nodes(r_max, beam)
    nodes = np.linspace(0.0, r_max, n_r)
    mean = np.asarray(vg.envelope_log_mean(nodes, env["peak"], env["r_c_mas"], env["gamma"], 1e-4 * env["peak"], beam_mas=beam))
    fdra, fddec = dg.field_offsets(npix, pixel_mas, stage["dra_mas"] if dra is None else dra, stage["ddec_mas"] if ddec is None else ddec)
    fld = vg.fourier_field(np.zeros((n_r, 1)), (npix, npix), r_max, m_max=0, inc=stage["inc_deg"], pa=stage["pa_deg"], length_r=vg.beam_mean_mas(beam), radial_mean=mean,
                           dra=fdra, ddec=fddec)

    pix = np.asarray(Image(fld, pixel_scale_mas=pixel_mas).brightness, float)
    return pix / (pixel_mas / 1e3) ** 2


def sign_check(stage, image, pixel_mas, centre, *, render_pixel_mas=5.0, npix=514):
    """V1 of the plan: does the field's offset convention put the model where the CLEAN image has the disc? Renders the z = 0 field for the four sign choices of
    ``(dra, ddec)`` and correlates each (after the CLEAN beam's blur) with the CLEAN image resampled onto the same grid. Returns the correlations by choice and
    ``ok`` (the stage's own signs correlate best); meaningful when the offset is more than a beam or so."""
    from scipy import ndimage

    from crosscheck.alma_maxent import phase_centre_cell

    r0, c0 = phase_centre_cell(npix)
    rr, cc = np.meshgrid(np.arange(npix), np.arange(npix), indexing="ij")
    north, east = (r0 - rr) * render_pixel_mas, (c0 - cc) * render_pixel_mas
    ref = ndimage.map_coordinates(np.asarray(image, float), [centre[0] - north / pixel_mas, centre[1] - east / pixel_mas], order=1, mode="constant")
    sig = np.array(stage["beam_mas"]).mean() / 2.3548 / render_pixel_mas  # the CLEAN image is already restored with the beam: blur only the model (circular, at the mean beam)
    out = {}
    for name, (sa, sd) in {"+,+": (1, 1), "-,-": (-1, -1), "-,+": (-1, 1), "+,-": (1, -1)}.items():
        mod = ndimage.gaussian_filter(render_field(stage, render_pixel_mas, npix, sa * stage["dra_mas"], sd * stage["ddec_mas"]), sig)
        out[name] = float(np.corrcoef(mod.ravel(), ref.ravel())[0, 1])
    offset = float(np.hypot(stage["dra_mas"], stage["ddec_mas"]))
    beam = float(np.array(stage["beam_mas"]).mean())
    decisive = [abs(stage["dra_mas"]) > beam, abs(stage["ddec_mas"]) > beam]  # an axis under a beam is the same image either way, to noise
    flips = {"-,-": (True, True), "-,+": (True, False), "+,-": (False, True)}  # a flip is tested when it reverses an axis that is decisive
    tested = [k for k, f in flips.items() if any(fi and di for fi, di in zip(f, decisive))]
    ok = bool(all(out["+,+"] > out[k] for k in tested)) if tested else None
    return dict(correlation=out, offset_mas=offset, decisive_axes=dict(dra=decisive[0], ddec=decisive[1]), ok=ok)


def parse_floors(items, discs):
    """``{disc: floor}`` from ``--floor DISC=VALUE`` items (Jy/arcsec^2, positive); an unknown disc or a bad value is an error."""
    out = {}
    for item in items or []:
        key, sep, val = item.partition("=")
        if not sep or key not in discs:
            raise SystemExit(f"--floor wants DISC=VALUE with DISC one of {', '.join(sorted(discs))}: got {item!r}")
        if key in out:
            raise SystemExit(f"--floor given twice for {key}")
        try:
            out[key] = float(val)
        except ValueError:
            raise SystemExit(f"--floor {item!r}: {val!r} is not a number") from None
        if not (math.isfinite(out[key]) and out[key] > 0.0):
            raise SystemExit(f"--floor {item!r}: the floor must be positive and finite")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--disc", nargs="+", default=list(CLEAN_IMAGES), choices=sorted(CLEAN_IMAGES))
    p.add_argument("--ref-root", default=str(pathlib.Path.home() / "data/dsharp/ref"))
    p.add_argument("--clean-flux", action="store_true", help="write the CLEAN flux inside the edge as flux_jy")
    p.add_argument("--floor", nargs="+", default=[], metavar="DISC=VALUE", help="override the envelope fit's floor for a disc, in Jy/arcsec^2 (default 0.1 x the image noise), e.g. --floor hd163296=0.000405 as209=0.000533")
    p.add_argument("--check-sign", action="store_true", help="render the z = 0 field for four sign choices and record which matches the CLEAN image")
    args = p.parse_args(argv)
    out = pathlib.Path(args.out)
    floors = parse_floors(args.floor, CLEAN_IMAGES)
    if unused := set(floors) - set(args.disc):
        raise SystemExit(f"--floor given for {sorted(unused)}, not in --disc")
    for key in args.disc:
        image, px, centre, beam, bpa = read_clean(pathlib.Path(args.ref_root) / CLEAN_IMAGES[key])
        st = build_stage(key, image, px, centre, beam, bpa, clean_flux=args.clean_flux, floor=floors.get(key))
        if args.check_sign:
            st["sign_check"] = sign_check(st, image, px, centre)
        (out / key).mkdir(parents=True, exist_ok=True)
        (out / key / "stage.json").write_text(json.dumps(st, indent=1))
        dg.say(f"{key}: inc {st['inc_deg']}, PA {st['pa_deg']}, centre (E {st['dra_mas']:.1f}, N {st['ddec_mas']:.1f}) mas, edge {st['edge_mas']:.0f} mas, r_max {st['r_max_mas']:.0f} mas, "
               f"envelope peak {st['envelope']['peak']:.3g}, r_c {st['envelope']['r_c_mas']:.0f}, gamma {st['envelope']['gamma']:.2f}" + (f", sign ok {st['sign_check']['ok']}" if args.check_sign else ""))


if __name__ == "__main__":
    main()
