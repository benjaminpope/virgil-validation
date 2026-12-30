"""Options of ``OrbitPipeline``, ``DiskPipeline`` and ``orbit_cells.position_leg`` that no other test sets, through virgil's
public API. Spec, with every limit and its reason: design/trust_specs/tc16d_pipeline_options.md."""

import dataclasses
import json
import math

import jax
import numpy as np
import pytest
from astropy.io import fits
from scipy import special, stats

from crosscheck import orbit_cells_ref as ref
from crosscheck import simulate, sky
from evidence.plugin import record
from virgil import orbit_cells as voc
from virgil import pipeline as vp
from virgil.night_summaries import NightPeak, NightSummary
from virgil.oidata import OIData

pytestmark = pytest.mark.x64

ROOT = ["mathematics"]
UTS = np.array([[-9.925, -20.335], [14.887, 30.502], [44.915, 66.183], [103.306, 43.999]])
T0 = 60000.0
MAS = np.deg2rad(1.0 / 3.6e6)
TIME_TOL = 1e-7  # days: 9 ms, above float64 rounding at MJD 60000 and far below any gap used


# --------------------------------------------------------------------------- files


def binary(dra, ddec, flux):
    def vis(u, v, w):
        return (sky.vis_point(u, v, w) + flux * sky.vis_point(u, v, w, dra, ddec)) / (1 + flux)

    return vis


def write_file(path, frame_mjds, n_tel=3, wavelengths=(2.0e-6, 2.3e-6), vis=None, hours=None, **noise):
    """One OIFITS file with one frame per entry of ``frame_mjds``."""
    hours = np.linspace(-1.0, 1.0, len(frame_mjds)) if hours is None else np.asarray(hours, float)
    noise = {"sigma_v2": 0.01, "sigma_cp_deg": 1.0, **noise}
    simulate.observe(path, vis or binary(3.0, 2.0, 0.2), UTS[:n_tel], hour_angles_h=hours, wavelengths=wavelengths, **noise)
    mjds = np.asarray(frame_mjds, float)
    with fits.open(path, mode="update") as h:
        for name in ("OI_VIS2", "OI_T3"):
            frame = np.rint((h[name].data["MJD"] - 60000.0) * 24).astype(int)  # the writer's frame k is at 60000 + k/24
            h[name].data["MJD"] = mjds[frame]
    return path


def write_moving_file(path, frame_mjds, position, flux, **kw):
    """As ``write_file``, the companion at ``position(mjd)`` (East, North; mas) in each frame."""
    write_file(path, frame_mjds, vis=binary(*position(frame_mjds[0]), flux), **kw)
    for mjd in frame_mjds[1:]:
        other = write_file(path.with_suffix(".frame"), frame_mjds, vis=binary(*position(mjd), flux), **kw)
        with fits.open(path, mode="update") as h, fits.open(other) as g:
            for name in ("OI_VIS2", "OI_T3"):
                rows = h[name].data["MJD"] == mjd
                assert rows.any() and np.array_equal(h[name].data["MJD"], g[name].data["MJD"])
                column = "VIS2DATA" if name == "OI_VIS2" else "T3PHI"
                h[name].data[column][rows] = g[name].data[column][rows]
    return path


def load_nights(paths, tmp_path, name, metadata=None, **settings):
    """``(rows, output)`` of the ``load`` stage."""
    output = tmp_path / name
    vp.OrbitPipeline.from_oifits(paths, metadata, output=output, quicklook_execute=False, **settings).run(through="load")
    return json.loads((output / "stages" / "load" / "report.json").read_text())["nights"], output


def nights_of(rows):
    """Nights in the order reported, each ``[(mjd, n_vis), ...]`` of its datasets in time order."""
    labels = list(dict.fromkeys(r["night"] for r in rows))
    return [sorted((r["mjd"], r["n_vis"]) for r in rows if r["night"] == label) for label in labels]


def check_nights(got, want):
    assert [[n for _, n in night] for night in got] == [[n for _, n in night] for night in want], (got, want)
    error = max(abs(g[0] - w[0]) for gs, ws in zip(got, want) for g, w in zip(gs, ws))
    assert error <= TIME_TOL, (got, want)
    record("max_time_error_days", error)


# n_vis = 3 baselines x 2 channels x frames = 6 x frames


@pytest.mark.validates("virgil.pipeline.OrbitPipeline", roots=ROOT)
def test_a1_gap_days(tmp_path):
    frames = [[0.0], [1.2, 1.21], [10.0, 10.01, 10.02], [20.0, 20.01, 21.2, 21.21]]
    paths = [write_file(tmp_path / f"f{k}.fits", [T0 + t for t in ts]) for k, ts in enumerate(frames)]

    rows, _ = load_nights(paths, tmp_path, "default")
    check_nights(nights_of(rows), [[(T0, 6)], [(T0 + 1.205, 12)], [(T0 + 10.01, 18)], [(T0 + 20.005, 12)], [(T0 + 21.205, 12)]])
    rows, _ = load_nights(paths, tmp_path, "wide", gap_days=2.0)
    check_nights(nights_of(rows), [[(T0, 6), (T0 + 1.205, 12)], [(T0 + 10.01, 18)], [(T0 + 20.605, 24)]])


@pytest.mark.validates("virgil.pipeline.OrbitPipeline", roots=["self-consistency"])
def test_a2_metadata_mjd(tmp_path):
    frames = [[0.0], [2.99, 3.01], [5.99, 6.0, 6.01]]
    paths = [write_file(tmp_path / f"f{k}.fits", [T0 + t for t in ts]) for k, ts in enumerate(frames)]

    rows, _ = load_nights(paths, tmp_path, "file_times")
    check_nights(nights_of(rows), [[(T0, 6)], [(T0 + 3, 12)], [(T0 + 6, 18)]])
    rows, _ = load_nights(paths, tmp_path, "given", metadata={paths[1].name: {"mjd": T0 + 20}})
    check_nights(nights_of(rows), [[(T0, 6)], [(T0 + 6, 18)], [(T0 + 20, 12)]])


@pytest.mark.validates("virgil.pipeline.OrbitPipeline", roots=["self-consistency"])
def test_a3_metadata_epoch_and_exclude(tmp_path):
    frames = [[0.0], [3.0, 3.01, 4.5, 4.51, 4.52, 4.53, 4.54], [6.0, 6.01, 6.02], [9.0, 9.01, 9.02, 9.03]]
    paths = [write_file(tmp_path / f"f{k}.fits", [T0 + t for t in ts]) for k, ts in enumerate(frames)]
    blocks = [frames[0], frames[1][:2], frames[1][2:], frames[2], frames[3]]  # the second file holds two nights
    a, b1, b2, c, d = [(T0 + float(np.mean(ts)), 6 * len(ts)) for ts in blocks]
    metadata = {paths[0].name: {"epoch": "first"}, str(paths[2]): {"epoch": "first"}}  # by name and by path

    rows, _ = load_nights(paths, tmp_path, "labelled", metadata=metadata)
    assert [r["night"] for r in rows if r["n_vis"] in (a[1], c[1])] == ["first", "first"], rows
    assert len({r["night"] for r in rows}) == 4, rows
    check_nights(sorted(nights_of(rows)), [[a, c], [b1], [b2], [d]])

    third = next(r["dataset"] for r in rows if r["n_vis"] == c[1])
    cases = {
        "file": (paths[1].name, [[a, c], [d]]),
        "night": ("first", [[b1], [b2], [d]]),
        "dataset": (third, [[a], [b1], [b2], [d]]),
    }
    for name, (key, want) in cases.items():
        exclude = {key: f"reason for the {name}"}
        rows, output = load_nights(paths, tmp_path, name, metadata=metadata, exclude=exclude)
        check_nights(sorted(nights_of(rows)), want)
        assert json.loads((output / "run.json").read_text())["config"]["exclude"] == exclude


@pytest.mark.validates("virgil.pipeline.OrbitPipeline", roots=ROOT, headline="p_min_rel_err")
def test_a4_period_window_default(tmp_path):
    """``p_max``, and ``p_min`` with the median separation (not the largest) and the longest night (not a typical one)."""
    centres = [0.0, 3.1, 7.4, 10.0]
    night_hours = [[-2.0, 0.0, 2.0], [-3.0, 0.0, 3.0], [-2.0, 0.0, 2.0], [-2.0, 0.0, 2.0]]  # the second night is longer
    orbit = (13.0, 1.0, 0.15, 50.0, 30.0, 20.0, 7.5)  # as TRUTH below; the companion moves within a night too
    wavelengths = np.linspace(1.9e-6, 2.3e-6, 4)
    rng = np.random.default_rng(1604)
    paths, finest, seps = [], [], []

    def position(mjd):
        east, north = ref.sky_state(np.array([mjd - T0]), *orbit)[:2]
        return float(east[0]), float(north[0])

    for k, (t, hours) in enumerate(zip(centres, night_hours)):
        seps.append(math.hypot(*position(T0 + t)))
        path = write_moving_file(
            tmp_path / f"n{k}.fits", [T0 + t + h / 24 for h in hours], position, 0.2, n_tel=4, wavelengths=wavelengths,
            hours=hours, sigma_v2=0.005, sigma_cp_deg=0.3, rng=rng,
        )
        paths.append(path)
        with fits.open(path) as h:
            d = h["OI_VIS2"].data
            baseline = np.hypot(d["UCOORD"], d["VCOORD"]).max()
            finest.append(float(np.min(h["OI_WAVELENGTH"].data["EFF_WAVE"])) / baseline / MAS)
    lengths = [(max(hours) - min(hours)) / 24 for hours in night_hours]

    def window(field, night):
        return ref.period_window_bounds(centres, field, night, resolution=min(finest))

    p_min, p_max = window(np.median(seps), max(lengths))

    pipe = vp.OrbitPipeline.from_oifits(
        paths, output=tmp_path / "run", a_range=(3.0, 9.0), ecc_max=0.3, max_grid=41, n_peaks=2, primary_diam=None,
        vis_amp=False, flip_flux=False, n_candidates=8, n_refine=2, max_steps=60, n_is=100, quicklook_execute=False,
    )
    assert pipe.run(through="search").status == "partial"
    search = tmp_path / "run" / "stages" / "search"
    assert (search / "report.json").exists()
    found = json.loads((search / "aliases.json").read_text())
    got = found["p_range"]
    best = max((band for band in found["bands"] if band["log_z"] is not None), key=lambda band: band["log_z"])
    assert record("period_rel_err", abs(best["period"] / orbit[0] - 1)) <= 0.01, best

    largest = window(max(seps), max(lengths))[0]
    typical = window(np.median(seps), np.median(lengths))[0]
    record("p_min_rel_err", abs(got[0] / p_min - 1))
    record("p_max_rel_err", abs(got[1] / p_max - 1))
    record("p_min_rel_err_largest_separation", abs(got[0] / largest - 1))
    record("p_min_rel_err_typical_night", abs(got[0] / typical - 1))
    assert abs(got[1] / p_max - 1) <= 1e-9, (got, p_max)
    assert abs(got[0] / p_min - 1) <= 0.02, (got, p_min)
    assert abs(got[0] / largest - 1) > 0.02 and abs(got[0] / typical - 1) > 0.02, (got, largest, typical)


# --------------------------------------------------------------------------- DiskPipeline


@pytest.mark.validates("virgil.pipeline.DiskPipeline", roots=["self-consistency"])
def test_b1_default_model(tmp_path):
    data = OIData(str(write_file(tmp_path / "d.fits", [T0])))
    pipe = vp.DiskPipeline(data, output=tmp_path / "run")
    assert pipe.model == "gp", pipe
    assert pipe.error_mode == "rescale"
    assert vp.DiskPipeline(data, "rings", output=tmp_path / "rings").error_mode == "quoted"
    for name in ("disk", "GP", ""):
        with pytest.raises(ValueError):
            vp.DiskPipeline(data, name, output=tmp_path / "bad")


def ring_and_star(u, v, w):
    """A point star and a Gaussian-blurred ring of 0.8 of its flux, inclined 42 deg with its major axis at PA 68 deg."""
    radius, width, flux = 5.0 * MAS, 1.2 * MAS, 0.8
    inc, pa = math.radians(42.0), math.radians(68.0)
    east, north = u / w, v / w
    q = np.hypot(east * math.sin(pa) + north * math.cos(pa), (east * math.cos(pa) - north * math.sin(pa)) * math.cos(inc))
    ring = special.j0(2 * math.pi * q * radius) * np.exp(-2 * (math.pi * q * width) ** 2)
    return (1 + flux * ring) / (1 + flux)


@pytest.mark.validates("virgil.pipeline.DiskPipeline", roots=ROOT, headline="scale_rel_err")
def test_b2_error_scale_rescale(tmp_path):
    factor, sigma_v2, sigma_cp = 2.0, 0.01, 1.0
    hours, wavelengths = np.linspace(-4.0, 4.0, 10), np.linspace(1.9e-6, 2.3e-6, 7)
    low_channel, floor = 2, 0.005
    path = tmp_path / "ring.fits"
    simulate.observe(path, ring_and_star, UTS, hour_angles_h=hours, wavelengths=wavelengths, sigma_v2=sigma_v2,
                     sigma_cp_deg=sigma_cp, rng=np.random.default_rng(1605))
    with fits.open(path, mode="update") as h:
        h["OI_VIS2"].data["VIS2ERR"] /= factor
        h["OI_VIS2"].data["VIS2ERR"][:, low_channel] = 0.001  # the floor puts it back
        h["OI_T3"].data["T3PHIERR"] /= factor
        waves = np.asarray(h["OI_WAVELENGTH"].data["EFF_WAVE"], float)
    data = OIData(str(path))
    cut = [float(waves[0]) - 1e-8, float((waves[-2] + waves[-1]) / 2)]  # drops the last channel
    n_data = (6 + 3) * len(hours) * (len(wavelengths) - 1)  # 6 V2 and 3 independent closure phases

    processed = {}
    for mode in ("rescale", "quoted"):
        pipe = vp.DiskPipeline(data, output=tmp_path / mode, error_scale=mode, wavel_range=cut, error_floor={"vis": floor},
                               r_in_mas=1.5, r_out_mas=9.0, n_inc=4, n_pa=5, ell_halffringes=[2.0],
                               quicklook_execute=False)
        pipe.run(through="profile")
        processed[mode] = pipe.processed

    quoted = processed["quoted"]
    for got in processed.values():
        assert got.n_independent == n_data, got.n_independent
        np.testing.assert_allclose(np.unique(np.asarray(got.wavel, float)), waves[:-1], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(quoted.d_vis), sigma_v2 / factor, rtol=1e-6)  # floored, not rescaled
    np.testing.assert_allclose(np.asarray(quoted.d_phi), np.asarray(data.d_phi)[0], rtol=1e-6)
    ratios = np.concatenate(
        [np.asarray(getattr(processed["rescale"], name)) / np.asarray(getattr(quoted, name)) for name in ("d_vis", "d_phi")]
    )
    scale = float(np.median(ratios))
    record("error_scale_over_injected", scale / factor)
    record("scale_rel_err", abs(scale / factor - 1))
    assert np.ptp(ratios) <= 1e-12 * scale, (ratios.min(), ratios.max())
    assert abs(scale / factor - 1) <= 5 / math.sqrt(2 * n_data), scale


def match(coords, wavel, table_coords, waves):
    """``(row, channel)`` in the file of each sample, by its baseline coordinates (m) and wavelength."""
    distance = np.abs(coords[:, None] - table_coords[None]).max(axis=2)
    row, channel = np.argmin(distance, axis=1), np.argmin(np.abs(wavel[:, None] - waves[None]), axis=1)
    assert np.all(np.sort(distance, axis=1)[:, 0] < 1e-3) and np.all(np.sort(distance, axis=1)[:, 1] > 0.1)
    np.testing.assert_allclose(waves[channel], wavel, rtol=1e-6)
    return row, channel


@pytest.mark.validates("virgil.pipeline.DiskPipeline", roots=ROOT)
def test_b3_wavel_range_and_error_floor(tmp_path):
    wavelengths = np.linspace(1.9e-6, 2.3e-6, 5)
    sigma_v2 = np.array([0.005, 0.01, 0.03, 0.04, 0.05])
    sigma_cp = np.array([0.5, 1.0, 2.0, 3.0, 4.0])
    floor_v2, floor_cp = 0.02, 0.03
    path = write_file(tmp_path / "d.fits", [T0, T0 + 0.01, T0 + 0.02], wavelengths=wavelengths)
    with fits.open(path, mode="update") as h:
        h["OI_VIS2"].data["VIS2ERR"][:] = sigma_v2
        h["OI_T3"].data["T3PHIERR"][:] = sigma_cp
        waves = np.asarray(h["OI_WAVELENGTH"].data["EFF_WAVE"], float)
        v2, cp = [np.array(h[t].data[c], float) for t, c in (("OI_VIS2", "VIS2DATA"), ("OI_T3", "T3PHI"))]
        v2_uv = np.column_stack([h["OI_VIS2"].data[c] for c in ("UCOORD", "VCOORD")]).astype(float)
        t3_uv = np.column_stack([h["OI_T3"].data[c] for c in ("U1COORD", "V1COORD", "U2COORD", "V2COORD")]).astype(float)
    data = OIData(str(path))
    low, high = 1.95e-6, 2.25e-6
    keep = (waves >= low) & (waves <= high)
    assert keep.sum() == 3

    got = vp.DiskPipeline(data, output=tmp_path / "run", error_scale="quoted", wavel_range=[low, high],
                          error_floor={"vis": floor_v2, "phi": floor_cp}).processed

    n_rows = v2.shape[0]
    np.testing.assert_allclose(np.unique(np.asarray(got.wavel, float)), waves[keep], rtol=1e-6)
    u, v, wavel = [np.asarray(x, float) for x in (got.u, got.v, got.wavel)]
    row, channel = match(np.column_stack([u, v]), wavel, v2_uv, waves)
    assert len(got.vis) == n_rows * keep.sum() == len(set(zip(row, channel)))
    np.testing.assert_allclose(np.asarray(got.vis, float), v2[row, channel], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(got.d_vis, float), np.maximum(sigma_v2[channel], floor_v2), rtol=1e-6)

    i, j = np.asarray(got.i_cps1), np.asarray(got.i_cps2)
    row, channel = match(np.column_stack([u[i], v[i], u[j], v[j]]), wavel[i], t3_uv, waves)
    assert len(got.phi) == len(cp) * keep.sum() == len(set(zip(row, channel)))
    difference = np.angle(np.exp(1j * (np.asarray(got.phi, float) - np.deg2rad(cp[row, channel]))))
    assert np.max(np.abs(difference)) <= 1e-6, difference
    np.testing.assert_allclose(np.asarray(got.d_phi, float), np.maximum(np.deg2rad(sigma_cp[channel]), floor_cp), rtol=1e-6)

    unset = vp.DiskPipeline(data, output=tmp_path / "unset", error_scale="quoted").processed
    for name in ("wavel", "vis", "d_vis", "phi", "d_phi"):
        np.testing.assert_array_equal(np.asarray(getattr(unset, name)), np.asarray(getattr(data, name)))


# --------------------------------------------------------------------------- position_leg

# P (d), periastron (d), e, i, omega, Omega (deg), a (mas)
TRUTH = (12.0, 1.4, 0.3, 46.0, 38.0, 115.0, 8.8)
NIGHTS = np.round(np.array([0.0, 2.3, 7.1, 12.4, 20.0]) * 2**30) / 2**30  # exact after adding 60000 d
ANCHOR = 2
CELL = voc.Cell(2, 8.0, 40.0 / 3.0, 0.0)
B_OUT = -20.0
OFFSET = 60000.0
BOUNDS = dict(a_range=(2.0, 20.0), e_max=0.8, flux_floor=1e-3, jitter=0.0, n_is=2000)


def summaries(offset=0.0, peaks=True):
    """One-frame nights on the true orbit, without noise."""
    dra, ddec, vra, vdec = ref.sky_state(NIGHTS, *TRUTH)
    cov = np.diag([0.1, 0.1, 0.3, 0.3, 0.05]) ** 2
    out = []
    for k, t in enumerate(NIGHTS):
        peak = NightPeak(
            mean=np.array([dra[k], ddec[k], vra[k], vdec[k], math.log(0.2)]), cov=cov, loglike=100.0, n=np.array([20.0]),
            chi2=np.array([20.0]), hessian=np.linalg.inv(cov)[None], rescalable=True,
        )
        out.append(NightSummary(float(t + offset), 0.0, 1, ("vis",), (peak,) if peaks else (), -200.0))
    return tuple(out)


def position_fit(key, offset=0.0, peaks=True, b=B_OUT, **options):
    return voc.position_leg(
        summaries(offset, peaks), b, CELL, jax.random.PRNGKey(key), t_anchor=NIGHTS[ANCHOR] + offset,
        t_nights=NIGHTS + offset, **{**BOUNDS, **options},
    )


def orbit_numbers(fit):
    """Period, semimajor axis, inclination (deg) and ``zeta**2`` (complex) of the best mode."""
    best = max(fit.modes, key=lambda m: m.log_target)
    mode = voc.decode_particles(dataclasses.replace(fit, draws=np.asarray(best.x)[None, :]))
    inc = math.degrees(math.acos(np.clip(float(mode["cos_inc"][0]), -1, 1)))
    zeta = complex(*np.asarray(mode["zeta"], float)[0])
    return np.array([float(mode["period"][0]), float(mode["a"][0]), inc]), zeta**2


@pytest.mark.validates("virgil.orbit_cells.position_leg", roots=ROOT, headline="zeta2_error")
def test_c1_common_origin():
    plain, shifted = [position_fit(1, offset=offset, posterior_draws=False) for offset in (0.0, OFFSET)]
    assert not plain.failed and plain.log_z_error < 0.1, (plain.log_z, plain.log_z_error)
    numbers, zeta2 = orbit_numbers(plain)
    period, a, inc = numbers
    assert abs(period / TRUTH[0] - 1) < 0.01 and abs(a / TRUTH[6] - 1) < 0.03, numbers
    assert abs(inc - TRUTH[3]) < 3.0, numbers  # not 180 - inc, which is the retrograde orbit

    # zeta**2 = e exp(i M_a), M_a the mean anomaly at t_anchor (the two signs of zeta are one orbit)
    e, t_peri = TRUTH[2], TRUTH[1]
    want = e * np.exp(2j * math.pi * (NIGHTS[ANCHOR] - t_peri) / TRUTH[0])
    record("zeta2_error", abs(zeta2 - want))
    assert abs(zeta2 - want) <= 0.02, (zeta2, want)

    assert not shifted.failed, (shifted.log_z, shifted.log_z_error)
    moved, moved_zeta2 = orbit_numbers(shifted)
    record("log_z_shift", abs(shifted.log_z - plain.log_z))
    record("orbit_rel_shift", np.max(np.abs(moved[:2] / numbers[:2] - 1)))
    assert abs(shifted.log_z - plain.log_z) <= 1e-6, (plain.log_z, shifted.log_z)
    np.testing.assert_allclose(moved[:2], numbers[:2], rtol=1e-8, atol=0)
    assert abs(moved[2] - numbers[2]) <= 1e-6 and abs(moved_zeta2 - zeta2) <= 1e-8, (moved, numbers, moved_zeta2, zeta2)


@pytest.mark.validates("virgil.orbit_cells.position_leg", roots=ROOT)
def test_c2_no_peaks_log_z():
    b = np.array([-20.0, -17.0, -23.0, -19.5, -21.0])
    fit = position_fit(2, peaks=False, b=b, posterior_draws=False)
    want = b.sum() + special.betaln(1 + len(b), 9) - special.betaln(1, 9)
    record("log_z_error_abs", abs(fit.log_z - want))
    assert fit.modes == []
    assert abs(fit.log_z - want) <= 1e-9, (fit.log_z, want)


ALPHA, DF, IMAGES = 0.1, 5.0, 16  # virgil.mode_search.ALPHA and DF; the order of the target's symmetry group
N_SHARE = 20000


def laplace_ln_z(mode):
    cov = np.asarray(mode.cov, float)
    return mode.log_target + 0.5 * len(cov) * math.log(2 * math.pi) + 0.5 * np.linalg.slogdet(cov)[1]


@pytest.mark.validates("virgil.orbit_cells.position_leg", roots=["self-consistency"], headline="log_z_diff")
def test_c3_shared_modes_recover_a_missed_mode():
    full = position_fit(3, posterior_draws=False)
    empty_plan = position_fit(4, peaks=False, posterior_draws=False).plan
    missed = position_fit(5, plan=empty_plan, shared=full.modes, posterior_draws=False)
    alone = position_fit(5, plan=empty_plan, posterior_draws=False)
    assert full.modes and missed.modes == [] and alone.modes == []
    assert full.log_z_error < 0.1, full.log_z_error
    assert alone.log_z < full.log_z - 10, (alone.log_z, full.log_z)  # control: the prior alone does not find it
    record("log_z_without_shared_below", full.log_z - alone.log_z)
    record("log_z_diff", abs(missed.log_z - full.log_z))
    assert abs(missed.log_z - full.log_z) <= 5 * math.hypot(full.log_z_error, missed.log_z_error), (missed.log_z, full.log_z)
    assert missed.log_z_error < 0.1, (missed.log_z, missed.log_z_error, full.log_z)

    # a search that finds its modes itself still samples a shared mode that it did not find: its first mode, moved by
    # 20 of its own widths, where the target is negligible
    first = full.modes[0]
    chol = np.linalg.cholesky(np.asarray(first.cov, float))
    step = 20 * chol @ np.ones(len(chol)) / math.sqrt(len(chol))
    moved = dataclasses.replace(first, x=np.asarray(first.x, float) + step)
    bare, extra = [position_fit(3, shared=shared, n_is=N_SHARE, posterior_draws=False) for shared in ((), [moved])]
    assert extra.modes, extra

    # q = ALPHA prior + (1 - ALPHA) sum_m w_m t_DF, w_m the Laplace evidence of mode m split over its IMAGES images
    lz = np.array([laplace_ln_z(mode) for mode in [*extra.modes, moved]])
    weight = math.exp(lz[-1] - special.logsumexp(lz))
    radius2 = len(chol) * stats.f.ppf(0.9, len(chol), DF)  # holds 0.9 of the draws of one component
    p = 0.9 * (1 - ALPHA) * weight / IMAGES
    near = [
        int(np.sum(np.sum(np.linalg.solve(chol, (np.asarray(fit.x_is) - moved.x).T) ** 2, axis=0) <= radius2))
        for fit in (bare, extra)
    ]
    expected, limit = N_SHARE * p, 5 * math.sqrt(N_SHARE * p * (1 - p))
    assert len(extra.x_is) == len(bare.x_is) == N_SHARE
    record("near_moved_without_shared", near[0])
    record("near_moved_with_shared", near[1])
    record("near_moved_expected", expected)
    record("log_z_diff_extra_component", abs(extra.log_z - bare.log_z))
    assert near[0] <= expected / 20, (near, expected)
    assert abs(near[1] - expected) <= limit, (near, expected, limit)
    assert abs(extra.log_z - bare.log_z) <= 5 * math.hypot(bare.log_z_error, extra.log_z_error), (extra.log_z, bare.log_z)
    assert extra.log_z_error < 0.1, (extra.log_z, extra.log_z_error)
