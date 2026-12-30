"""One end-to-end check for each of three pipelines, calling virgil's public API directly: no
``virgil_bridge``. Spec, with the scenes, noise, pass limits and their derivation:
design/trust_specs/tc16c_pipelines.md."""

import itertools

import numpy as np
import numpyro.distributions as dist
import pytest
from astropy.io import fits

import virgil.models as vm
from virgil.fitting import fit
from virgil.inference import laplace_cov
from virgil.likelihood import whitened_residuals
from virgil.oidata import OIData

from crosscheck import array, simulate, sky
from evidence.plugin import record

pytestmark = pytest.mark.x64

UTS = np.array([[-9.925, -20.335], [14.887, 30.502], [44.915, 66.183], [103.306, 43.999]])
LATITUDE = -24.6276
MIRRORED_EAST = {"disk": np.array([1, -1, 1, 1]), "binary": np.array([-1, 1, 1])}
ROTATED_180 = {"disk": np.array([1, -1, -1, 1]), "binary": np.array([-1, -1, 1])}


def disk_and_companion(t, u, v, w):
    """t = (diameter, East, North, flux ratio): uniform disk at the centre, point companion."""
    diam, dra, ddec, flux = t
    return (sky.vis_uniform_disk(u, v, w, diam) + flux * sky.vis_point(u, v, w, dra, ddec)) / (1 + flux)


def point_binary(t, u, v, w):
    """t = (East, North, flux ratio)."""
    dra, ddec, flux = t
    return (sky.vis_point(u, v, w) + flux * sky.vis_point(u, v, w, dra, ddec)) / (1 + flux)


def predicted(vis, truth, uvs, wavelengths, sigma_v2, sigma_cp_deg, n_tel):
    """Cramer-Rao standard deviations at the truth and the number of degrees of freedom, from the closed-form
    visibilities and the injected noise (phase noise per baseline, so closure phases are correlated)."""
    truth = np.asarray(truth, float)
    wl = np.atleast_1d(np.asarray(wavelengths, np.float32)).astype(float)

    def observables(t):
        v2, cp = [], []
        for u, v in uvs:
            def at(a, b):
                return vis(t, a[:, None], b[:, None], wl[None, :])

            v2.append(np.abs(at(u, v)) ** 2)
            cp.append(array.closure_phase(at, u, v, n_tel)[0])
        return np.array(v2), np.array(cp)

    steps = 1e-5 * np.maximum(np.abs(truth), 1.0)
    d_v2, d_cp = [], []
    for i, h in enumerate(steps):
        shift = h * (np.arange(len(truth)) == i)
        plus, minus = observables(truth + shift), observables(truth - shift)
        d_v2.append((plus[0] - minus[0]) / (2 * h))
        d_cp.append(np.angle(np.exp(1j * (plus[1] - minus[1]))) / (2 * h))
    d_v2, d_cp = np.array(d_v2), np.array(d_cp)  # (parameter, snapshot, baseline or triangle, channel)
    pairs = array.baselines(n_tel)
    closure = np.zeros((len(array.triangles(n_tel)), len(pairs)))
    for k, (a, b, c) in enumerate(array.triangles(n_tel)):
        closure[k, pairs.index((a, b))] = closure[k, pairs.index((b, c))] = 1
        closure[k, pairs.index((a, c))] = -1
    cov_cp = np.deg2rad(sigma_cp_deg) ** 2 / 3 * closure @ closure.T
    fisher = (np.einsum("ikbl,jkbl->ij", d_v2, d_v2) / sigma_v2**2
              + np.einsum("iktl,ts,jksl->ij", d_cp, np.linalg.pinv(cov_cp, rcond=1e-10), d_cp))
    nu = len(uvs) * len(wl) * (len(pairs) + np.linalg.matrix_rank(closure)) - len(truth)
    return np.sqrt(np.diag(np.linalg.inv(fisher))), int(nu)


def write_understated(path, vis, stations, *, k_v2, k_cp, sigma_v2, sigma_cp_deg, seed, **kwargs):
    """Simulate with the stated noise (none if ``seed`` is None), then write errors k times too small."""
    rng = None if seed is None else np.random.default_rng(seed)
    simulate.observe(path, vis, stations, sigma_v2=sigma_v2, sigma_cp_deg=sigma_cp_deg, rng=rng, **kwargs)
    with fits.open(path, mode="update") as h:
        h["OI_VIS2"].data["VIS2ERR"] /= k_v2
        h["OI_T3"].data["T3PHIERR"] /= k_cp


def fit_and_errors(template, priors, data, paths, start, **options):
    """virgil's fit from ``start``, its Laplace covariance and the chi-squared of its whitened residuals."""
    result = fit(template, priors, data, init=dict(zip(paths, start)), **options)
    values = np.array([float(result.values[p]) for p in paths])
    cov = np.asarray(laplace_cov(values, paths, result.model, data))
    chi2 = float(np.sum(np.asarray(whitened_residuals(result.model, data)) ** 2))
    return {"values": values, "cov": cov, "sigma": np.sqrt(np.diag(cov)), "chi2": chi2, "model": result.model}


def rejections(got, truth, p, nu, factor):
    """Which of the spec's three criteria this fit fails; ``factor`` is the pipeline's limit on s / p."""
    failed = set()
    if not np.all(np.abs(got["values"] - truth) <= 4 * p):
        failed.add("values")
    ratio = got["sigma"] / p
    if not np.all((ratio >= 1 / factor) & (ratio <= factor)):
        failed.add("errors")
    if not abs(got["chi2"] - nu) <= 4 * np.sqrt(2 * nu):
        failed.add("chi2")
    return failed


def check_pipeline(run, truth, kind, predict, factor):
    """The noisy fit of the truth must pass; mirrored East, a scene rotated by 180 deg and wrong errors must not.
    ``run(data_truth, extra_error_scale)`` simulates, reads and fits. Returns the main fit, p and the controls."""
    truth = np.asarray(truth, float)
    p, nu = predict(truth)
    main = run(truth, 1.0)
    pulls = np.abs(main["values"] - truth) / p
    # assert before recording: record() refuses a NaN, which would hide the criterion that failed
    assert not rejections(main, truth, p, nu, factor), (main["values"], truth, pulls, main["sigma"] / p, main["chi2"], nu)
    record("max_abs_pull", pulls.max())
    record("max_abs_sigma_ratio_minus_1", np.max(np.abs(main["sigma"] / p - 1)))
    record("chi2_over_nu", main["chi2"] / nu)

    controls = {}
    for name, sign in (("mirrored East", MIRRORED_EAST[kind]), ("rotated by 180 deg", ROTATED_180[kind])):
        wrong = sign * truth
        got = controls[name] = run(wrong, 1.0)
        assert "values" in rejections(got, truth, p, nu, factor), (name, got["values"])
        p_wrong, _ = predict(wrong)
        assert "values" not in rejections(got, wrong, p_wrong, nu, factor), (name, got["values"], wrong)
    # Chi-squared is not asked to reject errors twice too large: when nu is small its window reaches down to zero.
    # Errors halved make it 4 times larger, which leaves the window for every likely draw only when nu is large.
    for scale, criteria in ((2.0, {"errors"}), (0.5, {"errors", "chi2"} if nu >= 100 else {"errors"})):
        got = controls[scale] = run(truth, scale)
        # a NaN fails every criterion, so without this line a scale that returned NaN would count as rejected
        assert np.all(np.isfinite(got["sigma"])) and np.isfinite(got["chi2"]), (scale, got["sigma"], got["chi2"])
        failed = rejections(got, truth, p, nu, factor)
        assert criteria <= failed and "values" not in failed, (scale, got["values"], got["sigma"] / p, got["chi2"], nu)
    return main, p, controls


@pytest.mark.validates(
    "pipeline:synthetic-vlti-fit", "virgil.oifits.read_oifits", "virgil.oidata.OIData", "virgil.models.System",
    "virgil.likelihood.whitened_residuals", "virgil.fitting.fit", "virgil.inference.laplace_cov",
    roots=["mathematics"], headline="noise_free_max_err_in_sigma", alpha=0.005,
)
def test_synthetic_vlti_fit(tmp_path):
    truth = np.array([2.4, -7.0, 4.0, 0.15])
    offset = np.array([-0.4, 0.3, 0.3, -0.05])
    paths = ["star.diam", "comp.dra", "comp.ddec", "comp.flux"]
    hours, wl, dec = [-2.5, -0.5, 1.5, 3.0], np.linspace(1.5e-6, 2.3e-6, 5), -40.0
    sigma_v2, sigma_cp = 0.01, 1.0
    template = vm.System(star=vm.UniformDisk(1.0), comp=vm.PointSource(0.3, -3.0, 1.0))
    priors = {"star.diam": dist.Uniform(0, 8), "comp.dra": dist.Uniform(-30, 30),
              "comp.ddec": dist.Uniform(-30, 30), "comp.flux": dist.Uniform(0, 1)}
    uvs = [array.snapshot_uv(UTS, h, dec, LATITUDE) for h in hours]

    def predict(t):
        return predicted(disk_and_companion, t, uvs, wl, sigma_v2, sigma_cp, len(UTS))

    def read(t, seed):
        path = tmp_path / "vlti.fits"
        write_understated(path, lambda u, v, w: disk_and_companion(t, u, v, w), UTS, k_v2=2.0, k_cp=4.0,
                          sigma_v2=sigma_v2, sigma_cp_deg=sigma_cp, seed=seed, hour_angles_h=hours,
                          wavelengths=wl, dec_deg=dec, latitude_deg=LATITUDE)
        raw = OIData(str(path))
        return raw, raw.with_error_scale({"vis": 2.0, "phi": 4.0})

    def run(t, extra):
        raw, data = read(t, 20261224)
        data = data.with_error_scale(extra)
        got = fit_and_errors(template, priors, data, paths, t + offset)
        if extra == 1.0:
            # the noise terms of whitened_residuals are the same scaling by another public route
            r = whitened_residuals(got["model"], raw, vis_scale=2.0, phi_scale=4.0)
            np.testing.assert_allclose(np.sum(np.asarray(r) ** 2), got["chi2"], rtol=1e-8)
        return got

    check_pipeline(run, truth, "disk", predict, factor=1.1)

    _, clean = read(truth, None)
    got = fit_and_errors(template, priors, clean, paths, truth + offset)
    err = record("noise_free_max_err_in_sigma", np.max(np.abs(got["values"] - truth) / predict(truth)[0]))
    assert err <= 1e-3, got["values"]
    np.testing.assert_allclose(got["values"], truth, rtol=1e-6, atol=1e-8)


@pytest.mark.validates(
    "pipeline:dlux-masking-fit", "virgil.models.System", "virgil.fitting.fit",
    roots=["dlux"], headline="noise_free_max_abs_bias_sigma", alpha=0.005,
)
@pytest.mark.validates(  # dLux gives the images only; the errors are compared with the closed-form Fisher matrix
    "virgil.inference.laplace_cov", roots=["mathematics"], headline="max_abs_sigma_ratio_minus_1", alpha=0.005,
)
def test_dlux_masking_fit(tmp_path):
    from crosscheck import nrm

    truth = np.array([60.0, -150.0, 95.0, 0.08])
    offset = np.array([-15.0, 20.0, 15.0, -0.03])
    paths = ["star.diam", "comp.dra", "comp.ddec", "comp.flux"]
    wl, pix = float(np.float32(4.8e-6)), 30.0
    sigma_v2, sigma_cp = 0.02, 1.0
    uv = array.pupil_uv(nrm.HOLES)
    optics = nrm.dlux_optics(npix=256, pixel_mas=pix)
    disk = nrm.image_dlux(sky.uniform_disk(truth[0], n_r=12, n_theta=48), wl, optics)
    calibrator = nrm.image_dlux(sky.point(), wl, optics)
    template = vm.System(star=vm.UniformDisk(30.0), comp=vm.PointSource(0.2, -100.0, 50.0))
    priors = {"star.diam": dist.Uniform(0, 150), "comp.dra": dist.Uniform(-400, 400),
              "comp.ddec": dist.Uniform(-400, 400), "comp.flux": dist.Uniform(0, 1)}

    def predict(t):
        return predicted(disk_and_companion, t, [uv], wl, sigma_v2, sigma_cp, len(nrm.HOLES))

    def read(t, seed):
        _, dra, ddec, flux = t  # the disk's diameter is the truth's in every scene
        science = (disk + flux * nrm.image_dlux(sky.point(dra, ddec), wl, optics)) / (1 + flux)
        path = tmp_path / "nrm.fits"
        write_understated(path, nrm.calibrated_vis_fn(science, calibrator, wl, pix), nrm.HOLES, k_v2=3.0,
                          k_cp=3.0, sigma_v2=sigma_v2, sigma_cp_deg=sigma_cp, seed=seed, hour_angles_h=[0.0],
                          wavelengths=[wl], fixed_uv=uv)
        return OIData(str(path)).with_error_scale(3.0)

    def run(t, extra):
        data = read(t, 20261225).with_error_scale(extra)
        return fit_and_errors(template, priors, data, paths, t + offset, method="lbfgs")

    check_pipeline(run, truth, "disk", predict, factor=1.2)

    got = fit_and_errors(template, priors, read(truth, None), paths, truth + offset, method="lbfgs")
    bias = record("noise_free_max_abs_bias_sigma", np.max(np.abs(got["values"] - truth) / predict(truth)[0]))
    assert bias < 0.05, got["values"]


@pytest.mark.external
@pytest.mark.validates(
    "pipeline:pmoired-identical-fits", "virgil.oifits.read_oifits", "virgil.oidata.OIData",
    "virgil.models.BinaryModelCartesian", "virgil.fitting.fit", "virgil.inference.laplace_cov",
    roots=["pmoired"], headline="max_abs_dbest_sigma", alpha=0.005,
)
def test_pmoired_identical_fits(tmp_path):
    from external_bridge.pmoired_models import fit as pmoired_fit

    truth = np.array([-5.0, 3.5, 0.12])
    offset = np.array([0.3, -0.25, -0.04])
    paths = ["dra", "ddec", "flux"]
    free = ["B,x", "B,y", "B,f"]
    stations = UTS[:3]
    hours, wl, dec = np.linspace(-3, 3, 5), np.linspace(1.5e-6, 2.4e-6, 6), -50.0
    sigma_v2, sigma_cp = 0.01, 1.0
    template = vm.BinaryModelCartesian(-1.0, 1.0, 0.3)
    priors = {"dra": dist.Uniform(-20, 20), "ddec": dist.Uniform(-20, 20), "flux": dist.Uniform(0, 1)}
    uvs = [array.snapshot_uv(stations, h, dec, LATITUDE) for h in hours]
    number = itertools.count()

    def predict(t):
        return predicted(point_binary, t, uvs, wl, sigma_v2, sigma_cp, len(stations))

    def run(t, extra):
        path = tmp_path / f"pmoired_{next(number)}.fits"  # kept: PMOIRED reads the main one
        write_understated(path, lambda u, v, w: point_binary(t, u, v, w), stations, k_v2=2.0, k_cp=2.0,
                          sigma_v2=sigma_v2, sigma_cp_deg=sigma_cp, seed=20261226, hour_angles_h=hours,
                          wavelengths=wl, dec_deg=dec, latitude_deg=LATITUDE)
        data = OIData(str(path)).with_error_scale(2.0).with_error_scale(extra)
        return {**fit_and_errors(template, priors, data, paths, t + offset), "path": path}

    main, p, _ = check_pipeline(run, truth, "binary", predict, factor=1.2)

    start = {"A,ud": 0.0, "A,f": 1.0, "B,ud": 0.0, **dict(zip(free, truth + offset))}
    pm = pmoired_fit(main["path"], start, free)
    best = np.array([pm["best"][k] for k in free])
    sigma = 2.0 * np.array([pm["sigma"][k] for k in free])  # PMOIRED read the errors as written
    assert np.all(np.abs(best - truth) <= 4 * p), (best, truth)

    def agrees_values(got):
        return bool(np.all(np.abs(got["values"] - best) < 0.25 * got["sigma"]))

    def agrees_errors(got):
        return bool(np.all(np.abs(got["sigma"] / sigma - 1) < 0.04))

    def corr(c):
        d = np.sqrt(np.diag(c))
        return c / np.outer(d, d)

    record("max_abs_dbest_sigma", np.max(np.abs(main["values"] - best) / main["sigma"]))
    record("pmoired_max_abs_sigma_ratio_minus_1", np.max(np.abs(main["sigma"] / sigma - 1)))
    dcorr = record("max_abs_correlation_difference", np.max(np.abs(corr(main["cov"]) - corr(pm["cov"]))))
    assert agrees_values(main), (main["values"], best)
    assert agrees_errors(main), main["sigma"] / sigma
    assert dcorr < 0.05, dcorr
    # small enough to pass every check above, so only the comparison with PMOIRED can reject them
    assert not agrees_values({**main, "values": main["values"] + 0.5 * main["sigma"]})
    assert not agrees_errors({**main, "sigma": 1.1 * main["sigma"]})
