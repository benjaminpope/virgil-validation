"""One deterministic strict xfail per virgil 0.4.2 defect recorded for VR-1 (trust/ledger.yml F42-F46).

Each states what a fixed virgil does and fails today with the error the ledger names, so it flips when virgil is fixed.
No draw here moves with the VR-1 seed sweep: the numbers are written out or drawn from PCG64, which it does not sweep.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import numpyro.distributions as dist
import pytest

from crosscheck import simulate, sky, starlet_kkt_ref as ref

vens = pytest.importorskip("virgil.ensemble")
vfit = pytest.importorskip("virgil.fitting")
vi = pytest.importorskip("virgil.imaging")
vm = pytest.importorskip("virgil.models")
vo = pytest.importorskip("virgil.oidata")
vporbit = pytest.importorskip("virgil.pipeline.orbit")


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="F42: LCurve.corner takes np.gradient twice, so the ends bias the curvature")
@pytest.mark.validates("virgil.imaging.LCurve", roots=["mathematics"], kind="finding", tier="B")
def test_f42_the_l_curve_corner_is_the_point_of_largest_three_point_curvature():
    """A sweep of eight converged fits (written out): the corner by three-point second differences on the uniform ln w grid."""
    weights = np.geomspace(500.0, 0.05, 8)
    chi2 = np.array([63.1006, 25.9704, 16.2968, 12.3863, 10.2562, 9.16213, 8.96337, 8.93016])
    penalty = np.array([0.0993998, 0.165587, 0.231515, 0.336656, 0.552132, 0.941354, 1.18397, 1.32982])
    curve = vi.LCurve(weights, chi2, chi2 / 18, penalty, [])
    assert float(curve.corner()) == pytest.approx(float(ref.lcurve_corner_ref(weights, chi2, penalty)), rel=1e-12)


@pytest.mark.xfail(strict=True, raises=ValueError, reason="F43: fit refuses a start one rounding step above a LogUniform floor")
@pytest.mark.validates("virgil.fitting.fit", roots=["mathematics"], kind="finding", tier="B")
@pytest.mark.parametrize("low", [1e-4, 1e-3, 1e-2, 0.1])
def test_f43_fit_accepts_a_start_of_exp_log_low(low):
    """``exp(log(low))`` lies in the support of ``LogUniform(low, 1)``, so it is a valid start."""
    u, v = np.random.Generator(np.random.PCG64(1)).uniform(-100, 100, (2, 20))
    data = vo.OIData({"u": u, "v": v, "wavel": np.full(20, 1.65e-6), "vis": np.full(20, 0.9), "d_vis": np.full(20, 0.02)})
    start = vm.System(star=vm.PointSource(), c=vm.UniformDisk(diam=1.0, flux=0.2))
    x0 = float(np.exp(np.log(low)))
    assert x0 >= low
    result = vfit.fit(start, {"c.flux": dist.LogUniform(low, 1.0)}, data, init={"c.flux": x0}, max_steps=50)
    assert low <= float(result.values["c.flux"]) <= 1.0


@pytest.mark.slow
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="F44: kkt_report gates converged on band_limit")
@pytest.mark.validates("virgil.fitting.kkt_report", roots=["mathematics"], kind="finding", tier="B")
def test_f44_a_stationary_square_root_image_is_reported_converged(tmp_path):
    """The stationary MaxEntropy image of test_kkt_report_sqrt_linear_image_stationarity_and_exact_zero_pixel: ``converged`` alone."""
    from test_042_scenes_starlet_kkt import _start_ignored, _three_ut_oidata

    n, scale, flux = 8, 1.0, 0.3
    shape = ref.gaussian_blob_ref(n, scale, sigma_mas=1.8, dra=0.8, ddec=-0.6) * flux
    truth = vm.System(star=vm.PointSource(), env=vm.LinearImage(np.sqrt(shape), scale, parametrization="sqrt", reference_flux=flux))
    data = _three_ut_oidata(tmp_path / "sqrt.fits", truth, np.random.Generator(np.random.PCG64(1521655744)))  # the draw of the recorded case (ledger F44: band_limit 9.02)
    init = np.sqrt(np.full((n, n), flux / (n * n)))
    start = vm.System(star=vm.PointSource(), env=vm.LinearImage(init, scale, parametrization="sqrt", reference_flux=flux))
    priors = vi.image_priors(start)
    reg = [vi.MaxEntropy(15.0, path="env")]
    done = vfit.fit(start, priors, data, reg, max_steps=2000, gtol=1e-12)
    with _start_ignored():
        report = vfit.kkt_report(done, priors, data, reg, start={"env.pixels": init})
    assert report["converged"]


@pytest.mark.xfail(strict=True, raises=ValueError, reason="F45: the chi2_ratio cut can reject every member")
@pytest.mark.validates("virgil.ensemble.combine", roots=["mathematics"], kind="finding", tier="B")
def test_f45_members_that_are_each_best_on_one_dataset_are_not_all_rejected():
    """Two members, each ten times better than the other on one of two datasets: a cut relative to the best must keep one or report it."""

    def group(index, chi2):
        result = SimpleNamespace(info={"chi2": list(chi2), "ndata": [1, 1]})
        draw = vens.Draw(index=index, family="gp", npix=8, pixel_scale_mas=1.0, start="flat", weights=())
        return vens.Group(draw=draw, curve=None, gp=(SimpleNamespace(result=result),))

    try:
        vens.combine([object(), object()], [group(0, (1.0, 10.0)), group(1, (10.0, 1.0))])
    except ValueError as error:
        if "No member has chi2/N" in str(error):
            raise
    except (AttributeError, TypeError, KeyError):
        pass  # the cut was passed: the stand-in fits carry no image to average


@pytest.mark.slow
@pytest.mark.xfail(strict=True, raises=ValueError, reason="F46: OrbitPipeline's search plot takes the minimum of an empty array")
@pytest.mark.validates("virgil.pipeline.OrbitPipeline", roots=["mathematics"], kind="finding", tier="B")
def test_f46_the_orbit_search_reports_when_no_period_band_has_an_evidence(tmp_path, monkeypatch):
    """Companion-free nights, with every band left without a finite log Z (imposed on the band table, so that it
    does not depend on which bands the platform's Hessians happen to pass)."""
    rows = vporbit._band_rows
    monkeypatch.setattr(vporbit, "_band_rows", lambda result: [dict(row, log_z=float("nan")) for row in rows(result)])
    paths = []
    for k, day in enumerate([0.0, 3.0, 8.0, 15.0]):
        path = tmp_path / f"null_{k}.fits"
        simulate.observe(
            path,
            lambda u, v, w: sky.vis_point(u, v, w),
            np.array([[-9.925, -20.335], [14.887, 30.502], [103.306, 43.999]]),
            hour_angles_h=[-1.5, 0.0, 1.5],
            wavelengths=np.linspace(1.9e-6, 2.3e-6, 4),
            sigma_v2=0.015,
            sigma_cp_deg=1.2,
            rng=np.random.Generator(np.random.PCG64(750 + k)),
            phase_noise="triangle",
        )
        from astropy.io import fits

        with fits.open(path, mode="update") as hdul:
            hdul["OI_VIS2"].data["MJD"] += day
            hdul["OI_T3"].data["MJD"] += day
        paths.append(path)
    vporbit.OrbitPipeline.from_oifits(
        paths, output=tmp_path / "run", max_grid=21, n_peaks=2, a_range=(2.0, 12.0), flux_range=(0.05, 0.4), ecc_max=0.5,
        primary_diam=None, vis_amp=False, n_bands_max=6, n_candidates=12, n_refine=1, max_steps=25, n_is=80, max_modes=1,
        num_warmup=20, num_samples=20, num_chains=2, posterior_max_tree_depth=4, quicklook_execute=False,
    ).run()
