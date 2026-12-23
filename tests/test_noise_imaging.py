"""Check 3 of the N6 noise-scale check: vv's true image, data and refit loop, and virgil's side up to the estimator.

Random draws use streams [9, ...] only (no pre-registered seed). virgil's N2 estimator is not used.
"""

import pathlib

import numpy as np
import pytest
import yaml
from scipy import fft

from crosscheck import noise_imaging, noise_sim, sky

CRITERIA = yaml.safe_load((pathlib.Path(__file__).resolve().parents[1] / "design" / "n6_noise_criteria.yml").read_text())
CFG, IMAGE = CRITERIA["generator"], CRITERIA["check3_imaging"]["image"]
pytestmark = pytest.mark.validates("evidence", roots=["mathematics"], kind="reference")


def test_the_field_covariance_has_the_stated_variance_and_no_mean():
    c = noise_imaging.covariance(IMAGE)
    assert np.trace(c) / c.shape[0] == pytest.approx(IMAGE["field_sigma"] ** 2)
    assert np.abs(c.sum(axis=0)).max() < 1e-10
    eta = noise_imaging.field(IMAGE, np.random.default_rng([9, 4, 0]).standard_normal(c.shape[0]))
    assert abs(eta.mean()) < 1e-10


def test_the_start_latents_give_back_the_field():
    eta = noise_imaging.field(IMAGE, np.random.default_rng([9, 4, 1]).standard_normal(256))
    z = noise_imaging.start_latents(IMAGE, eta)
    n, m = IMAGE["shape"]
    basis = np.kron(fft.dct(np.eye(n), norm="ortho", axis=0), fft.dct(np.eye(m), norm="ortho", axis=0))
    spectrum = np.einsum("ij,jk,ik->i", basis, noise_imaging.covariance(IMAGE), basis)
    spectrum[0] = 0.0
    assert fft.idctn(np.sqrt(spectrum).reshape(n, m) * z, norm="ortho") == pytest.approx(eta, abs=1e-9)


def test_without_gains_and_noise_v2_is_the_fourier_sum_of_the_image():
    quiet = {**CFG, "gain_telescope": 0.0, "gain_baseline": 0.0, "sigma_true": {**CFG["sigma_true"], "vis": 0.0}}
    data = noise_imaging.draw(quiet, IMAGE, key=[9, 4, 2])
    image = noise_imaging.brightness(IMAGE, data["eta"])
    assert image.sum() == pytest.approx(1.0)
    u, v, wavel = noise_sim.geometry(CFG)
    east = (7.5 - np.arange(16)) * IMAGE["pixel_scale_mas"]
    north = (7.5 - np.arange(16)) * IMAGE["pixel_scale_mas"]
    fu, fv = u[3, 4] / wavel[5] * sky.MAS, v[3, 4] / wavel[5] * sky.MAS
    direct = np.sum(image * np.exp(-2j * np.pi * (fu * east[None, :] + fv * north[:, None])))
    assert data["v2"][3, 4, 5] == pytest.approx(abs(direct) ** 2, rel=1e-10)


def fake_step(truth, seen):
    """An estimator that sees the errors' true scale ``truth`` up to a shrinking offset."""

    def step(scale, start):
        seen.append((scale, start))
        offset = 1.0 + 0.1 ** len(seen)
        return {"r": truth / scale * offset, "s_se": 0.02, "gamma": 3.0, "n": 60, "converged": True, "latent": len(seen)}

    return step


def test_the_loop_stops_when_one_refit_changes_s_by_less_than_the_tolerance():
    seen = []
    out = noise_imaging.refit_loop(fake_step(2.0, seen), "truth", 1e-3, 10)
    assert out["loop_converged"] and out["converged"] and out["refits"] == len(seen) - 1
    assert abs(out["ratios"][-1] - 1.0) < 1e-3 <= abs(out["ratios"][-2] - 1.0)
    assert out["s"] == pytest.approx(np.prod(out["ratios"]))
    assert out["s_se"] == pytest.approx(0.02 * seen[-1][0])
    assert [start for _, start in seen] == ["truth", 1, 2, 3][: len(seen)]  # each refit starts at the previous MAP
    assert [scale for scale, _ in seen] == [1.0, *np.cumprod(out["ratios"])[:-1]]


def test_the_loop_reports_the_cap_and_an_unconverged_step():
    step = lambda scale, start: {"r": 1.5, "s_se": 0.1, "gamma": 3.0, "n": 60, "converged": True, "latent": 0}  # noqa: E731
    out = noise_imaging.refit_loop(step, 0, 1e-3, 10)
    assert out["refits"] == 10 and not out["loop_converged"] and out["converged"]
    bad = lambda scale, start: {**step(scale, start), "converged": scale == 1.0}  # noqa: E731
    out = noise_imaging.refit_loop(bad, 0, 1e-3, 10)
    assert not out["converged"] and not out["loop_converged"] and out["ratios"] == [1.5]


def test_virgil_starts_at_the_true_image_and_fits_the_file(tmp_path, monkeypatch):
    """virgil's side up to the estimator, which N2 brings: its image at vv's latents is vv's truth, and a fit of vv's
    file from there converges."""
    from virgil_bridge import noise_imaging as bridge

    data = noise_imaging.draw(CFG, IMAGE, key=[9, 4, 3])
    start = noise_imaging.start_latents(IMAGE, data["eta"])
    template = noise_imaging.template(IMAGE)
    model = bridge.scene(IMAGE, template, start)
    assert np.asarray(model.env.brightness) == pytest.approx(noise_imaging.brightness(IMAGE, data["eta"]), rel=1e-8)

    def error_scale(model, data, path, by_observable, full):
        group = {"s": 1.0, "s_se": 0.03, "gamma": 30.0, "n": 600}
        return 1.0, {"groups": {"vis": group}, "converged": True}

    monkeypatch.setattr(bridge.vi, "error_scale", error_scale)
    path = tmp_path / "v2.fits"
    noise_imaging.write(path, CFG, data, CRITERIA["check3_imaging"]["s0"])
    out = bridge.step_of(path, CFG, IMAGE, template)(0.5, start)
    assert out["converged"] and np.asarray(out["latent"]).shape == tuple(IMAGE["shape"])


def test_virgil_model_at_the_true_image_is_vv_noise_free_v2(tmp_path):
    """The pixel to sky orientation, pixel centres and baselines of the two sides: a mirrored or shifted image would
    show in check 3 as a wrong noise scale. The east-west mirror of the image is the control."""
    from virgil.oidata import OIData

    from virgil_bridge import noise_imaging as bridge

    quiet = {**CFG, "gain_telescope": 0.0, "gain_baseline": 0.0, "sigma_true": {**CFG["sigma_true"], "vis": 0.0}}
    data = noise_imaging.draw(quiet, IMAGE, key=[9, 4, 4])
    path = tmp_path / "v2.fits"
    noise_imaging.write(path, CFG, data, CRITERIA["check3_imaging"]["s0"])
    observed = OIData(str(path))
    v2 = np.asarray(observed.flatten_data()[0])
    template = noise_imaging.template(IMAGE)

    def model_v2(eta):
        return np.asarray(observed.model(bridge.scene(IMAGE, template, noise_imaging.start_latents(IMAGE, eta))))

    assert model_v2(data["eta"]) == pytest.approx(v2, abs=1e-8)
    assert np.abs(model_v2(data["eta"][:, ::-1]) - v2).max() > 1e-2
