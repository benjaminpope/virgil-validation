"""virgil's side of checks 4 (radio) and 5 (cross-validation) of the N6 noise-scale check: public API only."""

import jax
import numpy as np
import numpyro.distributions as dist

import virgil.models as vm
from virgil.crossval import cv_task
from virgil.radio import CalibrationNuisance, ComplexVisData

jax.config.update("jax_enable_x64", True)


def run_radio(arrays):
    """``sigma_scale`` per ddid and the weights after ``with_error_scale`` of its result."""
    data = ComplexVisData.from_arrays(**arrays)
    scale = data.sigma_scale(by="ddid")
    return {
        "s": np.asarray(scale.s, float).tolist(),
        "s_se": np.asarray(scale.s_se, float).tolist(),
        "n_pairs": np.asarray(scale.n_pairs, int).tolist(),
        "pair_weighted": float(scale.pooled["pair_weighted"]),
    }, np.asarray(data.with_error_scale(scale).weight, float)


def flux_start(scene, vis):
    """Starting total flux from the data: the mean amplitude of the shortest tenth of the training baselines."""
    training = scene["fold"] != 0
    radius = np.hypot(scene["u"], scene["v"])
    return float(np.mean(np.abs(vis[training & (radius <= np.quantile(radius[training], 0.1))])))


def run_cv(cfg, scene, vis):
    """``cv_task`` on fold 0 of the linear model of ``crosscheck.noise_radio``, with a profiled error scale."""
    data = ComplexVisData.from_arrays(scene["u"], scene["v"], vis, 1.0 / cfg["quoted_sigma_jy"] ** 2, scene["freq"])
    nuisance = CalibrationNuisance(data, sigmas="profile", alpha=False)
    positions = list(zip(scene["east"].tolist(), scene["north"].tolist()))
    ratios = [f"ratio{i}" for i in range(1, len(positions))]

    def model(**values):
        parts = {
            f"s{i}": vm.PointSource(flux=1.0 if i == 0 else values[f"ratio{i}"], dra=east, ddec=north)
            for i, (east, north) in enumerate(positions)
        }
        return vm.System(**parts)

    def scene_model(values):
        return model(**values)

    priors = {**nuisance.priors(), **{name: dist.Uniform(0.0, 10.0) for name in ratios}}
    init = {**nuisance.defaults(), "cal.flux": flux_start(scene, vis), **{name: 0.7 for name in ratios}}
    record = cv_task(
        0.0,
        0,
        scene["fold"],
        fit_kwargs=lambda setting: {"model": model, "priors": priors, "data": ()},
        make_term=lambda mask, sigma=None: data.term(scene_model, nuisance, mask=mask, sigma=sigma),
        init=init,
        fit_options={"gtol": 1e-7},  # the default 1e-4 misses the 1e-6 agreement asked of the score
    )
    keys = ("score", "chi2", "n_test", "n_train", "sigma_train", "converged", "steps")
    return {key: np.asarray(record[key]).tolist() for key in keys}
