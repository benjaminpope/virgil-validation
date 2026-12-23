"""virgil's side of the N6 noise-scale check: public API only, on the OIFITS files of ``crosscheck.noise_sim``.

Checks 1 (calibration of the scale) and 2 (coverage after rescaling) of the pre-registration
``design/n6_noise_criteria.yml``.
"""

import jax
import numpy as np
import numpyro.distributions as dist

import virgil.models as vm
from virgil.detection import rescale_errors
from virgil.fitting import fit
from virgil.inference import laplace_cov
from virgil.oidata import OIData

PARAMS = ["dra", "ddec", "flux"]
jax.config.update("jax_enable_x64", True)  # the exact-ML comparison is at 1e-6


def load(path, cfg, gains=True):
    data = OIData(str(path), extras=("t3amp",))
    if gains:
        data = data.with_gains(telescope=cfg["gain_telescope"], baseline=cfg["gain_baseline"])
    return data.with_closure_offsets(baseline=cfg["offset_baseline_rad"], triangle=cfg["offset_triangle_rad"])


def fit_binary(data, truth):
    """The fitted binary, started away from the truth (by -5 % of the separation and 30 % in flux)."""
    dra, ddec, flux = truth
    sep = np.hypot(dra, ddec)
    priors = {
        "dra": dist.Uniform(dra - sep, dra + sep),
        "ddec": dist.Uniform(ddec - sep, ddec + sep),
        "flux": dist.Uniform(0.0, 1.0),
    }
    init = {"dra": dra - 0.05 * sep, "ddec": ddec - 0.05 * sep, "flux": 0.7 * flux}
    return fit(vm.BinaryModelCartesian(dra, ddec, flux), priors, data, init=init)


def theta(result):
    return np.array([float(result.values[p]) for p in PARAMS])


def scales(model, data, priors=None):
    """(rescaled data, {kind: record}, converged) from ``rescale_errors``."""
    rescaled, _, report = rescale_errors(model, data, priors=priors, full=True)
    groups = {
        kind: {"s": float(g["s"]), "s_se": float(g["s_se"]), "gamma": float(g["gamma"]), "n": int(g["n"])}
        for kind, g in report["groups"].items()
    }
    return rescaled, groups, bool(report["converged"])


def intervals(data, truth):
    """Refit ``data``: estimate and Laplace error of the flux ratio and the separation (delta method)."""
    result = fit_binary(data, truth)
    value = theta(result)
    cov = np.asarray(laplace_cov(value, PARAMS, result.model, data))
    sep = np.hypot(*value[:2])
    grad = value[:2] / sep
    return {
        "theta": value.tolist(),
        "converged": bool(result.info["converged"]),
        "flux_ratio": [float(value[2]), float(np.sqrt(cov[2, 2]))],
        "separation": [float(sep), float(np.sqrt(grad @ cov[:2, :2] @ grad))],
    }


def run_scales(path, cfg, truth):
    """The scales alone, at the fitted binary with priors (the report-only arm of check 1)."""
    data = load(path, cfg)
    result = fit_binary(data, truth)
    _, groups, converged = scales(result.model, data, priors=PARAMS)
    return {"groups": groups, "converged": converged and bool(result.info["converged"])}


def run_seed(path, cfg, truth, guard):
    """One dataset through checks 1 and 2.

    Each report-only arm runs as ``guard(call)``, on its own, so that a crash there is recorded in its place and the
    scored quantities stand.
    """
    data = load(path, cfg)
    quoted_fit = fit_binary(data, truth)

    at_fit, groups, converged = scales(quoted_fit.model, data, priors=PARAMS)
    at_null, null_groups, null_converged = scales(vm.PointSource(), data)

    def diagnostic():
        _, found, fine = scales(vm.BinaryModelCartesian(*truth), data)
        return {"groups": found, "converged": fine}

    def gains_dropped():
        bare = load(path, cfg, gains=False)
        bare_scaled, _, fine = scales(fit_binary(bare, truth).model, bare, priors=PARAMS)
        return {**intervals(bare_scaled, truth), "scale_converged": fine}

    return {
        "fit": {"theta": theta(quoted_fit).tolist(), "converged": bool(quoted_fit.info["converged"])},
        "scales": {"groups": groups, "converged": converged},
        "diagnostic_true_binary": guard(diagnostic),
        "null": {"groups": null_groups, "converged": null_converged},
        "arms": {
            "A": intervals(at_fit, truth),
            "B": intervals(at_null, truth),
            "quoted": guard(lambda: intervals(data, truth)),
            "gains_dropped": guard(gains_dropped),
        },
    }
