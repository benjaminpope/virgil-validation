"""virgil's side of the OI_T3 coverage study: public API only, on the arrays of ``crosscheck.triple_product_sim``.

Three routes through the same data: ``bispectrum`` (virgil's block, fitted with a point source as the reference and
refitted once), ``t3amp`` (closure phases beside virgil's corrected T3AMP) and ``closure`` (the phases alone, the control
of ``t3amp``). T3AMP goes in as simulated, with its noise bias. Any correction is virgil's to make.
"""

import jax
import numpy as np
import numpyro.distributions as dist

import virgil.models as vm
from virgil.fitting import fit
from virgil.inference import laplace_cov
from virgil.oidata import OIData

from . import noise_scale  # the binary's fit and Laplace errors, the fitted error scales (N6), and float64

jax.config.update("jax_enable_x64", True)
ROUTES = ("bispectrum", "t3amp", "closure")


def load(geo, data, route):
    """OIData with closure phases, and T3AMP unless the ``route`` is ``closure``."""
    legs, unused = geo["legs"], np.ones(geo["u"].size)
    record = {
        "u": geo["u"], "v": geo["v"], "wavel": geo["wavel"],
        "vis": unused, "d_vis": unused,  # OIData needs V^2; the selection below removes them
        "phi": data["t3phi"], "d_phi": data["d_t3phi"],
        "i_cps1": legs[0], "i_cps2": legs[1], "i_cps3": legs[2],
        "stations": geo["pairs"] + 1, "frame": geo["frame"], "mjd": 60000.0 + geo["frame"] / 24.0,
    }  # fmt: skip
    if route == "closure":
        return OIData(record).select(observables="phi")
    record["t3amp"] = {"value": data["t3amp"], "error": data["d_t3amp"]}
    return OIData(record).select(observables=("phi", "t3amp"))


def with_bispectrum(data, q, scale_sd, reference):
    """virgil's bispectrum block with its covariance held at the model ``reference``, and scales of prior width ``scale_sd``."""
    return data.with_bispectrum(reference, q, scale_sd=scale_sd)


def with_scales(data, width):
    """T3AMP with a free scale per exposure: virgil's gains, a mode of ``width`` / 3 on log |V| of every sample of the exposure."""
    exposure = np.unique(np.asarray(data.frame), return_inverse=True)[1]
    return data.with_gains(modes=width / 3 * (exposure[None, :] == np.arange(exposure.max() + 1)[:, None]))


def fit_source(data, truth):
    if "diam" not in truth:
        return noise_scale.fit_binary(data, (truth["dra"], truth["ddec"], truth["flux"]))
    true = truth["diam"]
    return fit(vm.UniformDisk(true), {"diam": dist.Uniform(0.2 * true, 2.0 * true)}, data, init={"diam": 0.9 * true})


def intervals(data, truth):
    """{quantity: [estimate, Laplace standard error]} of the fitted source, and whether the fit converged."""
    if "diam" not in truth:
        out = noise_scale.intervals(data, (truth["dra"], truth["ddec"], truth["flux"]))
        return {key: out[key] for key in ("flux_ratio", "separation")}, out["converged"]
    result = fit_source(data, truth)
    value = np.array([float(result.values["diam"])])
    cov = np.asarray(laplace_cov(value, ["diam"], result.model, data))
    return {"diameter": [float(value[0]), float(np.sqrt(cov[0, 0]))]}, bool(result.info["converged"])


def analyse(geo, data, route, truth, cell):
    """One route as a user would run it: (intervals, converged, fitted error scales or None)."""
    loaded = load(geo, data, route)
    if route == "bispectrum":
        first = with_bispectrum(loaded, cell["q"], cell["scale_prior"][route], vm.PointSource())
        loaded = with_bispectrum(loaded, cell["q"], cell["scale_prior"][route], fit_source(first, truth).model)
    elif route == "t3amp":
        loaded = with_scales(loaded, cell["scale_prior"][route])
    scales, fine = None, True
    if cell["error_factor"] != 1:
        names = ["diam"] if "diam" in truth else noise_scale.PARAMS
        loaded, scales, fine = noise_scale.scales(fit_source(loaded, truth).model, loaded, priors=names)
    fitted, converged = intervals(loaded, truth)
    return fitted, converged and fine, scales
