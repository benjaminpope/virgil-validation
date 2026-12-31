"""virgil's side of the T3AMP check: public API only, on the arrays of ``crosscheck.triple_product_sim``.

T3AMP goes in as simulated, with its noise bias. Any correction, to the data or to the model, is virgil's to make.
"""

import jax
import numpy as np
import numpyro.distributions as dist

import virgil.models as vm
from virgil.fitting import fit
from virgil.inference import laplace_cov
from virgil.oidata import OIData

from . import noise_scale  # the binary's fit and Laplace errors (N6), and float64

jax.config.update("jax_enable_x64", True)


def load(geo, data, arm):
    """OIData of one ``arm``: ``t3amp`` (closure phases beside T3AMP) or ``closure`` (the same phases alone)."""
    legs, unused = geo["legs"], np.ones(geo["u"].size)
    record = {
        "u": geo["u"], "v": geo["v"], "wavel": geo["wavel"],
        "vis": unused, "d_vis": unused,  # OIData needs V^2; the selection below removes them
        "phi": data["t3phi"], "d_phi": data["d_t3phi"],
        "i_cps1": legs[0], "i_cps2": legs[1], "i_cps3": legs[2],
        "stations": geo["pairs"] + 1, "frame": geo["frame"], "mjd": 60000.0 + geo["frame"] / 24.0,
    }  # fmt: skip
    if arm == "closure":
        return OIData(record).select(observables="phi")
    record["t3amp"] = {"value": data["t3amp"], "error": data["d_t3amp"]}
    return OIData(record).select(observables=("phi", "t3amp"))


def intervals(data, truth):
    """{quantity: [estimate, Laplace standard error]} of the fitted source, and whether the fit converged."""
    if "diam" not in truth:
        out = noise_scale.intervals(data, (truth["dra"], truth["ddec"], truth["flux"]))
        return {key: out[key] for key in ("flux_ratio", "separation")}, out["converged"]
    true = truth["diam"]
    prior = {"diam": dist.Uniform(0.2 * true, 2.0 * true)}
    result = fit(vm.UniformDisk(true), prior, data, init={"diam": 0.9 * true})
    value = np.array([float(result.values["diam"])])
    cov = np.asarray(laplace_cov(value, ["diam"], result.model, data))
    return {"diameter": [float(value[0]), float(np.sqrt(cov[0, 0]))]}, bool(result.info["converged"])
