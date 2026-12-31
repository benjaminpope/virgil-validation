"""virgil's side of the bispectrum check: public API only, on the arrays of ``crosscheck.bispectrum_sim``."""

import jax
import numpy as np
import numpyro.distributions as dist

import virgil.imaging as vi
import virgil.models as vm
from virgil.fitting import fit
from virgil.inference import laplace_cov
from virgil.oidata import OIData

from . import noise_scale  # the binary's fit and Laplace errors (N6), and float64

jax.config.update("jax_enable_x64", True)


def accepted(data, min_snr):
    """The triangles virgil's documented limits accept: T3AMP / T3AMPERR >= min_snr and T3PHIERR <= 1 / min_snr."""
    return (data["t3amp"] >= min_snr * data["d_t3amp"]) & (data["d_t3phi"] * min_snr <= 1.0)


def load(geo, data, keep, arm, v2, min_snr=3.0):
    """OIData of one ``arm`` (``bispectrum`` or ``closure``) on the triangles ``keep``, with or without V^2."""
    legs = geo["legs"][:, keep]
    record = {
        "u": geo["u"], "v": geo["v"], "wavel": geo["wavel"],
        "vis": data["v2"], "d_vis": data["d_v2"],
        "phi": data["t3phi"][keep], "d_phi": data["d_t3phi"][keep],
        "i_cps1": legs[0], "i_cps2": legs[1], "i_cps3": legs[2],
        "stations": geo["pairs"] + 1, "frame": geo["frame"], "mjd": 60000.0 + geo["frame"] / 24.0,
    }  # fmt: skip
    if arm == "bispectrum":
        record["t3amp"] = {"value": data["t3amp"][keep], "error": data["d_t3amp"][keep]}
        return OIData(record).with_bispectrum(vis="independent" if v2 else "drop", min_snr=min_snr)
    out = OIData(record)
    return out if v2 else out.select(observables="phi")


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


def image(data, default, pixel_scale_mas, weight, start=None):
    """The maximum-entropy image (row 0 North, column 0 East) for one entropy ``weight``, and whether it converged."""
    model = vm.Image.from_brightness(default if start is None else start, pixel_scale_mas)
    model = vm.System(env=model)
    entropy = vi.MaxEntropy(weight, prior=default, path="env")
    result = fit(model, vi.image_priors(model), data, regularizers=[entropy])
    return np.asarray(result.model.env.brightness), bool(result.info["converged"])
