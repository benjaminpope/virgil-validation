"""virgil's side of the bispectrum check: public API only, on the arrays of ``crosscheck.bispectrum_sim``."""

import equinox as eqx
import jax
import numpy as np
import numpyro.distributions as dist

import virgil.imaging as vi
import virgil.models as vm
from virgil.fitting import fit
from virgil.inference import laplace_cov
from virgil.observables import TripleAmplitude
from virgil.oidata import OIData

from crosscheck import bispectrum_sim

from . import noise_scale  # the binary's fit and Laplace errors (N6), and float64

jax.config.update("jax_enable_x64", True)


class CorrelatedAmplitude(TripleAmplitude):
    """virgil's T3AMP block with the correlation |T||T|^T / 3 of triangles that share baselines, which virgil's own block leaves out."""

    noise: eqx.Module = None

    def whiten(self, prediction, data, errors):
        return self.noise.whiten(prediction - data, errors)


def load(geo, data, keep, arm, v2, min_snr=3.0):
    """OIData of one ``arm`` on the triangles ``keep``, with or without V^2 (the ``separate`` arms never have it).

    ``bispectrum``; ``closure``; ``separate``: closure phases beside virgil's T3AMP block; ``separate_debiased``: the same with
    the noise bias T3AMPERR^2 / (2 T3AMP) subtracted from T3AMP; ``separate_correlated``: that with ``CorrelatedAmplitude``.
    """
    legs = geo["legs"][:, keep]
    record = {
        "u": geo["u"], "v": geo["v"], "wavel": geo["wavel"],
        "vis": data["v2"], "d_vis": data["d_v2"],
        "phi": data["t3phi"][keep], "d_phi": data["d_t3phi"][keep],
        "i_cps1": legs[0], "i_cps2": legs[1], "i_cps3": legs[2],
        "stations": geo["pairs"] + 1, "frame": geo["frame"], "mjd": 60000.0 + geo["frame"] / 24.0,
    }  # fmt: skip
    amp, error = data["t3amp"][keep], data["d_t3amp"][keep]
    if arm == "bispectrum":
        record["t3amp"] = {"value": amp, "error": error}
        return OIData(record).with_bispectrum(vis="independent" if v2 else "drop", min_snr=min_snr)
    if arm.startswith("separate"):
        value = amp if arm == "separate" else bispectrum_sim.debiased(amp, error)
        whole = OIData({**record, "t3amp": {"value": value, "error": error}})
        out = whole.select(observables=("phi", "t3amp"))
        if arm != "separate_correlated":
            return out
        (old,), (joint,) = out.extras, whole.with_bispectrum(vis="drop", min_snr=min_snr).extras
        block = CorrelatedAmplitude(old.values, old.errors, old.i1, old.i2, old.i3, noise=joint.radial)
        return eqx.tree_at(lambda d: d.extras, out, (block,))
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
