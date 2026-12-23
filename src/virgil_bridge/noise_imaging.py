"""virgil's side of check 3 (imaging) of the N6 noise-scale check: public API only.

Written against the design of virgil's N2: ``imaging.error_scale(..., by_observable=True, full=True)`` returns a report
last, whose ``groups["vis"]`` holds ``s``, ``s_se``, ``gamma`` and ``n``, and which says whether it ``converged``.
``available`` is False on a virgil without it, and the script then refuses check 3.
"""

import inspect

import jax
import jax.numpy as jnp

import virgil.imaging as vi
import virgil.models as vm
from virgil.fields import GaussianField
from virgil.fitting import fit
from virgil.oidata import OIData

LATENT = "env.log_brightness.latent"
jax.config.update("jax_enable_x64", True)


def available():
    return "full" in inspect.signature(vi.error_scale).parameters


def scene(image, template, latent):
    """The GP image of the settings ``image``, about ``template``."""
    field = GaussianField(
        jnp.asarray(latent),
        sigma=image["field_sigma"],
        length_mas=image["length_mas"],
        order=image["order"],
        mean=jnp.asarray(template),
        mean_floor=image["mean_floor"],
    )
    return vm.System(env=vm.Image(field, image["pixel_scale_mas"]))


def step_of(path, generator, image, template):
    """``step(scale, start)`` of ``crosscheck.noise_imaging.refit_loop`` on one V^2 file."""
    data = OIData(str(path)).with_gains(telescope=generator["gain_telescope"], baseline=generator["gain_baseline"])

    def step(scale, start):
        scaled = data.with_error_scale({"vis": scale})
        model = scene(image, template, start)
        result = fit(model, vi.image_priors(model), scaled, init={LATENT: jnp.asarray(start)})
        report = vi.error_scale(result.model, scaled, path="env", by_observable=True, full=True)[-1]
        group = report["groups"]["vis"]
        return {
            "r": float(group["s"]),
            "s_se": float(group["s_se"]),
            "gamma": float(group["gamma"]),
            "n": int(group["n"]),
            "converged": bool(result.info["converged"]) and bool(report["converged"]),
            "latent": result.values[LATENT],
        }

    return step
