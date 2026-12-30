#!/usr/bin/env python
"""One case of the family gaussian_field: a star and a ``GaussianField`` image, ``fit`` then NUTS from the MAP with
``gauss_newton_mass``, the recipe of virgil's ``docs/imaging_sampling.md``.

    e2e_fit_gaussian_field.py --settings JSON DATA CASE_ID

``settings`` are the criteria's held values and sampler lengths; the sampler seed comes from CASE_ID (hexadecimal).
The last line printed is the JSON that ``crosscheck.sealed`` reads: the three flux fractions of every posterior image,
with their R-hat and effective sample size, and the fraction of divergent transitions. A fit that does not converge ends
the case: the mass matrix and the start of every chain are taken from it. Row 0 is North and column 0 East (docs/conventions.md).
"""

import argparse
import json

import jax

jax.config.update("jax_enable_x64", True)  # fit runs in float64 by itself, NUTS does not

import numpy as np
import virgil
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from numpyro.infer import MCMC, NUTS, init_to_value
from virgil.fields import GaussianField
from virgil.fitting import fit, gauss_newton_mass
from virgil.imaging import image_priors
from virgil.likelihood import numpyro_model
from virgil.models import Image, PointSource, System
from virgil.oidata import OIData

# the scene of design/e2e/gaussian_field.yml
NPIX, PIXEL_MAS, TEMPLATE_FWHM_MAS, CENTRAL_RADIUS_MAS = 16, 1.0, 6.0, 2.6
OFFSET_MAS = ((NPIX - 1) / 2 - np.arange(NPIX)) * PIXEL_MAS
RADIUS_MAS = np.hypot(OFFSET_MAS[:, None], OFFSET_MAS[None, :])


def fractions(images):
    """The three flux fractions of a stack of images."""
    half, total = NPIX // 2, images.sum(axis=(-2, -1))
    east, west = images[..., :, :half].sum(axis=(-2, -1)), images[..., :, half:].sum(axis=(-2, -1))
    north, south = images[..., :half, :].sum(axis=(-2, -1)), images[..., half:, :].sum(axis=(-2, -1))
    central = (images * (RADIUS_MAS <= CENTRAL_RADIUS_MAS)).sum(axis=(-2, -1))
    return {"east_minus_west": (east - west) / total, "north_minus_south": (north - south) / total,
            "central_2p6_mas": central / total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=json.loads, required=True)
    parser.add_argument("data")
    parser.add_argument("case_id")
    args = parser.parse_args()
    held = args.settings
    data = OIData(args.data)
    template = np.exp(-4 * np.log(2) * RADIUS_MAS**2 / TEMPLATE_FWHM_MAS**2)
    field = GaussianField(np.zeros((NPIX, NPIX)), sigma=held["sigma"], length_mas=held["length_mas"],
                          order=held["order"], mean=template)
    scene = System(star=PointSource(), env=Image(field, PIXEL_MAS, flux=held["env_flux"]))
    priors = image_priors(scene)
    (latent,) = priors  # the field's latents only: sigma, length, order and flux are held
    best = fit(scene, priors, data)
    if not best.info["converged"]:
        raise RuntimeError(f"the fit did not converge: {best.info.get('stop')}")
    kernel = NUTS(numpyro_model(best.model, priors, data, flat_coordinates=True),
                  init_strategy=init_to_value(values=best.values),
                  **gauss_newton_mass(scene, priors, data, best.values, flat_coordinates=True))
    mcmc = MCMC(kernel, num_warmup=held["warmup"], num_samples=held["samples"], num_chains=held["chains"],
                chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(int(args.case_id, 16) % 2**31), extra_fields=("diverging",))
    latents = mcmc.get_samples(group_by_chain=True)[latent]  # chain, draw, row, column
    chains, draws = latents.shape[:2]
    images = jax.lax.map(lambda x: best.model.set(latent, x).env.brightness, latents.reshape(-1, NPIX, NPIX))
    found = fractions(np.asarray(images, float))
    by_chain = {name: value.reshape(chains, draws) for name, value in found.items()}
    print(json.dumps({
        "draws": {name: value.tolist() for name, value in found.items()}, "virgil": virgil.__file__,
        "diagnostics": {"r_hat": {name: float(split_gelman_rubin(value)) for name, value in by_chain.items()},
                        "ess": {name: float(effective_sample_size(value)) for name, value in by_chain.items()},
                        "divergence_fraction": float(np.mean(mcmc.get_extra_fields()["diverging"]))},
    }))


if __name__ == "__main__":
    main()
