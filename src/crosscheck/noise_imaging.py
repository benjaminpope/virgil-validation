"""vv's side of check 3 (imaging) of the noise-scale check (N6): the true image, its V^2 data and the refit loop.

The settings are the ``generator`` and ``check3_imaging`` blocks of ``design/n6_noise_criteria.yml``. The true image is a
draw from the Gaussian-process prior that virgil documents, built here from its definition: with ``L`` the Laplacian of
the grid with reflecting edges and ``P`` removing the mean, the log-brightness about the template has covariance
``C = P (L + I / length^2)^(-order) P``, scaled so that ``trace(C) / npix = sigma^2``. Images have row 0 North and
column 0 East (``crosscheck.sky.pixel_image``).
"""

import numpy as np
from scipy import fft

from . import noise_sim, oifits_writer, sky


def covariance(image):
    """``C`` over the raveled pixels of the ``image`` settings."""
    (n, m), h = image["shape"], image["pixel_scale_mas"]

    def laplacian(size):
        ell = 2.0 * np.eye(size) - np.eye(size, k=1) - np.eye(size, k=-1)
        ell[0, 0] = ell[-1, -1] = 1.0
        return ell / h**2

    a = np.kron(laplacian(n), np.eye(m)) + np.kron(np.eye(n), laplacian(m)) + np.eye(n * m) / image["length_mas"] ** 2
    lam, vec = np.linalg.eigh(a)
    c = (vec * lam ** -float(image["order"])) @ vec.T
    p = np.eye(n * m) - 1.0 / (n * m)
    c = p @ c @ p
    return c * image["field_sigma"] ** 2 * (n * m) / np.trace(c)


def field(image, xi):
    """The log-brightness departure ``eta = C^(1/2) xi`` (symmetric square root), on the grid."""
    lam, vec = np.linalg.eigh(covariance(image))
    root = np.sqrt(np.where(lam > 1e-12 * lam.max(), lam, 0.0))  # the constant mode is zero, not rounding
    return ((vec * root) @ (vec.T @ np.ravel(xi))).reshape(image["shape"])


def start_latents(image, eta):
    """The whitened cosine latents of ``eta``: its orthonormal DCT-II over the square root of ``C``'s diagonal in that
    basis, 0 for the constant mode."""
    n, m = image["shape"]
    basis = np.kron(fft.dct(np.eye(n), norm="ortho", axis=0), fft.dct(np.eye(m), norm="ortho", axis=0))
    spectrum = np.einsum("ij,jk,ik->i", basis, covariance(image), basis)
    latent = np.zeros(n * m)
    latent[1:] = (basis @ np.ravel(eta))[1:] / np.sqrt(spectrum[1:])
    return latent.reshape(image["shape"])


def template(image):
    """The centred Gaussian template (peak 1 at the image centre)."""
    n, m = image["shape"]
    row, col = np.meshgrid(np.arange(n) - (n - 1) / 2, np.arange(m) - (m - 1) / 2, indexing="ij")
    r2 = (row**2 + col**2) * image["pixel_scale_mas"] ** 2
    return np.exp(-4.0 * np.log(2.0) * r2 / image["template_gaussian_fwhm_mas"] ** 2)


def brightness(image, eta):
    """Pixel fluxes ``(mu / max mu + floor) exp(eta)``, summing to 1."""
    mu = template(image)
    b = (mu / mu.max() + image["mean_floor"]) * np.exp(eta)
    return b / b.sum()


def draw(generator, image, key):
    """One dataset: the truth (``eta``, ``brightness``) and V^2 with check 1's gains and noise, from one stream:
    the field's latents, then the gains, then the noise."""
    rng = np.random.default_rng(key)
    eta = field(image, rng.standard_normal(int(np.prod(image["shape"]))))
    u, v, wavel = noise_sim.geometry(generator)
    cloud = sky.pixel_image(brightness(image, eta), image["pixel_scale_mas"])
    vis = sky.visibility(cloud, u[..., None], v[..., None], wavel)
    n_frame, n_bl, n_wl = vis.shape
    g = generator["gain_telescope"] * rng.standard_normal((n_frame, noise_sim.N_TEL))
    b = generator["gain_baseline"] * rng.standard_normal((n_frame, n_bl))
    log_gain = b + np.array([g[:, i] + g[:, j] for i, j in noise_sim.BASELINES]).T
    noise = generator["sigma_true"]["vis"] * rng.standard_normal(vis.shape)
    return {"eta": eta, "v2": np.abs(vis * np.exp(log_gain)[..., None]) ** 2 + noise}


def write(path, generator, data, s0):
    """Write the V^2 of ``data`` as OIFITS (no closure table) with quoted errors ``sigma_true.vis / s0``."""
    u, v, wavel = noise_sim.geometry(generator)
    n_frame, n_wl = u.shape[0], wavel.size
    n_bl = len(noise_sim.BASELINES)
    vis2 = {
        "vis2": data["v2"].reshape(-1, n_wl),
        "err": np.full((n_frame * n_bl, n_wl), generator["sigma_true"]["vis"] / s0),
        "u": u.ravel(),
        "v": v.ravel(),
        "sta": np.tile(noise_sim.BASELINES, (n_frame, 1)),
        "mjd": np.repeat(60000.0 + np.arange(n_frame) / 24.0, n_bl),
    }
    stations = np.column_stack([np.asarray(generator["stations_en_m"], float), np.zeros(noise_sim.N_TEL)])
    oifits_writer.write(path, wavelengths=wavel, stations_xyz=stations, vis2=vis2, t3=None)


def refit_loop(step, start, rtol, max_refits):
    """Fit and rescale until one refit changes ``s`` by less than ``rtol``.

    ``step(scale, start)`` fits at errors times ``scale`` from ``start`` and returns ``r`` (the error scale estimated on
    those errors), its ``s_se``, ``gamma``, ``n``, ``converged`` (fit and estimate) and ``latent`` (the MAP). The first
    call is the fit at the quoted errors and gives ``s_0``; refit ``j`` gives ``s_j = s_(j-1) r_j``. An unconverged step
    ends the loop, and its numbers are not used.
    """
    s, latent, ratios = 1.0, start, []
    out = {"s": None, "s_se": None, "gamma_over_n": None, "converged": True, "loop_converged": False}
    for j in range(max_refits + 1):
        result = step(s, latent)
        if not result["converged"]:
            out["converged"] = False
            break
        ratios.append(float(result["r"]))
        out.update(s=s * ratios[-1], s_se=s * float(result["s_se"]), gamma_over_n=result["gamma"] / result["n"])
        s, latent = out["s"], result["latent"]
        if j and abs(ratios[-1] - 1.0) < rtol:
            out["loop_converged"] = True
            break
    return {**out, "refits": max(len(ratios) - 1, 0), "ratios": ratios}
