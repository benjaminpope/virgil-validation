"""Reference covariance and marginal log density of three-telescope closure phases.

Closure phase: phi = phi12 + phi23 - phi13 (one per frame and spectral channel).
All angles are in radians. Residuals are used as given (no 2*pi wrapping): the
Gaussian model is linear, so wrap residuals beforehand if needed.

Two alternative offset models, both common to all channels of a frame and
independent between frames:
  (1) closure offset, standard deviation tau:
      C[i, j] = sigma_i**2 delta_ij + tau**2    [frames_i == frames_j]
  (2) one independent offset per baseline, each of standard deviation b.  The
      closure sees h.o with h = (+1, +1, -1), so
      C[i, j] = sigma_i**2 delta_ij + 3 b**2    [frames_i == frames_j]
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

# Signs of the baselines (12, 23, 13) in the closure phase.
H = np.array([1.0, 1.0, -1.0])


def _covariance(frames, sigma, offset_variance):
    frames = np.asarray(frames)
    if frames.ndim != 1:
        raise ValueError("frames must be 1-D: one label per closure phase")
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), frames.shape)
    same_frame = frames[:, None] == frames[None, :]
    return np.diag(sigma**2) + offset_variance * same_frame


def covariance_closure_offset(frames, sigma, tau):
    """Covariance (rad^2) of all closure phases, model (1).

    Arguments, in order:
      frames : 1-D sequence, one frame label per closure phase (any order, any
               number of channels per frame).
      sigma  : independent error per closure phase (rad), scalar or one each.
      tau    : sd (rad) of the closure-phase offset shared within a frame.

    Returns an (n, n) matrix whose rows and columns follow `frames` as given.
    The offset enters phi = phi12 + phi23 - phi13 additively.
    """
    return _covariance(frames, sigma, float(tau) ** 2)


def covariance_baseline_offset(frames, sigma, b):
    """Covariance (rad^2) of all closure phases, model (2).

    Arguments, in order:
      frames : 1-D sequence, one frame label per closure phase (any order, any
               number of channels per frame).
      sigma  : independent error per closure phase (rad), scalar or one each.
      b      : sd (rad) of each of the three independent baseline offsets of a
               frame.

    Returns an (n, n) matrix whose rows and columns follow `frames` as given.
    Offsets enter as phi = phi12 + phi23 - phi13, so the shared variance is
    b**2 (H.H) = 3 b**2.
    """
    return _covariance(frames, sigma, float(b) ** 2 * (H @ H))


def _log_gaussian(residual, cov):
    residual = np.asarray(residual, dtype=float)
    if residual.shape != (cov.shape[0],):
        raise ValueError("residual must be 1-D with one entry per frame label")
    factor = cho_factor(cov, lower=True)
    log_det = 2.0 * np.sum(np.log(np.diag(factor[0])))
    chi2 = residual @ cho_solve(factor, residual)
    return float(-0.5 * (chi2 + log_det + residual.size * np.log(2.0 * np.pi)))


def log_density_closure_offset(residual, frames, sigma, tau):
    """Natural log density of the residuals, marginalised over model (1).

    Arguments, in order: residual (rad, data minus model, closure sign
    phi12 + phi23 - phi13), frames, sigma (rad), tau (rad).  residual[i] belongs
    to frames[i].  Normalised density per rad^n; sigma must be positive.
    """
    return _log_gaussian(residual, covariance_closure_offset(frames, sigma, tau))


def log_density_baseline_offset(residual, frames, sigma, b):
    """Natural log density of the residuals, marginalised over model (2).

    Arguments, in order: residual (rad, data minus model, closure sign
    phi12 + phi23 - phi13), frames, sigma (rad), b (rad).  residual[i] belongs
    to frames[i].  Normalised density per rad^n; sigma must be positive.
    """
    return _log_gaussian(residual, covariance_baseline_offset(frames, sigma, b))


# --------------------------------------------------------------------------
# Self-checks
# --------------------------------------------------------------------------


def _check_covariance_mc(rng, n_draws=1_000_000):
    """Simulate the data (model 2 on the baselines) and compare sample moments."""
    frames = np.array([7, 3, 7, 9, 3, 7])  # interleaved, 3, 2 and 1 channels
    sigma = np.array([0.10, 0.12, 0.08, 0.15, 0.11, 0.09])
    tau, b, n = 0.13, 0.07, frames.size
    _, index = np.unique(frames, return_inverse=True)
    n_frames = index.max() + 1

    for name in ("tau", "b"):
        data = sigma * rng.standard_normal((n_draws, n))
        if name == "tau":
            offset = tau * rng.standard_normal((n_draws, n_frames))
            data += offset[:, index]
            cov = covariance_closure_offset(frames, sigma, tau)
        else:
            o = b * rng.standard_normal((n_draws, n_frames, 3))
            o12, o23, o13 = o[..., 0], o[..., 1], o[..., 2]
            data += (o12 + o23 - o13)[:, index]
            cov = covariance_baseline_offset(frames, sigma, b)
        sample = data.T @ data / n_draws  # the mean is known to be zero
        # Var(sample_ij) = (C_ii C_jj + C_ij^2) / N for Gaussian data.
        se = np.sqrt((np.outer(np.diag(cov), np.diag(cov)) + cov**2) / n_draws)
        z = np.max(np.abs(sample - cov) / se)
        assert z < 5.0, (name, z)
        print(f"MC covariance ({name}): max |z| = {z:.2f} (limit 5, N = {n_draws})")


def _check_density_mc(rng, n_draws=2_000_000):
    """p(r) = E_offsets[ N(r; offset, sigma^2 I) ], estimated by sampling."""
    frames = np.array(["a", "b", "a", "b", "a"])
    index = np.array([0, 1, 0, 1, 0])
    sigma = np.array([0.20, 0.25, 0.22, 0.18, 0.21])
    residual = np.array([0.25, -0.10, 0.05, -0.30, 0.20])
    tau, b = 0.15, 0.09

    for name in ("tau", "b"):
        if name == "tau":
            offset = tau * rng.standard_normal((n_draws, 2))
            exact = log_density_closure_offset(residual, frames, sigma, tau)
        else:
            offset = b * rng.standard_normal((n_draws, 2, 3)) @ H
            exact = log_density_baseline_offset(residual, frames, sigma, b)
        chi = (residual - offset[:, index]) / sigma
        p = np.exp(-0.5 * np.sum(chi**2, axis=1))
        p /= np.prod(sigma * np.sqrt(2.0 * np.pi))
        mean = p.mean()
        rel_se = p.std(ddof=1) / np.sqrt(n_draws) / mean
        z = (np.log(mean) - exact) / rel_se  # delta method: se(log) = rel_se
        assert abs(z) < 5.0, (name, z)
        print(
            f"MC marginal density ({name}): exact {exact:.5f}, MC "
            f"{np.log(mean):.5f} +/- {rel_se:.5f}, z = {z:+.2f} (limit 5)"
        )


def _independent_log_density(r, variance):
    return -0.5 * np.sum(r**2 / variance + np.log(2.0 * np.pi * variance))


def _check_limits(rng):
    frames = np.array([2, 0, 2, 1, 0, 2, 2])
    r = 0.2 * rng.standard_normal(frames.size)
    sigma = rng.uniform(0.05, 0.3, frames.size)

    # No offsets: independent Gaussians.  The correction is O(offset^2).
    for f in (log_density_closure_offset, log_density_baseline_offset):
        target = _independent_log_density(r, sigma**2)
        assert np.isclose(f(r, frames, sigma, 0.0), target, rtol=0, atol=1e-12)
        assert np.isclose(f(r, frames, sigma, 1e-8), target, rtol=0, atol=1e-10)
    print("limit tau, b -> 0: independent Gaussians")

    # One channel per frame: variance sigma^2 + tau^2 (or + 3 b^2).
    single = np.arange(frames.size)
    for f, v in (
        (log_density_closure_offset, 0.11**2),
        (log_density_baseline_offset, 3 * 0.11**2),
    ):
        target = _independent_log_density(r, sigma**2 + v)
        assert np.isclose(f(r, single, sigma, 0.11), target, rtol=0, atol=1e-12)
    print("limit one channel: variance sigma^2 + tau^2, or sigma^2 + 3 b^2")

    # Equal sigma within a frame: Sherman-Morrison and determinant lemma.
    s, tau = 0.12, 0.3
    total = 0.0
    for label in np.unique(frames):
        x = r[frames == label]
        m = x.size
        chi2 = (x @ x - tau**2 * x.sum() ** 2 / (s**2 + m * tau**2)) / s**2
        log_det = m * np.log(s**2) + np.log1p(m * tau**2 / s**2)
        total += -0.5 * (chi2 + log_det + m * np.log(2.0 * np.pi))
    got = log_density_closure_offset(r, frames, s, tau)
    assert np.isclose(got, total, rtol=0, atol=1e-10)
    print("closed form per frame (several channels): agrees")

    # b is equivalent to tau = sqrt(3) b; order follows the labels.
    assert np.allclose(
        covariance_baseline_offset(frames, sigma, 0.1),
        covariance_closure_offset(frames, sigma, np.sqrt(3) * 0.1),
        rtol=0,
        atol=1e-15,
    )
    order = rng.permutation(frames.size)
    cov = covariance_closure_offset(frames, sigma, tau)
    permuted = covariance_closure_offset(frames[order], sigma[order], tau)
    assert np.array_equal(permuted, cov[np.ix_(order, order)])
    print("b == tau/sqrt(3), and permuting inputs permutes the matrix: agrees")


if __name__ == "__main__":
    generator = np.random.default_rng(20261222)
    _check_limits(generator)
    _check_covariance_mc(generator)
    _check_density_mc(generator)
    print("all checks passed")
