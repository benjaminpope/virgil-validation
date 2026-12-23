"""The statistics of the N6 check: calibration tests, coverage tests and Holm's step-down over the family."""

import numpy as np
from scipy import stats


def calibration(s_hat, s_se, s0):
    """t-test of ``mean(s_hat^2 / s0^2 - 1) = 0`` and Kolmogorov-Smirnov test of ``(s_hat - s0) / s_se`` against
    N(0, 1), over seeds."""
    s_hat, s_se = np.asarray(s_hat, float), np.asarray(s_se, float)
    bias = (s_hat / s0) ** 2 - 1.0
    z = (s_hat - s0) / s_se
    return {
        "t": {"p": float(stats.ttest_1samp(bias, 0.0).pvalue), "bias": float(bias.mean())},
        "ks": {"p": float(stats.kstest(z, "norm").pvalue), "z_mean": float(z.mean()), "z_std": float(z.std(ddof=1))},
    }


def coverage(estimate, error, truth, level, one_sided):
    """Binomial test of the fraction of Gaussian ``level`` intervals that hold ``truth``; ``one_sided`` tests only that
    the coverage is not below ``level``."""
    estimate, error = np.asarray(estimate, float), np.asarray(error, float)
    inside = int(np.sum(np.abs(estimate - truth) <= stats.norm.ppf(0.5 + 0.5 * level) * error))
    test = stats.binomtest(inside, estimate.size, level, alternative="less" if one_sided else "two-sided")
    return {"p": float(test.pvalue), "coverage": inside / estimate.size, "n": int(estimate.size)}


def holm(p_values, m, alpha):
    """Holm (1979) step-down at family-wise error ``alpha`` for a family of ``m`` tests: the names rejected.

    With fewer than ``m`` p-values present, the missing tests count as not rejected, so the answer can only grow when
    they are added.
    """
    if len(p_values) > m:
        raise ValueError(f"{len(p_values)} tests in a family of {m}")
    rejected = []
    for k, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        if not p <= alpha / (m - k):
            break
        rejected.append(name)
    return rejected
