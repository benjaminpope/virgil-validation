"""fouriever side of binary task T4 (MCMC). Never imports virgil.

    $VIRGIL_BENCH_HOME/venv-fouriever/bin/python binary/run_fouriever.py --task T4 --case B-sim-6 --size tiny --out DIR

fouriever (J. Kammerer; github.com/kammerje/fouriever, pinned in ``env/requirements-fouriever.txt``) runs in its own
environment (``env/setup_fouriever.sh``). The outer and worker processes are those of the other runners. One run is
(``cases.yml``, ``tasks.T4.fouriever``): a local fit from the common start as one cell of ``uvfit.data.chi2map`` does it,
then ``uvfit.data.mcmc`` with its defaults (emcee) on that fit. fouriever's own likelihood, walker start and sampler
settings are used. Two things are wrapped in this process, without editing its source: the ``EnsembleSampler`` is kept
so that the chain can be read, and the chain and corner plots are replaced by no-ops (not timed).
"""

from __future__ import annotations

import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared as sh  # noqa: E402

common = sh.common
PACKAGES = ("fouriever", "emcee")
MCMC_ORDER = ("flux", "dra", "ddec")   # fouriever's parameter order


def _imports():
    """fouriever with a non-interactive matplotlib, and the two wrappers described in the module docstring."""
    import matplotlib

    matplotlib.use("Agg")
    if not hasattr(np, "infty"):  # removed in NumPy 2; fouriever at this commit still uses it
        np.infty = np.inf
    from types import SimpleNamespace

    import emcee
    import scipy.optimize
    from fouriever import plot, util, uvfit

    kept = []

    class Kept(emcee.EnsembleSampler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            kept.append(self)

    emcee.EnsembleSampler = Kept
    plot.chains = lambda *args, **kwargs: None
    plot.corner = lambda *args, **kwargs: None
    return SimpleNamespace(uvfit=uvfit, util=util, emcee=emcee, minimize=scipy.optimize.minimize, kept=kept)


def commit():
    """The commit fouriever was installed from, as env/setup_fouriever.sh (or the cluster stage) wrote it."""
    marker = Path(sys.prefix) / "fouriever_commit"
    return marker.read_text().strip() if marker.exists() else None


def load(f, files):
    """``uvfit.data`` on the case's files (V2 and closure phases)."""
    with contextlib.redirect_stdout(io.StringIO()):
        o = f.uvfit.data(f"{files[0].parent}/", [p.name for p in files])
        o.set_observables(["v2", "cp"])
    return o


def mask_flagged(o, files):
    """Give fouriever the samples ``sh.read_neutral`` keeps. At this commit it never reads the OIFITS FLAG column, so
    a flagged sample with a zero error makes its chi2 infinite. Its arrays are rectangular (row x wavelength), so a
    rejected sample is not dropped: its value is set to 0 and its error to infinity, which adds exactly 0 to chi2 and
    leaves fouriever's likelihood code as it is. Returns the number of V2 and closure-phase samples rejected."""
    from astropy.io import fits

    columns = (("v2", "dv2", "OI_VIS2", "VIS2DATA", "VIS2ERR", 1.0),
               ("cp", "dcp", "OI_T3", "T3PHI", "T3PHIERR", np.pi / 180.0))
    masked = {"v2": 0, "cp": 0}
    for path, observations in zip(files, o.data_list, strict=True):  # one OIFITS file per entry
        with fits.open(path) as h:
            for value, error, table, column, column_error, scale in columns:
                t = h[table].data
                read = np.concatenate([d[value] for d in observations])
                raw = np.asarray(t[column], float).reshape(read.shape)
                if not np.allclose(read, raw * scale, rtol=1e-6, atol=0.0, equal_nan=True):
                    raise RuntimeError(f"{path.name}: fouriever's {value} rows are not in the file's order")
                good = sh.good_samples(t, column, column_error).reshape(read.shape)
                masked[value] += int((~good).sum())
                first = 0
                for d in observations:
                    keep = good[first:first + len(d[value])]
                    first += len(keep)
                    d[value] = np.where(keep, d[value], 0.0)
                    d[error] = np.where(keep, d[error], np.inf)
    return masked


def check_start(chi2):
    """A non-finite chi2 at the start means the sampler cannot move: fail the run."""
    if not np.isfinite(chi2):
        raise RuntimeError(f"fouriever's chi2 at the start is {chi2}: the data it was given are unusable")


def check_sampled(acceptance):
    """A sampler that accepted no proposal has not sampled anything: fail the run."""
    if not acceptance > 0.0:
        raise RuntimeError(f"emcee accepted no proposal (mean acceptance fraction {acceptance})")


def flat_data(o):
    """The data structures of the selected instrument, as ``uvfit.data.mcmc`` collects them, without covariances."""
    return [dict(d, covflag=False) for name, obs in zip(o.inst_list, o.data_list) if name == o.inst for d in obs]


def local_fit(f, o, data, start):
    """One cell of ``uvfit.data.chi2map`` from ``start``: its optimiser, bounds, tolerance and error estimate."""
    ftol = f.uvfit.ftol
    res = f.minimize(f.util.chi2_bin, np.array([start[k] for k in MCMC_ORDER]), args=(data, o.observables, False, None),
                     method="L-BFGS-B", bounds=[(0.0, 1.0), (-np.inf, np.inf), (-np.inf, np.inf)], tol=ftol,
                     options={"maxiter": 1000})
    err = np.sqrt(max(1.0, abs(res.fun)) * ftol * np.diag(res.hess_inv.todense()))
    if not (np.all(np.isfinite(res.x)) and np.all(np.isfinite(err) & (err > 0))):
        # emcee's walkers start scattered by these errors: one that is zero or not finite cannot be sampled
        raise RuntimeError(f"fouriever's local fit gave unusable values {res.x} or errors {err}")
    return res, {"model": "bin", "p": np.array(res.x, float), "dp": np.array(err, float)}


def likelihood_mismatch(f, o, data, files, case):
    """Relative difference between fouriever's chi2 and the neutral independent-Gaussian chi2 at the reference."""
    ref = sh.reference(case)
    own = float(f.util.chi2_bin(np.array([ref[k] for k in MCMC_ORDER]), data, o.observables))
    neu = sh.neutral_chi2(sh.read_neutral(files), ref)["chi2"]
    return {"chi2_fouriever_at_reference": own, "chi2_neutral_at_reference": neu,
            "likelihood_mismatch_rel": (own - neu) / neu}


def task_t4(f, sw, case, size, **_):
    files = sh.case_files(case)
    with sw("t_load"):
        o = load(f, files)
    masked = mask_flagged(o, files)   # outside every timed region
    data = flat_data(o)
    start = sh.start_values(case)
    check_start(float(f.util.chi2_bin(np.array([start[k] for k in MCMC_ORDER]), data, o.observables)))
    chain = sh.T4_FOURIEVER[size]
    samples = {}

    def run(k):
        np.random.seed(1 + k)
        f.kept.clear()
        t0 = time.perf_counter()
        res, fit = local_fit(f, o, data, start)
        t1 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            o.mcmc(fit, cov=False, **chain)
        t2 = time.perf_counter()
        (sampler,) = f.kept
        acceptance = float(np.mean(sampler.acceptance_fraction))
        check_sampled(acceptance)
        x = sampler.get_chain()                       # (step, walker, parameter)
        samples[k] = x
        chains = {n: x[:, :, MCMC_ORDER.index(n)].T for n in sh.T4_NAMES}
        return chains, {"t_fit": t1 - t0, "t_sample": t2 - t1, "fit_converged": bool(res.success),
                        "fit_nfev": int(res.nfev), "walkers": int(x.shape[1]), "steps": int(x.shape[0]),
                        "acceptance_fraction_mean": acceptance}

    runs = sh.mcmc_repeats(sw, run, size)
    its, acc, ndat = sh.mcmc_payload(case, files, runs)
    for k, r in enumerate(runs):   # two sensitivity checks on the walkers-as-chains ESS (cases.yml, tasks.T4.ess)
        # does not take the walkers to be independent; emcee's integrated_time below does
        r["ess_min_ensemble"] = min(sh.ensemble_ess(samples[k][:, :, i].T) for i in range(len(MCMC_ORDER)))
        tau = f.emcee.autocorr.integrated_time(samples[k], quiet=True)
        n_draws = samples[k].shape[0] * samples[k].shape[1]
        r["ess_min_emcee_tau"] = float(n_draws / np.max(tau)) if np.all(np.isfinite(tau) & (tau > 0)) else None
    acc.update(likelihood_mismatch(f, o, data, files, case))
    acc["n_masked"] = masked
    return {"n_data": ndat, "n_param": 3, "iterations": its, "accuracy": acc,
            "settings": {"sampler": "uvfit.data.mcmc, sampler='emcee' (defaults), chain and corner plots not run",
                         "local_fit": "L-BFGS-B as one chi2map cell", "ftol": f.uvfit.ftol, "start": start,
                         "seeds": "numpy.random.seed(1 + repeat)", "temp": 1.0, "cov": False, **chain,
                         "fouriever_commit": commit(),
                         "priors": "flat: flux >= 0; |dra|, |ddec| <= 10000 mas"}}


def task_import(f, sw, **_):
    with sw("t_cold"):
        pass
    return {"n_data": 0, "n_param": 0, "iterations": {}, "accuracy": {}, "settings": {"import_only": True},
            "baseline_mb": common.rusage_peak_mb()}


TASK = {"T4": task_t4, "import": task_import}


def worker(args):
    sw = common.Stopwatch()
    sh.calib(sw)
    with sw("t_import"):
        f = _imports()
    payload = TASK[args.task](f, sw, case=args.case, size=args.size)
    prov = common.provenance(extra_packages=PACKAGES, data_manifest=common.manifest_hash(sh.md.MANIFEST))
    flags = sh.plan_flags(sw, args.task)
    mm = payload["accuracy"].get("likelihood_mismatch_rel")
    if mm is not None and abs(mm) > 1e-6:
        flags.append("likelihood_mismatch")
    payload["settings"].update({"code": "fouriever", "device": "cpu", "case": args.case, "config": args.config,
                                "size": args.size})
    common.emit_inner(sw, provenance=prov, flags=flags, **payload)


def main():
    args = sh.parser("fouriever").parse_args()
    if args.task not in TASK:
        sys.exit(f"run_fouriever.py has no task {args.task} (tasks: {', '.join(TASK)})")
    if args.worker:
        worker(args)
    else:
        sh.outer(args, "fouriever", Path(__file__).resolve())


if __name__ == "__main__":
    main()
