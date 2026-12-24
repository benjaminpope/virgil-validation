"""Sealed end-to-end runs: a fit sees data files, never the truth; the score reads a log.

The pattern of the N6 check (design/n6_noise_criteria.yml, scripts/n6_noise.py, tests/test_n6_campaign.py), made
reusable (design/trust_plan_v3_2026-12.md, sections 4 and 7). This guards against accidents. It is not proof of
blindness: the same people write the simulator, the fit and the score.

    run_id = run(criteria, simulate, fit_command, run_dir, log, mode="trial", faults=faults)
    summary = score(criteria, run_dir, log, run_id, faults=faults)          # a separate step

``simulate(rng, arm, path)`` writes one case's data to ``path`` and returns its truth, ``{parameter: value}``.
The fit is run as ``fit_command + [data path, case id]`` and prints, as its last line of output,
``{"draws": {parameter: [posterior draws]}, "flags": [...], "converged": true}`` (the last two optional).
A fault is ``name: ("data", damage(path))`` or ``name: ("output", damage(results) -> results)``.

Criteria (YAML): ``family``, ``signed_by``, ``seed``, ``draws`` (L), ``rank_bins``, ``rank_tests``, ``family_alpha``,
``rate_alpha``, ``max_failure_rate``, ``max_flag_rate``, ``faults`` (names),
``parameters: {name: {prior_std, max_width_ratio, period?}}`` and
``arms: {name: {scored: n, trial: n, bands?: {pull_spread, pull_mean, coverage_68, max_outlier_rate}}}``.
An arm without ``bands`` is matched (truths and noise drawn as the fit assumes) and scored by the ranks of the truths
(simulation-based calibration, Talts et al. 2018); one with ``bands`` is realistic and scored by its pulls.
"""

import copy
import datetime
import functools
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import time
import uuid

import numpy as np
import yaml

from crosscheck import preregistration
from crosscheck.noise_family import holm
from crosscheck.precision import cp_interval
from evidence.meta import _dirty, virgil_source

MAX_FAULTS = 5
STREAMS = {"scored": 1, "trial": 2}  # part of every seed key: a trial never draws a scored case
OUTLIER = 5.0  # |pull| beyond this is counted apart


class SealedError(SystemExit):
    """A run or a score that the rules refuse."""


def cases(crit, mode):
    """``[(case id, arm, seed key)]``: the denominator of a run, from the criteria alone."""
    return [(f"{arm}-{i:04d}", arm, [crit["seed"], STREAMS[mode], a, i])
            for a, (arm, spec) in enumerate(crit["arms"].items()) for i in range(spec[mode])]


def _load(criteria, faults):
    crit = yaml.safe_load(pathlib.Path(criteria).read_text())
    if type(crit.get("seed")) is not int:
        raise SealedError("the criteria register no integer seed")
    if (crit["draws"] + 1) % crit["rank_bins"]:
        raise SealedError("rank_bins must divide draws + 1")
    if len(faults) > MAX_FAULTS or set(faults) != set(crit["faults"]):
        raise SealedError(f"plant the faults the criteria list, at most {MAX_FAULTS}: {crit['faults']}")
    return crit


def _read(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _append(log, entry):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def _stamp(criteria, crit, mode, root, virgil):
    """The commits of a run; a scored run needs committed, signed criteria and unmodified virgil and harness."""
    signed = crit.get("signed_by")
    if mode == "scored" and not (isinstance(signed, str) and signed.strip()):
        raise SealedError("the criteria are not signed (signed_by): only trial runs")
    try:
        commit = preregistration.criteria_commit(criteria, root)
    except (preregistration.CriteriaError, ValueError):
        if mode == "scored":
            raise
        commit = None
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    stamp = {"criteria_commit": commit, "virgil_commit": virgil.get("commit"), "virgil_dirty": virgil.get("dirty"),
             "harness_commit": head or None, "harness_dirty": _dirty(str(root))}
    clean = stamp["virgil_commit"] and stamp["virgil_dirty"] is False and head and stamp["harness_dirty"] is False
    if mode == "scored" and not clean:
        raise SealedError(f"a scored run needs a committed, unmodified virgil and harness: {stamp}")
    return stamp


def _fit(command, data, case, timeout):
    """One fit in its own process. A crash, a timeout or unreadable output fails the case, never the run."""
    start = time.time()
    try:
        done = subprocess.run([*command, str(data), case], capture_output=True, text=True, timeout=timeout)
        if done.returncode:
            raise RuntimeError(f"exit {done.returncode}: {done.stderr[-400:]}")
        result = json.loads(done.stdout.strip().splitlines()[-1])
    except Exception as e:
        result = {"error": f"{type(e).__name__}: {e}"[:600]}
    return {"result": result, "seconds": round(time.time() - start, 3)}


def run(criteria, simulate, fit_command, run_dir, log, *, mode="trial", faults=None, root=None, virgil=None,
        suffix=".json", timeout=600):
    """Simulate every case, fit it, and append each result to ``log``. Nothing is scored here.

    ``root`` is the repository holding the criteria and the harness (default: this one)."""
    criteria, log, faults = pathlib.Path(criteria), pathlib.Path(log), faults or {}
    run_dir, root = pathlib.Path(run_dir).resolve(), root or preregistration.ROOT
    crit = _load(criteria, faults)
    stamp = _stamp(criteria, crit, mode, root, virgil or virgil_source())
    if mode == "scored" and any(e.get("mode") == "scored" and e.get("criteria_commit") == stamp["criteria_commit"]
                                and e.get("family") == crit["family"] for e in _read(log)):
        raise SealedError("the log already holds a scored run of these criteria: a scored run is made once")
    truth_path, data_dir = run_dir / "truth" / "truths.json", run_dir / "data"
    command = [str(word) for word in fit_command]
    for word in [*command, *os.environ.values()]:  # the fit inherits the environment, so look there too
        if truth_path.name in word or str(run_dir) in word:
            raise SealedError(f"a fit may not be given the truth or the run folder: {word!r}")
    run_dir.mkdir(parents=True)  # refuses an earlier run's folder
    data_dir.mkdir()
    truth_path.parent.mkdir()
    files, truths = {}, {}
    for case, arm, key in cases(crit, mode):
        files[case] = data_dir / f"{case}{suffix}"
        truths[case] = simulate(np.random.default_rng(key), arm, files[case])
    truth_path.write_text(json.dumps(truths, default=float))
    run_id = uuid.uuid4().hex[:12]
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    _append(log, {"event": "start", "run_id": run_id, "family": crit["family"], "mode": mode, "time": now, **stamp})
    for fault in [None, *(name for name, (where, _) in faults.items() if where == "data")]:
        for case, data in files.items():
            if fault:
                damaged = run_dir / f"fault-{fault}" / data.name
                damaged.parent.mkdir(exist_ok=True)
                shutil.copy(data, damaged)
                faults[fault][1](damaged)
                data = damaged
            fitted = _fit(command, data, case, timeout)
            _append(log, {"event": "case", "run_id": run_id, "case": case, "fault": fault, **fitted})
    return run_id


def _offsets(result, truth, parameters, n_draws):
    """``{name: draws - truth}``, thinned to ``n_draws`` and wrapped for a periodic parameter; raises if unusable."""
    if result is None:
        raise ValueError("no result in the log")
    if "error" in result:
        raise ValueError(result["error"])
    if result.get("converged") is False:
        raise ValueError("not converged")
    out = {}
    for name, spec in parameters.items():
        draws = np.asarray(result["draws"][name], dtype=float)
        if draws.ndim != 1 or draws.size < n_draws or not np.all(np.isfinite(draws)):
            raise ValueError(f"{name}: needs {n_draws} finite draws")
        offset = draws[np.linspace(0, draws.size - 1, n_draws).round().astype(int)] - truth[name]
        if not offset.std() > 0:
            raise ValueError(f"{name}: the draws are all equal")
        if "period" in spec:
            offset = (offset + spec["period"] / 2) % spec["period"] - spec["period"] / 2
        out[name] = offset
    return out


def _rate(count, n, limit, alpha):
    """A rate with its exact (Clopper-Pearson) interval; it passes if the upper bound is within ``limit``."""
    low, high = cp_interval(count, n, alpha)
    return {"count": count, "n": n, "interval": [low, high], "limit": limit, "passed": high <= limit}


@functools.lru_cache
def _rank_test():
    """The repository's rank-uniformity test, ``rank_pvalues`` of scripts/sbc_numpyro.py."""
    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "sbc_numpyro.py"
    spec = importlib.util.spec_from_file_location("sbc_numpyro_ranks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.rank_pvalues


def _score_arm(crit, bands, ids, truths, results):
    """One arm. Failed cases stay in every denominator: in the failure rate, and as intervals that miss the truth."""
    good, failures, flagged = [], {}, 0
    for case in ids:
        try:
            good.append(_offsets(results.get(case), truths[case], crit["parameters"], crit["draws"]))
            flagged += bool(results[case].get("flags"))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            failures[case] = str(e)
    alpha, n = crit["rate_alpha"], len(ids)
    rates = {"failures": _rate(len(failures), n, crit["max_failure_rate"], alpha),
             "flags": _rate(flagged, n, crit["max_flag_rate"], alpha)}
    reasons = [name for name, rate in rates.items() if not rate["passed"]]
    stats, p_values = {}, {}
    for name, spec in crit["parameters"].items() if good else []:
        offset = np.array([case[name] for case in good])  # cases x draws
        sd = offset.std(axis=1, ddof=1)
        pull = offset.mean(axis=1) / sd
        low, high = np.quantile(offset, [0.16, 0.84], axis=1)
        stats[name] = {"width_ratio": float(np.median(sd) / spec["prior_std"]), "pull_mean": float(pull.mean()),
                       "pull_std": float(pull.std()), "coverage_68": float(np.sum((low <= 0) & (high >= 0)) / n)}
        if not stats[name]["width_ratio"] <= spec["max_width_ratio"]:
            reasons.append(f"{name}: not sharper than the prior allows")
        if bands is None:
            ranks = (offset < 0).sum(axis=1)  # draws below the truth, 0..L
            found = _rank_test()(ranks, crit["draws"], crit["rank_bins"], crit["rank_tests"])
            p_values.update({f"{name}:{test}": p for test, p in found.items()})
            continue
        out = np.abs(pull) > OUTLIER
        spread = float(1.4826 * np.median(np.abs(pull - np.median(pull))))  # robust standard deviation
        mean = float(pull[~out].mean()) if not out.all() else None
        outliers = _rate(int(out.sum()), len(good), bands["max_outlier_rate"], alpha)
        stats[name].update(pull_mean=mean, pull_spread=spread, outliers=outliers)
        inside = {"pull_spread": bands["pull_spread"][0] <= spread <= bands["pull_spread"][1],
                  "pull_mean": mean is not None and abs(mean) <= bands["pull_mean"],
                  "coverage_68": bands["coverage_68"][0] <= stats[name]["coverage_68"] <= bands["coverage_68"][1],
                  "outliers": outliers["passed"]}
        reasons += [f"{name}: {test} outside its band" for test, passed in inside.items() if not passed]
    if not good:
        reasons.append("nothing to score")
    if p_values:
        size = len(crit["parameters"]) * len(crit["rank_tests"])
        reasons += [f"{test}: ranks not uniform" for test in holm(p_values, size, crit["family_alpha"])]
    return {"n": n, "failed_cases": failures, "rates": rates, "parameters": stats, "rank_p_values": p_values,
            "reasons": reasons, "passed": not reasons}


def score(criteria, run_dir, log, run_id, *, faults=None, root=None, out=None):
    """The summary of a logged run, from the log, the truths and the criteria alone."""
    faults = faults or {}
    crit = _load(criteria, faults)
    entries = [e for e in _read(pathlib.Path(log)) if e["run_id"] == run_id]
    starts = [e for e in entries if e["event"] == "start"]
    if len(starts) != 1:
        raise SealedError(f"the log holds {len(starts)} starts of run {run_id}")
    start, mode = starts[0], starts[0]["mode"]
    if mode == "scored" and preregistration.criteria_commit(criteria, root) != start["criteria_commit"]:
        raise SealedError("the run used other criteria than the file now holds")
    truths = json.loads((pathlib.Path(run_dir) / "truth" / "truths.json").read_text())
    arms = {arm: [case for case, a, _ in cases(crit, mode) if a == arm] for arm in crit["arms"]}
    if set(truths) != {case for ids in arms.values() for case in ids}:
        raise SealedError("the truths are not those of this run's cases")
    logged = {}
    for e in entries:
        if e["event"] == "case":
            block = logged.setdefault(e["fault"], {})
            if e["case"] in block:
                raise SealedError(f"{e['case']} is logged twice: a case is run once")
            block[e["case"]] = e["result"]

    def judge(results):
        return {arm: _score_arm(crit, crit["arms"][arm].get("bands"), ids, truths, results) for arm, ids in arms.items()}

    base = logged.get(None, {})
    summary = {key: value for key, value in start.items() if key not in ("event", "time")}
    summary["label"] = "scored" if mode == "scored" else "trial under proposed criteria"
    summary["arms"] = judge(base)
    summary["passed"] = all(arm["passed"] for arm in summary["arms"].values())
    summary["faults"] = {}
    for name, (where, damage) in faults.items():
        if where == "data" and set(logged.get(name, {})) != set(truths):
            raise SealedError(f"the fits of data fault {name} are not all in the log")
        damaged = judge(logged[name] if where == "data" else damage(copy.deepcopy(base)))
        failed = not all(arm["passed"] for arm in damaged.values())
        # a fault is only "caught" if the same run passes without it
        summary["faults"][name] = {"where": where, "caught": failed if summary["passed"] else None,
                                   "reasons": {arm: result["reasons"] for arm, result in damaged.items()}}
    if out:
        pathlib.Path(out).write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    return summary
