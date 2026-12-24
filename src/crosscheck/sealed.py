"""Sealed end-to-end runs: a fit sees one data file, never the truth; the score reads a log.

The pattern of the N6 check (design/n6_noise_criteria.yml, scripts/n6_noise.py, tests/test_n6_campaign.py), made
reusable (design/trust_plan_v3_2026-12.md, sections 4 and 7). It guards against honest mistakes and careless agents.
It is not proof of blindness: the same people write the simulator, the fit and the score, the fit runs as the same
user, and whoever reads the criteria can regenerate every truth from the seed.

    run_id = run(criteria, simulate, fit_command, run_dir, log, mode="trial", faults=faults)
    summary = score(criteria, simulate, run_dir, log, run_id, faults=faults)      # a separate step

``simulate(rng, arm, path)`` writes one case's data to ``path`` and returns its truth, ``{name: value}``. Truths are
not written while the fits run: only their sha256 is logged, and ``score`` draws them again from the seed.

Each fit runs in a temporary folder that holds only its data file, as ``fit_command + [that file, an id]`` (a command,
or ``{arm: command}``), and prints as its last line a JSON object::

    {"draws": {parameter: [...]}, "virgil": virgil.__file__, "flags": [...], "converged": true, "detected": true,
     "diagnostics": {"r_hat": {parameter: x}, "ess": {parameter: x}, "checks": {name: "pass" | "warn" | "fail"}}}

Only ``draws`` is needed (and ``virgil`` for a scored run): every pooled posterior draw, of which the score takes L at
random, so that fits which share a sampler seed do not share their Monte Carlo error. ``diagnostics`` are preferred to
the fit's own word (``converged``, ``flags``, ``detected``), which the summary counts as self-reported.
A fault is ``name: ("data", damage(path))`` or ``name: ("output", damage(results) -> results)``.

Criteria (YAML): ``family``, ``signed_by``, ``seed``, ``draws`` (L), ``rank_bins``, ``rank_tests``, ``family_alpha``,
``rate_alpha``, ``max_failure_rate``, ``fit_timeout_s``, ``faults`` (names), ``parameters: {name: {prior_std,
max_width_ratio, period?}}`` and ``arms: {name: {scored: n, trial: n, ...}}``. Optional: ``must_catch`` (default: every
fault), ``max_flag_rate``, ``flag_warnings`` (checks whose warning is a flag, as any failure is) and ``convergence:
{max_r_hat, min_ess}``. Per arm, optional: ``parameters`` (names), ``max_failure_rate``, ``max_flag_rate``;
``wrong_if: [{parameters: [...], beyond: x}]`` with ``max_wrong_unflagged_rate``; ``false_detection: {parameter,
below, check}`` with ``max_false_detections``; ``ranks_on: unflagged`` with ``min_unflagged``; and ``score``:
``pulls`` (the default with ``bands: {pull_spread, pull_mean, coverage_68, max_outlier_rate}``), ``rates`` (the
default with ``max_wrong_unflagged_rate``: no test of the error bars) or ``ranks`` (the default otherwise: truths and
noise drawn as the fit assumes, scored by simulation-based calibration, Talts et al. 2018).

``signed_by`` is a name and a date, ``"A. Name 2026-12-31"``, committed with the criteria. Software cannot prove who
signed: Ben's signature is his own commit of that line, or his merge of it. Each scored run is listed in
``<criteria>.ledger.jsonl`` beside the criteria file, which must be committed: a scored run is made once.
"""

import collections
import copy
import datetime
import functools
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import time
import uuid

import numpy as np
import yaml

from crosscheck import preregistration
from crosscheck.noise_family import holm
from crosscheck.precision import cp_interval
from evidence.meta import _dirty

MAX_FAULTS = 5
STREAMS = {"scored": 1, "trial": 2}  # part of every seed key: a trial never draws a scored case
THINNING = 3  # the third stream: which L of a fit's draws are scored
OUTLIER = 5.0  # |pull| beyond this is counted apart


class SealedError(SystemExit):
    """A run or a score that the rules refuse."""


def cases(crit, mode):
    """``[(case id, arm, seed key)]``: the denominator of a run, from the criteria alone."""
    arms = [(arm, spec) for arm, spec in crit["arms"].items() if isinstance(spec, dict)]  # prose may sit among arms
    return [(f"{arm}-{i:04d}", arm, [crit["seed"], STREAMS[mode], a, i])
            for a, (arm, spec) in enumerate(arms) for i in range(spec[mode])]


def _load(criteria, faults):
    crit = yaml.safe_load(pathlib.Path(criteria).read_text())
    if type(crit.get("seed")) is not int or crit["seed"] < 100000:
        raise SealedError("register an integer seed of six digits or more, so that a leak of it can be looked for")
    if (crit["draws"] + 1) % crit["rank_bins"]:
        raise SealedError("rank_bins must divide draws + 1")
    limit = crit.get("fit_timeout_s")
    if type(limit) not in (int, float) or not limit > 0:
        raise SealedError("the criteria give no fit_timeout_s: how long a fit may take is registered, not defaulted")
    must = set(crit.get("must_catch", crit["faults"]))
    if len(faults) > MAX_FAULTS or set(faults) != set(crit["faults"]) or not must <= set(faults):
        raise SealedError(f"plant the faults the criteria list, at most {MAX_FAULTS}: {list(crit['faults'])}")
    crit["arms"] = {arm: dict(spec) for arm, spec in crit["arms"].items() if isinstance(spec, dict)}
    for arm, spec in crit["arms"].items():
        spec.setdefault("score", "pulls" if "bands" in spec else
                        "rates" if "max_wrong_unflagged_rate" in spec else "ranks")
        spec.setdefault("parameters", list(crit["parameters"]))
        wrong_names = [name for rule in spec.get("wrong_if", []) for name in rule["parameters"]]
        for bad, why in (
            (spec["score"] not in ("ranks", "pulls", "rates"), "score is ranks, pulls or rates"),
            (spec["score"] == "pulls" and "bands" not in spec, "pulls need bands"),
            (not set(spec["parameters"]) <= set(crit["parameters"]), "a parameter that the criteria do not define"),
            ("max_wrong_unflagged_rate" in spec and not spec.get("wrong_if"), "no wrong_if to say what wrong means"),
            (not set(wrong_names) <= set(spec["parameters"]), "wrong_if names a parameter the arm does not score"),
            ("max_false_detections" in spec and "false_detection" not in spec, "no false_detection to count"),
            (not str(spec.get("ranks_on", "all")).startswith(("all", "unflagged")), "ranks_on is all or unflagged"),
        ):
            if bad:
                raise SealedError(f"arm {arm}: {why}")
    return crit


def _sha(data):
    """sha256 of bytes, or of anything else as sorted JSON."""
    return hashlib.sha256(data if isinstance(data, bytes) else json.dumps(data, sort_keys=True).encode()).hexdigest()


def _git(folder, *args):
    done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def _read(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _append(log, entry):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def _ledger(criteria, root):
    """``(ledger file, every scored run it lists or ever listed in a commit on any branch)``."""
    ledger = criteria.with_name(f"{criteria.stem}.ledger.jsonl")
    lines = ledger.read_text().splitlines() if ledger.exists() else []
    past = _git(root, "log", "--all", "-p", "--format=", "--", str(ledger)) or ""
    lines += [line[1:] for line in past.splitlines() if line.startswith("+{")]
    return ledger, list({entry["run_id"]: entry for entry in map(json.loads, lines)}.values())


def _refuse_a_second_run(criteria, seed, root):
    ledger, listed = _ledger(criteria, root)
    if ledger.exists() and (not _git(root, "ls-files", "--", str(ledger))
                            or _git(root, "status", "--porcelain", "--", str(ledger))):
        raise SealedError(f"commit {ledger.name} first: it records an earlier scored run")
    for entry in listed:
        if entry["criteria_sha256"] == _sha(criteria.read_bytes()) or entry["seed"] == seed:
            raise SealedError(f"a scored run is made once: {ledger.name} lists run {entry['run_id']} of these criteria "
                              "or of this seed, whose cases have been seen")


def _signed(value):
    """Whether ``value`` reads as a name followed by a date that is not in the future."""
    match = re.fullmatch(r"\s*[^\d\s].*?[ ,]+(\d{4}-\d{2}-\d{2})\s*", value) if isinstance(value, str) else None
    try:
        return bool(match) and datetime.date.fromisoformat(match[1]) <= datetime.date.today()
    except ValueError:
        return False


def _stamp(criteria, crit, mode, root):
    """The commits of a run; a scored run needs committed, signed criteria and an unmodified harness."""
    if mode == "scored" and not _signed(crit.get("signed_by")):
        raise SealedError("the criteria are not signed (signed_by: name and date): only trial runs")
    try:
        commit = preregistration.criteria_commit(criteria, root)
    except (preregistration.CriteriaError, ValueError):
        if mode == "scored":
            raise
        commit = None
    stamp = {"criteria_commit": commit, "harness_commit": _git(root, "rev-parse", "HEAD"),
             "harness_dirty": _dirty(str(root)), "signed_by": crit.get("signed_by")}
    if mode == "scored" and not (stamp["harness_commit"] and stamp["harness_dirty"] is False):
        raise SealedError(f"a scored run needs a committed, unmodified harness: {stamp}")
    return stamp


def _source(path):
    """``{path, commit, dirty}`` of the virgil a fit imported: of its git checkout if the file is tracked there, else
    of the installer's record beside it (PEP 610; a git install only)."""
    if not isinstance(path, str):
        return None
    path = pathlib.Path(path).resolve()
    if path.is_file() and _git(path.parent, "ls-files", "--", path.name):
        return {"path": str(path), "commit": _git(path.parent, "rev-parse", "HEAD"),
                "dirty": _dirty(_git(path.parent, "rev-parse", "--show-toplevel"))}
    commit = None
    for record in path.parent.parent.glob("virgil_astro-*.dist-info/direct_url.json"):
        commit = json.loads(record.read_text()).get("vcs_info", {}).get("commit_id")
    return {"path": str(path), "commit": commit, "dirty": False if commit else None}


def _environment(folder):
    """The environment of a fit: the caller's, without the way back to the folder it was started from."""
    env = {key: value for key, value in os.environ.items() if key != "OLDPWD"}
    env["PWD"] = folder
    if "PYTHONPATH" in env:  # the fit runs elsewhere, so relative entries would break
        env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p) for p in env["PYTHONPATH"].split(os.pathsep) if p)
    return env


def _command_sha(command):
    """The exact words of a fit command, and the content of every file among them."""
    return _sha([[word, _sha(pathlib.Path(word).read_bytes()) if os.path.isfile(word) else None] for word in command])


def _fit(command, data, suffix, timeout):
    """One fit in its own process and its own folder. A crash, a timeout or unreadable output fails the case."""
    start = time.time()
    with tempfile.TemporaryDirectory(prefix="fit-") as folder:
        own = pathlib.Path(folder) / f"data{suffix}"
        shutil.copy(data, own)
        digest = _sha(own.read_bytes())
        try:
            done = subprocess.run([*command, str(own), digest[:16]], capture_output=True, text=True, timeout=timeout,
                                  cwd=folder, env=_environment(folder))
            if done.returncode:
                raise RuntimeError(f"exit {done.returncode}: {done.stderr[-400:]}")
            result = json.loads(done.stdout.strip().splitlines()[-1])
            if not isinstance(result, dict):
                raise ValueError("the last line is not a JSON object")
        except subprocess.TimeoutExpired:
            result = {"error": f"timeout: no answer within {timeout} s", "timeout": True}
        except Exception as e:
            result = {"error": f"{type(e).__name__}: {e}"[:600]}
    return {"result": result, "seconds": round(time.time() - start, 3), "data_sha256": digest,
            "result_sha256": _sha(result)}


def _simulate(crit, mode, simulate, folder, suffix):
    """Write every case's data to ``folder``; the truths, and the JSON text whose sha256 the log holds."""
    truths = {case: simulate(np.random.default_rng(key), arm, folder / f"{case}{suffix}")
              for case, arm, key in cases(crit, mode)}
    return truths, json.dumps(truths, default=float, sort_keys=True)


def run(criteria, simulate, fit_command, run_dir, log, *, mode="trial", faults=None, root=None, suffix=".json"):
    """Simulate every case, fit it, and append each result to ``log``. Nothing is scored here.

    ``root`` is the repository holding the criteria and the harness (default: this one)."""
    criteria, log, faults = pathlib.Path(criteria).resolve(), pathlib.Path(log), faults or {}
    run_dir, root = pathlib.Path(run_dir).resolve(), pathlib.Path(root or preregistration.ROOT).resolve()
    crit = _load(criteria, faults)
    seed, arms, timeout = crit["seed"], list(crit["arms"]), crit["fit_timeout_s"]
    if mode == "scored":
        _refuse_a_second_run(criteria, seed, root)
    stamp = _stamp(criteria, crit, mode, root)
    commands = fit_command if isinstance(fit_command, dict) else {arm: fit_command for arm in arms}
    commands = {arm: [os.path.abspath(word) if os.path.isfile(word) else word for word in map(str, commands[arm])]
                for arm in arms}
    for word in [*(word for command in commands.values() for word in command), *_environment("").values()]:
        if "truths.json" in word or str(run_dir) in word or str(seed) in word:
            raise SealedError(f"a fit may not be given the truth, the run folder or the seed: {word!r}")
    if mode == "scored":  # before anything is recorded: one trial case per arm shows which virgil the fits import
        with tempfile.TemporaryDirectory() as folder:
            for a, arm in enumerate(arms):
                data = pathlib.Path(folder) / f"probe-{a}{suffix}"
                simulate(np.random.default_rng([seed, STREAMS["trial"], a, 0]), arm, data)
                source = _source(_fit(commands[arm], data, suffix, timeout)["result"].get("virgil"))
                if not source or not source["commit"] or source["dirty"] is not False:
                    raise SealedError(f"a scored run needs fits that report a committed, unmodified virgil: {source}")
    run_dir.mkdir(parents=True)  # refuses an earlier run's folder
    data_dir = run_dir / "data"
    data_dir.mkdir()
    _, truth_text = _simulate(crit, mode, simulate, data_dir, suffix)
    files = {case: (arm, data_dir / f"{case}{suffix}") for case, arm, _ in cases(crit, mode)}
    hashes = {}
    for case, (_, data) in files.items():
        content = data.read_bytes()
        if str(seed).encode() in content:
            raise SealedError(f"{data.name} holds the seed: a fit could draw the truth from it")
        hashes[case] = _sha(content)
    run_id = uuid.uuid4().hex[:12]
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    if mode == "scored":
        _append(_ledger(criteria, root)[0], {"run_id": run_id, "family": crit["family"], "seed": seed, "time": now,
                                            "criteria_sha256": _sha(criteria.read_bytes()), "log": log.name})
    command_sha = {arm: _command_sha(command) for arm, command in commands.items()}
    _append(log, {"event": "start", "run_id": run_id, "family": crit["family"], "mode": mode, "time": now, **stamp,
                  "criteria_sha256": _sha(criteria.read_bytes()), "suffix": suffix,
                  "truths_sha256": _sha(truth_text.encode()), "data_sha256": hashes, "fit_command": commands,
                  "command_sha256": command_sha})
    for fault in [None, *(name for name, (where, _) in faults.items() if where == "data")]:
        for case, (arm, data) in files.items():
            if fault:
                damaged = run_dir / f"fault-{fault}" / data.name
                damaged.parent.mkdir(exist_ok=True)
                shutil.copy(data, damaged)
                faults[fault][1](damaged)
                data = damaged
            used = _command_sha(commands[arm])
            fitted = _fit(commands[arm], data, suffix, timeout)
            _append(log, {"event": "case", "run_id": run_id, "case": case, "fault": fault, **fitted,
                          "command_sha256": used, "virgil": _source(fitted["result"].get("virgil"))})
    return run_id


def _offsets(result, truth, parameters, crit, key):
    """``({name: draws - truth}, convergence self-reported)`` for L of the draws, picked at random without replacement
    by ``key`` and wrapped for a periodic parameter; raises if the case failed."""
    if result is None:
        raise ValueError("no result in the log")
    if "error" in result:
        raise ValueError(result["error"])
    limits, found = crit.get("convergence") or {}, result.get("diagnostics") or {}
    stored = bool(limits) and "r_hat" in found and "ess" in found
    if stored and not (all(found["r_hat"][name] <= limits["max_r_hat"] for name in parameters)
                       and all(found["ess"][name] >= limits["min_ess"] for name in parameters)):
        raise ValueError("not converged (stored diagnostics)")
    if result.get("converged") is False:
        raise ValueError("not converged")
    out, n_draws = {}, crit["draws"]
    for name, spec in parameters.items():
        draws = np.asarray(result["draws"][name], dtype=float)
        if draws.ndim != 1 or draws.size < n_draws or not np.all(np.isfinite(draws)):
            raise ValueError(f"{name}: needs {n_draws} finite draws")
        offset = draws[np.random.default_rng(key).choice(draws.size, n_draws, replace=False)] - truth[name]
        if not offset.std() > 0:
            raise ValueError(f"{name}: the draws are all equal")
        if "period" in spec:
            offset = (offset + spec["period"] / 2) % spec["period"] - spec["period"] / 2
        out[name] = offset
    return out, not stored


def _rate(count, n, limit, alpha):
    """A rate with its exact (Clopper-Pearson) interval; it passes if the upper bound is within ``limit``, if any."""
    low, high = cp_interval(count, n, alpha)
    return {"count": count, "n": n, "interval": [low, high], "limit": limit, "passed": limit is None or high <= limit}


@functools.lru_cache
def _rank_test():
    """The repository's rank-uniformity test, ``rank_pvalues`` of scripts/sbc_numpyro.py."""
    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "sbc_numpyro.py"
    spec = importlib.util.spec_from_file_location("sbc_numpyro_ranks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.rank_pvalues


def _score_arm(crit, spec, ids, truths, results, arm=0):
    """One arm, the ``arm``-th. Failed cases count against the failure rate; the statistics are of the others."""
    parameters = {name: crit["parameters"][name] for name in spec["parameters"]}
    good, failures, flagged, warnings, said = {}, {}, {}, collections.Counter(), collections.Counter()
    timeouts = []
    for i, case in enumerate(ids):
        try:
            result = results.get(case)
            offsets, own_word = _offsets(result, truths[case], parameters, crit, [crit["seed"], THINNING, arm, i])
            checks = (result.get("diagnostics") or {}).get("checks")
            if checks is None:
                flagged[case] = bool(result.get("flags"))
            else:
                flagged[case] = any(status == "fail" or status == "warn" and name in crit.get("flag_warnings", [])
                                    for name, status in checks.items())
                warnings.update(name for name, status in checks.items() if status == "warn")
            good[case] = offsets
            said.update(convergence=own_word, flags=checks is None)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            flagged.pop(case, None)
            failures[case] = str(e)
            if (results.get(case) or {}).get("timeout"):
                timeouts.append(case)
    alpha, n = crit["rate_alpha"], len(ids)
    unflagged = [case for case in good if not flagged[case]]
    rates = {"failures": _rate(len(failures), n, spec.get("max_failure_rate", crit["max_failure_rate"]), alpha),
             "flags": _rate(len(good) - len(unflagged), n, spec.get("max_flag_rate", crit.get("max_flag_rate")), alpha)}
    if "max_wrong_unflagged_rate" in spec:
        wrong = sum(any(np.linalg.norm([np.median(good[case][name]) for name in rule["parameters"]]) > rule["beyond"]
                        for rule in spec["wrong_if"]) for case in unflagged)
        rates["wrong_unflagged"] = _rate(wrong, n, spec["max_wrong_unflagged_rate"], alpha)
    if "max_false_detections" in spec:
        rule = spec["false_detection"]
        absent = [case for case in ids if truths[case][rule["parameter"]] < rule["below"]]
        claimed = 0
        for case in set(absent) & set(good):
            checks = (results[case].get("diagnostics") or {}).get("checks")
            # a fit that says nothing about its detection has claimed one
            claimed += (checks.get(rule["check"], "pass") == "pass" if checks is not None
                        else results[case].get("detected") is not False)
        rates["false_detections"] = {"count": claimed, "n": len(absent), "limit": spec["max_false_detections"],
                                     "passed": claimed <= spec["max_false_detections"]}
    reasons = [name for name, rate in rates.items() if not rate["passed"]]
    if len(unflagged) < spec.get("min_unflagged", 0):
        reasons.append("too few unflagged cases")
    ranks_on_unflagged = spec["score"] == "ranks" and str(spec.get("ranks_on", "")).startswith("unflagged")
    used = [good[case] for case in (unflagged if ranks_on_unflagged else good)]
    stats, p_values = {}, {}
    for name, parameter in parameters.items() if used else []:
        offset = np.array([case[name] for case in used])  # cases x draws
        sd = offset.std(axis=1, ddof=1)
        pull = offset.mean(axis=1) / sd
        low, high = np.quantile(offset, [0.16, 0.84], axis=1)
        out = np.abs(pull) > OUTLIER
        stats[name] = {"n": len(used), "failed": len(failures),
                       "width_ratio": float(np.median(sd) / parameter["prior_std"]),
                       "pull_mean": float(pull[~out].mean()) if not out.all() else None,
                       "pull_spread": float(1.4826 * np.median(np.abs(pull - np.median(pull)))),  # robust std
                       "pull_std": float(pull.std()), "coverage_68": float(np.mean((low <= 0) & (high >= 0)))}
        if spec["score"] == "rates":
            continue
        if not stats[name]["width_ratio"] <= parameter["max_width_ratio"]:
            reasons.append(f"{name}: not sharper than the prior allows")
        if spec["score"] == "ranks":
            ranks = (offset < 0).sum(axis=1)  # draws below the truth, 0..L
            found = _rank_test()(ranks, crit["draws"], crit["rank_bins"], crit["rank_tests"])
            p_values.update({f"{name}:{test}": p for test, p in found.items()})
            continue
        bands, mean = spec["bands"], stats[name]["pull_mean"]
        outliers = stats[name]["outliers"] = _rate(int(out.sum()), len(used), bands["max_outlier_rate"], alpha)
        inside = {"pull_spread": bands["pull_spread"][0] <= stats[name]["pull_spread"] <= bands["pull_spread"][1],
                  "pull_mean": mean is not None and abs(mean) <= bands["pull_mean"],
                  "coverage_68": bands["coverage_68"][0] <= stats[name]["coverage_68"] <= bands["coverage_68"][1],
                  "outliers": outliers["passed"]}
        reasons += [f"{name}: {test} outside its band" for test, passed in inside.items() if not passed]
    if not used:
        reasons.append("nothing to score")
    return {"n": n, "unflagged": len(unflagged), "failed_cases": failures, "timeouts": timeouts, "rates": rates,
            "parameters": stats, "self_reported": dict(said), "warnings": dict(warnings), "rank_p_values": p_values,
            "reasons": reasons}


def _judge(crit, ids, truths, results):
    """Every arm, then the rank tests of all arms as one family."""
    arms = {arm: _score_arm(crit, spec, ids[arm], truths, results, a)
            for a, (arm, spec) in enumerate(crit["arms"].items())}
    p_values = {(arm, test): p for arm, result in arms.items() for test, p in result["rank_p_values"].items()}
    size = sum(len(spec["parameters"]) * len(crit["rank_tests"])
               for spec in crit["arms"].values() if spec["score"] == "ranks")
    for arm, test in holm(p_values, size, crit["family_alpha"]) if p_values else []:
        arms[arm]["reasons"].append(f"{test}: ranks not uniform")
    for result in arms.values():
        result["passed"] = not result["reasons"]
    return arms


def score(criteria, simulate, run_dir, log, run_id, *, faults=None, root=None, out=None):
    """The summary of a logged run. The truths are drawn again from the seed and written to ``run_dir/truth``;
    anything that no longer matches the sha256 in the log is refused."""
    criteria, run_dir, faults = pathlib.Path(criteria).resolve(), pathlib.Path(run_dir), faults or {}
    root = pathlib.Path(root or preregistration.ROOT).resolve()
    crit = _load(criteria, faults)
    entries = [e for e in _read(pathlib.Path(log)) if e["run_id"] == run_id]
    starts = [e for e in entries if e["event"] == "start"]
    if len(starts) != 1:
        raise SealedError(f"the log holds {len(starts)} starts of run {run_id}")
    start, mode, suffix = starts[0], starts[0]["mode"], starts[0]["suffix"]
    listed = _ledger(criteria, root)[1]
    if mode == "scored":
        if preregistration.criteria_commit(criteria, root) != start["criteria_commit"]:
            raise SealedError("the run used other criteria than the file now holds")
        if run_id not in [entry["run_id"] for entry in listed]:
            raise SealedError(f"the ledger does not list scored run {run_id}")

    with tempfile.TemporaryDirectory() as folder:
        _, truth_text = _simulate(crit, mode, simulate, pathlib.Path(folder), suffix)
    truth_path = run_dir / "truth" / "truths.json"
    if _sha(truth_text.encode()) != start["truths_sha256"] or (truth_path.exists()
                                                             and truth_path.read_text() != truth_text):
        raise SealedError("the truths are not those whose sha256 was logged before the fits")
    truth_path.parent.mkdir(exist_ok=True)
    truth_path.write_text(truth_text)
    truths = json.loads(truth_text)

    arm_of = {case: arm for case, arm, _ in cases(crit, mode)}
    for case, digest in start["data_sha256"].items():
        if _sha((run_dir / "data" / f"{case}{suffix}").read_bytes()) != digest:
            raise SealedError(f"the data of {case} changed after the run")
    logged, virgils = {}, {}
    for e in entries:
        if e["event"] != "case":
            continue
        block = logged.setdefault(e["fault"], {})
        if e["case"] in block:
            raise SealedError(f"{e['case']} is logged twice: a case is run once")
        data = run_dir / (f"fault-{e['fault']}" if e["fault"] else "data") / f"{e['case']}{suffix}"
        for what, found, expected in (
            ("data", _sha(data.read_bytes()), e["data_sha256"]),
            ("result", _sha(e["result"]), e["result_sha256"]),
            ("fit command", e["command_sha256"], start["command_sha256"][arm_of[e["case"]]]),
        ):
            if found != expected:
                raise SealedError(f"{e['case']}: the {what} does not match its sha256 in the log")
        if "error" not in e["result"]:
            virgils[json.dumps(e["virgil"], sort_keys=True)] = e["virgil"]
        block[e["case"]] = e["result"]
    if len(virgils) > 1:
        raise SealedError(f"the fits of one run imported more than one virgil: {list(virgils)}")
    virgil = next(iter(virgils.values()), None)
    if mode == "scored" and virgils and not (virgil and virgil["commit"] and virgil["dirty"] is False):
        raise SealedError(f"the fits of a scored run imported no committed, unmodified virgil: {virgil}")

    ids = {arm: [case for case, a in arm_of.items() if a == arm] for arm in crit["arms"]}
    base = logged.get(None, {})
    kept = ("run_id", "family", "mode", "criteria_commit", "criteria_sha256", "harness_commit", "harness_dirty",
            "signed_by", "truths_sha256", "fit_command")
    summary = {key: start[key] for key in kept}
    changed = any(entry["criteria_sha256"] != _sha(criteria.read_bytes()) for entry in listed)
    summary["label"] = ("scored" if mode == "scored" else "trial under proposed criteria") + (
        ", criteria changed after a scored run" if changed else "")
    summary.update(virgil=virgil, scored_runs=listed, criteria_changed_after_a_scored_run=changed)
    summary["arms"] = _judge(crit, ids, truths, base)
    arms_passed = all(arm["passed"] for arm in summary["arms"].values())
    summary["faults"] = {}
    for name, (where, damage) in faults.items():
        if where == "data" and set(logged.get(name, {})) != set(truths):
            raise SealedError(f"the fits of data fault {name} are not all in the log")
        damaged = _judge(crit, ids, truths, logged[name] if where == "data" else damage(copy.deepcopy(base)))
        failed = not all(arm["passed"] for arm in damaged.values())
        # a fault is only "caught" if the same run passes without it
        summary["faults"][name] = {"where": where, "caught": failed if arms_passed else None,
                                   "reasons": {arm: result["reasons"] for arm, result in damaged.items()}}
    summary["passed"] = arms_passed and all(summary["faults"][name]["caught"] is True
                                            for name in crit.get("must_catch", crit["faults"]))
    if out:
        pathlib.Path(out).write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    return summary
