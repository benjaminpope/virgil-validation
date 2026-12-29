"""Sealed end-to-end runs: a fit sees one data file, never the truth; the score reads a log.

The pattern of the N6 check (design/n6_noise_criteria.yml, scripts/n6_noise.py, tests/test_n6_campaign.py), made
reusable (design/trust_plan_v3_2026-12.md, sections 4 and 7). It guards against honest mistakes and careless agents.
It is not proof of blindness: the same people write the simulator, the fit and the score, the fit runs as the same
user, the truths are on disk beside the run, and whoever reads the criteria can regenerate every truth from the seed.
One run or resume at a time holds a log. A scored run is entered in the ledger, and no scored fit starts until a
remote branch holds that commit: push it, then ``resume``.

    run_id = run(criteria, simulate, fit_command, run_dir, log, faults=faults)   # resume(...) after an interruption
    summary = score(criteria, run_dir, log, run_id, faults=faults)               # a separate step
    rehearse(criteria, simulate, trial_seed, faults=faults)                      # no fits: a stand-in perfect one

``simulate(rng, arm, path)`` writes one case's data to ``path`` and returns its truth, ``{name: value}``. The truths are
saved once, to ``run_dir/truth/truths.json.gz``, and the log holds that file's sha256.

Each fit runs in a temporary folder that holds only its data file, as ``fit_command + [that file, an id]`` (a command,
or ``{arm: command}``); the id is the start of the data's sha256. It prints as its last line a JSON object::

    {"draws": {parameter: [...]}, "virgil": virgil.__file__,
     "diagnostics": {"checks": {name: "pass" | "warn" | "fail"}, "r_hat": {parameter: x}, "ess": {parameter: x},
                     "divergence_fraction": x}}

with, at the top level, any value of the result that a ``wrong_if`` rule names. Of the pooled draws the harness keeps L,
picked at random without replacement by the rng ``[seed, 3, arm, case]`` (so fits that share a sampler seed do not share
their Monte Carlo error), and summaries of all of them. A crash, a timeout, draws with fewer than L different finite
values, an absent required check, diagnostic or value, or another check status makes the case a failed fit. A fault is
``name: damage(results) -> results``, applied to the logged results.

Criteria (YAML): ``family``, ``signed_by``, ``seed``, ``fit_timeout_s``, ``draws`` (L), ``rank_bins``, ``rank_tests``,
``family_alpha``, ``rate_alpha``, ``max_failure_rate``, ``required_checks``, ``faults`` (names), ``parameters: {name:
{prior_std, max_width_ratio}}`` and ``arms: {name: {scored: n, trial: n, ...}}``. Every fault listed must be caught.
Optional: ``flag_warnings`` (checks whose warning is a flag, as any failure is), ``convergence: {max_r_hat,
min_ess, max_divergence_fraction}`` (all three; a result without them, or beyond them, is a failed fit), ``max_flag_rate`` and ``max_wide_rate`` (unflagged cases wider than
``max_width_ratio``). Per arm, optional: ``parameters`` (names), ``required_checks`` (added), ``max_failure_rate``,
``max_flag_rate``, ``max_wide_rate``; ``wrong_if: [{parameters: [...], beyond: x} or {result: name, beyond_relative:
x}]`` with ``max_wrong_unflagged_rate``; ``false_detection: {parameter, below, check, status, reported_only: true}``
(counted, never scored); ``ranks_on: unflagged`` with ``min_unflagged``; and ``score``:
``pulls`` (the default with ``bands: {pull_spread, pull_mean, coverage_68, max_outlier_rate}``), ``rates`` (the default
with ``max_wrong_unflagged_rate``: no test of the error bars) or ``ranks`` (the default otherwise: truths and noise drawn
as the fit assumes, scored by simulation-based calibration, Talts et al. 2018).

``signed_by`` is a name and a date, ``"A. Name 2026-12-31"``, committed with the criteria. Software cannot prove who
signed: Ben's signature is his own commit of that line, or his merge of it. Every scored run, of any family, is listed in
``design/e2e/ledger.jsonl``, which the harness commits before the first scored fit: a seed is used once. Keep the run
folder and the log outside the repository.
"""

import collections
import contextlib
import copy
import datetime
import fcntl
import functools
import gzip
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import re
import shutil
import signal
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

LEDGER = "design/e2e/ledger.jsonl"
MAX_FAULTS = 5
STREAMS = {"scored": 1, "trial": 2}  # part of every seed key: a trial never draws a scored case
THINNING = 3  # the third stream: which L of a fit's draws are kept
OUTLIER = 5.0  # |pull| beyond this is counted apart
CONVERGENCE = {"max_r_hat", "min_ess", "max_divergence_fraction"}
STATUSES = ("pass", "warn", "fail")
STAND_IN_WIDTH = 0.1  # the rehearsal's posterior width, as a fraction of the widest allowed


class SealedError(SystemExit):
    """A run or a score that the rules refuse."""


# ------------------------------------------------------------------------------------------------------- criteria


def cases(crit, mode):
    """``[(case id, arm, seed key)]``: the denominator of a run, from the criteria alone."""
    arms = [(arm, spec) for arm, spec in crit["arms"].items() if isinstance(spec, dict)]  # prose may sit among arms
    return [(f"{arm}-{i:04d}", arm, [crit["seed"], STREAMS[mode], a, i])
            for a, (arm, spec) in enumerate(arms) for i in range(spec[mode])]


def _required(crit, spec):
    return [*crit["required_checks"], *spec.get("required_checks", [])]


def _quantities(crit):
    """The values of a result, other than draws, that the rules read."""
    return sorted({rule["result"] for spec in crit["arms"].values() for rule in spec.get("wrong_if", [])
                   if "result" in rule})


def _load(criteria, faults=None, *, timed=True):
    """The criteria, refused if a limit lacks what it needs. ``faults``, when given, must be the ones listed."""
    crit = yaml.safe_load(pathlib.Path(criteria).read_text())
    if type(crit.get("seed")) is not int or crit["seed"] < 100000:
        raise SealedError("register an integer seed of six digits or more, so that a leak of it can be looked for")
    if (crit["draws"] + 1) % crit["rank_bins"]:
        raise SealedError("rank_bins must divide draws + 1")
    limit = crit.get("fit_timeout_s")
    if timed and (type(limit) not in (int, float) or not limit > 0):
        raise SealedError("the criteria give no fit_timeout_s: how long a fit may take is registered, not defaulted")
    if not isinstance(crit.get("required_checks"), list):
        raise SealedError("the criteria give no required_checks: what every fit must report is registered ([] if none)")
    if crit.get("convergence") and set(crit["convergence"]) != CONVERGENCE:
        raise SealedError(f"convergence gives {sorted(CONVERGENCE)}, no more and no less")
    if faults is not None and (len(faults) > MAX_FAULTS or set(faults) != set(crit["faults"])):
        raise SealedError(f"plant the faults the criteria list, at most {MAX_FAULTS}: {list(crit['faults'])}")
    crit["arms"] = {arm: dict(spec) for arm, spec in crit["arms"].items() if isinstance(spec, dict)}
    for spec in crit["arms"].values():
        spec.setdefault("score", "pulls" if "bands" in spec else
                        "rates" if "max_wrong_unflagged_rate" in spec else "ranks")
        spec.setdefault("parameters", list(crit["parameters"]))
    unknown = set(crit.get("flag_warnings", [])) - {c for spec in crit["arms"].values() for c in _required(crit, spec)}
    if unknown:
        raise SealedError(f"flag_warnings {sorted(unknown)} are not required_checks: a fit could leave them out")
    for arm, spec in crit["arms"].items():
        rules, false = spec.get("wrong_if", []), spec.get("false_detection")
        named = [name for rule in rules for name in rule.get("parameters", [])]
        for bad, why in (
            (spec["score"] not in ("ranks", "pulls", "rates"), "score is ranks, pulls or rates"),
            (spec["score"] == "pulls" and "bands" not in spec, "pulls need bands"),
            (not set(spec["parameters"]) <= set(crit["parameters"]), "a parameter that the criteria do not define"),
            ("max_wrong_unflagged_rate" in spec and not rules, "no wrong_if to say what wrong means"),
            (any(set(rule) not in ({"parameters", "beyond"}, {"result", "beyond_relative"}) for rule in rules),
             "a wrong_if rule is {parameters, beyond} or {result, beyond_relative}"),
            (not set(named) <= set(spec["parameters"]), "wrong_if names a parameter the arm does not score"),
            (spec["score"] == "rates" and spec.get("max_flag_rate", crit.get("max_flag_rate")) is None,
             "rates need max_flag_rate: a fit that always warns would pass"),
            (spec.get("ranks_on", "all") not in ("all", "unflagged"), "ranks_on is all or unflagged"),
            (spec.get("ranks_on") == "unflagged" and not spec.get("min_unflagged"), "ranks_on unflagged needs "
             "min_unflagged"),
            (bool(false) and false.get("reported_only") is not True,
             "false_detection is counted, not scored: say reported_only: true"),
            (bool(false) and false.get("check") not in _required(crit, spec), "false_detection reads a check that "
             "is not required"),
        ):
            if bad:
                raise SealedError(f"arm {arm}: {why}")
    return crit


# ---------------------------------------------------------------------------------------------- files and commits


def _sha(data):
    """sha256 of bytes, or of anything else as sorted JSON."""
    return hashlib.sha256(data if isinstance(data, bytes) else json.dumps(data, sort_keys=True).encode()).hexdigest()


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _git(folder, *args):
    done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def _read(log):
    """The entries of a log. A last line without its newline was torn by a crash and is not one."""
    text = log.read_text(errors="replace") if log.exists() else ""
    return [json.loads(line) for line in text[: text.rfind("\n") + 1].splitlines()]


def _append(log, entry):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a+b") as f:
        if f.seek(0, os.SEEK_END):
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":  # drop the torn line
                f.seek(0)
                f.truncate(f.read().rfind(b"\n") + 1)
        f.write((json.dumps(entry) + "\n").encode())


@contextlib.contextmanager
def _held(log):
    """Keep ``log`` to this process: one run or resume at a time (a lock file beside it)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.with_name(log.name + ".lock").open("ab") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SealedError(f"another run or resume holds {log}") from None
        yield


def _ledger(root):
    """Every scored run the ledger lists, or ever listed in a commit of this clone."""
    ledger = root / LEDGER
    lines = ledger.read_text().splitlines() if ledger.exists() else []
    plain = ("--no-color", "--no-ext-diff", "--no-textconv")  # whatever the configuration, lines start "+{"
    past = _git(root, "log", "--all", "--reflog", "-p", "--format=", *plain, "--", LEDGER) or ""
    lines += [line[1:] for line in past.splitlines() if line.startswith("+{")]
    return list({entry["run_id"]: entry for entry in map(json.loads, lines)}.values())


def _refuse_a_second_run(seed, root):
    if _git(root, "status", "--porcelain", "--", LEDGER) != "":
        raise SealedError(f"{LEDGER} has uncommitted changes (or {root} is no git checkout)")
    for entry in _ledger(root):
        if entry["seed"] == seed:
            raise SealedError(f"a scored run is made once: {LEDGER} lists run {entry['run_id']} of this seed, "
                              "whose cases have been seen")


def _enter(root, entry):
    """Append ``entry`` to the ledger and commit it, or leave the ledger as it was and refuse."""
    ledger = root / LEDGER
    before = ledger.read_bytes() if ledger.exists() else None
    _append(ledger, entry)
    message = f"Scored run {entry['run_id']} of {entry['family']}: ledger entry"
    if _git(root, "add", "--", LEDGER) is None or _git(root, "commit", "-q", "-m", message, "--", LEDGER) is None:
        _git(root, "reset", "-q", "--", LEDGER)
        if before is None:
            ledger.unlink()
        else:
            ledger.write_bytes(before)
        raise SealedError(f"{LEDGER} could not be committed: no scored fit was made")


def _published(root, run_id):
    """Refuse a scored fit unless, after a fetch, a remote branch holds a commit that has the run in the ledger."""
    fetched = _git(root, "fetch", "-q", "--all", "--prune") is not None
    commits = (_git(root, "log", "--all", "--reflog", "--format=%H", f"-S{run_id}", "--", LEDGER) or "").split()
    if not (fetched and any(_git(root, "branch", "-r", "--contains", commit) for commit in commits)):
        raise SealedError(f"no remote branch holds the ledger entry of run {run_id}, so no scored fit was made: "
                          "push that commit, then resume the run")


def _harness(root):
    """What a run is made and scored with: the source and script trees of HEAD, and this file."""
    return [_git(root, "rev-parse", "HEAD:src"), _git(root, "rev-parse", "HEAD:scripts"),
            _sha(pathlib.Path(__file__).read_bytes())]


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
             "harness": _harness(root),
             "harness_dirty": _dirty(str(root)), "signed_by": crit.get("signed_by")}
    if mode == "scored" and not (stamp["harness_commit"] and stamp["harness_dirty"] is False):
        raise SealedError(f"a scored run needs a committed, unmodified harness: {stamp}")
    return stamp


# ----------------------------------------------------------------------------------------------------------- fits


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


def _commands(fit_command, arms, seed, run_dir):
    """``{arm: command}`` with absolute paths, refused if it would tell a fit where the truth is."""
    commands = fit_command if isinstance(fit_command, dict) else {arm: fit_command for arm in arms}
    commands = {arm: [os.path.abspath(word) if os.path.isfile(word) else word for word in map(str, commands[arm])]
                for arm in arms}
    for word in [*(word for command in commands.values() for word in command), *_environment("").values()]:
        paths = [os.path.realpath(part) for part in re.split(f"[={os.pathsep}]", word) if os.sep in part]
        for text in (word, *paths):  # a symlink must not hide the run folder
            if "truths.json" in text or str(run_dir) in text or str(seed) in text:
                raise SealedError(f"a fit may not be given the truth, the run folder or the seed: {word!r}")
    return commands


def _fit(command, data, suffix, timeout):
    """One fit in its own process group and its own folder. A crash, a timeout or unreadable output fails the case."""
    start, process = time.time(), None
    with tempfile.TemporaryDirectory(prefix="fit-") as folder:
        own = pathlib.Path(folder) / f"data{suffix}"
        shutil.copy(data, own)
        digest = _sha(own.read_bytes())
        try:
            process = subprocess.Popen([*command, str(own), digest[:16]], stdout=subprocess.PIPE, text=True,
                                       stderr=subprocess.PIPE, cwd=folder, env=_environment(folder),
                                       start_new_session=True)
            out, err = process.communicate(timeout=timeout)
            if process.returncode:
                raise RuntimeError(f"exit {process.returncode}: {err[-400:]}")
            result = json.loads(out.strip().splitlines()[-1])
            if not isinstance(result, dict):
                raise ValueError("the last line is not a JSON object")
        except subprocess.TimeoutExpired:
            result = {"error": f"timeout: no answer within {timeout} s", "timeout": True}
        except Exception as e:
            result = {"error": f"{type(e).__name__}: {e}"[:600]}
        finally:
            if process:  # whatever the fit started goes with it
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.stdout.close()
                process.stderr.close()
                process.wait()
    return {"result": result, "seconds": round(time.time() - start, 3), "data_sha256": digest}


def _thin(result, needed, crit, key):
    """What is logged of one fit: L draws per parameter, picked at random without replacement by ``key``, summaries of
    all of them, the diagnostics and the values the rules read. A fit without ``needed`` draws is logged as failed."""
    if "error" in result:
        return result
    n, raw = crit["draws"], {}
    found = result.get("draws") if isinstance(result.get("draws"), dict) else {}
    for name in crit["parameters"]:
        try:
            values = np.asarray(found[name], float)
        except (KeyError, TypeError, ValueError):
            continue
        if values.ndim == 1 and np.all(np.isfinite(values)) and np.unique(values).size >= n:
            raw[name] = values
    sizes = {raw[name].size for name in needed if name in raw}
    if set(needed) - set(raw) or len(sizes) != 1:
        return {"error": f"needs {n} different finite draws, as many for each of {list(needed)}"}
    size = sizes.pop()
    pick = np.random.default_rng(key).choice(size, n, replace=False)
    raw = {name: values for name, values in raw.items() if values.size == size}
    kept = {k: result[k] for k in ("virgil", "diagnostics", *_quantities(crit)) if k in result}
    return {"draws": {name: values[pick].tolist() for name, values in raw.items()},
            "summary": {name: {"n": size, "mean": float(values.mean()), "std": float(values.std()),
                               "median": float(np.median(values)), "unique": int(np.unique(values).size)}
                        for name, values in raw.items()}, **kept}


def _fit_cases(crit, mode, run_dir, log, start, done):
    """Fit every case that is not in ``done``: the attempt is logged before the fit, the result after it."""
    run_id, suffix = start["run_id"], start["suffix"]
    for case, arm, key in cases(crit, mode):
        if case in done:
            continue
        data, command = run_dir / "data" / f"{case}{suffix}", start["fit_command"][arm]
        used = _command_sha(command)
        if used != start["command_sha256"][arm] or _sha(data.read_bytes()) != start["data_sha256"][case]:
            raise SealedError(f"{case}: the fit command or the data changed during the run: put them back and resume")
        _append(log, {"event": "attempt", "run_id": run_id, "case": case, "time": _now()})
        fitted = _fit(command, data, suffix, crit["fit_timeout_s"])
        raw = fitted.pop("result")
        result = _thin(raw, crit["arms"][arm]["parameters"], crit, [crit["seed"], THINNING, *key[2:]])
        _append(log, {"event": "case", "run_id": run_id, "case": case, "result": result, **fitted,
                      "command_sha256": used, "virgil": _source(raw.get("virgil"))})


def _probe(crit, simulate, commands, suffix):
    """The virgil that the fits of a scored run import, by one trial case per arm; refused unless committed."""
    sources = {}
    with tempfile.TemporaryDirectory() as folder:
        for a, arm in enumerate(crit["arms"]):
            data = pathlib.Path(folder) / f"probe-{a}{suffix}"
            simulate(np.random.default_rng([crit["seed"], STREAMS["trial"], a, 0]), arm, data)
            source = _source(_fit(commands[arm], data, suffix, crit["fit_timeout_s"])["result"].get("virgil"))
            if not source or not source["commit"] or source["dirty"] is not False:
                raise SealedError(f"a scored run needs fits that report a committed, unmodified virgil: {source}")
            sources[arm] = source
    return sources


def _simulate(crit, mode, simulate, folder, suffix):
    """Write every case's data to ``folder``; ``{case: truth}``."""
    truths = {case: simulate(np.random.default_rng(key), arm, folder / f"{case}{suffix}")
              for case, arm, key in cases(crit, mode)}
    return json.loads(json.dumps(truths, default=float))


# ------------------------------------------------------------------------------------------------ run and resume


def run(criteria, simulate, fit_command, run_dir, log, *, mode="trial", faults=None, root=None, suffix=".json"):
    """Simulate every case, fit it, and append each result to ``log``. Nothing is scored here.

    ``root`` is the repository holding the criteria, the harness and the ledger (default: this one)."""
    criteria, log = pathlib.Path(criteria).resolve(), pathlib.Path(log).resolve()
    run_dir, root = pathlib.Path(run_dir).resolve(), pathlib.Path(root or preregistration.ROOT).resolve()
    with _held(log):
        crit = _load(criteria, faults or {})
        seed = crit["seed"]
        if mode == "scored":
            _refuse_a_second_run(seed, root)
        stamp = _stamp(criteria, crit, mode, root)
        commands = _commands(fit_command, list(crit["arms"]), seed, run_dir)
        sources = _probe(crit, simulate, commands, suffix) if mode == "scored" else None
        run_dir.mkdir(parents=True)  # refuses an earlier run's folder
        (run_dir / "data").mkdir()
        (run_dir / "truth").mkdir()
        truths = _simulate(crit, mode, simulate, run_dir / "data", suffix)
        content = gzip.compress(json.dumps(truths, sort_keys=True).encode(), mtime=0)
        (run_dir / "truth" / "truths.json.gz").write_bytes(content)
        hashes = {}
        for case, _, _ in cases(crit, mode):
            data = (run_dir / "data" / f"{case}{suffix}").read_bytes()
            if str(seed).encode() in data:
                raise SealedError(f"the data of {case} hold the seed: a fit could draw the truth from it")
            hashes[case] = _sha(data)
        start = {"event": "start", "run_id": uuid.uuid4().hex[:12], "family": crit["family"], "mode": mode, "time": _now(),
                 **stamp, "criteria_sha256": _sha(criteria.read_bytes()), "suffix": suffix, "virgil": sources,
                 "truths_sha256": _sha(content), "data_sha256": hashes, "fit_command": commands,
                 "command_sha256": {arm: _command_sha(command) for arm, command in commands.items()}}
        if mode == "scored":
            _refuse_a_second_run(seed, root)
        _append(log, start)  # before the ledger: a log that cannot be written must not spend the seed
        if mode == "scored":  # entered, committed and published before the first scored fit
            _enter(root, {"run_id": start["run_id"], "family": crit["family"], "seed": seed, "time": start["time"],
                          "criteria_sha256": start["criteria_sha256"], "log": log.name})
            _published(root, start["run_id"])
        _fit_cases(crit, mode, run_dir, log, start, done=set())
        return start["run_id"]


def _entries(log, run_id):
    """``(the start entry, all entries)`` of one run."""
    entries = [e for e in _read(pathlib.Path(log)) if e["run_id"] == run_id]
    starts = [e for e in entries if e["event"] == "start"]
    if len(starts) != 1:
        raise SealedError(f"the log holds {len(starts)} starts of run {run_id}")
    return starts[0], entries


def _check_unchanged(criteria, run_dir, start):
    """The criteria, the truths and the data of a run are those whose sha256 it logged."""
    if _sha(criteria.read_bytes()) != start["criteria_sha256"]:
        raise SealedError("the run used other criteria than the file now holds")
    for case, digest in start["data_sha256"].items():
        if _sha((run_dir / "data" / f"{case}{start['suffix']}").read_bytes()) != digest:
            raise SealedError(f"the data of {case} changed after the run")
    if _sha((run_dir / "truth" / "truths.json.gz").read_bytes()) != start["truths_sha256"]:
        raise SealedError("the truths are not those whose sha256 was logged before the fits")


def resume(criteria, simulate, run_dir, log, run_id, *, root=None):
    """Fit the cases of an interrupted run that have no result, with the same criteria, harness, commands and data."""
    criteria, log = pathlib.Path(criteria).resolve(), pathlib.Path(log).resolve()
    run_dir, root = pathlib.Path(run_dir).resolve(), pathlib.Path(root or preregistration.ROOT).resolve()
    with _held(log):
        crit = _load(criteria)
        start, entries = _entries(log, run_id)
        if any(e["event"] == "abandoned" for e in entries):
            raise SealedError(f"run {run_id} was declared abandoned")
        _check_unchanged(criteria, run_dir, start)
        stamp = _stamp(criteria, crit, start["mode"], root)
        if stamp["harness"] != start["harness"]:
            raise SealedError("the harness is not the one the run started with")
        commands = _commands(start["fit_command"], list(crit["arms"]), crit["seed"], run_dir)
        if {arm: _command_sha(command) for arm, command in commands.items()} != start["command_sha256"]:
            raise SealedError("the fit command is not the one the run started with")
        if start["mode"] == "scored":
            if run_id not in [entry["run_id"] for entry in _ledger(root)]:
                raise SealedError(f"the ledger does not list scored run {run_id}")
            _published(root, run_id)
            if _probe(crit, simulate, commands, start["suffix"]) != start["virgil"]:
                raise SealedError("the fits import another virgil than the run started with")
        _fit_cases(crit, start["mode"], run_dir, log, start, done={e["case"] for e in entries if e["event"] == "case"})
        return run_id


def abandon(log, run_id, why):
    """Declare that an incomplete run will not be resumed: it can then be scored, and it has not passed."""
    log = pathlib.Path(log).resolve()
    with _held(log):  # not while a run or resume is fitting its cases
        _entries(log, run_id)
        _append(log, {"event": "abandoned", "run_id": run_id, "why": why, "time": _now()})


# ---------------------------------------------------------------------------------------------------------- score


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _read_case(crit, spec, result, truth):
    """``(offsets {parameter: draws - truth}, flagged, warned checks)`` of one logged fit; raises if the case failed."""
    if result is None:
        raise ValueError("no result in the log")
    if "error" in result:
        raise ValueError(result["error"])
    diagnostics = result.get("diagnostics") or {}
    limits = crit.get("convergence") or {}
    for what in ("r_hat", "ess") if limits else ():
        absent = [name for name in spec["parameters"] if not _number(diagnostics.get(what, {}).get(name))]
        if absent:
            raise ValueError(f"no {what} of {absent}")
    if limits and not _number(diagnostics.get("divergence_fraction")):
        raise ValueError("no divergence_fraction")
    if limits and diagnostics["divergence_fraction"] > limits["max_divergence_fraction"]:
        raise ValueError(f"{diagnostics['divergence_fraction']:.2g} of the transitions diverged")
    if limits and not all(diagnostics["r_hat"][name] <= limits["max_r_hat"]
                          and diagnostics["ess"][name] >= limits["min_ess"] for name in spec["parameters"]):
        raise ValueError("not converged")
    checks = diagnostics.get("checks") or {}
    absent = [name for name in _required(crit, spec) if name not in checks]
    if absent:
        raise ValueError(f"required checks absent: {absent}")
    odd = {name: status for name, status in checks.items() if status not in STATUSES}
    if odd:
        raise ValueError(f"a check's status is pass, warn or fail, not {odd}")
    absent = [name for name in _quantities(crit) if not _number(result.get(name))]
    if absent:
        raise ValueError(f"no value of {absent}")
    offsets = {}
    for name in spec["parameters"]:
        offsets[name] = np.asarray(result["draws"][name], float) - truth[name]
        if offsets[name].shape != (crit["draws"],) or not offsets[name].std() > 0:
            raise ValueError(f"{name}: needs {crit['draws']} different draws")
    flagged = any(status == "fail" or status == "warn" and name in crit.get("flag_warnings", [])
                  for name, status in checks.items())
    return offsets, flagged, [name for name, status in checks.items() if status == "warn"]


def _rate(count, n, limit, alpha):
    """A rate with its exact (Clopper-Pearson) interval; it passes if the upper bound is within ``limit``, if any.
    Of no cases nothing is known: the interval is 0 to 1, so any limit below 1 fails."""
    low, high = cp_interval(count, n, alpha) if n else (0.0, 1.0)
    return {"count": count, "n": n, "interval": [low, high], "limit": limit,
            "passed": limit is None or high <= limit}


@functools.lru_cache
def _rank_test():
    """The repository's rank-uniformity test, ``rank_pvalues`` of scripts/sbc_numpyro.py."""
    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "sbc_numpyro.py"
    spec = importlib.util.spec_from_file_location("sbc_numpyro_ranks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.rank_pvalues


def _statistics(offset, prior_std):
    """The statistics of one parameter from ``offset``, cases x draws, and the pulls."""
    sd = offset.std(axis=1, ddof=1)
    pull = offset.mean(axis=1) / sd
    low, high = np.quantile(offset, [0.16, 0.84], axis=1)
    out = np.abs(pull) > OUTLIER
    return {"n": len(offset), "width_ratio": float(np.median(sd) / prior_std),
            "pull_mean": float(pull[~out].mean()) if not out.all() else None,
            "pull_spread": float(1.4826 * np.median(np.abs(pull - np.median(pull)))),  # robust std
            "coverage_68": float(np.mean((low <= 0) & (high >= 0)))}, pull


def _score_arm(crit, spec, ids, truths, results):
    """One arm. Failed cases count against the failure rate; the statistics are of the others."""
    good, failures, flagged, warnings, timeouts = {}, {}, {}, collections.Counter(), []
    for case in ids:
        try:
            good[case], flagged[case], warned = _read_case(crit, spec, results.get(case), truths[case])
            warnings.update(warned)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            failures[case] = str(e)
            if (results.get(case) or {}).get("timeout"):
                timeouts.append(case)
    alpha, n = crit["rate_alpha"], len(ids)
    unflagged = [case for case in good if not flagged[case]]

    def limit(key):
        return spec.get(key, crit.get(key))

    rates = {"failures": _rate(len(failures), n, limit("max_failure_rate"), alpha),
             "flags": _rate(len(good) - len(unflagged), n, limit("max_flag_rate"), alpha)}
    if limit("max_wide_rate") is not None:  # a median width passes a fit that ignores the data in some cases
        wide = sum(any(good[case][name].std(ddof=1) > crit["parameters"][name]["max_width_ratio"]
                       * crit["parameters"][name]["prior_std"] for name in spec["parameters"]) for case in unflagged)
        rates["wide"] = _rate(wide, len(unflagged), limit("max_wide_rate"), alpha)
    if "max_wrong_unflagged_rate" in spec:
        def wrong(case, rule):
            if "result" in rule:
                name = rule["result"]
                return abs(results[case][name] / truths[case][name] - 1) > rule["beyond_relative"]
            return np.linalg.norm([np.median(good[case][name]) for name in rule["parameters"]]) > rule["beyond"]

        count = sum(any(wrong(case, rule) for rule in spec["wrong_if"]) for case in unflagged)
        rates["wrong_unflagged"] = _rate(count, n, spec["max_wrong_unflagged_rate"], alpha)
    if "false_detection" in spec:
        rule = spec["false_detection"]
        absent = [case for case in ids if truths[case][rule["parameter"]] < rule["below"]]
        claimed = sum(results[case]["diagnostics"]["checks"][rule["check"]] == rule.get("status", "pass")
                      for case in absent if case in good)
        rates["false_detections"] = {"count": claimed, "n": len(absent), "passed": None}  # reported, not scored
    reasons = [name for name, rate in rates.items() if rate["passed"] is not None and not rate["passed"]]
    if len(unflagged) < spec.get("min_unflagged", 0):
        reasons.append("too few unflagged cases")
    used = unflagged if spec["score"] == "ranks" and spec.get("ranks_on") == "unflagged" else list(good)
    stats, p_values = {}, {}
    for name in spec["parameters"] if used else []:
        parameter = crit["parameters"][name]
        offset = np.array([good[case][name] for case in used])  # cases x draws
        stats[name], pull = _statistics(offset, parameter["prior_std"])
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
        outliers = stats[name]["outliers"] = _rate(int((np.abs(pull) > OUTLIER).sum()), len(used),
                                                   bands["max_outlier_rate"], alpha)
        inside = {"pull_spread": bands["pull_spread"][0] <= stats[name]["pull_spread"] <= bands["pull_spread"][1],
                  "pull_mean": mean is not None and abs(mean) <= bands["pull_mean"],
                  "coverage_68": bands["coverage_68"][0] <= stats[name]["coverage_68"] <= bands["coverage_68"][1],
                  "outliers": outliers["passed"]}
        reasons += [f"{name}: {test} outside its band" for test, passed in inside.items() if not passed]
    if not used:
        reasons.append("nothing to score")
    reported = {}  # parameters that this arm does not score
    for name in set(crit["parameters"]) - set(spec["parameters"]):
        offset = [np.asarray(results[case]["draws"][name]) - truths[case][name]
                  for case in used if name in results[case]["draws"]]
        if offset:
            reported[name] = _statistics(np.array(offset), crit["parameters"][name]["prior_std"])[0]
    return {"n": n, "unflagged": len(unflagged), "failed_cases": failures, "timeouts": timeouts, "rates": rates,
            "parameters": stats, "reported_only": reported, "warnings": dict(warnings), "rank_p_values": p_values,
            "reasons": reasons}


def _judge(crit, ids, truths, results):
    """Every arm, then the rank tests of all arms as one family."""
    arms = {arm: _score_arm(crit, spec, ids[arm], truths, results) for arm, spec in crit["arms"].items()}
    p_values = {(arm, test): p for arm, result in arms.items() for test, p in result["rank_p_values"].items()}
    size = sum(len(spec["parameters"]) * len(crit["rank_tests"])
               for spec in crit["arms"].values() if spec["score"] == "ranks")
    for arm, test in holm(p_values, size, crit["family_alpha"]) if p_values else []:
        arms[arm]["reasons"].append(f"{test}: ranks not uniform")
    for result in arms.values():
        result["passed"] = not result["reasons"]
    return arms


def _verdict(crit, mode, truths, results, faults):
    """The arms, each planted fault, and whether all arms passed and every fault was caught."""
    ids = {arm: [] for arm in crit["arms"]}
    for case, arm, _ in cases(crit, mode):
        ids[arm].append(case)
    arms = _judge(crit, ids, truths, results)
    passed = all(arm["passed"] for arm in arms.values())
    found = {}
    for name, damage in faults.items():
        damaged = _judge(crit, ids, truths, damage(copy.deepcopy(results)))
        # a fault is only "caught" if the same run passes without it
        found[name] = {"caught": not all(arm["passed"] for arm in damaged.values()) if passed else None,
                       "reasons": {arm: result["reasons"] for arm, result in damaged.items()}}
    return {"arms": arms, "faults": found,
            "passed": passed and all(found[name]["caught"] is True for name in crit["faults"])}


def score(criteria, run_dir, log, run_id, *, faults=None, root=None, out=None):
    """The summary of a logged run. Refused if the harness, or anything with a sha256 in the log, has changed."""
    criteria, run_dir, faults = pathlib.Path(criteria).resolve(), pathlib.Path(run_dir), faults or {}
    root = pathlib.Path(root or preregistration.ROOT).resolve()
    crit = _load(criteria, faults)
    start, entries = _entries(log, run_id)
    mode, listed = start["mode"], _ledger(root)
    _check_unchanged(criteria, run_dir, start)
    if _harness(root) != start["harness"]:
        raise SealedError("the harness is not the one the run started with: score it at commit "
                          f"{start['harness_commit']}")
    if mode == "scored":
        if _dirty(str(root)) is not False:
            raise SealedError("a scored run is scored by a committed, unmodified harness")
        if run_id not in [entry["run_id"] for entry in listed]:
            raise SealedError(f"the ledger does not list scored run {run_id}")
    truths = json.loads(gzip.decompress((run_dir / "truth" / "truths.json.gz").read_bytes()))

    arm_of = {case: arm for case, arm, _ in cases(crit, mode)}
    results, virgils = {}, {}
    for e in entries:
        if e["event"] != "case":
            continue
        if e["case"] in results:
            raise SealedError(f"{e['case']} is logged twice: a case is run once")
        for what, found, expected in (
            ("data", e["data_sha256"], start["data_sha256"][e["case"]]),
            ("fit command", e["command_sha256"], start["command_sha256"][arm_of[e["case"]]]),
        ):
            if found != expected:
                raise SealedError(f"{e['case']}: the {what} does not match its sha256 in the log")
        if "error" not in e["result"]:
            virgils[json.dumps(e["virgil"], sort_keys=True)] = e["virgil"]
        results[e["case"]] = e["result"]
    if len(virgils) > 1:
        raise SealedError(f"the fits of one run imported more than one virgil: {list(virgils)}")
    virgil = next(iter(virgils.values()), None)
    if mode == "scored" and virgils and not (virgil and virgil["commit"] and virgil["dirty"] is False):
        raise SealedError(f"the fits of a scored run imported no committed, unmodified virgil: {virgil}")
    abandoned = [e["why"] for e in entries if e["event"] == "abandoned"]
    missing = [case for case in arm_of if case not in results]
    if missing and not abandoned:
        raise SealedError(f"{len(missing)} cases have no result: resume the run, or declare it abandoned")

    attempts = collections.Counter(e["case"] for e in entries if e["event"] == "attempt")
    kept = ("run_id", "family", "mode", "criteria_commit", "criteria_sha256", "harness_commit", "harness_dirty",
            "signed_by", "truths_sha256", "fit_command")
    summary = {key: start[key] for key in kept}
    others = [entry for entry in listed if entry["family"] == crit["family"] and entry["run_id"] != run_id]
    changed = any(entry["criteria_sha256"] != start["criteria_sha256"] for entry in others)
    summary.update(
        label=", ".join([("scored" if mode == "scored" else "trial under proposed criteria"),
                         *(["repeated family"] if others else []),
                         *(["criteria changed after a scored run"] if changed else []),
                         *(["abandoned"] if abandoned else [])]),
        scoring_commit=_git(root, "rev-parse", "HEAD"), virgil=virgil, scored_runs=listed,
        repeated_family=[entry["run_id"] for entry in others], abandoned=abandoned, never_fitted=len(missing),
        retried={case: count for case, count in attempts.items() if count > 1},
        **_verdict(crit, mode, truths, results, faults))
    summary["passed"] = summary["passed"] and not abandoned
    if out:
        pathlib.Path(out).write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    return summary


# ------------------------------------------------------------------------------------------------------ rehearsal


def _stand_in(crit, spec, truth, rng):
    """The result of a perfect fit: a Gaussian posterior that is exactly calibrated, every check passing."""
    draws = {}
    for name, parameter in crit["parameters"].items():
        if name in truth:
            width = STAND_IN_WIDTH * parameter["max_width_ratio"] * parameter["prior_std"]
            draws[name] = (truth[name] + width * (rng.standard_normal() + rng.standard_normal(4 * crit["draws"] + 4)))
    checks = dict.fromkeys(_required(crit, spec), "pass")
    rule = spec.get("false_detection")
    if rule and truth[rule["parameter"]] < rule["below"]:
        checks[rule["check"]] = "warn"  # nothing there, and it says so
    named = {"r_hat": 1.0, "ess": 1e4}
    diagnostics = {what: dict.fromkeys(crit["parameters"], value) for what, value in named.items()}
    diagnostics["divergence_fraction"] = 0.0
    return {"draws": draws, "diagnostics": {**diagnostics, "checks": checks},
            **{name: truth[name] for name in _quantities(crit)}}


def rehearse(criteria, simulate, trial_seed, *, faults=None, root=None, suffix=".json"):
    """The scored counts and rules with a stand-in perfect fit on a trial seed: it must pass, and each planted fault
    must be caught. It tests the rules and the wiring, not virgil and not the power at virgil's widths."""
    criteria, faults = pathlib.Path(criteria).resolve(), faults or {}
    root = pathlib.Path(root or preregistration.ROOT).resolve()
    crit = _load(criteria, faults, timed=False)
    if trial_seed == crit["seed"] or any(entry["seed"] == trial_seed for entry in _ledger(root)):
        raise SealedError("a rehearsal takes a trial seed, never a registered one")
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        truths = {}
        for case, arm, key in cases(crit, "scored"):
            path = folder / f"case{suffix}"
            found = simulate(np.random.default_rng([trial_seed, STREAMS["trial"], *key[2:]]), arm, path)
            truths[case] = json.loads(json.dumps(found, default=float))
    results = {}
    for case, arm, key in cases(crit, "scored"):
        spec = crit["arms"][arm]
        raw = _stand_in(crit, spec, truths[case], np.random.default_rng([trial_seed, 4, *key[2:]]))
        results[case] = _thin(raw, spec["parameters"], crit, [trial_seed, THINNING, *key[2:]])
    return {"family": crit["family"], "trial_seed": trial_seed, **_verdict(crit, "scored", truths, results, faults)}
