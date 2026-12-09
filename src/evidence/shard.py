"""Run one shard of the suite (VR-1 V03).

``pytest --shard K/N`` runs the test files assigned to shard K of N (K from 1) and no others. Files are packed
whole, greedily, from the durations in ``trust/shards.yml``: files in descending order of duration, each onto the
shard with the least load so far (ties go to the lower index). A test file missing from the table goes to the last
shard, so a new file is never dropped. The packing reads only the table and N, so it does not depend on what else
was collected, on ``-m``, or on the machine.

Files that belong to other shards are not collected at all (``pytest_ignore_collect``), so their modules are not
imported and their import-time skips leave no record here. Nothing is deselected: the evidence header's
``deselected`` count is unchanged by sharding, and a release run still reports zero.

``--shard-manifest PATH`` writes the ids a run collected, as JSON ``{"ids": [...]}``: the ids of tests in modules
that skipped themselves at import (the evidence plugin records those from the file), then the ids that have
items: the order a serial run writes records in. Made once, without ``--shard``, in the same workflow as the shards, it is what ``scripts/merge_evidence.py``
checks the merged id set against. It is written with ``--collect-only`` too.

The plugin sets ``VV_SHARD`` to ``K/N`` for the run, so each evidence record carries its shard. Nothing here
changes a record otherwise: a sharded run's records equal a serial run's apart from ``shard``, ``duration_s`` and
the header.
"""

import json
import math
import os
import pathlib

import pytest
import yaml

TABLE = pathlib.Path(__file__).resolve().parents[2] / "trust" / "shards.yml"
_PLAN = pytest.StashKey[dict]()
_MANIFEST = pytest.StashKey[list]()
_PREVIOUS = pytest.StashKey[object]()


def parse_shard(text):
    """``"K/N"`` as ``(k, n)``; ValueError unless 1 <= K <= N."""
    try:
        k, n = (int(part) for part in text.split("/"))
    except ValueError:
        raise ValueError(f"--shard wants K/N, got {text!r}") from None
    if not 1 <= k <= n:
        raise ValueError(f"--shard K/N needs 1 <= K <= N, got {text!r}")
    return k, n


def load_durations(path=TABLE):
    """``{test file: seconds}`` from ``trust/shards.yml`` (``files:`` maps a path relative to the repository root to
    seconds)."""
    data = yaml.safe_load(pathlib.Path(path).read_text()) or {}
    files = data.get("files") if isinstance(data, dict) else None
    if files is None:
        files = {}
    if not isinstance(files, dict):
        raise ValueError(f"{path}: `files:` must map test files to seconds")
    out = {}
    for name, seconds in files.items():
        value = float(seconds)  # ValueError / TypeError on a non-number
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{path}: {name}: duration {seconds!r} is not a finite non-negative number")
        out[str(name)] = value
    return out


def pack(durations, n):
    """``{test file: shard index in 1..n}`` for every file of the table: greedy, longest first, onto the least
    loaded shard, ties to the lower index; equal durations in name order."""
    load = [0.0] * n
    plan = {}
    for name, seconds in sorted(durations.items(), key=lambda kv: (-kv[1], kv[0])):
        k = min(range(n), key=lambda i: (load[i], i))
        load[k] += seconds
        plan[name] = k + 1
    return plan


def loads(durations, n):
    """Seconds per shard under :func:`pack`, plus the ones a file missing from the table adds (nothing: it has no
    duration)."""
    plan = pack(durations, n)
    out = [0.0] * n
    for name, k in plan.items():
        out[k - 1] += durations[name]
    return out


def shard_of(relpath, plan, n):
    """The shard a test file runs in: its table entry, else the last shard."""
    return plan.get(relpath, n)


def pytest_addoption(parser):
    group = parser.getgroup("shard")
    group.addoption("--shard", metavar="K/N", default=None,
                    help="run shard K of N: whole test files, packed by trust/shards.yml (VR-1 V03)")
    group.addoption("--shard-table", metavar="PATH", default=None,
                    help="durations table to pack from (default: trust/shards.yml)")
    group.addoption("--shard-manifest", metavar="PATH", default=None,
                    help="write the collected test ids to PATH as JSON (use it without --shard for the full set)")


def pytest_configure(config):
    config.stash[_MANIFEST] = []
    _config_ref["config"] = config
    spec = config.getoption("--shard")
    if not spec:
        return
    try:
        k, n = parse_shard(spec)
        table = config.getoption("--shard-table") or TABLE
        plan = pack(load_durations(table), n)
    except (ValueError, TypeError, OSError, yaml.YAMLError) as e:
        raise pytest.UsageError(str(e)) from None
    config.stash[_PLAN] = {"k": k, "n": n, "plan": plan}
    config.stash[_PREVIOUS] = os.environ.get("VV_SHARD")
    os.environ["VV_SHARD"] = f"{k}/{n}"  # read by evidence.fields.shard() for every record


def pytest_unconfigure(config):
    _config_ref.clear()
    if _PREVIOUS in config.stash:  # leave the environment as found (in-process runs, child processes)
        previous = config.stash[_PREVIOUS]
        if previous is None:
            os.environ.pop("VV_SHARD", None)
        else:
            os.environ["VV_SHARD"] = previous


def _relpath(config, path):
    try:
        return pathlib.Path(path).resolve().relative_to(config.rootpath.resolve()).as_posix()
    except ValueError:
        return None


def _is_test_file(path):
    name = pathlib.Path(path).name
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def pytest_ignore_collect(collection_path, config):
    sharding = config.stash.get(_PLAN, None)
    if sharding is None or not _is_test_file(collection_path):
        return None
    rel = _relpath(config, collection_path)
    if rel is None:
        return None
    return True if shard_of(rel, sharding["plan"], sharding["n"]) != sharding["k"] else None


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Safety net behind ``pytest_ignore_collect``: nothing of another shard stays in the run. It goes first, before
    the ``-m`` and ``-k`` deselection, and removes items without calling ``pytest_deselected``, so they are not counted
    as deselected (a count each shard would report, and the merge would sum)."""
    sharding = config.stash.get(_PLAN, None)
    if sharding is None:
        return
    keep = []
    for item in items:
        rel = _relpath(config, item.path)
        if rel is None or shard_of(rel, sharding["plan"], sharding["n"]) == sharding["k"]:
            keep.append(item)
    items[:] = keep


def pytest_collectreport(report):
    """Collection-skipped modules have no items; their tests are in the manifest by id, as the evidence plugin
    records them. Appended in collection order, with the items' ids added in ``pytest_collection_finish``."""
    if not report.skipped or not report.nodeid.endswith(".py"):
        return
    config = _config_ref.get("config")
    if config is None or not config.getoption("--shard-manifest", default=None):
        return
    from . import plugin  # the same reader the evidence plugin uses for these records

    try:
        tests = plugin.tests_in_file(config.rootpath / report.nodeid)
    except (OSError, SyntaxError, ValueError):
        return
    config.stash[_MANIFEST].extend(f"{report.nodeid}::{name}" for name, _, _, claims in tests if claims)


_config_ref = {}


@pytest.hookimpl(trylast=True)
def pytest_collection_finish(session):
    config = session.config
    path = config.getoption("--shard-manifest")
    if not path:
        return
    # in the order a serial run writes records: module-level skips (at collection), then the items
    from . import plugin

    # only items that get a record: the evidence plugin writes none for a test without a validates marker
    ids = config.stash[_MANIFEST] + [item.nodeid for item in session.items if plugin._claims(item)]
    pathlib.Path(path).write_text(json.dumps({"ids": ids}, indent=0) + "\n")
