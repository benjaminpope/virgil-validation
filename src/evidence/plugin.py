"""pytest plugin: the ``validates`` marker, the ``metric`` fixture and the
``--evidence PATH`` option (see evidence/__init__.py)."""

import ast
import functools
import importlib
import json
import math
import os
import pathlib
import re

import pytest

from . import KINDS, ROOTS, fields
from . import via as _via
from .meta import invocation, run_header

_RECORDS = pytest.StashKey[list]()
_STAMP = pytest.StashKey[dict]()
_HEADER = pytest.StashKey[dict]()
_DESELECTED = pytest.StashKey[list]()
_CONFIG = {}


def pytest_addoption(parser):
    parser.addoption(
        "--evidence",
        metavar="PATH",
        default=None,
        help="write evidence records (JSON lines) to PATH",
    )
    parser.addoption(
        "--require-validates",
        action="store_true",
        help="fail collection if a test has no validates marker",
    )


def record(name, value):
    """Record a number with the evidence of the running test, e.g. the
    largest difference an assertion checked. Usable from helpers that have
    no access to fixtures."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"metric {name!r} must be finite, got {value!r}")
    item = _CONFIG.get("item")
    if item is None:
        return value
    item.user_properties.append((name, value))
    return value


def _has_attribute(dotted):
    """Whether the dotted path (``package.module.name``) imports in the installed environment."""
    module, _, name = dotted.rpartition(".")
    try:
        return hasattr(importlib.import_module(module), name)
    except ImportError:
        return False


def stamp_campaign(summary, requires=None):
    """For a test that reads a campaign summary (``trust/campaigns/*.json``): put the commits the summary was made at
    into the test's evidence record, as ``virgil_commit`` and ``criteria_commit``. The Trust page reads a test's
    ``virgil_commit`` in preference to its run's, so a campaign measured on one virgil commit is shown at that commit
    whichever virgil the run installed. A summary without a ``criteria_commit`` predates the criteria-commit scheme and is
    not gate evidence (AGENTS.md), one without a ``virgil_commit`` cannot be placed, and one whose ``virgil_dirty`` is
    true or missing ran on an edited or unknown virgil tree: all skip. The record also carries ``virgil_dirty: false``,
    which ``scripts/trust.py --strict-provenance`` requires of a stamped record. ``check_evidence_pin.py --release``
    fails a stamped record at any commit but the release's.

    ``requires`` names the dotted attribute of the installed virgil the campaign tests (``"virgil.metrics.ring_features"``).
    When the installed virgil lacks it the test skips, so a summary made on a newer virgil than the one pinned is not
    gate evidence for a release that does not ship the feature. The exclusion is keyed to the feature, not to a release
    name: where the feature exists, a stale summary is stamped with its own commit and fails the release gate."""
    if requires and not _has_attribute(requires):
        pytest.skip(f"the installed virgil has no {requires}: this campaign is not evidence for this virgil")
    if not summary.get("criteria_commit"):
        pytest.skip("the committed summary has no criteria_commit (it predates the criteria-commit scheme): "
                    "not gate evidence; rerun the campaign at the release commit")
    if not summary.get("virgil_commit"):
        pytest.skip("the committed summary does not say which virgil commit it ran on: rerun the campaign")
    if summary.get("virgil_dirty") is not False:
        pytest.skip("the committed summary does not record a clean virgil tree (virgil_dirty is "
                    f"{summary.get('virgil_dirty')!r}): rerun the campaign from a clean virgil checkout")
    item = _CONFIG.get("item")
    if item is not None:
        item.stash[_STAMP] = {"virgil_commit": summary["virgil_commit"], "virgil_dirty": False,
                              "criteria_commit": summary["criteria_commit"]}


def metrics_of(user_properties):
    """{name: value} of the recorded properties. A name recorded more than once keeps every value, as a list in
    recording order (``dict()`` would keep only the last, hiding the other numbers a test checked)."""
    values = {}
    for name, value in user_properties:
        values.setdefault(name, []).append(value)
    return {name: v[0] if len(v) == 1 else v for name, v in values.items()}


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _CONFIG["item"] = item
    try:
        yield
    finally:
        _CONFIG["item"] = None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Watch the workers (a ``.py`` script run through ``subprocess.run`` or ``Popen``) a test starts, setup to teardown,
    and record the reference nodes it loads for ``via`` (see via.py)."""
    started = set()
    _CONFIG["workers"] = started
    launched = []
    _CONFIG["launched"] = launched
    _via.set_item(item.nodeid)
    fields.start_monitoring()
    try:
        with fields.watch_workers(started, launched):
            yield
    finally:
        fields.stop_monitoring()
        _via.set_item(None)
        _CONFIG["workers"] = None


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    _via.push_fixture(fixturedef)
    try:
        yield
    finally:
        _via.pop_fixture()


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "validates(obj, *more, roots, kind='check', tier='A', headline=None): "
        "the virgil objects (or our references) this test validates, against "
        "which roots of trust, and optionally which recorded metric "
        "summarises it on the Trust page; via=[...] names reference nodes "
        "(crosscheck.*, external_bridge.*, virgil_bridge*) the check relies on "
        "that the recorder cannot see (code started outside _subprocess.run)",
    )
    config.stash[_RECORDS] = []
    config.stash[_DESELECTED] = []
    _CONFIG["config"] = config
    _via.install_recorder()
    _via.install_import_recorder()


@functools.lru_cache(maxsize=1)
def _golden_names():
    """Names listed in trust/golden.yml (the only golden roots that count)."""
    import yaml

    path = pathlib.Path(__file__).resolve().parents[2] / "trust" / "golden.yml"
    return frozenset(yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else frozenset()


def _claims(item, runtime=frozenset()):
    base_via = set(_via.static_via(str(item.path))) | set(runtime)
    claims = []
    for mark in item.iter_markers("validates"):
        objects = list(mark.args)
        roots = list(mark.kwargs.get("roots", ()))
        kind = mark.kwargs.get("kind", "check")
        tier = mark.kwargs.get("tier", "A")
        headline = mark.kwargs.get("headline")
        if not objects or not roots:
            raise pytest.UsageError(f"{item.nodeid}: validates needs objects and roots")
        bad = [r for r in roots if r not in ROOTS and not r.startswith("golden:")]
        if bad or kind not in KINDS or tier not in ("A", "B", "C"):
            raise pytest.UsageError(
                f"{item.nodeid}: unknown roots {bad}, kind {kind!r} or tier {tier!r}"
            )
        unlisted = [r for r in roots if r.startswith("golden:") and r[7:] not in _golden_names()]
        if unlisted:
            raise pytest.UsageError(
                f"{item.nodeid}: golden roots {unlisted} are not listed in trust/golden.yml"
            )
        via = base_via | set(mark.kwargs.get("via", ()))
        prop = mark.kwargs.get("property", ())
        claim = {"objects": objects, "roots": roots, "kind": kind, "tier": tier,
                 "via": sorted(via - set(objects)),
                 "properties": [prop] if isinstance(prop, str) else list(prop)}
        if headline is not None:
            claim["headline"] = str(headline)
        claims.append(claim)
    return claims


def pytest_collection_modifyitems(config, items):
    # fail early on malformed markers, even without --evidence
    missing = []
    bad_xfail = []
    for item in items:
        claims = _claims(item)
        if not claims:
            missing.append(item.nodeid)
            continue
        xfail_marks = list(item.iter_markers("xfail"))
        has_finding = any(c["kind"] in ("finding", "upstream") for c in claims)
        if xfail_marks:
            if not all(m.kwargs.get("strict") is True for m in xfail_marks):
                bad_xfail.append(f"{item.nodeid}: xfail must set strict=True")
            if not has_finding:
                bad_xfail.append(
                    f"{item.nodeid}: xfail requires kind='finding' or kind='upstream'"
                )
            if not all(m.kwargs.get("raises") for m in xfail_marks):
                bad_xfail.append(
                    f"{item.nodeid}: xfail must set raises=<exception class> "
                    "(a strict xfail counts only the failure it states)"
                )
            else:
                for m in xfail_marks:
                    raises = m.kwargs["raises"]
                    classes = raises if isinstance(raises, tuple) else (raises,)
                    if any(c in (Exception, BaseException) for c in classes):
                        bad_xfail.append(
                            f"{item.nodeid}: xfail raises= must name the specific exception class, "
                            "not Exception or BaseException (they match any failure, including an API change)"
                        )
                        break
        elif has_finding:
            bad_xfail.append(
                f"{item.nodeid}: kind='finding' or 'upstream' requires @pytest.mark.xfail(strict=True, raises=<exception class>)"
            )
    if missing and config.getoption("--require-validates"):
        raise pytest.UsageError(
            "tests without a validates marker (docs/method/index.md):\n  "
            + "\n  ".join(missing)
        )
    if bad_xfail:
        raise pytest.UsageError(
            "invalid xfail / finding markers:\n  " + "\n  ".join(bad_xfail)
        )


@pytest.fixture
def metric(record_property):
    """Record a number with the evidence: ``metric("max_dV2", err)``."""

    def record(name, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"metric {name!r} must be finite, got {value!r}")
        record_property(name, value)
        return value

    return record


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    report.validates = _claims(item, _via.recorded_via(item))
    report.validates_where = {**_where(item), **item.stash.get(_STAMP, {})}
    # call phase only: a headline metric recorded in fixture teardown (after a yield) is not yet in user_properties here
    # and would fail with a misleading "not a recorded metric"; record headline metrics in the test body
    if call.when == "call" and report.passed and not hasattr(report, "wasxfail"):
        recorded = {name for name, _ in report.user_properties}
        for claim in report.validates:
            name = claim.get("headline")
            if name is not None and name not in recorded:
                report.outcome = "failed"
                report.longrepr = f"headline {name} is not a recorded metric"
                break


def _where(item):
    """The test's line (1-based) and the first paragraph of its docstring,
    for the Trust page's description of each check."""
    doc = getattr(getattr(item, "function", None), "__doc__", None) or ""
    first = " ".join(doc.strip().split("\n\n")[0].split())
    return {"line": item.location[1] + 1, "doc": first}


def _outcome(report):
    if hasattr(report, "wasxfail"):
        return "xfailed" if report.skipped else "xpassed"
    return report.outcome


def pytest_runtest_logreport(report):
    """One record per test, finished only at teardown, so that a failure
    in any phase decides the outcome as pytest's own summary does: a
    failing setup or teardown is an error even if the body passed."""
    claims = getattr(report, "validates", None)
    if not claims:
        return
    pending = _CONFIG.setdefault("pending", {})
    if report.when == "setup":
        if report.outcome != "passed":
            pending[report.nodeid] = (
                "error" if report.failed else _outcome(report),
                report,
            )
    elif report.when == "call":
        pending[report.nodeid] = (_outcome(report), report)
    elif report.when == "teardown":
        outcome, decisive = pending.pop(report.nodeid, (None, None))
        if outcome is None:
            return
        if report.failed:
            outcome = "error"
        records = _CONFIG["config"].stash[_RECORDS]
        files = fields.executed_files()
        extra = {
            # why a test skipped, at setup or at call (N10); None for any other outcome
            "skip_reason": _skip_reason(decisive) if outcome == "skipped" else None,
            # what the test loaded and ran (N9): record only, no verdict reads it
            "roots_seen": fields.roots_seen(_CONFIG.get("workers") or (), files),
            "workers": sorted(_CONFIG.get("workers") or ()),
            "virgil_files": fields.virgil_files(files),
            # a subprocess runs Python this process cannot see: its files are then incomplete (VR-2 refuses to carry over)
            "virgil_files_complete": None if files is None else not _CONFIG.get("launched"),
            "seed_offset": fields.seed_offset(),
            "shard": fields.shard(),
        }
        for claim in claims:
            records.append(
                {
                    "record": "test",
                    "test": report.nodeid,
                    **claim,
                    "outcome": outcome,
                    **extra,
                    "duration_s": round(decisive.duration, 3),
                    # the teardown report carries every recorded property
                    "metrics": metrics_of(report.user_properties),
                    **getattr(report, "validates_where", {}),
                }
            )


def pytest_sessionstart(session):
    # The provenance of the code under test, taken before any test runs and
    # before the evidence file exists: in CI that file is written into the
    # checkout, and an untracked file there would mark the run dirty.
    if session.config.getoption("--evidence"):
        session.config.stash[_HEADER] = run_header(evidence=session.config.getoption("--evidence"))


def pytest_sessionfinish(session):
    path = session.config.getoption("--evidence")
    if not path:
        return
    header = session.config.stash.get(_HEADER, None) or run_header(evidence=path)
    # known only now: what the run was asked to select and what it left out
    deselected = len(set(session.config.stash.get(_DESELECTED, ())))
    header["invocation"] = {**invocation(session.config), "deselected": deselected}
    # provenance by content, not by declaration (N1)
    header.update(fields.header_fields(deselected))
    with open(path, "w") as f:
        f.write(json.dumps(header) + "\n")
        for record in session.config.stash[_RECORDS]:
            f.write(json.dumps(record) + "\n")


# Collection skips: a module that skips itself at import has no test items, so
# the hooks above never see it. Its tests are recorded here, from the file.

REQUIRE_VIRGIL_ENV = "VV_REQUIRE_VIRGIL_IMPORTS"
_IMPORT_SKIP = re.compile(r"could not import '(virgil(?:\.[\w.]+)?)'(?:: (.*))?", re.S)


def pytest_deselected(items):
    config = _CONFIG.get("config")
    if config is not None:
        config.stash[_DESELECTED].extend(item.nodeid for item in items)


def _skip_reason(report):
    longrepr = report.longrepr
    reason = longrepr[2] if isinstance(longrepr, tuple) and len(longrepr) == 3 else str(longrepr)
    return reason.removeprefix("Skipped: ")


def _missing_virgil(reason):
    """True when a module skipped because virgil, or a virgil module, is not
    there. A virgil module that fails because an optional extra is missing
    (``No module named 'casatools'``) is not: that skip is legitimate."""
    found = _IMPORT_SKIP.match(reason)
    if not found:
        return False
    missing = re.search(r"No module named '([^']+)'", found.group(2) or "")
    return missing is None or missing.group(1).split(".")[0] == "virgil"


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """With ``VV_REQUIRE_VIRGIL_IMPORTS=1`` (set in CI) a test file that skips
    because a ``virgil.*`` module is missing is a collection error, so that a
    renamed or removed virgil module cannot silently remove its tests."""
    is_module = isinstance(collector, pytest.Module)
    previous = _via.set_collecting(collector.path) if is_module else None
    try:
        outcome = yield
    finally:
        if is_module:
            _via.set_collecting(previous)
    report = outcome.get_result()
    if (
        report.skipped
        and isinstance(collector, pytest.Module)
        and os.environ.get(REQUIRE_VIRGIL_ENV) == "1"
    ):
        reason = _skip_reason(report)
        if _missing_virgil(reason):
            report.outcome = "failed"
            report.longrepr = (
                f"{collector.nodeid}: {reason}\n"
                f"{REQUIRE_VIRGIL_ENV}=1: a missing virgil module is an error, not a skip. "
                "Its tests would otherwise vanish from the evidence."
            )


def _marker_claim(call):
    """A validates(...) call node as a claim, read from literals only."""
    def literal(node):
        try:
            return ast.literal_eval(node)
        except ValueError:
            return None

    objects = [
        a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
    ] or ["<computed>"]
    kwargs = {k.arg: literal(k.value) for k in call.keywords if k.arg}
    prop = kwargs.get("property") or ()
    roots = kwargs.get("roots") or ()
    headline = kwargs.get("headline")
    claim = {
        "objects": objects,
        "roots": [roots] if isinstance(roots, str) else list(roots),
        "kind": kwargs.get("kind") or "check",
        "tier": kwargs.get("tier") or "A",
        "via": sorted(set(kwargs.get("via") or ()) - set(objects)),
        "properties": [prop] if isinstance(prop, str) else list(prop),
    }
    if headline is not None:
        claim["headline"] = str(headline)
    return claim


def _validates_calls(node):
    """The validates markers in an assignment value or a decorator."""
    return [
        n for n in ast.walk(node)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "validates"
    ]


def tests_in_file(path):
    """[(name, line, doc, claims)] for every test function of a file, read
    with the AST because the file could not be imported. Module-level
    ``pytestmark`` claims apply to every test."""
    tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
    module = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            module += [_marker_claim(c) for c in _validates_calls(node.value)]
    found = []

    def visit(body, prefix):
        for node in body:
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                visit(node.body, prefix + node.name + "::")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                own = [_marker_claim(c) for d in node.decorator_list for c in _validates_calls(d)]
                doc = ast.get_docstring(node) or ""
                first = " ".join(doc.strip().split("\n\n")[0].split())
                found.append((prefix + node.name, node.lineno, first, module + own))

    visit(tree.body, "")
    return found


def pytest_collectreport(report):
    """One ``skipped`` record, with ``phase: "collection"`` and the reason, for
    each test function of a module that skipped itself at import."""
    if not report.skipped or not report.nodeid.endswith(".py"):
        return
    config = _CONFIG.get("config")
    if config is None:
        return
    reason = _skip_reason(report)
    try:
        tests = tests_in_file(config.rootpath / report.nodeid)
    except (OSError, SyntaxError, ValueError):  # ValueError includes UnicodeDecodeError
        return
    records = config.stash[_RECORDS]
    unmarked = [f"{report.nodeid}::{name}" for name, _, _, claims in tests if not claims]
    if unmarked and config.getoption("--require-validates"):
        # the skipped module has no items, so pytest_collection_modifyitems never sees these
        raise pytest.UsageError(
            "tests without a validates marker (docs/method/index.md):\n  "
            + "\n  ".join(unmarked)
        )
    for name, line, doc, claims in tests:
        for claim in claims:
            records.append(
                {
                    "record": "test",
                    "test": f"{report.nodeid}::{name}",
                    **claim,
                    "outcome": "skipped",
                    "phase": "collection",
                    "reason": reason,
                    "skip_reason": reason,
                    "roots_seen": [],
                    "workers": [],
                    "virgil_files": [],
                    "virgil_files_complete": True,
                    "seed_offset": fields.seed_offset(),
                    "shard": fields.shard(),
                    "duration_s": 0.0,
                    "metrics": {},
                    "line": line,
                    "doc": doc,
                }
            )
