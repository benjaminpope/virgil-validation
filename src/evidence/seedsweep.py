"""Seed sweep for the validation release (VR-1 V05).

With ``VV_SEED_SOURCE`` set (and ``VV_SEED_OFFSET`` = k, default 0) every integer seed that code under ``<rootdir>/tests``
or ``<rootdir>/src/crosscheck`` passes to ``numpy.random.default_rng``, ``numpy.random.SeedSequence``,
``jax.random.PRNGKey`` or ``jax.random.key``, and every integer ``seed=`` keyword argument of a call made from a module
under ``<rootdir>/tests``, is replaced by

    seed XOR int(sha256(source + ':sweep:' + k)[:8], 16)        (the first 8 hex digits)

Seeds that virgil or any other package passes are untouched: the generator wrappers look at the caller's file, and the
``seed=`` rewrite is applied to test modules only (an AST pass inside pytest's assertion rewriter, whose pyc cache is
bypassed for the run so a sweep never leaves rewritten bytecode behind). The replacement happens while a test runs
(setup, call, teardown) and never during collection, so the set of collected ids cannot depend on the offset. A seed
built at import time of a test module is therefore not swept; the per-test ``replaced`` count in the output shows which
tests were reached, and ``scripts/seed_sweep.py`` lists a selected test that saw no replacement.

``--seed-sweep-out PATH`` writes a JSON-lines file: a header (source, offset, every collected id) and one record per
test run (``id``, ``outcome`` of passed / failed / xfailed / skipped, ``replaced``, ``alpha`` from the ``validates`` marker).
Without ``VV_SEED_SOURCE`` the plugin does nothing.
"""

import builtins
import ast
import functools
import hashlib
import json
import os
import pathlib
import sys

import pytest

ENV_SOURCE = "VV_SEED_SOURCE"
ENV_OFFSET = "VV_SEED_OFFSET"

# (module, attribute, name of the seed parameter)
TARGETS = (
    ("numpy.random", "default_rng", "seed"),
    ("numpy.random", "SeedSequence", "entropy"),
    ("jax.random", "PRNGKey", "seed"),
    ("jax.random", "key", "seed"),
)


def seed_mask(source, k):
    """``int(sha256(source + ':sweep:' + k)[:8], 16)``: the first 8 hex digits of the digest."""
    return int(hashlib.sha256(f"{source}:sweep:{k}".encode()).hexdigest()[:8], 16)


def swept_seed(seed, source, k):
    """The seed the sweep uses at offset ``k`` in place of ``seed``."""
    return int(seed) ^ seed_mask(source, k)


class _State:
    source = None
    offset = 0
    mask = 0
    active = False
    count = 0
    scopes = ()  # directories whose generator calls are swept
    tests_dir = None
    installed = False
    undo = []
    swept = set()  # the replacement values handed out; a value in it is never replaced again (XOR twice restores the seed)


STATE = _State()


def _is_int(x):
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    np = sys.modules.get("numpy")
    return np is not None and isinstance(x, np.integer)


def _swap(x):
    """The replacement for an integer seed. A value that is itself one of our replacements (a keyword seed on its way to
    ``default_rng``, even after ``int(seed)``, ``seed % 2**32`` or ``np.int64(seed)``) is passed on unchanged, by value."""
    if _is_int(x):
        if int(x) in STATE.swept:
            return int(x)
        STATE.count += 1
        new = int(x) ^ STATE.mask
        STATE.swept.add(new)
        return new
    return x


def _in_scope(filename):
    path = os.path.realpath(filename)
    return any(path.startswith(scope + os.sep) for scope in STATE.scopes)


def _wrap_generator(orig, argname):
    @functools.wraps(orig)
    def wrapper(*args, **kwargs):
        if STATE.active and _in_scope(sys._getframe(1).f_code.co_filename):
            if args:
                args = (_swap(args[0]),) + args[1:]
            elif argname in kwargs:
                kwargs = {**kwargs, argname: _swap(kwargs[argname])}
        return orig(*args, **kwargs)

    wrapper.__vv_seed_sweep__ = True
    return wrapper


def _swap_keyword(x):
    """The wrapper that the ``seed=`` rewrite puts around the value of every ``seed=`` keyword in a test module."""
    return _swap(x) if STATE.active else x


class _SeedKeywords(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        for kw in node.keywords:
            if kw.arg == "seed":
                call = ast.Call(func=ast.Name(id="__vv_swap_seed__", ctx=ast.Load()), args=[kw.value], keywords=[])
                kw.value = ast.copy_location(call, kw.value)
        return node


def install(source, offset, rootdir, rewrite_module=None):
    """Patch the four generator constructors and pytest's assertion rewriter. ``rewrite_module`` is
    ``_pytest.assertion.rewrite`` (given by the plugin; a parameter so a test can pass a stand-in)."""
    if STATE.installed:
        return
    root = os.path.realpath(rootdir)
    STATE.source, STATE.offset, STATE.mask = source, offset, seed_mask(source, offset)
    STATE.swept = set()
    STATE.tests_dir = os.path.join(root, "tests")
    STATE.scopes = (STATE.tests_dir, os.path.join(root, "src", "crosscheck"))
    undo = []
    import importlib

    for module_name, attr, argname in TARGETS:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            if module_name.startswith("jax"):
                continue  # a jax-free environment has no jax seeds to sweep
            raise
        orig = getattr(module, attr)
        setattr(module, attr, _wrap_generator(orig, argname))
        undo.append(lambda m=module, a=attr, o=orig: setattr(m, a, o))
    # numpy.random's own namespace is what `np.random.default_rng` and `from numpy.random import ...` read; numpy
    # also exposes the same objects at numpy.random.__init__ only, so nothing else needs patching.

    rw = rewrite_module
    needed = ("rewrite_asserts", "_read_pyc", "_write_pyc")
    if rw is None or any(not hasattr(rw, n) for n in needed):
        raise pytest.UsageError(
            "seed sweep: this pytest has no assertion-rewriter hooks (rewrite_asserts, _read_pyc, _write_pyc); "
            "the seed= keyword rewrite cannot be applied, and the sweep refuses to run without it"
        )
    orig_rewrite, orig_read, orig_write = rw.rewrite_asserts, rw._read_pyc, rw._write_pyc

    def rewrite_asserts(mod, source_bytes, module_path=None, config=None):
        if module_path and os.path.realpath(str(module_path)).startswith(STATE.tests_dir + os.sep):
            _SeedKeywords().visit(mod)
            ast.fix_missing_locations(mod)
        return orig_rewrite(mod, source_bytes, module_path, config)

    rw.rewrite_asserts = rewrite_asserts
    rw._read_pyc = lambda *a, **k: None  # never reuse a cached rewrite: it would lack (or keep) our pass
    rw._write_pyc = lambda *a, **k: None  # and never leave one behind
    undo += [lambda: setattr(rw, "rewrite_asserts", orig_rewrite), lambda: setattr(rw, "_read_pyc", orig_read),
             lambda: setattr(rw, "_write_pyc", orig_write)]
    builtins.__vv_swap_seed__ = _swap_keyword
    undo.append(lambda: delattr(builtins, "__vv_swap_seed__"))
    STATE.undo, STATE.installed = undo, True


def uninstall():
    for fn in reversed(STATE.undo):
        fn()
    STATE.undo, STATE.installed, STATE.active, STATE.scopes = [], False, False, ()


def pytest_addoption(parser):
    parser.addoption("--seed-sweep-out", metavar="PATH", default=None,
                     help="write the per-test outcomes of a seed-sweep run (needs VV_SEED_SOURCE) to PATH, JSON lines")


_OUT = pytest.StashKey[dict]()


def _start(config):
    source = os.environ.get(ENV_SOURCE)
    if not source:
        if config.getoption("--seed-sweep-out"):
            raise pytest.UsageError(f"--seed-sweep-out needs {ENV_SOURCE}")
        return
    try:
        offset = int(os.environ.get(ENV_OFFSET, "0"))
    except ValueError:
        raise pytest.UsageError(f"{ENV_OFFSET} must be an integer") from None
    if STATE.installed:
        return
    import _pytest.assertion.rewrite as rw

    install(source, offset, config.rootpath, rw)
    config.stash[_OUT] = {"ids": [], "records": {}}
    hook = getattr(config.pluginmanager, "rewrite_hook", None)
    tests = config.rootpath / "tests"
    if hook is not None and tests.is_dir():
        # helper modules in tests/ (not test_*.py) are not rewritten by default; their seed= calls are swept too
        hook.mark_rewrite(*sorted(p.stem for p in tests.glob("*.py") if not p.name.startswith("test_")))


@pytest.hookimpl(tryfirst=True)
def pytest_load_initial_conftests(early_config, parser, args):
    _start(early_config)  # before any conftest or test module can bind a constructor


def pytest_configure(config):
    if _OUT not in config.stash:
        _start(config)


def pytest_unconfigure(config):
    if STATE.installed and config.stash.get(_OUT, None) is not None:
        uninstall()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    out = item.config.stash.get(_OUT, None)
    if out is None:
        yield
        return
    STATE.active, STATE.count = True, 0
    reports = out.setdefault("reports", [])
    reports.clear()
    try:
        yield
    finally:
        STATE.active = False
    phases = list(reports)
    if any(r.failed for r in phases):
        outcome = "failed"
    elif any(r.skipped and hasattr(r, "wasxfail") for r in phases):
        outcome = "xfailed"  # an expected failure that failed: the test behaved as committed
    elif any(r.skipped for r in phases) or not phases:
        outcome = "skipped"
    else:
        outcome = "passed"
    alphas = [m.kwargs["alpha"] for m in item.iter_markers("validates") if "alpha" in m.kwargs]
    out["records"][item.nodeid] = {"id": item.nodeid, "outcome": outcome, "replaced": STATE.count,
                                   "alpha": alphas[0] if alphas else None}


def pytest_runtest_logreport(report):
    # the wrapper above reads the reports of the item that is running
    cfg = _current_config()
    out = cfg.stash.get(_OUT, None) if cfg is not None else None
    if out is not None and "reports" in out:
        out["reports"].append(report)


_CONFIG = {}


def _current_config():
    return _CONFIG.get("config")


def pytest_sessionstart(session):
    _CONFIG["config"] = session.config


def pytest_collection_finish(session):
    out = session.config.stash.get(_OUT, None)
    if out is not None:
        out["ids"] = [item.nodeid for item in session.items]


def pytest_sessionfinish(session, exitstatus):
    config = session.config
    out = config.stash.get(_OUT, None)
    path = config.getoption("--seed-sweep-out")
    _CONFIG.pop("config", None)
    if out is None or not path:
        return
    header = {"seedsweep": 1, "source": STATE.source, "offset": STATE.offset, "ids": out["ids"]}
    lines = [json.dumps(header)] + [json.dumps(out["records"][i]) for i in out["ids"] if i in out["records"]]
    pathlib.Path(path).write_text("\n".join(lines) + "\n")
