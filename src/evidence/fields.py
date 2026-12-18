"""Provenance and per-test fields of an evidence file (VR-1 rules N1, N9, N10).

Everything here is *record only*: nothing in this module decides a verdict.

Header (per run): ``virgil_tree_digest``, ``vlti_sha``, ``lock_hash``, ``ext_lock_hashes``, ``ext_envs``, ``deselected``.
Record (per test): ``skip_reason``, ``roots_seen``, ``virgil_files``, ``seed_offset``, ``shard``.
"""

import contextlib
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import types
import urllib.parse
from importlib import metadata

# Registered roots that are packages: the root name, and the top-level modules whose presence in
# ``sys.modules`` shows the package was loaded into the test process. A root that runs in its own
# environment (candid, fouriever, orbitize, ehtim, mpol) shows only as the worker script it started.
# Roots with no package (mathematics, standards, literature, statistics, self-consistency, golden:*)
# cannot be seen or unseen and are not listed.
ROOT_MODULES = {
    "dlux": ("dLux", "dlux"),
    "pmoired": ("pmoired",),
    "candid": ("candid",),
    "fouriever": ("fouriever",),
    "orbitize": ("orbitize",),
    "ehtim": ("ehtim",),
    "frank": ("frank",),
    "visr": ("vis_r", "visr"),
    "frap": ("frap",),
    "oimodeler": ("oimodeler",),
    "basis": ("BASIS", "basis"),
    "casa": ("casatools", "casatasks"),
    "mpol": ("mpol",),
}

# Worker scripts (src/external_bridge) and the root each one exercises. Matching by name prefix is unreliable
# (m87_casa_worker.py is casa); tests/test_evidence_fields.py checks that every *_worker.py there has an entry.
# basis_worker.py and m87_worker.py run in BASIS's own environment (Lai et al.), the `basis` root.
WORKER_ROOTS = {
    "alma_worker.py": "casa",
    "casa_clean_worker.py": "casa",
    "m87_casa_worker.py": "casa",
    "candid_worker.py": "candid",
    "ehtim_worker.py": "ehtim",
    "ehtim_models_worker.py": "ehtim",
    "basis_worker.py": "basis",
    "m87_worker.py": "basis",
    "fouriever_worker.py": "fouriever",
    "mpol_worker.py": "mpol",
    "orbitize_worker.py": "orbitize",
}


def virgil_package_dir():
    """Directory of the ``virgil`` package this process imported (or would import), or None."""
    mod = sys.modules.get("virgil")
    if mod is not None and getattr(mod, "__file__", None):
        return pathlib.Path(mod.__file__).resolve().parent
    try:
        spec = importlib.util.find_spec("virgil")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return pathlib.Path(next(iter(spec.submodule_search_locations))).resolve()


def tree_digest(package_dir):
    """SHA-256 over the sorted relative paths and bytes of every ``.py`` file under ``package_dir``.

    Each file contributes ``path NUL length NUL bytes`` so that moving bytes between files changes the digest."""
    if package_dir is None:
        return None
    h = hashlib.sha256()
    files = [p for p in package_dir.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts]
    for path in sorted(files, key=lambda p: p.relative_to(package_dir).as_posix()):
        data = path.read_bytes()
        h.update(path.relative_to(package_dir).as_posix().encode() + b"\0" + str(len(data)).encode() + b"\0" + data)
    return h.hexdigest()


def _canonical(name):
    """PEP 503 normalised distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def lock_hash():
    """SHA-256 of the sorted lines of every distribution installed in this environment: the canonical name, the
    version and, for a git install (PEP 610 ``direct_url.json``), the commit. What was actually installed, not what
    a requirements file says; two commits of one version hash differently."""
    lines = set()
    for d in metadata.distributions():
        name = d.metadata["Name"]
        if not name:
            continue
        try:
            info = json.loads(d.read_text("direct_url.json") or "{}")
        except ValueError:
            info = {}
        commit = (info.get("vcs_info") or {}).get("commit_id") or ""
        lines.add(f"{_canonical(name)}=={d.version}@{commit}")
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


def ext_lock_hashes(root=None):
    """``{env: sha256}`` of every ``requirements-ext-<env>.txt`` of the checkout (the locks of the external-code
    environments, scripts/ext_lock.sh), sorted by name; ``{}`` when there are none. The hash is of the file's bytes, as
    freeze.yml records it, so a frozen lock and the evidence header can be compared. ``root`` defaults to the repository
    this module lives in (``src/evidence`` is two levels below it)."""
    root = pathlib.Path(root) if root is not None else pathlib.Path(__file__).resolve().parents[2]
    return {p.name[len("requirements-ext-"):-len(".txt")]: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.glob("requirements-ext-*.txt"))}


_ENV_SNIPPET = ("import json, importlib.metadata as m; "
                "print(json.dumps(sorted({(d.metadata['Name'] or '') + '==' + d.version for d in m.distributions()})))")
_ENV_TOOLS = {"pip", "setuptools", "wheel"}  # the installer's own tools: ignored unless the lock pins them (setuptools is pinned in several locks)


def _pins(lock_text):
    """``{canonical name: version}`` of the ``name==version`` lines of a lock file."""
    return {_canonical(n): v for n, v in re.findall(r"^([A-Za-z0-9._-]+)==([^\s\\]+)", lock_text, re.M)}


def compare_env_to_lock(installed, lock_text, env=None):
    """``(extra, missing)``: ``name==version`` lines installed but not in the lock, and in the lock but not installed.
    ``installed`` is an iterable of ``name==version``. pip, setuptools and wheel are ignored unless the lock pins them; in the
    ``candid`` environment, ``candid`` itself (the pinned commit, installed from source) is not in the lock but must be installed."""
    have = {}
    for line in installed:
        name, _, version = line.partition("==")
        if name:
            have[_canonical(name)] = version
    want = _pins(lock_text)
    for tool in _ENV_TOOLS - set(want):
        have.pop(tool, None)
    candid = have.pop("candid", None) if env == "candid" and "candid" not in want else None
    extra = sorted(f"{n}=={v}" for n, v in have.items() if want.get(n) != v)
    missing = sorted(f"{n}=={v}" for n, v in want.items() if have.get(n) != v)
    if env == "candid" and candid is None and "candid" not in want:
        missing.append("candid")
    return extra, missing


def _worker_python(env, root, default_root):
    """The interpreter a worker of ``env`` runs: for this checkout (no ``root`` given) the one src/external_bridge/_subprocess.py
    resolves, which honours ``<NAME>_PYTHON`` and a git worktree's parent checkout; for an explicit ``root`` its own ``.venv-<env>``."""
    if root is None:
        try:
            from external_bridge import _subprocess
            return pathlib.Path(_subprocess.python(env))
        except ImportError:
            pass
    return default_root / f".venv-{env}" / "bin" / "python"


def ext_envs(root=None):
    """What is installed for each external-code environment named by a ``requirements-ext-<env>.txt`` lock, compared with that
    lock: ``{env: {lock, installed_hash, matches_lock, extra, missing}}``, or ``{env: {error}}`` when the interpreter or the lock
    cannot be read (an environment that is absent is an error entry, never omitted). ``installed_hash`` is the sha256 of the
    sorted ``name==version`` lines; ``lock`` is the lock file compared with (``mpol`` follows the installed torch's local tag, cpu or
    cu126). The interpreter is the one the workers run (``_worker_python``)."""
    default_root = pathlib.Path(root) if root is not None else pathlib.Path(__file__).resolve().parents[2]
    out = {}
    for env in sorted({k.removesuffix("-cu126") for k in ext_lock_hashes(root)}):
        py = _worker_python(env, root, default_root)
        if not py.exists():
            out[env] = {"error": f"no interpreter at {py}"}
            continue
        try:
            installed = json.loads(subprocess.run([str(py), "-I", "-c", _ENV_SNIPPET], capture_output=True, text=True,
                                                  timeout=120, check=True).stdout)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            out[env] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
            continue
        lock = env
        torch = next((i.partition("==")[2] for i in installed if i.lower().startswith("torch==")), "")
        if "+" in torch and (default_root / f"requirements-ext-{env}-{torch.partition('+')[2]}.txt").exists():
            lock = f"{env}-{torch.partition('+')[2]}"
        extra, missing = compare_env_to_lock(installed, (default_root / f"requirements-ext-{lock}.txt").read_text(), env)
        out[env] = {"lock": lock, "installed_hash": hashlib.sha256("\n".join(sorted(installed)).encode()).hexdigest(),
                    "matches_lock": not extra and not missing, "extra": extra[:20], "missing": missing[:20]}
    return out


def vlti_sha():
    """The virgil-vlti commit installed: the installer's record (PEP 610) or, for a local checkout, its HEAD.
    A checkout with uncommitted changes gives ``<sha>-dirty``."""
    try:
        info = metadata.distribution("virgil-vlti").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    info = json.loads(info or "{}")
    commit = info.get("vcs_info", {}).get("commit_id")
    url = info.get("url") or ""
    if url.startswith("file://"):
        path = urllib.parse.unquote(urllib.parse.urlparse(url).path)
        try:
            commit = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True,
                                             stderr=subprocess.DEVNULL).strip()
            if subprocess.check_output(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                                       text=True, stderr=subprocess.DEVNULL).strip():
                commit += "-dirty"
        except (OSError, subprocess.CalledProcessError):
            commit = None
    return commit


def header_fields(deselected):
    return {
        "virgil_tree_digest": tree_digest(virgil_package_dir()),
        "vlti_sha": vlti_sha(),
        "lock_hash": lock_hash(),
        "ext_lock_hashes": ext_lock_hashes(),
        "ext_envs": ext_envs(),
        "deselected": deselected,
    }


def seed_offset():
    """The seed offset of this run (``VV_SEED_OFFSET``, an integer; 0 when unset or empty, ValueError when it is not an integer)."""
    raw = os.environ.get("VV_SEED_OFFSET")
    return int(raw) if raw else 0  # an unset or empty variable is 0; anything else must be an integer


def shard():
    """The shard of this run (``VV_SHARD``, free text such as ``2/8``), or None."""
    return os.environ.get("VV_SHARD") or None


def _worker_name(args):
    """Basename of the first ``*_worker.py`` argument of a command (a worker script), or None for any other command."""
    if isinstance(args, (str, bytes, os.PathLike)):
        args = str(os.fsdecode(args)).split()
    for a in args or ():
        a = os.fsdecode(a) if isinstance(a, (bytes, os.PathLike)) else str(a)
        if a.endswith("_worker.py"):
            return os.path.basename(a)
    return None


@contextlib.contextmanager
def watch_workers(started, launched=None):
    """Add the basename of every worker script started through ``subprocess.run`` or ``subprocess.Popen`` to the
    set ``started`` (and any command, worker or not, to the list ``launched``) while the block runs. A worker counts once it has started; a launch that raises (no such
    interpreter, no such file) is not credited. Its exit status is not read: a worker that ran and failed ran."""
    real_run, real_init = subprocess.run, subprocess.Popen.__init__

    def run(args, *a, **kw):
        return real_run(args, *a, **kw)  # starts a Popen, which records the worker

    def init(self, args, *a, **kw):
        real_init(self, args, *a, **kw)
        if launched is not None:
            launched.append(args)  # any subprocess: its Python is invisible to this process's monitoring
        name = _worker_name(args)
        if name:
            started.add(name)

    subprocess.run, subprocess.Popen.__init__ = run, init
    try:
        yield
    finally:
        # restore only what we installed: a test that patched them itself restores its own
        if subprocess.run is run:
            subprocess.run = real_run
        if subprocess.Popen.__init__ is init:
            subprocess.Popen.__init__ = real_init


# --- what executed during a test (sys.monitoring, Python 3.12+) ---
#
# "Imported" is the wrong measure: a collection-time importorskip makes a package look loaded for every test, and
# sys.modules is cumulative across a shard. Instead a PY_START / PY_RESUME callback records the file of each
# Python function that starts, once per code object (the callback then returns DISABLE, so a function costs one
# callback per test). ``restart_events`` at each test's start re-arms every code object.
# Limits: only Python functions are seen (not C extensions' own code); a module-scoped fixture runs in the setup of
# the first test that uses it, so later tests of the module do not show what it executed.

_TOOL_NAME = "vv-evidence"
_state = {"tool": None, "files": None}


def monitoring_available():
    return hasattr(sys, "monitoring") and os.environ.get("VV_NO_MONITORING") != "1"


def _claim_tool():
    mon = sys.monitoring
    for tool in (3, 4, 2):  # 0 debugger, 1 coverage, 5 optimizer are left to others
        try:
            mon.use_tool_id(tool, _TOOL_NAME)
        except ValueError:
            continue
        files = set()

        def on_start(code, offset, _files=files):
            _files.add(code.co_filename)
            return mon.DISABLE

        mon.register_callback(tool, mon.events.PY_START, on_start)
        mon.register_callback(tool, mon.events.PY_RESUME, on_start)
        _state.update(tool=tool, files=files)
        return True
    return False


def start_monitoring():
    """Begin recording the functions that execute. False (and nothing recorded, so the fields are null) when
    ``sys.monitoring`` is unavailable or every tool id is taken."""
    if not monitoring_available():
        return False
    if _state["tool"] is None and not _claim_tool():
        return False
    mon = sys.monitoring
    _state["files"].clear()
    mon.set_events(_state["tool"], mon.events.PY_START | mon.events.PY_RESUME)
    mon.restart_events()
    return True


def stop_monitoring():
    if _state["tool"] is not None:
        sys.monitoring.set_events(_state["tool"], 0)


def executed_files():
    """Files of the Python functions executed since ``start_monitoring``, or None when not recording."""
    return None if _state["tool"] is None or _state["files"] is None else frozenset(_state["files"])


def _package_locations():
    """{root: [paths]} for each registered root package in ``sys.modules``: its package directories or its file."""
    where = {}
    for root, mods in ROOT_MODULES.items():
        for m in mods:
            mod = sys.modules.get(m)
            if mod is None:
                continue
            paths = list(getattr(mod, "__path__", ()) or ())
            if not paths and getattr(mod, "__file__", None):
                paths = [mod.__file__]
            where.setdefault(root, []).extend(str(pathlib.Path(p).resolve()) for p in paths)
    return where


def roots_seen(started, files):
    """Registered root packages with at least one executed function in ``files`` (None when nothing was recorded),
    plus the worker scripts started. None when ``files`` is None: not a guess."""
    if files is None:
        return None
    seen = set()
    for root, paths in _package_locations().items():
        for f in files:
            try:
                rf = str(pathlib.Path(f).resolve())
            except OSError:
                continue
            if any(rf == p or rf.startswith(p + os.sep) for p in paths):
                seen.add(root)
                break
    return sorted(seen | set(started))


def virgil_files(files):
    """virgil source files with at least one executed function in ``files``, relative to the package's parent;
    None when ``files`` is None."""
    pkg = virgil_package_dir()
    if files is None or pkg is None:
        return None if files is None else []
    out = set()
    for f in files:
        try:
            out.add(f"{pkg.name}/{pathlib.Path(f).resolve().relative_to(pkg).as_posix()}")
        except (ValueError, OSError):
            continue
    return sorted(out)


def root_is_seen(root, seen):
    """Whether declared root ``root`` shows in a record's ``roots_seen``: its module first loaded in the test, or a
    worker of that root (``WORKER_ROOTS``) was started."""
    return root in seen or any(WORKER_ROOTS.get(s) == root for s in seen)


def roots_unseen(record):
    """Declared package roots of a record that its ``roots_seen`` does not show None for a record without the field (older evidence),
    so that absence of the field is not read as absence of the root."""
    if record.get("roots_seen") is None:  # older evidence, or no monitoring
        return None
    return [r for r in record.get("roots", ()) if r in ROOT_MODULES and not root_is_seen(r, record["roots_seen"])]
