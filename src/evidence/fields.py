"""Provenance and per-test fields of an evidence file (VR-1 rules N1, N9, N10).

Everything here is *record only*: nothing in this module decides a verdict.

Header (per run): ``virgil_tree_digest``, ``vlti_sha``, ``lock_hash``, ``deselected``.
Record (per test): ``skip_reason``, ``roots_seen``, ``virgil_files``, ``seed_offset``, ``shard``.
"""

import contextlib
import hashlib
import importlib.util
import os
import pathlib
import subprocess
import sys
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
    "casa": ("casatools", "casatasks"),
    "mpol": ("mpol",),
}

# Worker scripts (src/external_bridge) and the root each one exercises. Matching by name prefix is unreliable
# (m87_casa_worker.py is casa); tests/test_evidence_fields.py checks that every *_worker.py there has an entry.
# basis_worker.py and m87_worker.py run Lai et al.'s BASIS/RingFit on eht-imaging, so they count as ehtim.
WORKER_ROOTS = {
    "alma_worker.py": "casa",
    "casa_clean_worker.py": "casa",
    "m87_casa_worker.py": "casa",
    "candid_worker.py": "candid",
    "ehtim_worker.py": "ehtim",
    "basis_worker.py": "ehtim",
    "m87_worker.py": "ehtim",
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
    for path in sorted(p for p in package_dir.rglob("*.py") if "__pycache__" not in p.parts):
        data = path.read_bytes()
        h.update(path.relative_to(package_dir).as_posix().encode() + b"\0" + str(len(data)).encode() + b"\0" + data)
    return h.hexdigest()


def lock_hash():
    """SHA-256 of the sorted ``name==version`` lines of every distribution installed in this environment:
    what was actually installed, not what a requirements file says."""
    lines = sorted({f"{(d.metadata['Name'] or '').lower()}=={d.version}" for d in metadata.distributions()
                    if d.metadata["Name"]})
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def vlti_sha():
    """The virgil-vlti commit installed: the installer's record (PEP 610) or, for a local checkout, its HEAD."""
    try:
        info = metadata.distribution("virgil-vlti").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    import json

    info = json.loads(info or "{}")
    commit = info.get("vcs_info", {}).get("commit_id")
    url = info.get("url") or ""
    if url.startswith("file://"):
        try:
            commit = subprocess.check_output(["git", "-C", url[len("file://"):], "rev-parse", "HEAD"], text=True,
                                             stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
    return commit


def header_fields(deselected):
    return {
        "virgil_tree_digest": tree_digest(virgil_package_dir()),
        "vlti_sha": vlti_sha(),
        "lock_hash": lock_hash(),
        "deselected": deselected,
    }


def seed_offset():
    """The seed offset of this run (``VV_SEED_OFFSET``, an integer; 0 when unset)."""
    try:
        return int(os.environ.get("VV_SEED_OFFSET", "0"))
    except ValueError:
        return 0


def shard():
    """The shard of this run (``VV_SHARD``, free text such as ``2/8``), or None."""
    return os.environ.get("VV_SHARD") or None


def _worker_name(args):
    """Basename of the first ``.py`` argument of a command (the worker script), or None for a plain command."""
    if isinstance(args, (str, bytes, os.PathLike)):
        args = str(os.fsdecode(args)).split()
    for a in args or ():
        a = os.fsdecode(a) if isinstance(a, (bytes, os.PathLike)) else str(a)
        if a.endswith(".py"):
            return os.path.basename(a)
    return None


@contextlib.contextmanager
def watch_workers(started):
    """Add the basename of every worker script started through ``subprocess.run`` or ``subprocess.Popen``
    to the set ``started`` while the block runs."""
    real_run, real_init = subprocess.run, subprocess.Popen.__init__

    def run(args, *a, **kw):
        name = _worker_name(args)
        if name:
            started.add(name)
        return real_run(args, *a, **kw)

    def init(self, args, *a, **kw):
        name = _worker_name(args)
        if name:
            started.add(name)
        return real_init(self, args, *a, **kw)

    subprocess.run, subprocess.Popen.__init__ = run, init
    try:
        yield
    finally:
        # restore only what we installed: a test that patched them itself restores its own
        if subprocess.run is run:
            subprocess.run = real_run
        if subprocess.Popen.__init__ is init:
            subprocess.Popen.__init__ = real_init


def modules_before():
    """Snapshot of the module names loaded before a test starts."""
    return frozenset(sys.modules)


def _root_modules_in(names):
    return {root for root, mods in ROOT_MODULES.items() if any(m in names for m in mods)}


def roots_seen(started, before):
    """Registered root packages whose module first appeared in ``sys.modules`` during this test, plus the worker
    scripts started. A module an earlier test (or conftest) imported is not seen here: it is in ``roots_preloaded``.
    A module virgil itself imports during the test still counts (casatools as virgil's optional extra); the
    record cannot tell that from the test's own import."""
    new = _root_modules_in(sys.modules) - _root_modules_in(before)
    return sorted(new | set(started))


def roots_preloaded(before):
    """Root packages already loaded when the test began: the test may have used them, or not."""
    return sorted(_root_modules_in(before))


def virgil_files():
    """Source files of the virgil package imported so far (paths relative to the package's parent)."""
    pkg = virgil_package_dir()
    if pkg is None:
        return []
    files = set()
    for name, mod in list(sys.modules.items()):
        if name != "virgil" and not name.startswith("virgil."):
            continue
        f = getattr(mod, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        try:
            files.add(pathlib.Path(f).resolve().relative_to(pkg.parent).as_posix())
        except ValueError:
            continue
    return sorted(files)


def root_is_seen(root, seen):
    """Whether declared root ``root`` shows in a record's ``roots_seen``: its module first loaded in the test, or a
    worker of that root (``WORKER_ROOTS``) was started."""
    return root in seen or any(WORKER_ROOTS.get(s) == root for s in seen)


def roots_unseen(record):
    """Declared package roots of a record that its ``roots_seen`` does not show (``roots_preloaded`` says which of
    them were loaded before the test and so cannot be told). None for a record without the field (older evidence),
    so that absence of the field is not read as absence of the root."""
    if "roots_seen" not in record:
        return None
    return [r for r in record.get("roots", ()) if r in ROOT_MODULES and not root_is_seen(r, record["roots_seen"])]
