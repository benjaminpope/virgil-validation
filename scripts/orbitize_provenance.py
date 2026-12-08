"""N1 provenance of the orbitize-posterior run (VR-1 V08e): written next to the pytest evidence by the job script.

The orbitize driver is a pytest test, whose evidence plugin records numbers only, so the digests that N1 requires go in
a sidecar ``provenance.json``: the SHA-256 of the ``.py`` files of the virgil package this interpreter imports (the one
the test ran against; ``evidence.fields.tree_digest``, one recipe for the whole release), ``env_hash`` (fields.lock_hash: the
installed environment) and ``lock_file_hash`` (the committed lock file, or null; neither uv.lock nor requirements-vr1.txt exists before V12, so it
is null today), the orbitize! version and a digest of its venv's installed distributions, of the criteria file's bytes, the criteria commit (git only: ``CRITERIA_COMMIT`` is never
trusted; refuses a dirty file), the vv sha and dirtiness, and the seed of the run is the
test's fixed ``PRNGKey(2020)`` (no seed base: this is one deterministic task).

    <env python> scripts/orbitize_provenance.py OUT/provenance.json

Run it with the same interpreter as the pytest run, after it (V09's job script). Outside a git checkout it records
None for the commit fields and the readout checks the byte digests against the freeze.
"""

import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import crosscheck.preregistration as prereg  # noqa: E402
from evidence import fields, meta  # noqa: E402

CRITERIA_FILE = ROOT / "design" / "orbitize_posterior.yml"
LOCK_FILES = ("uv.lock", "requirements-vr1.txt")


def file_sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def orbitize_environment():
    """orbitize!'s version and a SHA-256 of its venv's installed distributions (name==version, sorted), from its own
    interpreter (external_bridge._subprocess.python); (None, None) when that venv is not there."""
    from external_bridge import _subprocess as sp

    code = ("import orbitize, hashlib; from importlib import metadata as m; "
            "l = sorted({d.metadata['Name'].lower() + '==' + d.version for d in m.distributions() if d.metadata['Name']}); "
            "print(orbitize.__version__); print(hashlib.sha256('\\n'.join(l).encode()).hexdigest())")
    try:
        r = subprocess.run([sp.python("orbitize"), "-W", "ignore", "-c", code], capture_output=True, text=True, check=True)
        version, digest = r.stdout.strip().splitlines()[-2:]
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None, None
    return version, digest


def provenance():
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)
    top = git("rev-parse", "--show-toplevel")
    # a git-archive snapshot inside some other checkout is not a checkout of vv: the toplevel must be ROOT itself
    in_git = top.returncode == 0 and pathlib.Path(top.stdout.strip()).resolve() == ROOT.resolve()
    head = git("rev-parse", "HEAD") if in_git else None
    vsrc = meta.virgil_source()
    ov, oh = orbitize_environment()
    lock = next((n for n in LOCK_FILES if (ROOT / n).exists()), None)
    return {"vv_commit": head.stdout.strip() if in_git and head.returncode == 0 else None,
            "vv_dirty": meta._dirty(ROOT) if in_git else None,
            "virgil_commit": vsrc.get("commit"), "virgil_dirty": vsrc.get("dirty"),
            "criteria_file": CRITERIA_FILE.relative_to(ROOT).as_posix(),
            "criteria_commit": prereg.criteria_commit(CRITERIA_FILE, root=ROOT) if in_git else None,
            "criteria_sha256": file_sha256(CRITERIA_FILE),
            "virgil_tree_sha256": fields.tree_digest(fields.virgil_package_dir()),
            "env_hash": fields.lock_hash(),
            "orbitize_version": ov, "orbitize_env_sha256": oh,
            "lock_file": lock, "lock_file_hash": file_sha256(ROOT / lock) if lock else None}


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    text = json.dumps(provenance(), indent=1, sort_keys=True)
    out.write_text(text + "\n") if out else print(text)
