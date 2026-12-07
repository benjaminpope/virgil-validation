"""N1 provenance of the orbitize-posterior run (VR-1 V08e): written next to the pytest evidence by the job script.

The orbitize driver is a pytest test, whose evidence plugin records numbers only, so the digests that N1 requires go in
a sidecar ``provenance.json``: the SHA-256 of the ``.py`` files of the virgil package this interpreter imports (the one
the test ran against), of the criteria file's bytes, the criteria commit (git only: ``CRITERIA_COMMIT`` is never
trusted; refuses a dirty file), the vv sha and dirtiness, the lock-file hash if present, and the seed of the run is the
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

CRITERIA_FILE = ROOT / "design" / "orbitize_posterior.yml"
LOCK_FILES = ("uv.lock", "requirements-vr1.txt")


def file_sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def virgil_tree_sha256():
    """SHA-256 over the ``.py`` files (relative path, then bytes, sorted) of the virgil package actually imported;
    the same definition as scripts/pull_campaign.py, compared by the readout with ``git ls-tree`` of TAG."""
    import virgil

    base = pathlib.Path(virgil.__file__).resolve().parent
    h = hashlib.sha256()
    for f in sorted(base.rglob("*.py"), key=lambda f: f.relative_to(base).as_posix()):
        h.update(f.relative_to(base).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def provenance():
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)
    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--", "src", "scripts", "design", "tests")
    in_git = head.returncode == 0 and status.returncode == 0
    lock = next((n for n in LOCK_FILES if (ROOT / n).exists()), None)
    return {"vv_commit": head.stdout.strip() if head.returncode == 0 else None,
            "vv_dirty": bool(status.stdout.strip()) if in_git else None,
            "criteria_file": CRITERIA_FILE.relative_to(ROOT).as_posix(),
            "criteria_commit": prereg.criteria_commit(CRITERIA_FILE, root=ROOT) if in_git else None,
            "criteria_sha256": file_sha256(CRITERIA_FILE),
            "virgil_tree_sha256": virgil_tree_sha256(),
            "lock_file": lock, "lock_sha256": file_sha256(ROOT / lock) if lock else None}


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    text = json.dumps(provenance(), indent=1, sort_keys=True)
    out.write_text(text + "\n") if out else print(text)
