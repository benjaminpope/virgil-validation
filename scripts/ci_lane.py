#!/usr/bin/env python3
"""Which lane a pull request takes in tests.yml (VR-1 V03).

    ci_lane.py BASE HEAD            # prints GitHub step outputs: lane=fast|full and tests=<space-separated files>

The fast lane is for a pull request whose changed files are all *new* and none of which is on the protected
surface (``scripts/freeze_diff.py``: ``on_surface``), except new ``tests/test_*.py`` files, which are free under N3.
It runs those new test files and the trust tests (``tests/test_trust_*.py``), not the suite. Anything else (a modified
or deleted file, a new ``conftest.py`` or ``pytest.ini``, a new file under ``src/evidence``, ``pyproject.toml``)
takes the full lane. A pull request that changes no file takes the full lane.

Git and the standard library only, plus freeze_diff's own imports (PyYAML).
"""

import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import freeze_diff  # noqa: E402

TRUST_TESTS = "tests/test_trust_*.py"


def changed(base, head):
    """``[(status letter, path)]`` between the merge base of BASE and HEAD and HEAD, renames as D + A."""
    out = subprocess.check_output(["git", "diff", "--name-status", "--no-renames", "-z", f"{base}...{head}"], text=True)
    fields = out.split("\0")
    return [(fields[i][0], fields[i + 1]) for i in range(0, len(fields) - 1, 2) if fields[i]]


def lane(files):
    """``("fast", [tests to run])`` or ``("full", [])`` for ``[(status, path)]``."""
    if not files:
        return "full", []
    new_tests = []
    for status, path in files:
        if status != "A" or path.rsplit("/", 1)[-1] in freeze_diff.CONFIG_FILES or path in freeze_diff.ROOT_CONFIG:
            return "full", []
        if freeze_diff.is_test_file(path):
            new_tests.append(path)
        elif freeze_diff.on_surface(path):
            return "full", []
    return "fast", sorted(new_tests)


def trust_tests(root="."):
    return sorted(p.as_posix() for p in pathlib.Path(root).glob(TRUST_TESTS))


def main(argv):
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    kind, tests = lane(changed(argv[1], argv[2]))
    print(f"lane={kind}")
    print("tests=" + " ".join(sorted(set(tests) | set(trust_tests())) if kind == "fast" else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
