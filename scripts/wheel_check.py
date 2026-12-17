"""The PyPI wheel against the tag (VR-1 V12): every file of the installed `virgil` package against `git archive <tag> src/virgil`.

    wheel_check.py WHEEL_TARGET_DIR ARCHIVE_DIR     # the dirs that contain `virgil/` and `src/virgil/` respectively

Prints the N1 tree digest of each side (src/evidence/fields.py), then either `identical` (last line) or the lists
`only in wheel:`, `only in archive:` and `differing:` (the line the readout, scripts/validation_release.py, parses) with the sha256
of both sides of each differing file, over all files (bytecode caches excepted). Exit 1 if there is any difference. Run with PYTHONPATH=src so that `evidence` imports.
"""
import hashlib
import pathlib
import sys

from evidence.fields import tree_digest


def files(root: pathlib.Path) -> dict[str, pathlib.Path]:
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(wheel_dir: str, archive_dir: str) -> int:
    wheel, archive = pathlib.Path(wheel_dir) / "virgil", pathlib.Path(archive_dir) / "src" / "virgil"
    for d in (wheel, archive):
        assert d.is_dir(), f"no package at {d}"
    w, a = files(wheel), files(archive)
    print("wheel  ", wheel, tree_digest(wheel), f"{len(w)} files")
    print("archive", archive, tree_digest(archive), f"{len(a)} files")
    only_w, only_a = sorted(w.keys() - a.keys()), sorted(a.keys() - w.keys())
    differ = sorted(n for n in w.keys() & a.keys() if sha(w[n]) != sha(a[n]))
    if not (only_w or only_a or differ):
        print("identical")  # the last line: scripts/validation_release.py reads it, and the `differing:` line below
        return 0
    print("only in wheel:", only_w)
    print("only in archive:", only_a)
    print("differing:", differ)
    for n in differ:
        print(f"  {n} wheel={sha(w[n])} archive={sha(a[n])}")
    return 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
