"""VR-1 V12: ``requirements-vr1.txt`` holds every base dependency of this package.

``scripts/vr1_lock.sh`` installs the lock with ``--no-deps`` and then this checkout, so a base dependency that the lock
lacks fails ``uv pip check`` in every job that installs from it. virgil-astro is installed separately, at a commit."""
import pathlib
import re
import tomllib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")


def _name(requirement):
    """The canonical distribution name at the start of a requirement line (PEP 503)."""
    return re.sub(r"[-_.]+", "-", re.match(r"[A-Za-z0-9._-]+", requirement).group()).lower()


def test_the_lock_pins_every_base_dependency():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    wanted = {_name(r) for r in project["dependencies"]} - {"virgil-astro"}
    lines = (ROOT / "requirements-vr1.txt").read_text().splitlines()
    pinned = {_name(line) for line in lines if "==" in line and not line.startswith("#")}
    assert wanted - pinned == set()
