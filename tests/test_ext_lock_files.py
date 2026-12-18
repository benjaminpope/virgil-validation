"""VR-1: the committed external-environment locks are exact, hashed, and agree with their inputs (review of #382).
Record only: nothing here decides a verdict."""
import pathlib
import re

import pytest

from evidence import fields

ROOT = pathlib.Path(__file__).resolve().parents[1]
GUARD = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
ENVS = ["alma", "candid", "ehtim", "fouriever", "mpol", "mpol-cu126", "orbitize"]


def _logical_lines(path):
    """Requirement lines of a pip-compile file, continuation lines joined, comments and options dropped."""
    out = []
    for stanza in re.sub(r"\\\n", " ", path.read_text()).splitlines():
        stanza = stanza.strip()
        if stanza and not stanza.startswith("#"):
            out.append(stanza)
    return out


@GUARD
@pytest.mark.parametrize("env", ENVS)
def test_every_logical_line_of_a_lock_is_an_exact_pin_with_hashes(env):
    lines = _logical_lines(ROOT / f"requirements-ext-{env}.txt")
    assert lines
    for line in lines:
        assert re.match(r"^[A-Za-z0-9._-]+==[^\s;]+(\s*;[^-]*?)?(\s+--hash=sha256:[0-9a-f]{64})+\s*$", line), line


@GUARD
@pytest.mark.parametrize("env", ENVS)
def test_the_lock_agrees_with_its_input_file(env):
    """Every entry of the .in file is in the lock (by PEP 503 name), at the exact version when the .in names one."""
    pins = fields._pins((ROOT / f"requirements-ext-{env}.txt").read_text())
    entries = [re.split(r"\s+#", ln)[0].strip() for ln in (ROOT / f"requirements-ext-{env.removesuffix('-cu126')}.in").read_text().splitlines()]
    entries = [e for e in entries if e and not e.startswith("#")]
    assert entries
    if env.startswith("mpol"):
        entries.append("visread==0.0.5")  # appended by scripts/ext_lock.sh: installed without its CASA dependency
    for e in entries:
        name, _, version = e.partition("==")
        assert fields._canonical(name) in pins, e
        if version:
            assert pins[fields._canonical(name)].partition("+")[0] == version, e  # a local tag (+cpu, +cu126) is the index's


@GUARD
def test_setup_external_pins_what_the_lock_inputs_pin():
    """The macOS fallback pins in setup_external.sh must not drift from the .in files (torch above all)."""
    script = (ROOT / "scripts" / "setup_external.sh").read_text()
    for env in ("ehtim", "mpol", "fouriever", "orbitize", "alma"):
        spec = re.search(rf'^\s*{env}\) echo "([^"]*)"', script, re.M).group(1).split()
        for token in (t for t in spec if "==" in t):
            assert token in (ROOT / f"requirements-ext-{env}.in").read_text().replace(" ", ""), (env, token)
