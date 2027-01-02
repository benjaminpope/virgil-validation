"""Guards on design/orbitize_posterior.yml (VR-1 V08e): its structure, and that the provenance sidecar's digests are
those of the files on disk. They do not restate the acceptance numbers."""

import hashlib
import importlib.util
import pathlib
import re
import subprocess

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
CRITERIA = ROOT / "design" / "orbitize_posterior.yml"


def _provenance_module():
    spec = importlib.util.spec_from_file_location("orbitize_provenance", ROOT / "scripts" / "orbitize_provenance.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_criteria_file_is_consistent():
    c = yaml.safe_load(CRITERIA.read_text())
    assert c["n_checks"] == len(c["quantities"]) * len(c["quantiles"])
    assert 0 < c["bound"] < 1 and all(0 < q < 100 for q in c["quantiles"])
    assert set(c["full_run"]) == {"virgil", "orbitize"} and set(c["min_ess"]) == {"virgil", "orbitize"}
    assert set(c["full_run"]["virgil"]) == {"chains", "warmup", "draws"}
    assert set(c["full_run"]["orbitize"]) == {"num_temps", "num_walkers", "n", "burn", "thin"}


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_provenance_digests_are_computed_independently(tmp_path, monkeypatch):
    """The sidecar's digests against independent computations. Needs a clean, committed design/orbitize_posterior.yml
    (provenance() refuses a dirty one, as a run does), so it fails for anyone with uncommitted edits to it."""
    m = _provenance_module()
    tree = tmp_path / "virgil"
    (tree / "sub" / "__pycache__").mkdir(parents=True)
    (tree / "a.py").write_bytes(b"x = 1\n")
    (tree / "sub" / "b.py").write_bytes(b"y = 22\n")
    (tree / "sub" / "__pycache__" / "c.py").write_bytes(b"ignored")
    monkeypatch.setattr(m.fields, "virgil_package_dir", lambda: tree)
    h = hashlib.sha256()
    for rel, data in (("a.py", b"x = 1\n"), ("sub/b.py", b"y = 22\n")):
        h.update(rel.encode() + b"\0" + str(len(data)).encode() + b"\0" + data)
    p = m.provenance()
    assert p["virgil_tree_sha256"] == h.hexdigest()
    assert p["criteria_sha256"] == hashlib.sha256(CRITERIA.read_bytes()).hexdigest()
    last = subprocess.run(["git", "-C", str(ROOT), "log", "-n1", "--format=%H", "--", "design/orbitize_posterior.yml"],
                          capture_output=True, text=True).stdout.strip()
    assert p["criteria_commit"] == last != ""
    assert len(p["env_hash"]) == 64 and "lock_hash" not in p and "lock_file_hash" in p
    assert p["criteria_file"] == "design/orbitize_posterior.yml"


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_criteria_file_is_wired_like_the_other_gates():
    """What tests/test_gate_criteria.py checks of the other criteria files: tracked, with a change log, and the run
    refuses an uncommitted file before any draw (the posterior test calls criteria_commit, through its loader)."""
    assert subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", "--", "design/orbitize_posterior.yml"],
                          capture_output=True).returncode == 0
    text = CRITERIA.read_text()
    assert re.search(r"change log", text, re.I) and re.search(r"changed after seeing a result", text, re.I)
    src = (ROOT / "tests" / "test_orbitize.py").read_text()
    assert "prereg.criteria_commit(path)" in src and "posterior_criteria()" in src and "show-toplevel" in src
    assert "--allow" not in src


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_orbitize_num_threads_from_environment():
    """ORBITIZE_NUM_THREADS, the posterior campaign's only runtime setting: a positive integer, 1 if unset."""
    from external_bridge.orbitize_bridge import num_threads_from_env

    assert num_threads_from_env({}) == 1
    assert num_threads_from_env({"ORBITIZE_NUM_THREADS": "8"}) == 8
    for bad in ("", "0", "-2", "1.5", "4 ", "all"):
        with pytest.raises(ValueError, match="positive integer"):
            num_threads_from_env({"ORBITIZE_NUM_THREADS": bad})
