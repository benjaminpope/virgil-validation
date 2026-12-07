"""Guards on design/orbitize_posterior.yml (VR-1 V08e): its structure, and that the provenance sidecar's digests are
those of the files on disk. They do not restate the acceptance numbers."""

import importlib.util
import pathlib

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
CRITERIA = ROOT / "design" / "orbitize_posterior.yml"


def _provenance_module():
    spec = importlib.util.spec_from_file_location("orbitize_provenance", ROOT / "scripts" / "orbitize_provenance.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_criteria_file_is_consistent():
    c = yaml.safe_load(CRITERIA.read_text())
    assert c["n_checks"] == len(c["quantities"]) * len(c["quantiles"])
    assert 0 < c["bound"] < 1 and all(0 < q < 100 for q in c["quantiles"])
    assert set(c["full_run"]) == {"virgil", "orbitize"}


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_provenance_digests_follow_the_files(tmp_path):
    m = _provenance_module()
    p = m.provenance()
    assert p["criteria_sha256"] == m.file_sha256(CRITERIA)
    assert len(p["virgil_tree_sha256"]) == 64 and len(p["env_hash"]) == 64
    assert "lock_hash" not in p and "lock_file_hash" in p
    assert p["criteria_file"] == "design/orbitize_posterior.yml"
