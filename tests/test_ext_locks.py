"""VR-1: the external-code environments are locked and the evidence header carries the hash of each lock (debt 1 of
trust/audit/external_fairness.md). Record only: nothing here decides a verdict."""
import hashlib
import pathlib
import re

import pytest

from evidence import fields

ROOT = pathlib.Path(__file__).resolve().parents[1]
GUARD = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
ENVS = ["alma", "candid", "ehtim", "fouriever", "mpol", "mpol-cu126", "orbitize"]


@GUARD
def test_ext_lock_hashes_are_the_sha256_of_each_lock_file_by_env_name(tmp_path):
    (tmp_path / "requirements-ext-b.txt").write_bytes(b"b==1 --hash=sha256:00\n")
    (tmp_path / "requirements-ext-a-cu126.txt").write_bytes(b"a==2\n")
    (tmp_path / "requirements-ext-a.in").write_bytes(b"not a lock\n")  # the input file is not a lock
    (tmp_path / "requirements-vr1.txt").write_bytes(b"not an external lock\n")
    got = fields.ext_lock_hashes(tmp_path)
    assert got == {"a-cu126": hashlib.sha256(b"a==2\n").hexdigest(), "b": hashlib.sha256(b"b==1 --hash=sha256:00\n").hexdigest()}
    assert list(got) == sorted(got)
    assert fields.ext_lock_hashes(tmp_path / "nowhere") == {}
    (tmp_path / "requirements-ext-b.txt").write_bytes(b"b==2\n")  # a changed lock changes its hash and no other
    assert fields.ext_lock_hashes(tmp_path)["a-cu126"] == got["a-cu126"]
    assert fields.ext_lock_hashes(tmp_path)["b"] == hashlib.sha256(b"b==2\n").hexdigest() != got["b"]


@GUARD
def test_the_header_carries_one_hash_per_committed_external_lock():
    hashes = fields.header_fields(0)["ext_lock_hashes"]
    assert sorted(hashes) == ENVS
    for env, h in hashes.items():
        assert h == hashlib.sha256((ROOT / f"requirements-ext-{env}.txt").read_bytes()).hexdigest()


@GUARD
@pytest.mark.parametrize("env", ENVS)
def test_every_external_lock_is_exact_and_hashed(env):
    text = (ROOT / f"requirements-ext-{env}.txt").read_text()
    pins = re.findall(r"^([A-Za-z0-9._-]+)==([^\s\\]+)", text, re.M)
    assert pins
    # each pin carries at least one hash, and nothing is an unpinned requirement line
    blocks = re.split(r"\n(?=[A-Za-z0-9._-]+==)", text)
    assert all("--hash=sha256:" in b for b in blocks if re.match(r"[A-Za-z0-9._-]+==", b))
    top = [ln.split("==")[0].strip().lower() for ln in (ROOT / f"requirements-ext-{env.removesuffix('-cu126')}.in").read_text().splitlines()
           if "==" in ln and not ln.startswith("#")]
    assert set(top) <= {n.lower().replace("_", "-") for n, _ in pins}


@GUARD
@pytest.mark.parametrize("env,local", [("mpol", "+cpu"), ("mpol-cu126", "+cu126")])
def test_mpol_pins_a_torch_that_torchkbnufft_works_with_on_both_indexes(env, local):
    # torch 2.16.0 removed torch.jit.script, which torchkbnufft 1.5.2 uses: every mpol test failed
    text = (ROOT / f"requirements-ext-{env}.txt").read_text()
    assert f"torch==2.14.1{local}" in text and "torchkbnufft==1.5.2" in text
