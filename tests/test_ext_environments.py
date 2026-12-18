"""VR-1: what is installed in each external-code environment is compared with its lock, and the readout refuses a venv that is
not its lock or lock files that differ from freeze.yml (review of #382). Record only: nothing here decides a verdict."""
import pathlib
import re
import sys

import pytest

from evidence import fields

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
GUARD = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")


LOCK = "numpy==2.0.1 \\\n    --hash=sha256:00\ntorch==2.14.1+cpu \\\n    --hash=sha256:11\nscipy==1.15.0 \\\n    --hash=sha256:22\n"


@GUARD
def test_an_environment_is_compared_with_its_lock_exactly():
    ok = ["numpy==2.0.1", "torch==2.14.1+cpu", "SciPy==1.15.0", "pip==25.0", "setuptools==80.0"]  # installer tools the lock does not pin are ignored
    assert fields.compare_env_to_lock(ok, LOCK) == ([], [])
    pinned = LOCK + "setuptools==84.2.1 \\\n    --hash=sha256:33\n"  # ... but not when it does (ehtim, mpol and mpol-cu126 pin setuptools)
    assert fields.compare_env_to_lock(ok, pinned) == (["setuptools==80.0"], ["setuptools==84.2.1"])
    assert fields.compare_env_to_lock(ok[:3] + ["setuptools==84.2.1"], pinned) == ([], [])
    # candid is exempt (and required) only in the candid environment
    assert fields.compare_env_to_lock(ok + ["candid==1.1.0"], LOCK, "candid") == ([], [])
    assert fields.compare_env_to_lock(ok, LOCK, "candid") == ([], ["candid"])
    assert fields.compare_env_to_lock(ok + ["candid==1.1.0"], LOCK, "mpol") == (["candid==1.1.0"], [])
    extra, missing = fields.compare_env_to_lock(["numpy==2.0.1", "torch==2.14.1+cu126", "scipy==1.15.0", "nvidia-x==1"], LOCK)
    assert extra == ["nvidia-x==1", "torch==2.14.1+cu126"] and missing == ["torch==2.14.1+cpu"]  # a stale package and the wrong torch build
    assert fields.compare_env_to_lock(["numpy==2.0.1"], LOCK)[1] == ["scipy==1.15.0", "torch==2.14.1+cpu"]


@GUARD
def test_ext_envs_reads_each_locked_environment_with_its_own_interpreter(tmp_path):
    (tmp_path / ".venv-demo" / "bin").mkdir(parents=True)
    (tmp_path / ".venv-demo" / "bin" / "python").symlink_to(sys.executable)
    (tmp_path / ".venv-basis" / "bin").mkdir(parents=True)  # a venv no lock names is not an external-code environment
    assert fields.ext_envs(tmp_path) == {}
    (tmp_path / "requirements-ext-absent.txt").write_text("x==1 \\\n    --hash=sha256:00\n")  # a locked environment that is not installed is reported
    (tmp_path / "requirements-ext-demo.txt").write_text("nothingreal==1 \\\n    --hash=sha256:00\n")
    got = fields.ext_envs(tmp_path)
    assert sorted(got) == ["absent", "demo"] and "no interpreter" in got["absent"]["error"]
    info = got["demo"]
    assert info["lock"] == "demo" and info["matches_lock"] is False and "nothingreal==1" in info["missing"]
    assert re.fullmatch(r"[0-9a-f]{64}", info["installed_hash"])


@GUARD
@pytest.mark.parametrize("env", ["alma", "candid", "ehtim", "fouriever", "mpol", "mpol-cu126", "orbitize"])
def test_a_clean_install_of_each_committed_lock_matches_it(env):
    """The packages a locked install holds (every pin, and candid itself in the candid environment) are accepted: no committed lock
    makes a correct Linux environment fail."""
    text = (ROOT / f"requirements-ext-{env}.txt").read_text()
    installed = [f"{n}=={v}" for n, v in fields._pins(text).items()] + ["candid==1.1.0"] * (env == "candid")
    assert fields.compare_env_to_lock(installed, text, env.removesuffix("-cu126")) == ([], [])


class _Col:
    def __init__(self):
        self.refusals = []

    def refuse(self, code, scope, subject, detail):
        self.refusals.append(code)


class _Fz:
    def __init__(self, ext):
        self.cfg = {"lock": {"ext": ext}}


@GUARD
def test_the_readout_refuses_a_header_whose_lock_files_or_environments_differ():
    import validation_release as vr
    frozen = {"mpol": "a" * 64}
    good = {"mpol": {"matches_lock": True}}
    # lock files differ from the frozen ones
    col = _Col()
    vr.check_ext_envs(col, _Fz(frozen), "tag", "e.jsonl", {"ext_lock_hashes": {"mpol": "b" * 64}, "ext_envs": good}, "suite-tag")
    assert col.refusals == [vr.Refusal.LOCK_FILE_MISMATCH]
    # a header that reports no environment for a frozen lock (ext_envs missing or empty, or an environment left out) is refused
    for header_envs in ({}, {"other": {"matches_lock": True}}):
        col = _Col()
        vr.check_ext_envs(col, _Fz({"mpol-cu126": "a" * 64}), "tag", "e.jsonl", {"ext_lock_hashes": {"mpol-cu126": "a" * 64}, "ext_envs": header_envs}, "suite-tag")
        assert vr.Refusal.LOCK_ENV_MISMATCH in col.refusals
    # an installed environment that is not its lock, or cannot be read
    for info in ({"matches_lock": False, "lock": "mpol", "extra": ["nvidia-x==1"], "missing": []}, {"error": "no python"}):
        col = _Col()
        vr.check_ext_envs(col, _Fz(frozen), "tag", "e.jsonl", {"ext_lock_hashes": frozen, "ext_envs": {"mpol": info}}, "suite-tag")
        assert col.refusals == [vr.Refusal.LOCK_ENV_MISMATCH]
    # everything agrees; and a freeze without lock.ext asks nothing of the header
    col = _Col()
    vr.check_ext_envs(col, _Fz(frozen), "tag", "e.jsonl", {"ext_lock_hashes": frozen, "ext_envs": {"mpol": {"matches_lock": True}}}, "suite-tag")
    vr.check_ext_envs(col, _Fz(None), "tag", "e.jsonl", {}, "suite-tag")
    assert col.refusals == []
