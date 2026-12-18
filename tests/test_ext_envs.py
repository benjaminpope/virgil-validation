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
    ok = ["numpy==2.0.1", "torch==2.14.1+cpu", "SciPy==1.15.0", "pip==25.0", "candid==1.1.0"]  # installer tools and candid itself are ignored
    assert fields.compare_env_to_lock(ok, LOCK) == ([], [])
    extra, missing = fields.compare_env_to_lock(["numpy==2.0.1", "torch==2.14.1+cu126", "scipy==1.15.0", "nvidia-x==1"], LOCK)
    assert extra == ["nvidia-x==1", "torch==2.14.1+cu126"] and missing == ["torch==2.14.1+cpu"]  # a stale package and the wrong torch build
    assert fields.compare_env_to_lock(["numpy==2.0.1"], LOCK)[1] == ["scipy==1.15.0", "torch==2.14.1+cpu"]


@GUARD
def test_ext_envs_reads_each_venv_with_its_own_interpreter(tmp_path):

    (tmp_path / ".venv-demo" / "bin").mkdir(parents=True)
    (tmp_path / ".venv-demo" / "bin" / "python").symlink_to(sys.executable)
    (tmp_path / ".venv-nopython").mkdir()
    assert fields.ext_envs(tmp_path) == {"demo": {"error": "no lock file requirements-ext-demo.txt"}}
    (tmp_path / "requirements-ext-demo.txt").write_text("nothingreal==1 \\\n    --hash=sha256:00\n")
    info = fields.ext_envs(tmp_path)["demo"]
    assert info["lock"] == "demo" and info["matches_lock"] is False and "nothingreal==1" in info["missing"]
    assert re.fullmatch(r"[0-9a-f]{64}", info["installed_hash"])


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
    # lock files differ from the frozen ones
    col = _Col()
    vr.check_ext_envs(col, _Fz(frozen), "tag", "e.jsonl", {"ext_lock_hashes": {"mpol": "b" * 64}}, "suite-tag")
    assert col.refusals == [vr.Refusal.LOCK_FILE_MISMATCH]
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
