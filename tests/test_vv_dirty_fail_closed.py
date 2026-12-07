"""Unknown is never clean: ``vv_dirty`` fails closed in the three campaign scripts (SBC v2, pull, detection).

A checkout is clean only if git says so. HEAD resolving while ``git status`` fails is dirty (True); no git at all (a
git-archive snapshot) is unknown (None); an aggregate of runs is None only if every run is None, otherwise dirty
unless every run says False. The tier C ``check_summary`` functions keep ``vv_dirty is False``, so a summary that is
unknown or mixed is refused until the readout supplies a verified value (VR-1 coordinator ruling, 2026-12-08).
"""

import argparse
import json
import subprocess

import pytest
from test_pull_precision import check_summary as pull_check
from test_pull_precision import pc
from test_pull_precision import synthetic_summary as pull_summary
from test_sbc_v2_campaign import check_summary as sbc_check
from test_sbc_v2_campaign import sbc
from test_sbc_v2_campaign import synthetic_summary as sbc_summary


def _status_fails(monkeypatch):
    real = subprocess.run

    def run(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and "status" in cmd and "--porcelain" in cmd:
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: cannot status")
        return real(cmd, *a, **k)

    monkeypatch.setattr(subprocess, "run", run)


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
@pytest.mark.parametrize("module", [sbc, pc], ids=["sbc_v2", "pull"])
def test_a_failing_git_status_with_a_resolving_head_is_dirty(module, monkeypatch):
    _status_fails(monkeypatch)
    p = module.provenance()
    assert p["vv_commit"] and p["vv_dirty"] is True


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_sbc_a_none_run_with_a_false_run_is_refused(tmp_path, monkeypatch, capsys):
    s = sbc_summary(tmp_path / "all_none", monkeypatch, capsys, n=80, archive=True)
    assert s["vv_dirty"] is None  # every run unknown: unknown, not clean
    with pytest.raises(AssertionError):
        sbc_check(s)
    out = tmp_path / "mixed"
    sbc_summary(out, monkeypatch, capsys, n=80, archive=True)
    f = sorted(out.glob("task_bright_*.json"))[0]
    r = json.loads(f.read_text())
    f.write_text(json.dumps({**r, "vv_dirty": False}))
    with pytest.raises(SystemExit, match="vv_dirty differs"):  # SBC v2 is stricter still: mixed runs are not aggregated
        sbc.aggregate(argparse.Namespace(dirs=[str(out)], summary=str(out / "s.json")))


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_pull_a_none_run_with_a_false_run_is_dirty_and_refused(tmp_path, monkeypatch):
    out = tmp_path / "mixed"
    pull_summary(out, monkeypatch, 20, tasks=2)
    files = sorted(out.glob("pull_*_*.json"))
    assert len(files) >= 2
    for i, f in enumerate(files):
        r = json.loads(f.read_text())
        f.write_text(json.dumps({**r, "vv_dirty": None if i == 0 else False}))
    pc.aggregate(argparse.Namespace(dirs=[str(out)], summary=str(out / "s.json")))
    s = json.loads((out / "s.json").read_text())
    assert s["vv_dirty"] is True
    with pytest.raises(AssertionError):
        pull_check(s)
    for f in files:  # every run unknown: unknown
        f.write_text(json.dumps({**json.loads(f.read_text()), "vv_dirty": None}))
    pc.aggregate(argparse.Namespace(dirs=[str(out)], summary=str(out / "s.json")))
    s = json.loads((out / "s.json").read_text())
    assert s["vv_dirty"] is None
    with pytest.raises(AssertionError):
        pull_check(s)


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_detection_unknown_is_dirty_at_the_run_and_in_the_aggregate(monkeypatch):
    """The detection script was already fail closed: ``virgil_dirty`` is True unless the installer's record says False, and
    the aggregate is True unless every run says False (a None run among False runs is dirty). Its summary rule
    (``test_detection_v3.violations``) already refuses anything but False; this pins the two expressions."""
    import importlib.util
    import inspect
    import pathlib

    import evidence.meta as meta

    root = pathlib.Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("detection_campaign_dirty", root / "scripts" / "detection_campaign.py")
    det = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(det)
    for src in ({"commit": "a" * 40, "dirty": None}, {"commit": "a" * 40, "dirty": True}):
        monkeypatch.setattr(meta, "virgil_source", lambda src=src: src)
        assert det.virgil_dirty() is True
    monkeypatch.setattr(meta, "virgil_source", lambda: {"commit": "a" * 40, "dirty": False})
    assert det.virgil_dirty() is False
    assert 'any(r.get("virgil_dirty") is not False for r in records)' in inspect.getsource(det.aggregate)
