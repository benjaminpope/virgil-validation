"""The N6 noise-scale gate is on the git scheme of ``crosscheck.preregistration`` (see test_gate_criteria.py): the
script refuses criteria with uncommitted changes, an aggregate refuses mixed commits, and there is no override flag."""

import argparse
import importlib.util
import json
import os
import pathlib
import subprocess

import pytest
import yaml

from crosscheck import preregistration as prereg

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")

spec = importlib.util.spec_from_file_location("n6_noise", ROOT / "scripts" / "n6_noise.py")
n6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n6)


def test_run_refuses_edited_criteria_before_any_draw(tmp_path, monkeypatch):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True, env=env)  # noqa: E731
    file = tmp_path / n6.CRITERIA_FILE.name
    file.write_text(n6.CRITERIA_FILE.read_text())
    git("init", "-q")
    git("add", file.name)
    git("commit", "-q", "-m", "criteria")
    monkeypatch.setattr(prereg, "ROOT", tmp_path)
    monkeypatch.setattr(n6, "CRITERIA_FILE", file)
    assert n6.criteria_commit(file)
    file.write_text(file.read_text() + "# edited\n")
    args = argparse.Namespace(check="1", seeds="pilot", virgil_commit="0" * 40, out=str(tmp_path / "out"))
    with pytest.raises(SystemExit, match="uncommitted changes"):
        n6.run(args)
    assert not (tmp_path / "out").exists()


def test_run_refuses_while_ben_has_not_ruled(tmp_path, monkeypatch):
    file = tmp_path / n6.CRITERIA_FILE.name
    file.write_text(yaml.safe_dump({"pending_ben": ["a ruling"]}))
    monkeypatch.setattr(n6, "CRITERIA_FILE", file)
    monkeypatch.setattr(n6, "criteria_commit", lambda path: "0" * 40)
    args = argparse.Namespace(check="1", seeds="pilot", virgil_commit="0" * 40, out=str(tmp_path / "out"))
    with pytest.raises(SystemExit, match="waiting for Ben"):
        n6.run(args)
    assert not (tmp_path / "out").exists()


def test_a_failed_seed_is_named_and_never_counts_as_one():
    good = {"check": "4", "s": [1.0], "s_se": [0.1], "chi2_bias": 0.0, "pooled_bias": 0.0}
    assert n6.failures(good) == []
    assert n6.failures({**good, "s_se": [0.0]}) == ["s_se <= 0"]
    assert n6.failures({**good, "s": [float("nan")]}) == ["non-finite number"]
    cv = {"check": "5", "converged": False, "score": 1.0, "measured": 1.0, "sigma_train": [1.0]}
    assert n6.failures(cv) == ["cv did not converge"]
    assert n6.failures({"check": "5", "error": "Traceback\nValueError: x\n"}) == ["virgil raised: ValueError: x"]
    assert n6.guarded(int, "x")["error"].rstrip().endswith("invalid literal for int() with base 10: 'x'")


def test_every_seed_key_starts_with_the_root():
    crit = yaml.safe_load(n6.CRITERIA_FILE.read_text())
    assert n6.seed_key(crit, 1, 2, 3) == [crit["seeds"]["root"], 1, 2, 3]
    assert "default_rng(" not in (ROOT / "scripts" / "n6_noise.py").read_text()


def test_the_script_checks_commits_and_has_no_override_flag():
    source = (ROOT / "scripts" / "n6_noise.py").read_text()
    assert "require_same_commit(" in source and "criteria_commit(" in source
    assert "--allow" not in source and "--force" not in source


def test_the_family_is_the_pre_registered_one():
    crit = yaml.safe_load(n6.CRITERIA_FILE.read_text())
    calibration = len(crit["cells"]) * 3 * 2
    coverage = 2 * len(crit["check2_coverage"]["parameters"]) * len(crit["check2_coverage"]["levels"])
    others = len(crit["check3_imaging"]["tests"]) + len(crit["check4_radio"]["tests"]) + len(crit["check5_cv"]["tests"])
    assert calibration + coverage + others == crit["family"]["size"] == 32
    assert "change log" in n6.CRITERIA_FILE.read_text().lower()


def fabricated_records():
    """Records as ``run`` writes them, for 2 pilot seeds, with made-up numbers."""
    stamp = {"criteria_commit": "c" * 40, "virgil_commit": "v", "virgil_dirty": False, "harness_commit": "h", "set": "pilot", "seconds": 1.0}
    out = {}
    for i, seed in enumerate((10000, 10001)):
        for cell, s0 in enumerate(yaml.safe_load(n6.CRITERIA_FILE.read_text())["cells"]):
            groups = {k: {"s": s0[k] * (1 + 0.01 * i), "s_se": 0.02 * s0[k], "gamma": 40.0, "n": 600} for k in s0}
            arm = {"converged": True, "flux_ratio": [0.05, 0.001], "separation": [10.0, 0.1]}
            record = {
                "check": "1-2",
                "cell": cell,
                "fit": {"theta": [1.0, 1.0, 0.05], "converged": True},
                "scales": {"groups": groups, "converged": True},
                "diagnostic_true_binary": {"groups": groups, "converged": True},
                "null": {"converged": True},
                "arms": {"A": arm, "B": arm, "quoted": arm, "gains_dropped": {**arm, "scale_converged": True}},
                "reference_s": {k: groups[k]["s"] for k in groups},
            }
            out[f"cell{cell}_seed{seed}"] = record
        out[f"radio_seed{seed}"] = {
            "check": "4",
            "s": [1.0] * 8,
            "s_se": [0.1] * 8,
            "chi2_bias": 0.001 * i,
            "pooled_bias": -0.001 * i,
        }
        cv = {"check": "5", "converged": True, "score": 100.0, "measured": 0.9 + 0.01 * i, "prediction": 0.9}
        out[f"cv_seed{seed}"] = {**cv, "sigma_train": [1.5], "reference_score": cv["measured"], "reference_s": 1.5}
    return {name: {**record, **stamp, "seed": int(name.split("seed")[1])} for name, record in out.items()}


def test_one_failed_seed_fails_the_aggregate(tmp_path, monkeypatch):
    crit = yaml.safe_load(n6.CRITERIA_FILE.read_text())
    crit["seeds"]["pilot"]["count"] = 2
    file = tmp_path / "criteria.yml"
    file.write_text(yaml.safe_dump(crit))
    monkeypatch.setattr(n6, "CRITERIA_FILE", file)
    monkeypatch.setattr(n6, "criteria_commit", lambda path: "c" * 40)

    def verdict(records):
        for name, record in records.items():
            (tmp_path / f"{name}.json").write_text(json.dumps(record))
        n6.main(["aggregate", str(tmp_path), "--seeds", "pilot", "--out", str(tmp_path / "summary.json")])
        return json.loads((tmp_path / "summary.json").read_text())

    records = fabricated_records()
    clean = verdict(records)
    assert clean["failed_seeds"] == {} and clean["exact_ml"]["passed"] and clean["cv_by_seed"]["passed"]
    assert clean["tests_present"] == 30  # check 3's two are not there yet
    records["cell0_seed10000"]["scales"]["converged"] = False
    bad = verdict(records)
    assert bad["verdict"] == "failed" and list(bad["failed_seeds"]) == ["cell0_seed10000"]
    records = fabricated_records()
    records["cv_seed10001"]["reference_s"] = 1.4
    assert verdict(records)["cv_by_seed"]["passed"] is False


def test_imaging_records_complete_the_family(tmp_path, monkeypatch):
    crit = yaml.safe_load(n6.CRITERIA_FILE.read_text())
    crit["seeds"]["pilot"]["count"] = 2
    file = tmp_path / "criteria.yml"
    file.write_text(yaml.safe_dump(crit))
    monkeypatch.setattr(n6, "CRITERIA_FILE", file)
    monkeypatch.setattr(n6, "criteria_commit", lambda path: "c" * 40)
    records = fabricated_records()
    stamp = {k: records["cv_seed10000"][k] for k in ("criteria_commit", "virgil_commit", "virgil_dirty", "harness_commit", "set", "seconds")}
    s0 = crit["check3_imaging"]["s0"]
    for i, seed in enumerate((10000, 10001)):
        loop = {"check": "3", "s": s0 * (1 + 0.01 * i), "s_se": 0.03 * s0, "gamma_over_n": 0.06, "refits": 2}
        records[f"imaging_seed{seed}"] = {**loop, **stamp, "seed": seed, "converged": True, "loop_converged": True}

    def verdict():
        for name, record in records.items():
            (tmp_path / f"{name}.json").write_text(json.dumps(record))
        n6.main(["aggregate", str(tmp_path), "--seeds", "pilot", "--out", str(tmp_path / "summary.json")])
        return json.loads((tmp_path / "summary.json").read_text())

    summary = verdict()
    assert summary["tests_present"] == crit["family"]["size"] and summary["refits"]["passed"]
    records["imaging_seed10001"]["loop_converged"] = False
    summary = verdict()
    assert summary["verdict"] == "failed" and summary["refits"]["unsettled"] == 1
    records["imaging_seed10001"].update(converged=False, s=None, s_se=None)
    assert list(verdict()["failed_seeds"]) == ["imaging_seed10001"]


@pytest.mark.parametrize("arm", ["diagnostic", "quoted", "gains_dropped"])
def test_a_crash_in_a_report_only_arm_fails_nothing(monkeypatch, arm):
    """virgil's calls are replaced by stand-ins, and the arm's own call raises."""
    from virgil_bridge import noise_scale as bridge

    groups = {k: {"s": 1.0, "s_se": 0.1, "gamma": 40.0, "n": 600} for k in ("vis", "phi", "t3amp")}
    fine = {"theta": [1.0, 1.0, 0.05], "converged": True, "flux_ratio": [0.05, 0.001], "separation": [10.0, 0.1]}
    truth, fitted = (1.0, 1.0, 0.05), argparse.Namespace(model="fitted", info={"converged": True})

    def scales(model, data, priors=None):
        if arm == "diagnostic" and priors is None and type(model).__name__ == "BinaryModelCartesian":
            raise RuntimeError("diagnostic")
        null = type(model).__name__ == "PointSource"
        return ("null" if null else "scaled " + data), groups, True

    def intervals(data, truth):
        if (arm, data) in (("quoted", "data"), ("gains_dropped", "scaled bare")):
            raise RuntimeError(arm)
        return fine

    monkeypatch.setattr(bridge, "load", lambda path, cfg, gains=True: "data" if gains else "bare")
    monkeypatch.setattr(bridge, "fit_binary", lambda data, truth: fitted)
    monkeypatch.setattr(bridge, "theta", lambda result: __import__("numpy").array(truth))
    monkeypatch.setattr(bridge, "scales", scales)
    monkeypatch.setattr(bridge, "intervals", intervals)

    record = {**n6.guarded(bridge.run_seed, "data.fits", {}, truth, n6.guarded), "check": "1-2"}
    assert n6.failures(record) == []
    assert n6.report_only_events(record) == [arm]


@pytest.mark.parametrize("source", [{"commit": "a" * 40, "dirty": True}, {"commit": "a" * 40}, {"commit": None}])
def test_a_virgil_not_known_to_be_unmodified_is_refused(monkeypatch, source):
    monkeypatch.setattr(n6, "virgil_source", lambda: source)
    with pytest.raises(SystemExit, match="unmodified git commit"):
        n6.installed_virgil()


def aggregate_records(tmp_path, monkeypatch, records, which="pilot"):
    """The summary of fabricated records, under criteria cut to 2 seeds in each set."""
    crit = yaml.safe_load(n6.CRITERIA_FILE.read_text())
    crit["seeds"][which] = {"first": 10000, "count": 2}
    for check in ("check3_imaging", "check4_radio", "check5_cv"):
        crit[check]["seeds"] = {"count": 2}
    file = tmp_path / "criteria.yml"
    file.write_text(yaml.safe_dump(crit))
    monkeypatch.setattr(n6, "CRITERIA_FILE", file)
    monkeypatch.setattr(n6, "criteria_commit", lambda path: "c" * 40)
    for name, record in records.items():
        (tmp_path / f"{name}.json").write_text(json.dumps({**record, "set": which}))
    n6.main(["aggregate", str(tmp_path), "--seeds", which, "--out", str(tmp_path / "summary.json")])
    return json.loads((tmp_path / "summary.json").read_text())


@pytest.mark.parametrize("head", ["another", "uncommitted"])
def test_a_real_verdict_needs_the_unmodified_harness_that_ran_the_seeds(tmp_path, monkeypatch, head):
    def harness_commit():
        if head == "uncommitted":
            raise SystemExit("the worktree has uncommitted changes")
        return "another"

    monkeypatch.setattr(n6, "harness_commit", harness_commit)
    match = "uncommitted changes" if head == "uncommitted" else "harness that ran the seeds"
    with pytest.raises(SystemExit, match=match):
        aggregate_records(tmp_path, monkeypatch, fabricated_records(), which="real")
    assert not (tmp_path / "summary.json").exists()
    monkeypatch.setattr(n6, "harness_commit", lambda: "h")
    assert aggregate_records(tmp_path, monkeypatch, fabricated_records(), which="real")["harness_commit"] == "h"


@pytest.mark.parametrize("flag", [True, None])
def test_records_not_marked_clean_are_refused(tmp_path, monkeypatch, flag):
    records = fabricated_records()
    records["cv_seed10001"]["virgil_dirty"] = flag
    with pytest.raises(SystemExit, match="unmodified virgil"):
        aggregate_records(tmp_path, monkeypatch, records)
    assert not (tmp_path / "summary.json").exists()


def test_the_exact_ml_item_needs_every_comparison(tmp_path, monkeypatch):
    summary = aggregate_records(tmp_path, monkeypatch, fabricated_records())
    assert summary["exact_ml"] == {"n": 18, "max_rel": 0.0, "passed": True}  # 2 seeds, 3 cells, 3 kinds
    records = fabricated_records()
    del records["cell2_seed10001"]["reference_s"]
    summary = aggregate_records(tmp_path, monkeypatch, records)
    assert summary["exact_ml"] == {"n": 15, "max_rel": 0.0, "passed": False} and summary["verdict"] == "failed"
