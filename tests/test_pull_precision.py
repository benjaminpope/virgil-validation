"""Pull campaign, equivalence form (design/pull_campaign_precision.yml, the addendum to design/pull_campaign.yml;
scripts/pull_campaign.py). The tier C test reads the committed campaign summary and applies the registered pass rule
(every one of the 40 mean and sd tests is equivalent within the margins). The others check the addendum, the verdicts
and the recorded provenance on synthetic draws, including a synthetic passing summary that passes the rule and
synthetic failing ones that fail it. The v1 criteria file and its tests are not touched."""

import argparse
import hashlib
import importlib.util
import json
import pathlib

import numpy as np
import pytest

from crosscheck import precision as P
from crosscheck.preregistration import criteria_commit
from evidence.plugin import stamp_campaign

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pull_campaign", ROOT / "scripts" / "pull_campaign.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

S, PRE = pc.spec(), pc.precision_spec()
# the VR-1 summary is a new file: v1's trust/campaigns/pull_campaign.json and its test stay as they are
SUMMARY = ROOT / "trust" / "campaigns" / "pull_precision.json"


def check_summary(s, freeze_sha=None):
    """The tier C rule: the summary was made at the committed criteria (both files), carries its provenance and the
    seed base, and every test of the addendum is equivalent. Raises AssertionError otherwise."""
    assert s["criteria_commit"] == criteria_commit(pc.CRITERIA_FILE)
    assert s["precision_criteria_commit"] == criteria_commit(pc.PRECISION_FILE)
    assert s["criteria_sha256"] == pc.file_sha256(pc.CRITERIA_FILE)
    assert s["precision_criteria_sha256"] == pc.file_sha256(pc.PRECISION_FILE)
    assert s["design_hash"] == pc.design_hash()
    assert s["virgil_dirty"] is False
    assert isinstance(s["seed_base"], int) and 0 <= s["seed_base"] < 16**8
    if freeze_sha is not None:  # the readout recomputes it from the freeze sha (N6)
        assert s["seed_base"] == pc.campaign_seed_base(freeze_sha)
    assert len(s["virgil_tree_sha256"]) == 64 and len(s["env_hash"]) == 64 and (s["lock_file_hash"] is None or len(s["lock_file_hash"]) == 64)
    assert s["vv_dirty"] is False and s["aggregate_vv_dirty"] is False  # run code and aggregating checkout were clean
    assert s["incomplete_tasks"] == 0 and s["virgil_commit"]
    n_tasks = PRE["counts"]["tasks_per_cell"]
    assert s["tasks"] == n_tasks * len(S["cells"]) and all(t == list(range(n_tasks)) for t in s["task_ids"].values()), \
        "every planned task of every cell is in the summary"
    p = s["precision"]
    assert p["mean_margin"] == PRE["equivalence"]["mean_margin"] and p["sd_interval"] == PRE["equivalence"]["sd_interval"]
    assert p["tests"] == p["tests_registered"] == PRE["equivalence"]["tests"], "the claim is all 40 tests"
    # recompute from the per-parameter intervals; do not trust the stored verdict
    assert set(p["cells"]) == set(S["cells"])
    m, (slo, shi) = p["mean_margin"], p["sd_interval"]
    alpha = p["alpha"]
    for cell, e in p["cells"].items():
        n = e["finite"]
        assert n >= PRE["counts"]["min_draws_per_cell"], cell
        assert s["cells"][cell]["nonfinite_fraction"] <= PRE["fit_failures"]["max_nonfinite_fraction"], cell  # not the stored flag
        assert set(e["params"]) == set(pc.param_names(cell)), cell
        for name, v in e["params"].items():  # recomputed from the stored moments, not from the stored intervals
            mci, sci = P.mean_ci(v["bias"], v["width"], n, alpha), P.sd_ci(v["width"], v["kurtosis"], n, alpha)
            assert v["bias_ci"] == pytest.approx(list(mci)) and v["width_ci"] == pytest.approx(list(sci)), (cell, name)
            assert pc.interval_verdict(mci, -m, m) == "equivalent", (cell, name, "bias")
            assert pc.interval_verdict(sci, slo, shi) == "equivalent", (cell, name, "width")
    assert p["verdict"] == "equivalent", p["counts"]


@pytest.mark.skipif(not SUMMARY.exists(), reason="the VR-1 pull campaign has not run (no committed trust/campaigns/pull_precision.json)")
@pytest.mark.validates("virgil.inference.laplace_cov", roots=["statistics"], tier="C")
def test_pull_campaign_is_equivalent_within_the_margins():
    import os

    s = json.loads(SUMMARY.read_text())
    check_summary(s, os.environ.get("VR1_FREEZE_SHA"))  # first: a dirty or incomplete summary fails here, not skips
    from evidence.plugin import record

    params = [v for e in s["precision"]["cells"].values() for v in e["params"].values()]
    record("worst_bias_interval_bound", max(max(abs(v["bias_ci"][0]), abs(v["bias_ci"][1])) for v in params))
    record("widest_width_interval", [min(v["width_ci"][0] for v in params), max(v["width_ci"][1] for v in params)])
    # the gate of this test is the addendum: stamp its commit as the criteria commit of the evidence record
    stamp_campaign(dict(s, criteria_commit=s["precision_criteria_commit"]))


def fake_draw(scale=1.0, shift=0.0):
    def f(cell, seed, tmp):
        rng = np.random.default_rng(seed)
        return list(shift + scale * rng.standard_normal(len(pc.param_names(cell))))

    return f


def synthetic_summary(out, monkeypatch, draws, seed_base=7, tasks=1, **kw):
    """Run every cell as ``tasks`` tasks of fake draws (``draws`` in all), aggregate, and return the summary."""
    monkeypatch.setitem(S["counts"], "min_draws_per_cell", draws)
    monkeypatch.setitem(PRE["counts"], "min_draws_per_cell", draws)
    monkeypatch.setattr(pc, "spec", lambda: S)
    monkeypatch.setattr(pc, "precision_spec", lambda: PRE)
    for cell in S["cells"]:
        for task in range(tasks):
            pc.run(argparse.Namespace(cell=cell, task=task, draws=draws // tasks, seed_base=seed_base, out=str(out)),
                   draw_fn=fake_draw(**kw))
    pc.aggregate(argparse.Namespace(dirs=[str(out)], summary=str(out / "s.json")))
    return json.loads((out / "s.json").read_text())


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_addendum_registers_bens_margins_and_the_v1_count():
    e = PRE["equivalence"]
    assert (e["mean_margin"], e["sd_interval"], e["alpha"], e["tests"]) == (0.2, [0.8, 1.2], 0.05, 40)
    assert (PRE["counts"]["draws_per_task"], PRE["counts"]["tasks_per_cell"]) == (125, 10)  # 1250 draws per cell, not 1875
    assert PRE["counts"]["min_draws_per_cell"] == S["counts"]["min_draws_per_cell"]
    assert sum(len(pc.param_names(c)) for c in S["cells"]) * 2 == e["tests"]
    head = (ROOT / "design" / "pull_campaign_precision.yml").read_text().split("\n\n")[0]
    assert "changed after seeing a result" in head and "| yes |" in head
    assert "ported from review/integration 506359da, re-pinned from virgil 0c1be69 to TAG" in head
    assert "2026-12-07" in head and "rim.inc" in head and "AFTER pull v1" in head


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_interval_verdicts():
    assert pc.interval_verdict([-0.1, 0.1], -0.2, 0.2) == "equivalent"
    assert pc.interval_verdict([0.1, 0.3], -0.2, 0.2) == "inconclusive"
    assert pc.interval_verdict([0.21, 0.3], -0.2, 0.2) == "different"
    assert pc.interval_verdict([-0.4, -0.25], -0.2, 0.2) == "different"
    assert pc.interval_verdict([0.7, 0.9], 0.8, 1.2) == "inconclusive"
    assert pc.interval_verdict([1.25, 1.3], 0.8, 1.2) == "different"


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_calibrated_campaign_is_equivalent_and_passes_the_rule(tmp_path, monkeypatch, capsys):
    s = synthetic_summary(tmp_path, monkeypatch, 1250, tasks=PRE["counts"]["tasks_per_cell"])
    check_summary(s)
    pr = s["precision"]
    assert pr["verdict"] == "equivalent" and pr["counts"] == {"equivalent": 40, "different": 0, "inconclusive": 0}
    # every parameter's bias and width are written with intervals
    n_params = 0
    for e in pr["cells"].values():
        for v in e["params"].values():
            n_params += 1
            assert v["bias_ci"][0] < v["bias"] < v["bias_ci"][1] and v["width_ci"][0] < v["width"] < v["width_ci"][1]
    assert n_params == 20
    assert s["seed_base"] == 7 and s["virgil_dirty"] is False and len(s["virgil_tree_sha256"]) == 64
    assert s["criteria_sha256"] == hashlib.sha256(pc.CRITERIA_FILE.read_bytes()).hexdigest()
    assert s["lock_file_hash"] is None or len(s["lock_file_hash"]) == 64


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
@pytest.mark.parametrize("kw", [{"scale": 1.3}, {"shift": 0.4}, {"scale": 0.7}])
def test_a_miscalibrated_campaign_is_different_and_fails_the_rule(tmp_path, monkeypatch, capsys, kw):
    s = synthetic_summary(tmp_path, monkeypatch, 1250, **kw)
    assert s["precision"]["verdict"] == "different" and s["precision"]["counts"]["different"] > 0
    with pytest.raises(AssertionError):
        check_summary(s)
    assert all("bias" in v and "width" in v for e in s["precision"]["cells"].values() for v in e["params"].values())


# alpha: the random assertions are the verdict and the 4 sd mean-bias check (6e-5). For standard normal pulls shifted by 0.05, 1250 draws and 20
# parameters, the chance that some 90 % interval leaves its margin is 20 x P(z > (0.2 - 1.645 / sqrt(1250) - 0.05)
# sqrt(1250) = 3.66) = 0.0025 from the means (the sd intervals add less); a simulation of this null gives 0.0038
@pytest.mark.validates("evidence", roots=["statistics"], kind="guard", alpha=0.004)
def test_a_small_bias_inside_the_margin_is_equivalent_and_visible(tmp_path, monkeypatch, capsys):
    s = synthetic_summary(tmp_path, monkeypatch, 1250, shift=0.05)  # inside +-0.2 with room for the 90 % interval
    assert s["precision"]["verdict"] == "equivalent"
    (tmp_path / "zero").mkdir()
    s0 = synthetic_summary(tmp_path / "zero", monkeypatch, 1250)  # the same draws without the shift
    biases, zero = ([v["bias"] for e in x["precision"]["cells"].values() for v in e["params"].values()] for x in (s, s0))
    # the bias is written even though the verdict is equivalent: paired with the same draws, it is the shift exactly
    np.testing.assert_allclose(np.subtract(biases, zero), 0.05, rtol=0, atol=1e-12)
    # and in absolute terms: the mean of the 20 biases has sd 1 / sqrt(20 x 1250) = 0.0063, so this is 4 sd
    assert np.mean(biases) == pytest.approx(0.05, abs=0.025)


# alpha: with 60 standard normal pulls per parameter, the verdict is "different" (not "inconclusive") when a 90 %
# interval of one of 20 means or sds lies wholly outside its margin: |mean| > 0.2 + 1.645 sd / sqrt(60), about 0.41,
# has probability 20 x 0.0014 = 0.028 and the sd intervals add about 0.012; a simulation of this null (2e5 campaigns,
# the addendum's intervals) gives 0.040
@pytest.mark.validates("evidence", roots=["statistics"], kind="guard", alpha=0.04)
def test_too_few_draws_is_inconclusive_not_equivalent(tmp_path, monkeypatch, capsys):
    s = synthetic_summary(tmp_path, monkeypatch, 60)  # a 90 % interval of a mean at N = 60 is wider than the margin
    assert s["precision"]["verdict"] == "inconclusive" and s["precision"]["counts"]["equivalent"] < 40
    with pytest.raises(AssertionError):
        check_summary(s)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_cell_below_the_minimum_draws_blocks_equivalence():
    rng = np.random.default_rng(3)
    cells = {c: (pc.param_names(c), [{"pulls": list(rng.standard_normal(len(pc.param_names(c))))} for _ in range(1500)])
             for c in S["cells"]}
    assert pc.equivalence(cells, S, PRE)["verdict"] == "equivalent"
    short = dict(cells, binary_fit=(cells["binary_fit"][0], cells["binary_fit"][1][:900]))  # still tight, but under 1000
    assert pc.equivalence(short, S, PRE)["verdict"] == "inconclusive"


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_environment_does_not_set_a_commit(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PIN_COMMIT", "a" * 40)
    monkeypatch.setenv("CRITERIA_COMMIT", "b" * 40)
    s = synthetic_summary(tmp_path, monkeypatch, 20)
    assert s["virgil_commit"] != "a" * 40
    assert s["criteria_commit"] == criteria_commit(pc.CRITERIA_FILE) != "b" * 40
    assert s["precision_criteria_commit"] == criteria_commit(pc.PRECISION_FILE)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_runs_with_different_seed_bases_or_criteria_digests_are_refused(tmp_path, monkeypatch, capsys):
    synthetic_summary(tmp_path, monkeypatch, 20)
    f = next(tmp_path.glob("pull_*.json"))
    for key, bad in (("seed_base", 99), ("precision_criteria_sha256", "0" * 64), ("precision_criteria_commit", "0" * 40)):
        r = json.loads(f.read_text())
        good = r[key]
        r[key] = bad
        f.write_text(json.dumps(r))
        with pytest.raises(SystemExit):
            pc.aggregate(argparse.Namespace(dirs=[str(tmp_path)], summary=None))
        r[key] = good
        f.write_text(json.dumps(r))


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_seed_base_comes_from_the_freeze_sha(monkeypatch):
    assert pc.campaign_seed_base("rehearsal") == int(hashlib.sha256(b"rehearsal:campaign:pull").hexdigest()[:8], 16)
    assert pc.campaign_seed_base("a" * 40) != pc.campaign_seed_base("b" * 40)
    import sys

    with pytest.raises(SystemExit):  # --seed-base has no default
        monkeypatch.setattr(sys, "argv", ["pull_campaign.py", "run", "--cell", "binary_fit", "--task", "0", "--out", "x"])
        pc.main()


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_addendum_is_tracked_has_a_change_log_and_an_edited_copy_is_refused(tmp_path, monkeypatch):
    import shutil
    import subprocess

    from crosscheck.preregistration import CriteriaError

    assert criteria_commit(pc.PRECISION_FILE)  # tracked and committed
    assert pc.PRECISION_FILE.read_text().startswith("# CHANGE LOG") and "| changed after seeing a result" in pc.PRECISION_FILE.read_text()
    repo = tmp_path / "repo"
    (repo / "design").mkdir(parents=True)
    for f in (pc.CRITERIA_FILE, pc.PRECISION_FILE):
        shutil.copy(f, repo / "design" / f.name)
    git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "x")
    monkeypatch.setattr(pc, "ROOT", repo)
    monkeypatch.setattr(pc, "CRITERIA_FILE", repo / "design" / "pull_campaign.yml")
    monkeypatch.setattr(pc, "PRECISION_FILE", repo / "design" / "pull_campaign_precision.yml")
    assert pc.provenance()["precision_criteria_commit"]
    (repo / "design" / "pull_campaign_precision.yml").write_text("# edited\n" + pc.PRECISION_FILE.read_text())
    with pytest.raises(CriteriaError):  # run and aggregate both call provenance()
        pc.provenance()


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_collapsed_pulls_are_different_and_the_summary_is_valid_json(tmp_path, monkeypatch, capsys):
    s = synthetic_summary(tmp_path, monkeypatch, 60, scale=0.0)  # every pull is 0: a stuck estimator
    assert s["precision"]["verdict"] == "different"
    assert all(v["width_verdict"] == "different" for e in s["precision"]["cells"].values() for v in e["params"].values())
    assert "NaN" not in (tmp_path / "s.json").read_text() and "Infinity" not in (tmp_path / "s.json").read_text()
    assert pc.interval_verdict([None, None], 0.8, 1.2) == "different" and pc.interval_verdict([float("nan"), 1.0], 0.8, 1.2) == "different"


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_relabelled_or_shopped_task_is_refused(tmp_path, monkeypatch, capsys):
    synthetic_summary(tmp_path, monkeypatch, 20)
    files = sorted(tmp_path.glob("pull_*.json"))
    f = files[0]
    r0 = json.loads(f.read_text())

    def aggregate_with(edit):
        r = json.loads(json.dumps(r0))
        edit(r)
        f.write_text(json.dumps(r))
        with pytest.raises(SystemExit):
            pc.aggregate(argparse.Namespace(dirs=[str(tmp_path)], summary=None))
        f.write_text(json.dumps(r0))

    aggregate_with(lambda r: r.update(seed_base=99, seed0=99))  # relabelled consistently in the header: rows disagree
    aggregate_with(lambda r: r.update(task=11))  # a task outside the registered ten
    aggregate_with(lambda r: r.update(seed_base=None))
    aggregate_with(lambda r: r.update(virgil_tree_sha256="x"))
    aggregate_with(lambda r: r["rows"][0].update(seed=5))


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
@pytest.mark.parametrize("edited", ["pull_campaign_precision.yml", "pull_campaign.yml"])
def test_run_and_aggregate_refuse_an_edited_addendum_and_a_snapshot_records_no_commit(tmp_path, monkeypatch, edited):
    import shutil
    import subprocess

    from crosscheck.preregistration import CriteriaError

    repo = tmp_path / "repo"
    (repo / "design").mkdir(parents=True)
    for f in (pc.CRITERIA_FILE, pc.PRECISION_FILE):
        shutil.copy(f, repo / "design" / f.name)
    git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "x")
    monkeypatch.setattr(pc, "ROOT", repo)
    monkeypatch.setattr(pc, "CRITERIA_FILE", repo / "design" / "pull_campaign.yml")
    monkeypatch.setattr(pc, "PRECISION_FILE", repo / "design" / "pull_campaign_precision.yml")
    (repo / "design" / edited).write_text("# edited\n" + (repo / "design" / edited).read_text())
    out = tmp_path / "out"
    with pytest.raises(CriteriaError):
        pc.run(argparse.Namespace(cell="binary_fit", task=0, draws=2, seed_base=1, out=str(out)), draw_fn=fake_draw())
    assert not out.exists() or not list(out.glob("*.json"))  # refused before any draw
    with pytest.raises(CriteriaError):
        pc.aggregate(argparse.Namespace(dirs=[str(out)], summary=None))
    snap = tmp_path / "snapshot"  # a git-archive snapshot: no repository
    (snap / "design").mkdir(parents=True)
    for f in (pc.CRITERIA_FILE, pc.PRECISION_FILE):
        shutil.copy(f, snap / "design" / f.name)
    monkeypatch.setattr(pc, "ROOT", snap)
    monkeypatch.setattr(pc, "CRITERIA_FILE", snap / "design" / "pull_campaign.yml")
    monkeypatch.setattr(pc, "PRECISION_FILE", snap / "design" / "pull_campaign_precision.yml")
    monkeypatch.setenv("CRITERIA_COMMIT", "c" * 40)  # never read
    prov = pc.provenance()
    assert prov["criteria_commit"] is None and prov["precision_criteria_commit"] is None
    assert prov["criteria_sha256"] == pc.file_sha256(snap / "design" / "pull_campaign.yml")


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_an_unknown_virgil_commit_is_recorded_as_null_not_a_crash(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pc, "virgil_commit", lambda: None)
    s = synthetic_summary(tmp_path, monkeypatch, 20)
    assert s["virgil_commit"] is None and len(s["virgil_tree_sha256"]) == 64
    with pytest.raises(AssertionError):  # such a summary cannot pass the tier C rule
        check_summary(s)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_virgil_tree_digest_is_the_one_recipe_of_evidence_fields(tmp_path, monkeypatch):
    """N1 unified: the campaign scripts call ``evidence.fields.tree_digest`` (path NUL length NUL bytes per file, sorted
    by relative POSIX path), the digest V04 records in the pytest header, not a copy of its recipe."""
    import sys
    import types

    pkg = tmp_path / "fakevirgil"
    (pkg / "foo").mkdir(parents=True)
    (pkg / "__init__.py").write_text("a")
    (pkg / "foo.py").write_text("b")
    (pkg / "foo" / "__init__.py").write_text("c")
    mod = types.ModuleType("virgil")
    mod.__file__ = str(pkg / "__init__.py")
    monkeypatch.setitem(sys.modules, "virgil", mod)
    from evidence import fields

    expected = hashlib.sha256(b"__init__.py\x001\x00afoo.py\x001\x00bfoo/__init__.py\x001\x00c").hexdigest()
    assert pc.virgil_tree_sha256() == fields.tree_digest(pkg) == expected


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_an_unknown_or_dirty_virgil_record_is_dirty(monkeypatch):
    import evidence.meta as meta

    for src in ({"commit": "a" * 40, "url": "https://x", "dirty": None}, {"commit": None, "url": None, "dirty": False},
                {"commit": "a" * 40, "url": None, "dirty": False}):
        monkeypatch.setattr(meta, "virgil_source", lambda src=src: src)
        assert pc.virgil_dirty() is True
