"""SBC v2 as the VR-1 campaign runs it: design/sbc_v2.yml with its addendum (the position-measured low regime) and its
precision addendum (equivalence targets, counts), scripts/sbc_v2.py. The tier C test reads the committed summary and
applies the registered pass rule (no Holm rejection, sampler health, all 36 intervals inside their margins). The others
check the two addenda, the recorded provenance and the verdicts on synthetic replicates, including a synthetic passing
summary that passes the rule and synthetic failing ones that fail it. The registered file's tests
(tests/test_sbc_v2.py) are not touched."""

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
_spec = importlib.util.spec_from_file_location("sbc_v2", ROOT / "scripts" / "sbc_v2.py")
sbc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sbc)

# the registered tier C test reads this file too (tests/test_sbc_v2.py); the campaign summary is read by both
SUMMARY = ROOT / "trust" / "campaigns" / "sbc_v2.json"
QUANTITIES = ("diam", "flux", "sep", "pa", "vis_scale", "loglike")


def check_summary(s, freeze_sha=None):
    """The tier C rule: the summary was made at the committed criteria (all three files), carries its provenance and the
    seed base, both regimes have enough healthy replicates, nothing is rejected, and every one of the 36 intervals lies
    inside its margin (recomputed from the stored estimates, not read from the stored verdict). Raises AssertionError."""
    c = sbc.campaign_spec()
    assert s["criteria_commit"] == criteria_commit(sbc.CRITERIA_FILE)
    assert s["addendum_criteria_commit"] == criteria_commit(sbc.ADDENDUM_FILE)
    assert s["precision_criteria_commit"] == criteria_commit(sbc.PRECISION_FILE)
    assert s["criteria_sha256"] == sbc.file_sha256(sbc.CRITERIA_FILE)
    assert s["addendum_criteria_sha256"] == sbc.file_sha256(sbc.ADDENDUM_FILE)
    assert s["precision_criteria_sha256"] == sbc.file_sha256(sbc.PRECISION_FILE)
    assert s["design_hash"] == sbc.design_hash()
    assert s["virgil_dirty"] is False
    assert isinstance(s["seed_base"], int) and not isinstance(s["seed_base"], bool) and 0 <= s["seed_base"] < 16**8
    if freeze_sha is not None:  # the readout recomputes it from the freeze sha (N6)
        assert s["seed_base"] == sbc.campaign_seed_base(freeze_sha)
    assert len(s["virgil_tree_sha256"]) == 64 and len(s["env_hash"]) == 64 and "lock_file_hash" in s
    assert s["vv_dirty"] is False and s["aggregate_vv_dirty"] is False  # the run code and the aggregating checkout were clean
    assert s["provenance_ok"] is True and not s["provenance_problems"]
    assert s["incomplete_tasks"] == 0 and s["virgil_commit"]
    assert set(s["regimes"]) == set(c["regimes"]) == {"bright", "low_astrometric"}
    for regime, e in s["regimes"].items():
        assert e["n"] >= c["counts"]["min_replicates_per_regime"] and e["enough"], (regime, e["n"])
        h, hl = e["health"], c["sampler_health"]  # recomputed from the counts, not read from the stored flag
        assert h["unhealthy"] / e["n"] <= hl["max_unhealthy_fraction"] and h["with_divergences"] / e["n"] <= hl["max_divergent_fraction"], (regime, h)
        assert h["pass"], (regime, h)
        reg = c["regimes"][regime]
        assert s["task_ids"][regime] == list(range(reg["tasks"])), regime  # the registered layout, no shopping
    expected = {f"{r}:{q}:{t}" for r in c["regimes"] for q in c["quantities"] for t in c["rank_tests"]}
    assert s["tests"] == 60 and set(s["pvalues"]) == expected and not s["rejected"], s["rejected"]
    pv = sorted(s["pvalues"].values())
    assert all(isinstance(x, float) and 0.0 <= x <= 1.0 for x in pv), "a p-value is missing or not finite"
    assert pv[0] > c["family_alpha"] / len(pv), "Holm step-down at the family alpha rejects (checked independently)"
    p = s["precision"]
    assert set(p["tests"]) == {f"{r}:{q}:{t}" for r in c["regimes"] for q in c["quantities"] for t in ("coverage_68", "coverage_95", "mean_rank")}
    assert p["expected"] == c["precision"]["tests"] == 36 and len(p["tests"]) == 36, "the claim is all 36 tests"
    margins, alpha, L = c["precision"]["margins"], c["precision"]["alpha"], c["draws_per_replicate"]
    sd_rank = float(np.sqrt(((L + 1) ** 2 - 1) / 12.0)) / L
    for key, v in p["tests"].items():
        regime, _q, test = key.split(":")
        n = s["regimes"][regime]["n"]
        m = margins[test]
        if test == "mean_rank":
            ci = P.mean_ci(v["estimate"], sd_rank, n, alpha)
        else:
            ci = P.cp_interval(int(round(v["estimate"] * n)), n, alpha)
        assert v["ci"] == pytest.approx(list(ci)), key
        if test == "mean_rank":
            nominal = 0.5
        else:  # recomputed from L, not read from the summary
            level = int(test.split("_")[1])
            nominal = float((np.abs(np.arange(L + 1) - L / 2) < level / 100 * (L + 1) / 2).mean())
            assert nominal == pytest.approx({68: 0.68, 95: 0.94}[level])  # the registered values for L = 99
        assert v["nominal"] == pytest.approx(nominal), key
        assert P.inside(ci, nominal - m, nominal + m), (key, ci, m)
    assert s["outcome"] == "pass" and s["pass"] is True, s["signals"]


@pytest.mark.skipif(not SUMMARY.exists(), reason="the VR-1 SBC v2 campaign has not run (no committed trust/campaigns/sbc_v2.json)")
@pytest.mark.validates("virgil.likelihood.numpyro_model", roots=["statistics"], tier="C")
def test_sbc_v2_campaign_is_calibrated_within_the_margins():
    import os

    s = json.loads(SUMMARY.read_text())
    check_summary(s, os.environ.get("VR1_FREEZE_SHA"))  # first: a dirty or incomplete summary fails here, not skips
    from evidence.plugin import record

    tests = s["precision"]["tests"].values()
    record("widest_coverage_68_interval", max(v["ci"][1] - v["ci"][0] for k, v in s["precision"]["tests"].items() if k.endswith("coverage_68")))
    record("worst_mean_rank_bound", max(max(abs(v["ci"][0] - 0.5), abs(v["ci"][1] - 0.5)) for k, v in s["precision"]["tests"].items()
                                       if k.endswith("mean_rank")))
    record("intervals_inside_margin", sum(v["met"] for v in tests))
    stamp_campaign(dict(s, criteria_commit=s["precision_criteria_commit"]))  # the gate of this test is the precision addendum


def balanced_ranks(n, q, seed=0):
    """Ranks as uniform as n replicates allow, in an order that depends on the quantity."""
    r = (np.arange(n) + 7 * QUANTITIES.index(q)) % 100
    return np.random.default_rng(seed + QUANTITIES.index(q)).permutation(r)


def synthetic_summary(out, monkeypatch, capsys, rank_of=balanced_ranks, n=1280, seed_base=7, healthy=True, dirty=False, strip=(),
                      archive=False):
    """Run each campaign regime as ``n / 8`` tasks of 8 stub replicates (the registered layout), aggregate through the
    script, return the summary. ``archive`` records the run as made from a git-archive snapshot (no commits)."""
    full = sbc.campaign_spec()
    monkeypatch.setattr(sbc, "campaign_spec", lambda: {**full, "ecdf_simulations": 300})
    real = sbc.provenance
    monkeypatch.setattr(sbc, "provenance", lambda: {**real(), "vv_dirty": False})  # a developer's tree is not the run's
    monkeypatch.setattr(sbc, "virgil_dirty", lambda: dirty)
    per = full["regimes"]["bright"]["replicates_per_task"]
    out.mkdir(parents=True, exist_ok=True)

    def stub(regime):
        def f(seed, reg, override):
            k = seed - (seed_base + sbc.SEED_OFFSET[regime])
            return {"seed": seed, "regime": regime, "truth": {}, "ranks": {q: int(rank_of(n, q)[k]) for q in QUANTITIES},
                    "ess": {q: 1e3 if healthy else 10.0 for q in QUANTITIES}, "rhat": {q: 1.0 for q in QUANTITIES},
                    "divergences": 0, "fit_converged": True}
        return f

    for regime in full["regimes"]:  # one real ``run`` for the head (provenance), copied to every task with its stub replicates
        sbc.run(argparse.Namespace(regime=regime, task=0, replicates=1, seed_base=seed_base, warmup=0, samples=0, chains=0,
                                   out=str(out)), replicate_fn=stub(regime))
        head = json.loads((out / f"task_{regime}_0000.json").read_text())
        for task in range(-(-n // per)):
            r = dict(head, task=task, replicates_planned=per)
            r["replicates"] = [stub(regime)(seed_base + sbc.SEED_OFFSET[regime] + k, regime, None)
                               for k in range(task * per, min(n, (task + 1) * per))]
            if archive:
                r.update(criteria_commit=None, addendum_criteria_commit=None, precision_criteria_commit=None, vv_commit=None,
                         vv_dirty=None)
            (out / f"task_{regime}_{task:04d}.json").write_text(json.dumps(r))
    for f in out.glob("task_*.json"):
        r = json.loads(f.read_text())
        for k in strip:
            r.pop(k)
        f.write_text(json.dumps(r))
    sbc.aggregate(argparse.Namespace(dirs=[str(out)], summary=str(out / "s.json")))
    capsys.readouterr()
    return json.loads((out / "s.json").read_text())


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_addenda_register_the_regime_the_counts_and_the_margins():
    c = sbc.campaign_spec()
    assert set(c["regimes"]) == {"bright", "low_astrometric"} and "low" not in c["regimes"]
    low = c["regimes"]["low_astrometric"]
    assert (low["flux_lo"], low["flux_hi"], low["astrometry_sigma_mas"]) == (1e-3, 2e-2, 0.5)
    assert c["astrometry"]["position_jitter_mas"] == 0.1 and c["astrometry"]["grid_diam"]["n"] == 60
    for regime in c["regimes"].values():
        assert (regime["tasks"], regime["replicates_per_task"]) == (160, 8)
    assert c["counts"]["min_replicates_per_regime"] == 1270
    pr = c["precision"]
    assert pr["margins"] == {"coverage_68": 0.06, "coverage_95": 0.03, "mean_rank": 0.04} and pr["alpha"] == 0.05
    assert pr["tests"] == len(c["regimes"]) * len(c["quantities"]) * 3 == 36
    assert len(c["regimes"]) * len(c["quantities"]) * len(c["rank_tests"]) == 60 and c["family_alpha"] == 0.01
    assert sbc.spec()["regimes"]["low"]["flux_hi"] == 2e-2, "the registered file is read as it was: spec() still has the low regime"
    for f, key in ((sbc.ADDENDUM_FILE, "addendum"), (sbc.PRECISION_FILE, "precision")):
        head = f.read_text().split("\n\n")[0]
        assert head.startswith("# CHANGE LOG") and "changed after seeing a result" in head
        assert "ported from review/integration 506359da, re-pinned from virgil 0c1be69 to TAG" in head, key
        assert "| no |" in head
        assert criteria_commit(f)  # tracked and committed


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_trust_page_says_sbc_v2_does_not_test_multimodal_posteriors():
    text = (ROOT / "trust" / "not_covered.md").read_text()
    assert "Multimodal posteriors" in text and "SBC v2" in text and "says nothing" in text and "cold-start" in text
    assert "must_hold" in sbc.PRECISION_FILE.read_text() and "multimodality_stated" in sbc.PRECISION_FILE.read_text()


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_calibrated_campaign_passes_the_rule(tmp_path, monkeypatch, capsys):
    s = synthetic_summary(tmp_path, monkeypatch, capsys)
    check_summary(s)
    assert s["outcome"] == "pass" and s["tests"] == 60 and s["precision"]["all_met"] and not s["signals"]
    assert s["seed_base"] == 7 and s["virgil_dirty"] is False and len(s["virgil_tree_sha256"]) == 64
    assert s["criteria_sha256"] == hashlib.sha256(sbc.CRITERIA_FILE.read_bytes()).hexdigest()
    assert (s["lock_file_hash"] is None or len(s["lock_file_hash"]) == 64) and s["provenance_ok"]
    for v in s["precision"]["tests"].values():  # every interval is published with its estimate
        assert v["ci"][0] <= v["estimate"] <= v["ci"][1]


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_biased_flux_rank_fails_the_rule(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(1)

    def biased(n, q):
        r = balanced_ranks(n, q)
        return np.clip(rng.normal(70, 20, n), 0, 99).astype(int) if q == "flux" else r

    s = synthetic_summary(tmp_path, monkeypatch, capsys, rank_of=lambda n, q, cache={}: cache.setdefault(q, biased(n, q)))
    assert s["outcome"] == "fail" and any(k.startswith("low_astrometric:flux:") for k in s["rejected"])
    with pytest.raises(AssertionError):
        check_summary(s)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_an_overconfident_posterior_fails_the_rule(tmp_path, monkeypatch, capsys):
    """Ranks piled at both ends (a posterior too narrow): coverage far below nominal."""
    rng = np.random.default_rng(2)
    cache = {}

    def narrow(n, q):
        return cache.setdefault(q, np.where(rng.random(n) < 0.5, rng.integers(0, 10, n), rng.integers(90, 100, n)))

    s = synthetic_summary(tmp_path, monkeypatch, capsys, rank_of=narrow)
    assert s["outcome"] == "fail" and s["rejected"] and s["precision"]["not_met"]
    with pytest.raises(AssertionError):
        check_summary(s)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_sick_sampler_fails_the_rule_whatever_the_ranks(tmp_path, monkeypatch, capsys):
    s = synthetic_summary(tmp_path, monkeypatch, capsys, healthy=False)
    assert s["outcome"] == "fail" and not s["regimes"]["bright"]["health"]["pass"] and not s["rejected"]
    with pytest.raises(AssertionError):
        check_summary(s)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_too_few_replicates_is_not_a_pass(tmp_path, monkeypatch, capsys):
    s = synthetic_summary(tmp_path, monkeypatch, capsys, n=1000)  # under 1270
    assert not s["pass"] and not s["regimes"]["bright"]["enough"]
    assert s["outcome"] == "incomplete" and "incomplete:bright" in s["signals"]  # not the final "inconclusive"
    with pytest.raises(AssertionError):
        check_summary(s)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_margin_the_data_cannot_show_is_inconclusive_not_a_pass():
    """No rank test rejects but an interval is not inside its margin: the registered third outcome."""
    s = sbc.campaign_spec()
    s = {**s, "ecdf_simulations": 300}
    # a mean rank 0.027 high in the flux quantity: z about 3.3 (above Holm's threshold for 60 tests), interval upper end 0.0403 > 0.04
    n = 1280
    by = {}
    for regime in s["regimes"]:
        reps = []
        for k in range(n):
            ranks = {q: int(balanced_ranks(n, q)[k]) for q in QUANTITIES}
            reps.append({"seed": k, "ranks": ranks, "ess": {q: 1e3 for q in QUANTITIES}, "rhat": {q: 1.0 for q in QUANTITIES},
                         "divergences": 0, "fit_converged": True})
        by[regime] = reps
    # a smooth linear tilt of the rank density, f(u) = 1 + eps (2u - 1): the mean rank rises by eps / 6 = 0.028 while the
    # histogram, the central coverages and the ECDF stay close to uniform
    eps = 0.17
    base = np.array([r["ranks"]["flux"] for r in by["bright"]])
    v = (base + (np.arange(n) * 0.6180339887) % 1.0) / 100.0
    u = (-(1 - eps) + np.sqrt((1 - eps) ** 2 + 4 * eps * v)) / (2 * eps)
    shifted = np.clip(np.floor(u * 100), 0, 99)
    for r, x in zip(by["bright"], shifted):
        r["ranks"]["flux"] = int(x)
    out = sbc.analyse(by, s)
    mean_flux = out["precision"]["tests"]["bright:flux:mean_rank"]
    assert not out["rejected"], out["rejected"]  # nothing is rejected ...
    assert not mean_flux["met"] and 0.5 + 0.02 < mean_flux["estimate"] < 0.5 + 0.04  # ... but the margin is not shown
    assert out["outcome"] == "inconclusive" and not out["pass"] and out["signals"] == ["margin:bright:flux:mean_rank"]


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_runs_without_provenance_aggregate_but_cannot_pass(tmp_path, monkeypatch, capsys):
    """Fail closed: a task that records no seed base, tree digest or addendum commit is still counted and reported,
    as a summary with ``provenance_ok`` false and the outcome ``invalid``."""
    s = synthetic_summary(tmp_path, monkeypatch, capsys,
                          strip=("seed_base", "env_hash", "virgil_tree_sha256", "addendum_criteria_commit", "precision_criteria_commit",
                                 "addendum_criteria_sha256", "precision_criteria_sha256"))
    assert not s["provenance_ok"] and s["outcome"] == "invalid" and not s["pass"] and s["provenance_problems"]
    with pytest.raises(AssertionError):
        check_summary(s)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_dirty_or_unknown_virgil_cannot_pass(tmp_path, monkeypatch, capsys):
    s = synthetic_summary(tmp_path, monkeypatch, capsys, dirty=True)
    assert s["virgil_dirty"] is True and not s["pass"] and s["outcome"] == "invalid"
    with pytest.raises(AssertionError):
        check_summary(s)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_summary_at_other_criteria_fails_the_tier_c_rule(tmp_path, monkeypatch, capsys):
    s = synthetic_summary(tmp_path, monkeypatch, capsys)
    check_summary(s)
    for key, bad in (("criteria_commit", "0" * 40), ("addendum_criteria_commit", "0" * 40), ("precision_criteria_commit", "0" * 40),
                     ("precision_criteria_sha256", "0" * 64), ("design_hash", "0" * 16), ("virgil_dirty", True), ("seed_base", None),
                     ("vv_dirty", True), ("aggregate_vv_dirty", True), ("incomplete_tasks", 1)):
        with pytest.raises(AssertionError):
            check_summary({**s, key: bad})
    tampered = json.loads(json.dumps(s))
    tampered["precision"]["tests"]["bright:flux:coverage_95"]["ci"] = [0.93, 0.95]  # a stored interval that is not the recomputed one
    with pytest.raises(AssertionError):
        check_summary(tampered)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_runs_with_different_seed_bases_or_criteria_digests_are_refused(tmp_path, monkeypatch, capsys):
    synthetic_summary(tmp_path, monkeypatch, capsys, n=20)
    files = sorted(tmp_path.glob("task_*.json"))
    for key, bad in (("seed_base", 99), ("precision_criteria_sha256", "0" * 64), ("addendum_criteria_commit", "0" * 40),
                     ("virgil_tree_sha256", "0" * 64)):
        r = json.loads(files[0].read_text())
        good = r[key]
        r[key] = bad
        files[0].write_text(json.dumps(r))
        with pytest.raises(SystemExit):
            sbc.aggregate(argparse.Namespace(dirs=[str(tmp_path)], summary=None))
        r[key] = good
        files[0].write_text(json.dumps(r))


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_relabelled_task_or_the_registered_low_regime_is_not_counted(tmp_path, monkeypatch, capsys):
    synthetic_summary(tmp_path, monkeypatch, capsys, n=20)
    f = sorted(tmp_path.glob("task_bright_*.json"))[0]
    r = json.loads(f.read_text())
    r["task"] = 5  # seeds no longer those of the registered function of (seed_base, task)
    f.write_text(json.dumps(r))
    sbc.aggregate(argparse.Namespace(dirs=[str(tmp_path)], summary=str(tmp_path / "t.json")))
    t = json.loads((tmp_path / "t.json").read_text())
    assert not t["provenance_ok"] and any("seeds are not those" in x for x in t["provenance_problems"])
    (tmp_path / "t.json").unlink()
    r["task"] = 0
    r["regime"] = "low"  # the registered regime, replaced by the addendum: smoke only
    f.write_text(json.dumps(r))
    sbc.aggregate(argparse.Namespace(dirs=[str(tmp_path)], summary=str(tmp_path / "t.json")))
    t = json.loads((tmp_path / "t.json").read_text())
    assert "low" not in t["regimes"] and not t["pass"] and any("not a campaign regime" in x for x in t["provenance_problems"])


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_environment_does_not_set_a_commit(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PIN_COMMIT", "a" * 40)
    monkeypatch.setenv("CRITERIA_COMMIT", "b" * 40)
    s = synthetic_summary(tmp_path, monkeypatch, capsys, n=20)
    assert s["virgil_commit"] != "a" * 40 and s["criteria_commit"] == criteria_commit(sbc.CRITERIA_FILE) != "b" * 40
    assert s["addendum_criteria_commit"] == criteria_commit(sbc.ADDENDUM_FILE)
    assert s["precision_criteria_commit"] == criteria_commit(sbc.PRECISION_FILE)
    assert sbc.virgil_commit() != "a" * 40


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_seed_base_is_recorded_and_comes_from_the_freeze_sha(tmp_path, monkeypatch, capsys):
    assert sbc.campaign_seed_base("rehearsal") == int(hashlib.sha256(b"rehearsal:campaign:sbc_v2").hexdigest()[:8], 16)
    assert sbc.campaign_seed_base("a" * 40) != sbc.campaign_seed_base("b" * 40)
    s = synthetic_summary(tmp_path, monkeypatch, capsys, n=20, seed_base=123456)
    assert s["seed_base"] == 123456
    task = json.loads((tmp_path / "task_bright_0000.json").read_text())
    assert task["seed_base"] == 123456 and task["replicates"][0]["seed"] == 123456 + sbc.SEED_OFFSET["bright"]


def _isolated_repo(tmp_path, monkeypatch, git):
    """The three criteria files copied into a scratch directory (a git repository when ``git``), and the script pointed at it."""
    import shutil
    import subprocess

    d = tmp_path / "repo"
    (d / "design").mkdir(parents=True)
    for name in ("CRITERIA_FILE", "ADDENDUM_FILE", "PRECISION_FILE"):
        src = getattr(sbc, name)
        shutil.copy(src, d / "design" / src.name)
        monkeypatch.setattr(sbc, name, d / "design" / src.name)
    monkeypatch.setattr(sbc, "ROOT", d)
    if git:
        run = lambda *a: subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True)  # noqa: E731
        run("init", "-q")
        run("-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
        run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "criteria")
    return d


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
@pytest.mark.parametrize("which", ["CRITERIA_FILE", "ADDENDUM_FILE", "PRECISION_FILE"])
def test_an_uncommitted_edit_to_any_criteria_file_is_refused_before_any_draw(tmp_path, monkeypatch, which):
    """provenance() reads all three criteria files with git and raises on an uncommitted edit; ``run`` calls it first."""
    from crosscheck.preregistration import CriteriaError

    d = _isolated_repo(tmp_path, monkeypatch, git=True)
    assert sbc.provenance()["addendum_criteria_commit"]
    f = getattr(sbc, which)
    f.write_text(f.read_text() + "\n# edited\n")
    with pytest.raises(CriteriaError):
        sbc.provenance()
    with pytest.raises(CriteriaError):
        sbc.run(argparse.Namespace(regime="bright", task=0, replicates=1, seed_base=1, warmup=0, samples=0, chains=0,
                                   out=str(d / "out")), replicate_fn=lambda *a: pytest.fail("a draw was made"))


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_git_archive_snapshot_records_digests_without_commits_and_aggregates(tmp_path, monkeypatch, capsys):
    """V09 runs on a snapshot with no repository: no commits, the byte digests are the record, and the aggregate (in a
    checkout) accepts them; a checkout run that lacks a commit is a provenance problem."""
    d = _isolated_repo(tmp_path / "snap", monkeypatch, git=False)
    p = sbc.provenance()
    assert p["criteria_commit"] is None and p["addendum_criteria_commit"] is None and p["precision_criteria_commit"] is None
    assert all(len(p[k]) == 64 for k in ("criteria_sha256", "addendum_criteria_sha256", "precision_criteria_sha256"))
    monkeypatch.undo()
    s = synthetic_summary(tmp_path / "agg", monkeypatch, capsys, n=80, archive=True)
    assert s["provenance_ok"] and s["vv_commit"] is None and s["vv_dirty"] is None  # unknown, never clean
    s2 = synthetic_summary(tmp_path / "agg2", monkeypatch, capsys, n=80, strip=("addendum_criteria_commit",))
    assert not s2["provenance_ok"] and s2["outcome"] == "invalid"


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_task_windows_outside_the_registered_layout_are_not_counted(tmp_path, monkeypatch, capsys):
    """Task ``160`` (outside 0..159), a task file that plans another block size, and an unknown regime are provenance
    problems, never an exception or a silent extra window."""
    synthetic_summary(tmp_path, monkeypatch, capsys, n=80)
    base = json.loads((tmp_path / "task_bright_0000.json").read_text())
    for name, change in (("far", dict(task=160)), ("planned", dict(replicates_planned=16)), ("regime", dict(regime="nonsense"))):
        d = tmp_path / name
        d.mkdir()
        for f in tmp_path.glob("task_*.json"):
            (d / f.name).write_text(f.read_text())
        (d / "task_bright_0000.json").write_text(json.dumps(dict(base, **change)))
        sbc.aggregate(argparse.Namespace(dirs=[str(d)], summary=str(d / "s.json")))
        s = json.loads((d / "s.json").read_text())
        capsys.readouterr()
        assert not s["provenance_ok"] and s["outcome"] == "invalid" and not s["pass"], name


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_the_position_measurement_term_and_the_jitter_follow_the_addendum():
    import jax

    jax.config.update("jax_enable_x64", True)
    meas, sigma = np.array([3.0, -4.0]), 0.5
    term = sbc.astrometry_term(meas, sigma)
    p = np.degrees(np.arctan2(3.0, -4.0))  # pa east of north of (dra, ddec) = (3, -4)
    assert np.allclose(np.asarray(term({"sep": 5.0, "pa": p})), 0.0, atol=1e-9)  # no residual at the measured offset
    assert np.allclose(np.asarray(term({"sep": 5.0 + 0.5, "pa": p})), [0.6, -0.8], atol=1e-9)  # one sigma along the line of sight
    start = {"diam": 1.0, "flux": 5e-3, "sep": 12.0, "pa": 40.0, "vis_scale": 1.0}
    rng = np.random.default_rng(0)
    inits = sbc.jittered_inits(start, "low_astrometric", rng, 4000)
    xy = np.array([[c["sep"] * np.sin(np.arctan2(c["pa_vec"][1], c["pa_vec"][0])), c["sep"] * np.cos(np.arctan2(c["pa_vec"][1], c["pa_vec"][0]))]
                   for c in inits])
    centre = 12.0 * np.array([np.sin(np.radians(40.0)), np.cos(np.radians(40.0))])
    assert np.allclose(xy.mean(0), centre, atol=0.01) and np.allclose(xy.std(0), 0.1, rtol=0.1)  # isotropic 0.1 mas around the fit
    rng = np.random.default_rng(0)
    for regime in ("bright", "low_astrometric"):
        flux = [sbc.draw_truth(rng, regime)["flux"] for _ in range(2000)]
        lo, hi = sbc.campaign_spec()["regimes"][regime]["flux_lo"], sbc.campaign_spec()["regimes"][regime]["flux_hi"]
        assert lo <= min(flux) and max(flux) <= hi and abs(np.mean(np.log(flux)) - (np.log(lo) + np.log(hi)) / 2) < 0.1


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_the_start_calls_likelihood_grid_by_keyword():
    """virgil 0.4 made ``likelihood_grid(model, *, data, grid)`` keyword-only; the earlier positional call invalidated the
    only SBC v2 run. Checked on the source, so it holds whatever virgil is installed; the smoke replicate and
    tests/test_sbc_v2.py::test_sbc_v2_start_is_finite_when_the_grid_peaks_on_a_prior_bound exercise it for real."""
    import inspect
    import re

    src = inspect.getsource(sbc.start_from_fit)
    assert re.search(r"likelihood_grid\(model=template, data=data, grid=samples\)", src)
    assert not re.search(r"likelihood_grid\((data|template)", src)
