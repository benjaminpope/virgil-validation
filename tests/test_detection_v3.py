"""Detection campaign, version 3 (scripts/detection_campaign.py, criteria design/detection_v3.yml).

Tier C: the committed summary ``trust/campaigns/detection_mc_v3.json`` meets the registered pass rule. The rule is
applied here again from the summary's own numbers (its ``pass`` field is not trusted): the criteria commit and the seed
base are the ones registered, the virgil tree was clean, the counts reach the registered minimums, Holm over the four
primary equivalence tests at 0.05 and over the secondary p-values at 0.01 rejects nothing, and every must-hold check
holds. The test skips until the campaign has run.

The rule itself is tested on synthetic summaries, one that passes and one failure for each clause, so that a rule that
could not fail would be seen.

Detection version 2 (``tests/test_detection_campaign.py``, ``trust/campaigns/detection_mc_v2.json``) is retired by
version 3: its tail test was absorbed by a family of eleven (see design/detection_v3.md); it stays as a record.
"""

import copy
import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest

from crosscheck.preregistration import criteria_commit
from evidence.plugin import record, stamp_campaign

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "trust" / "campaigns" / "detection_mc_v3.json"
CAMPAIGN = "detection_v3"  # the name in int(sha256(freeze_sha + ':campaign:' + name)[:8], 16), scripts' --seed-base


def script():
    spec = importlib.util.spec_from_file_location("detection_campaign", ROOT / "scripts" / "detection_campaign.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def registered_seed_base(freeze_sha):
    return int(hashlib.sha256(f"{freeze_sha}:campaign:{CAMPAIGN}".encode()).hexdigest()[:8], 16)


def holm_rejects(pvalues, alpha):
    """Names Holm's step-down rejects (independent of the script's own implementation)."""
    rejected = []
    pvalues = {k: (v if v == v and 0.0 <= v <= 1.0 else 1.0) for k, v in pvalues.items()}  # NaN or out of range fails
    for rank, (name, p) in enumerate(sorted(pvalues.items(), key=lambda kv: kv[1])):
        if p > alpha / (len(pvalues) - rank):
            break
        rejected.append(name)
    return rejected


def violations(summary, spec, crit_commit, seed_base):
    """The clauses of the registered pass rule that ``summary`` breaks (empty: it passes)."""
    bad = []
    if summary.get("version") != 3:
        bad.append("version")
    if summary.get("criteria_commit") != crit_commit:
        bad.append("criteria_commit")
    if summary.get("seed_base") != seed_base:
        bad.append("seed_base")
    if summary.get("virgil_dirty") is not False:
        bad.append("virgil_dirty")
    for key in ("virgil_commit", "virgil_tree_sha256", "criteria_sha256"):
        if not summary.get(key):
            bad.append(key)
    if not (isinstance(summary.get("env_hash"), str) and len(summary["env_hash"]) == 64):
        bad.append("env_hash")
    if "lock_file_hash" not in summary or summary["lock_file_hash"] is not None and len(summary["lock_file_hash"]) != 64:
        bad.append("lock_file_hash")
    c, n = spec["counts"], summary["counts"]
    cpu = n["virgil"].get("cpu", 0)
    other = max([v for d, v in n["virgil"].items() if d != "cpu"] or [0])
    enough = (n["null"] >= c["min_null"] and n["inject"] >= c["min_injected"] and cpu >= c["min_virgil_cpu"]
              and other >= c["min_virgil_other"] and set(n["proxy"]) == {"proxy_ours", "proxy_virgil"}
              and all(v >= c["min_proxy"] for v in n["proxy"].values())
              and all(n["is"].get(f"{sim}@{t}", 0) >= c["min_is"] for sim in ("null_is", "virgil_is") for t in spec["thresholds"])
              and len(n["check"]) >= 2 and all(v >= c["min_check"] for v in n["check"].values()))
    if not enough:
        bad.append("counts")
    prim = spec["primary"]
    if set(summary["primary"]) != set(prim["tests"]):
        bad.append("primary tests")
    else:
        import math

        for v in summary["primary"].values():  # the margin and the precision target, applied to the numbers themselves
            if (v.get("ratio") is None or not 1 / prim["margin"] < v["ratio"] < prim["margin"] or v.get("log_se") is None
                    or v["log_se"] > prim["precision_target"] or not math.isfinite(v["log_se"])):
                bad.append("primary margin or precision")
                break
        # equivalence is shown when Holm rejects "not equivalent": a failure is a test that is NOT rejected
        from crosscheck.tails import equivalence_pvalue

        # the TOST p-value is recomputed from the ratio and its error, not read from the summary
        pv = {k: equivalence_pvalue(v["ratio"], v["log_se"], prim["margin"]) if (v.get("ratio") or 0) > 0 and (v.get("log_se") or 0) > 0 else 1.0
              for k, v in summary["primary"].items()}
        rejected = holm_rejects(pv, prim["family_alpha"])
        if set(rejected) != set(prim["tests"]):
            bad.append("primary equivalence")
    registered = {"chernoff_zero_fraction", "chernoff_positive", "chernoff_mean", "boundary_pit", "boundary_mean",
                  "simulators_ad_delta_chi2", "simulators_ad_log_bayes_factor", "simulators_ad_max_snr"}
    if set(summary["pvalues"]) != registered:
        bad.append("secondary names")
    if holm_rejects(summary["pvalues"], spec["secondary"]["family_alpha"]):
        bad.append("secondary")
    required = set(spec["must_hold"])
    if summary.get("criteria_file") != "design/detection_v3.yml":
        bad.append("criteria_file")
    required = required | {"primary_precision"}
    if not required <= set(summary["must_hold"]) or not all(v["pass"] for v in summary["must_hold"].values()):
        bad.append("must_hold")
    return bad


def synthetic(spec, crit_commit="c" * 40, seed_base=12345):
    """A summary that meets every clause, with the shape the aggregator writes."""
    c = spec["counts"]
    return {
        "version": 3, "virgil_dirty": False, "virgil_commit": "a" * 40, "virgil_tree_sha256": "b" * 64,
        "criteria_file": "design/detection_v3.yml", "criteria_commit": crit_commit, "criteria_sha256": "d" * 64,
        "seed_base": seed_base, "env_hash": "c" * 64, "lock_file_hash": None, "design_hash": "0" * 16,
        "primary": {name: {"ratio": 1.0, "log_se": 0.05, "p": 0.0} for name in spec["primary"]["tests"]},
        "pvalues": {"chernoff_zero_fraction": 0.5, "chernoff_positive": 0.4, "chernoff_mean": 0.3,
                    "simulators_ad_delta_chi2": 0.2, "simulators_ad_log_bayes_factor": 0.3, "simulators_ad_max_snr": 0.4,
                    "boundary_pit": 0.6, "boundary_mean": 0.7},
        "must_hold": {name: {"pass": True} for name in [*spec["must_hold"], "primary_precision"]},
        "counts": {"null": c["min_null"], "inject": c["min_injected"],
                   "virgil": {"cpu": c["min_virgil_cpu"], "gpu": c["min_virgil_other"]},
                   "proxy": {"proxy_ours": c["min_proxy"], "proxy_virgil": c["min_proxy"]},
                   "is": {f"{sim}@{t}": c["min_is"] for sim in ("null_is", "virgil_is") for t in spec["thresholds"]},
                   "check": {"cpu": c["min_check"], "gpu": c["min_check"]}},
        "rejected_primary": [], "rejected": [], "enough": True, "pass": True,
    }


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard", tier="C")
def test_the_registered_pass_rule_passes_a_synthetic_pass_and_fails_each_clause():
    spec = script().criteria()
    good = synthetic(spec)
    assert violations(good, spec, "c" * 40, 12345) == []

    def broken(edit):
        s = copy.deepcopy(good)
        edit(s)
        return violations(s, spec, "c" * 40, 12345)

    assert broken(lambda s: s.update(criteria_commit="e" * 40)) == ["criteria_commit"]
    assert broken(lambda s: s.update(seed_base=1)) == ["seed_base"]
    assert broken(lambda s: s.update(virgil_dirty=True)) == ["virgil_dirty"]
    assert broken(lambda s: s.pop("virgil_dirty")) == ["virgil_dirty"]
    assert broken(lambda s: s.pop("env_hash")) == ["env_hash"]
    assert broken(lambda s: s.pop("lock_file_hash")) == ["lock_file_hash"]
    assert broken(lambda s: s["counts"].update(null=spec["counts"]["min_null"] - 1)) == ["counts"]
    assert broken(lambda s: s["counts"]["virgil"].pop("gpu")) == ["counts"]
    assert broken(lambda s: s["primary"]["e2e_tail_1e-3"].update(ratio=1.25, log_se=0.08, p=1e-6)) == ["primary equivalence"]
    assert broken(lambda s: s["primary"].pop("noise_tail_1e-2")) == ["primary tests"]
    assert broken(lambda s: s["pvalues"].update(boundary_pit=1e-5)) == ["secondary"]
    assert broken(lambda s: s["must_hold"]["is_weights"].update({"pass": False})) == ["must_hold"]
    assert broken(lambda s: s["must_hold"].pop("bookkeeping")) == ["must_hold"]
    assert broken(lambda s: s["must_hold"].pop("primary_precision")) == ["must_hold"]
    assert broken(lambda s: s["primary"]["noise_tail_1e-2"].update(ratio=1.5)) == ["primary margin or precision", "primary equivalence"]
    assert broken(lambda s: s["primary"]["noise_tail_1e-2"].update(log_se=0.1)) == ["primary margin or precision"]
    assert broken(lambda s: s["pvalues"].pop("boundary_mean")) == ["secondary names"]
    assert broken(lambda s: s.update(criteria_file="design/detection_v2.yml")) == ["criteria_file"]
    # a summary that says it passed is not believed
    assert broken(lambda s: (s.update(**{"pass": True}), s["primary"]["noise_tail_1e-3"].update(ratio=1.2, log_se=0.085))) == ["primary equivalence"]


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard", tier="C")
def test_the_registered_seed_base_is_the_submit_scripts_rule():
    assert registered_seed_base("0" * 40) == int("34e03bec", 16)  # a fixed vector, from the rule written out by hand
    assert registered_seed_base("0" * 40) != registered_seed_base("1" * 40)


def freeze_sha():
    out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", "vr1-freeze^{commit}"], capture_output=True, text=True)
    if out.returncode:
        pytest.fail("the summary is committed but the vr1-freeze tag is not here: the seed base cannot be checked")
    return out.stdout.strip()


@pytest.mark.skipif(not SUMMARY.exists(), reason="the version 3 detection campaign has not run (design/detection_v3.md)")
@pytest.mark.validates("virgil.detection.detection_statistics", "virgil.detection.injection_recovery",
                       "virgil.detection.DetectionMC", "virgil.detection.gaussian_null", roots=["statistics"], tier="C")
def test_detection_v3_campaign_meets_its_registered_pass_rule():
    summary = json.loads(SUMMARY.read_text())
    s = script()
    # the rule first: stamp_campaign skips (hides) a summary without a commit or a clean virgil tree, which must fail here
    bad = violations(summary, s.criteria(), criteria_commit(s.CRITERIA_FILE), registered_seed_base(freeze_sha()))
    assert not bad, bad
    assert summary["criteria_sha256"] == s.criteria_sha256(), "the criteria bytes changed after the campaign ran"
    assert summary["design_hash"] == s.design_hash(), "the experiment changed after the campaign ran"
    stamp_campaign(summary)
    for name, test in summary["primary"].items():
        record(f"p_equivalence_{name}", test["p"])
        record(f"ratio_{name}", test["ratio"])
    for name, p in summary["pvalues"].items():
        record(f"p_{name}", p)


def aggregate(*dirs, **kw):
    cmd = [sys.executable, str(ROOT / "scripts" / "detection_campaign.py"), "aggregate", *map(str, dirs)]
    return subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, **kw)


@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_detection_v3_aggregate_refuses_empty_mixed_and_foreign_runs(tmp_path):
    s = script()
    assert "no results found" in aggregate(tmp_path).stderr
    head = {"part": "check", "draws": 1, "device": "cpu", "threshold": None, "criteria_commit": criteria_commit(s.CRITERIA_FILE),
            "criteria_sha256": s.criteria_sha256(), "virgil_tree_sha256": "b" * 64, "virgil_dirty": False, "seed_base": 7,
            "env_hash": "c" * 64, "lock_file_hash": None, "design_hash": s.design_hash(), "complete": True, "rows": [{"seed": 1, "real": 0.0, "proxy": 0.0}]}
    make = lambda d, name, **kw: (d / name).write_text(json.dumps({**head, **kw}))  # noqa: E731
    make(tmp_path, "check_cpu_0000.json", task=0, seed0=1, virgil_commit="a" * 40)
    make(tmp_path, "check_cpu_0001.json", task=1, seed0=2, virgil_commit="b" * 40, rows=[{"seed": 2, "real": 0.0, "proxy": 0.0}])
    assert "different virgil commits" in aggregate(tmp_path).stderr
    # the registered two-device check repeats its keys on purpose: cpu and gpu files of one task are not "repeated seeds"
    pair = tmp_path / "pair"
    pair.mkdir()
    make(pair, "check_cpu_0000.json", task=0, seed0=1, virgil_commit="a" * 40)
    make(pair, "check_gpu_0000.json", task=0, seed0=1, virgil_commit="a" * 40, device="gpu")
    assert "repeated seeds" not in aggregate(pair).stderr
    same = tmp_path / "same"
    same.mkdir()
    make(same, "check_cpu_0000.json", task=0, seed0=1, virgil_commit="a" * 40)
    assert "given twice" in aggregate(same, same).stderr
    make(same, "check_cpu_0001.json", task=1, seed0=1, virgil_commit="a" * 40)
    assert "repeated seeds" in aggregate(same).stderr
    for name, change, message in (
            ("design", {"design_hash": "0" * 16}, "experiment changed"),
            ("criteria_bytes", {"criteria_sha256": "0" * 64}, "criteria changed"),
            ("criteria_commit", {"criteria_commit": "f" * 40}, "criteria changed"),
            ("tree", {"virgil_tree_sha256": None}, "no digest of the virgil tree")):
        d = tmp_path / name
        d.mkdir()
        make(d, "check_cpu_0000.json", task=0, seed0=1, virgil_commit="a" * 40, **change)
        assert message in aggregate(d).stderr, name
    # runs that disagree on the seed base or the lock are refused
    d = tmp_path / "seeds"
    d.mkdir()
    make(d, "check_cpu_0000.json", task=0, seed0=1, virgil_commit="a" * 40)
    make(d, "check_cpu_0001.json", task=1, seed0=2, virgil_commit="a" * 40, seed_base=8, rows=[{"seed": 2, "real": 0.0, "proxy": 0.0}])
    assert "disagree on seed_base" in aggregate(d).stderr


@pytest.mark.slow
@pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")
def test_detection_v3_runs_record_their_provenance_and_the_aggregate_carries_it(tmp_path):
    """A small real run (2e3 proxy draws of each simulator; the counts are far short, so it does not pass): every run file
    and the summary carry the criteria commit, the digest of the imported virgil tree, the seed base, the dirty flag and the
    lock hash, and the summary's commit and digest are the repository's own."""
    s = script()
    cmd = [sys.executable, str(ROOT / "scripts" / "detection_campaign.py")]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    for sim in ("ours", "virgil"):
        out = subprocess.run([*cmd, "run", "--part", f"proxy_{sim}", "--task", "0", "--draws", "2000", "--seed-base", "4242",
                              "--out", str(tmp_path)], capture_output=True, text=True, env=env)
        assert out.returncode == 0, out.stderr[-2000:]
    run_file = json.loads(next(tmp_path.glob("proxy_ours_*.json")).read_text())
    assert run_file["seed_base"] == 4242 and "virgil_dirty" in run_file and "env_hash" in run_file and "lock_file_hash" in run_file
    out = subprocess.run([*cmd, "aggregate", str(tmp_path), "--summary", str(tmp_path / "summary.json")],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["version"] == 3 and summary["seed_base"] == 4242
    assert summary["criteria_commit"] == criteria_commit(s.CRITERIA_FILE)
    assert summary["criteria_sha256"] == hashlib.sha256((ROOT / "design" / "detection_v3.yml").read_bytes()).hexdigest()
    assert summary["virgil_tree_sha256"] == run_file["virgil_tree_sha256"] and len(summary["virgil_tree_sha256"]) == 64
    assert summary["pass"] is False and summary["enough"] is False
    assert summary["primary"]["noise_tail_1e-2"]["ours"] > 0 and summary["primary"]["noise_tail_1e-2"]["virgil"] > 0
    # a run made under other criteria bytes is refused
    altered = dict(run_file, criteria_sha256="0" * 64)
    next(tmp_path.glob("proxy_ours_*.json")).write_text(json.dumps(altered))
    assert "criteria changed" in subprocess.run([*cmd, "aggregate", str(tmp_path)], capture_output=True, text=True, env=env).stderr
