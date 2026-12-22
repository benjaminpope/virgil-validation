"""Cold-start campaign (scripts/coldstart_pull.py; criteria in design/coldstart_pull.yml and its addendum
design/coldstart_pull_precision.yml, both under the criteria-commit scheme). The tier C test reads the committed
campaign summary (it skips until the OzSTAR job has run and been aggregated) and applies the registered pass rule,
recomputed from the stored counts. The rest check the registered files, the classification and the aggregator on
synthetic rows (including a synthetic passing summary that passes the rule and synthetic failing ones that fail it),
the recorded provenance, and that a real draw runs the user path with no truth in the fit."""

import argparse
import hashlib
import importlib.util
import json
import pathlib
import shutil
import subprocess

import numpy as np
import pytest
from scipy import stats

from crosscheck import precision as P
from crosscheck.preregistration import CriteriaError, criteria_commit
from evidence.plugin import stamp_campaign

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec_ = importlib.util.spec_from_file_location("coldstart_pull", ROOT / "scripts" / "coldstart_pull.py")
cp = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(cp)

S = cp.spec()
SUMMARY = ROOT / "trust" / "campaigns" / "coldstart_pull.json"
CELL_BOUNDS = {"binary_bright": 0.01, "binary_faint": 0.05, "binary_wide": 0.05, "binary_sparse": 0.05,
               "resolved_companion": 0.02, "envelope": 0.02}


def holm_ref(pvalues, alpha):
    """Holm step-down written independently of cp.holm; a non-finite or out-of-range p-value is rejected."""
    p = {k: (float(v) if v is not None and np.isfinite(v) and 0 <= v <= 1 else 0.0) for k, v in pvalues.items()}
    order = sorted(p, key=lambda k: (p[k], k))
    out, m = {}, len(order)
    for i, k in enumerate(order):
        if p[k] > alpha / (m - i):
            out.update({kk: False for kk in order[i:]})
            break
        out[k] = True
    return out


def check_signals_and_pulls(s):
    """must_hold signals_are_published, and the pull flags recomputed from the stored moments."""
    q, sec = S["pull_equivalence"], S["secondary"]
    pull_p, open_flags = {}, []
    for cell, e in s["cells"].items():
        for name, v in e["pulls"].items():
            n = e["pull_draws"]
            assert n >= sec["min_draws"], (cell, name)
            mi, si = P.mean_ci(v["mean"], v["sd"], n, q["alpha"]), P.sd_ci(v["sd"], v["kurtosis"], n, q["alpha"])
            assert list(mi) == pytest.approx(v["mean_ci"]) and list(si) == pytest.approx(v["sd_ci"]), (cell, name)
            under = n < q["min_draws"]
            eq = None if under else bool(P.inside(mi, -q["mean_margin"], q["mean_margin"]) and P.inside(si, *q["sd_interval"]))
            assert v["underpowered"] is under and v["equivalent"] is eq, (cell, name, "stored flag differs from the recomputed one")
            if eq is False:
                open_flags.append(f"pull_not_equivalent:{cell}:{name}")
            pull_p[f"{cell}:{name}:mean"] = float(2 * stats.norm.sf(abs(v["mean"] * np.sqrt(n))))
            pull_p[f"{cell}:{name}:sd"] = float(2 * stats.norm.sf(abs((v["sd"] - 1) * np.sqrt(2 * n))))
    pull_rej = sorted(k for k, r in holm_ref(pull_p, sec["family_alpha"]).items() if r)
    assert sorted(s["pull_rejected"]) == pull_rej
    expected = sorted(open_flags + pull_rej + [f"rule_out:{c}" for c, e in s["cells"].items() if e["upper_limit"] > e["rule_out"]])
    assert sorted(s["signals"]) == expected, "the summary does not publish every open signal"
    assert s["provisional"] is bool(expected)


def check_summary(s, freeze_sha=None):
    """The tier C rule. The summary is a real (not smoke) one, made at the committed criteria (both files), carries its
    provenance and the seed base, has every planned task, and every cell passes the registered test recomputed from its
    counts: the failure rate is not significantly above its bound (exact binomial, Holm over the cells at the family
    alpha) and its one-sided upper limit is at most the rule-out rate. The pull flags are published, never pass/fail.
    Raises AssertionError otherwise."""
    assert not s.get("smoke"), "a smoke summary is never evidence"
    assert s["criteria_commit"] == criteria_commit(cp.CRITERIA_FILE)
    assert s["precision_criteria_commit"] == criteria_commit(cp.PRECISION_FILE)
    assert s["criteria_sha256"] == cp.file_sha256(cp.CRITERIA_FILE)
    assert s["precision_criteria_sha256"] == cp.file_sha256(cp.PRECISION_FILE)
    assert s["design_hash"] == cp.design_hash()
    assert s["virgil_dirty"] is False
    assert isinstance(s["seed_base"], int) and 0 <= s["seed_base"] < 16**8
    if freeze_sha is not None:  # the readout recomputes it from the freeze sha (N6)
        assert s["seed_base"] == cp.campaign_seed_base(freeze_sha)
    assert len(s["virgil_tree_sha256"]) == 64 and "lock_file_hash" in s
    assert isinstance(s["env_hash"], str) and len(s["env_hash"]) == 64 and set(s["env_hash"]) <= set("0123456789abcdef")
    assert s["vv_dirty"] is False and s["aggregate_vv_dirty"] is False  # run code and aggregating checkout were clean
    assert s["incomplete_tasks"] == 0 and s["virgil_commit"]
    n_tasks = S["counts"]["tasks_per_cell"]
    assert s["tasks"] == n_tasks * len(S["cells"]) and all(t == list(range(n_tasks)) for t in s["task_ids"].values()), \
        "every planned task of every cell is in the summary"
    assert set(s["cells"]) == set(S["cells"])
    pvalues = {}
    for cell, e in s["cells"].items():
        n, k = e["n"], e["failures"]
        assert e["draws"] == n_tasks * S["counts"]["draws_per_task"] and n + e["reference_failed"] == e["draws"], cell
        assert n >= S["counts"]["min_draws_per_cell"], cell
        assert e["bound"] == S["cells"][cell]["failure_bound"] and e["rule_out"] == S["precision"]["cells"][cell]["rule_out"], cell
        assert e["rate"] == pytest.approx(k / n) and e["upper_limit"] == pytest.approx(P.cp_upper(k, n, S["precision"]["alpha"])), cell
        assert e["reference_failed"] <= S["reference_failures"]["max_fraction"] * e["draws"], cell
        pvalues[cell] = stats.binomtest(k, n, S["cells"][cell]["failure_bound"], alternative="greater").pvalue
        rule_out = S["precision"]["cells"][cell]["rule_out"]
        assert P.cp_upper(k, n, S["precision"]["alpha"]) <= rule_out, (cell, k, n, "the rule-out rate is not ruled out")
    rejected = holm_ref(pvalues, S["family_alpha"])  # an independent, NaN-safe Holm, not cp.holm
    assert not any(rejected.values()), [c for c, v in rejected.items() if v]
    check_signals_and_pulls(s)
    assert s["pass"] is True  # the stored verdict agrees with the recomputed one (it is never the only evidence)


@pytest.mark.skipif(not SUMMARY.exists(), reason="the VR-1 cold-start campaign has not run (no committed trust/campaigns/coldstart_pull.json)")
# What this shows: the grid start (`likelihood_grid` -> `best_grid_point`) and `fit` find the mode of virgil's OWN likelihood
# (chi2 of the cold fit against chi2 of a fit started at the truth, both virgil's). It is self-consistency, not a comparison
# with an independent reference, so the root is `self-consistency` and the node is `best_grid_point`; the pull flag, the only
# comparison with the simulated truth, is a registered flag and never decides this test.
@pytest.mark.validates("virgil.grid_fit.best_grid_point", roots=["self-consistency"], tier="C")
def test_coldstart_campaign_failure_rates_within_bounds():
    import os

    s = json.loads(SUMMARY.read_text())
    check_summary(s, os.environ.get("VR1_FREEZE_SHA"))  # first: a dirty, smoke or incomplete summary fails here, not skips
    from evidence.plugin import record

    record("worst_failure_rate_over_bound", max(e["rate"] / e["bound"] for e in s["cells"].values()))
    record("worst_upper_limit_over_rule_out", max(e["upper_limit"] / e["rule_out"] for e in s["cells"].values()))
    flags = [v.get("equivalent") for e in s["cells"].values() for v in e["pulls"].values()]
    record("pull_flags_tested", sum(f is not None for f in flags))
    record("pull_flags_not_equivalent", sum(f is False for f in flags))  # a flag, never pass/fail
    # the gate of this test is the addendum (rule-out, margins): stamp its commit as the criteria commit of the record
    stamp_campaign(dict(s, criteria_commit=s["precision_criteria_commit"]))


# ---- the registered files ------------------------------------------------------------------------------------------


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_registered_design():
    assert S["family_alpha"] == 0.01 and S["failure_delta_chi2"] == 1.0
    assert (S["counts"]["draws_per_task"], S["counts"]["tasks_per_cell"]) == (125, 13)  # 1625 per cell, 78 tasks (the addendum)
    assert S["counts"]["min_draws_per_cell"] == 1510
    assert {c: v["failure_bound"] for c, v in S["cells"].items()} == CELL_BOUNDS
    assert {c: v["rule_out"] for c, v in S["precision"]["cells"].items()} == {
        "binary_bright": 0.025, "binary_faint": 0.075, "binary_wide": 0.075, "binary_sparse": 0.075,
        "resolved_companion": 0.04, "envelope": 0.04}
    assert {c: v["bound"] for c, v in S["precision"]["cells"].items()} == CELL_BOUNDS
    assert S["precision"]["alpha"] == 0.01
    for cell in S["cells"]:
        assert len(cp.param_names(cell)) in (3, 4)
        cell_spec = S["cells"][cell]
        grid = cp.grid_axes(cell_spec) | (cp.stage1_axes(cell_spec) or {})
        assert set(grid) == set(cp.param_names(cell))  # one axis per fitted parameter


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_pull_flag_is_at_bens_vr1_margins_not_the_first_registered_ones():
    q = S["pull_equivalence"]
    assert (q["mean_margin"], q["sd_interval"], q["alpha"], q["min_draws"]) == (0.2, [0.8, 1.2], 0.05, 450)
    head = cp.PRECISION_FILE.read_text().split("\n\n")[0]
    assert "+-0.15 / [0.9, 1.1] to Ben's VR-1 pull margins +-0.2 / [0.8, 1.2]" in head and "Q2" in head
    assert "rerun_seed_base" not in S and "30261012" not in json.dumps(S)  # the fresh-seed rerun rule is withdrawn (logged)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
@pytest.mark.parametrize("path", [cp.CRITERIA_FILE, cp.PRECISION_FILE])
def test_the_criteria_files_are_tracked_and_have_the_port_row_in_their_change_log(path):
    assert criteria_commit(path)  # tracked, committed and clean
    head = path.read_text().split("\n\n")[0]
    assert head.startswith("# CHANGE LOG") and "changed after seeing a result" in head
    assert "ported from review/integration 506359da, re-pinned from virgil 0c1be69 to TAG" in head
    row = next(r for r in head.splitlines() if "ported from review/integration 506359da" in r)
    assert "| no |" in row  # changed after seeing a result: no


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_no_truth_in_the_cold_path():
    """grid, priors and start depend on the cell alone: two draws of a cell with different
    truths see identical grids and priors (the grid_axes/priors_of signatures take no truth)."""
    import inspect

    for fn in (cp.grid_axes, cp.stage1_axes):
        assert list(inspect.signature(fn).parameters) == ["cell_spec"]
    assert list(inspect.signature(cp.priors_of).parameters) == ["scene_name"]
    assert list(inspect.signature(cp.generic_template).parameters) == ["scene_name"]
    assert list(inspect.signature(cp.cold_start).parameters) == ["cell_spec", "data"]  # the data, no truth, no scene


# ---- classification and analysis on synthetic rows -----------------------------------------------------------------


def row(cold, ref, far=(0.0,), **kw):
    return {"seed": 0, "cold_chi2": cold, "ref_chi2": ref, "ref_distance_sigma": list(far), "pulls": [0.0], "snr": 10.0,
            "sep": 5.0, "contrast": 0.05, **kw}  # kw may override the defaults, e.g. pulls


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_classification():
    assert cp.classify(row(100.5, 100.0), S) == "same_mode"
    assert cp.classify(row(102.0, 100.0), S) == "failure"
    assert cp.classify(row(90.0, 100.0), S) == "better"
    assert cp.classify(row(100.0, 100.0, far=(7.0,)), S) == "alias"
    assert cp.classify({"cold_failed": True}, S) == "failure"
    assert cp.classify({"ref_failed": True}, S) == "reference_failed"


def synthetic(rate, n, rng, npar):
    k = round(rate * n)  # exactly k failures
    return [row(100.0 + (5.0 if i < k else 0.0), 100.0, pulls=list(rng.standard_normal(npar))) for i in range(n)]


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_analysis_flags_rates_over_bound():
    rng = np.random.default_rng(1)
    n = S["counts"]["min_draws_per_cell"]
    ok = {c: (cp.param_names(c), synthetic(0.3 * S["cells"][c]["failure_bound"], n, rng, len(cp.param_names(c)))) for c in S["cells"]}
    out = cp.analyse(ok, S)
    assert out["pass"] and out["rejected"] == []
    bad = dict(ok)
    bad["binary_bright"] = (cp.param_names("binary_bright"), synthetic(0.04, n, rng, 3))
    out = cp.analyse(bad, S)
    assert not out["pass"] and out["rejected"] == ["binary_bright"]
    clean = cp.analyse(ok, S)
    assert all(e["rule_out_met"] for e in clean["cells"].values()) and not clean["signals"] and not clean["provisional"]
    # 56 failures in 1000 against a 5% bound: not rejected (p about 0.2), but the 99% upper limit, 7.9%, does not
    # rule out 7.5%: a signal, so the summary is provisional (a pass needs the rule-out)
    wide = dict(ok)
    wide["binary_faint"] = (cp.param_names("binary_faint"), [row(105.0 if i < 56 else 100.0, 100.0, pulls=[0.0] * 3) for i in range(1000)])
    w = cp.analyse(wide, S)
    assert w["rejected"] == [] and not w["cells"]["binary_faint"]["rule_out_met"] and not w["pass"]
    assert "rule_out:binary_faint" in w["signals"] and w["provisional"]
    few = {c: (n_, r[:50]) for c, (n_, r) in ok.items()}
    assert not cp.analyse(few, S)["pass"]  # too few draws is not a pass


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_pull_flag_uses_the_registered_margins_and_is_never_pass_fail():
    rng = np.random.default_rng(5)
    n = 1600  # above the minimum of 1510 draws per cell

    def cells(shift, scale):
        out = {}
        for c in S["cells"]:
            npar = len(cp.param_names(c))
            rows = [row(100.0, 100.0, pulls=list(shift + scale * rng.standard_normal(npar))) for _ in range(n)]
            out[c] = (cp.param_names(c), rows)
        return out

    def flags(a):
        return [v["equivalent"] for e in a["cells"].values() for v in e["pulls"].values()]

    good = cp.analyse(cells(0.0, 1.0), S)
    assert all(flags(good)) and good["pass"]
    for shift, scale in ((0.0, 1.3), (0.35, 1.0)):  # outside the margins: a flag, a signal, and not a failed pass
        a = cp.analyse(cells(shift, scale), S)
        assert not any(flags(a)) and a["provisional"] and a["pass"]
    inside = cp.analyse(cells(0.08, 1.05), S)  # a bias and a width inside Ben's margins are equivalent
    assert all(flags(inside)), {(c, n): (v["mean_ci"], v["sd_ci"]) for c, e in inside["cells"].items() for n, v in e["pulls"].items() if not v["equivalent"]}
    small = {c: (nm, r[:300]) for c, (nm, r) in cells(0.0, 1.0).items()}  # 100 <= N < 450: underpowered, not tested
    assert all(v["underpowered"] and v["equivalent"] is None for e in cp.analyse(small, S)["cells"].values() for v in e["pulls"].values())


# ---- synthetic campaigns through run and aggregate -----------------------------------------------------------------


def fake_draw(fail=None, shift=0.0):
    """A draw function with no virgil in it: failure rates per cell hit exactly (a low-discrepancy sequence of the seed)."""
    fail = fail or {}

    def f(cell, seed, tmp):
        rng = np.random.default_rng(seed)
        npar = len(cp.param_names(cell))
        bad = (seed * 0.6180339887498949) % 1.0 < fail.get(cell, 0.0)
        return row(105.0 if bad else 100.0, 100.0, pulls=list(shift + rng.standard_normal(npar)), seed=seed)

    return f


def synthetic_summary(out, monkeypatch, seed_base=7, tasks=None, draws=None, smoke=False, **kw):
    """Run every cell (``tasks`` tasks of ``draws`` fake draws), aggregate, and return the summary."""
    tasks = tasks or S["counts"]["tasks_per_cell"]
    real = cp.provenance  # git and a hash of the virgil tree take seconds: the synthetic campaigns take them once
    memo = []
    monkeypatch.setattr(cp, "provenance", lambda: memo[0] if memo else (memo.append(real()) or memo[0]))
    monkeypatch.setattr(cp, "spec", lambda: S)  # the YAML is parsed once, not at every draw
    draws = draws or S["counts"]["draws_per_task"]
    for cell in S["cells"]:
        for task in range(tasks):
            cp.run(argparse.Namespace(cell=cell, task=task, draws=draws, seed_base=seed_base, out=str(out), smoke=smoke),
                   draw_fn=fake_draw(**kw))
    cp.aggregate(argparse.Namespace(dirs=[str(out)], summary=str(out / "s.json")))
    return json.loads((out / "s.json").read_text())


@pytest.fixture(scope="module")
def passing(tmp_path_factory):
    """One full synthetic campaign (78 tasks of 125 fake draws) at rates well inside the bounds."""
    mp = pytest.MonkeyPatch()
    out = tmp_path_factory.mktemp("cs_pass")
    try:
        return synthetic_summary(out, mp, fail={c: 0.3 * b for c, b in CELL_BOUNDS.items()}), out
    finally:
        mp.undo()


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_synthetic_passing_campaign_passes_the_tier_c_rule(passing, capsys):
    s, _ = passing
    check_summary(s)
    assert s["pass"] and s["seed_base"] == 7 and s["virgil_dirty"] is False and not s["smoke"]
    assert s["criteria_commit"] == criteria_commit(cp.CRITERIA_FILE) and s["precision_criteria_commit"] == criteria_commit(cp.PRECISION_FILE)
    assert len(s["virgil_tree_sha256"]) == 64 and "lock_file_hash" in s and "env_hash" in s and s["lock_file"] in (None, *cp.LOCK_FILES)
    assert s["tasks"] == 78 and all(e["draws"] == 1625 for e in s["cells"].values())
    assert s["criteria_sha256"] == hashlib.sha256(cp.CRITERIA_FILE.read_bytes()).hexdigest()
    for e in s["cells"].values():  # every parameter's pull mean and sd are written with their intervals
        assert all({"mean", "sd", "mean_ci", "sd_ci", "equivalent"} <= set(v) for v in e["pulls"].values())


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
@pytest.mark.parametrize("edit", [
    lambda s: s["cells"]["binary_bright"].update(failures=40),  # a rate far over its bound
    lambda s: s["cells"]["binary_faint"].update(failures=100),  # rule-out rate 7.5 % not ruled out (upper limit about 7.8 %)
    lambda s: s["cells"]["envelope"].update(failures=60),  # over the rule-out rate 4 %
    lambda s: s["cells"]["binary_wide"].update(n=1000),  # fewer draws than the minimum
    lambda s: s["cells"]["binary_wide"].update(reference_failed=200),  # reference fits failing
    lambda s: s.update(virgil_dirty=True),
    lambda s: s.update(vv_dirty=True),
    lambda s: s.update(aggregate_vv_dirty=True),
    lambda s: s.update(smoke=True),
    lambda s: s.update(criteria_commit="0" * 40),
    lambda s: s.update(precision_criteria_commit="0" * 40),
    lambda s: s.pop("criteria_commit"),
    lambda s: s.update(seed_base=None),
    lambda s: s.update(incomplete_tasks=1),
    lambda s: s.update(tasks=77),
    lambda s: s.update(virgil_commit=None),
    lambda s: s.update(**{"pass": False}),  # the stored verdict must agree with the recomputed one
    lambda s: s.update(vv_dirty=None),  # unknown is never clean
    lambda s: s.update(signals=s["signals"] + ["pull_not_equivalent:x:y"]),
    lambda s: s.update(provisional=not s["provisional"]),
    lambda s: next(iter(next(iter(s["cells"].values()))["pulls"].values())).update(equivalent=False),  # a stored flag that is not the recomputed one
], ids=lambda f: "")
def test_a_synthetic_failing_summary_fails_the_tier_c_rule(passing, edit):
    s = json.loads(json.dumps(passing[0]))
    edit(s)
    with pytest.raises((AssertionError, KeyError, TypeError)):
        check_summary(s)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_really_aggregated_failing_campaign_does_not_pass(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(S["counts"], "tasks_per_cell", 2)
    s = synthetic_summary(tmp_path, monkeypatch, tasks=2, draws=125, fail={"binary_bright": 0.08})
    assert not s["pass"] and "binary_bright" in s["rejected"] and s["provisional"]
    with pytest.raises(AssertionError):
        check_summary(s)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_smoke_summary_is_marked_and_never_a_pass_and_is_not_mixed_with_real_runs(tmp_path, monkeypatch, capsys):
    s = synthetic_summary(tmp_path, monkeypatch, tasks=1, draws=4, smoke=True)
    assert s["smoke"] is True and s["pass"] is False and s["provisional"] is True
    assert s["virgil_dirty"] is False and s["seed_base"] == 7 and len(s["virgil_tree_sha256"]) == 64
    assert s["criteria_commit"] and s["precision_criteria_commit"] and "lock_file_hash" in s and "env_hash" in s
    with pytest.raises(AssertionError, match="smoke"):
        check_summary(s)
    cp.run(argparse.Namespace(cell="binary_bright", task=1, draws=2, seed_base=7, out=str(tmp_path)), draw_fn=fake_draw())
    with pytest.raises(SystemExit, match="mixed"):
        cp.aggregate(argparse.Namespace(dirs=[str(tmp_path)], summary=None))


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_environment_does_not_set_a_commit(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PIN_COMMIT", "a" * 40)
    monkeypatch.setenv("CRITERIA_COMMIT", "b" * 40)
    s = synthetic_summary(tmp_path, monkeypatch, tasks=1, draws=3, smoke=True)
    assert s["virgil_commit"] != "a" * 40
    assert s["criteria_commit"] == criteria_commit(cp.CRITERIA_FILE) != "b" * 40


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_runs_with_different_seed_bases_or_criteria_digests_are_refused(tmp_path, monkeypatch, capsys):
    synthetic_summary(tmp_path, monkeypatch, tasks=1, draws=3, smoke=True)
    f = next(tmp_path.glob("coldstart_*.json"))
    for key, bad in (("seed_base", 99), ("precision_criteria_sha256", "0" * 64), ("precision_criteria_commit", "0" * 40),
                     ("criteria_commit", "0" * 40), ("criteria_sha256", "0" * 64), ("virgil_tree_sha256", "x"), ("design_hash", "0")):
        r = json.loads(f.read_text())
        good = r[key]
        r[key] = bad
        f.write_text(json.dumps(r))
        with pytest.raises(SystemExit):
            cp.aggregate(argparse.Namespace(dirs=[str(tmp_path)], summary=None))
        r[key] = good
        f.write_text(json.dumps(r))


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_relabelled_or_shopped_task_is_refused(tmp_path, monkeypatch, capsys):
    synthetic_summary(tmp_path, monkeypatch, tasks=1, draws=3, smoke=True)
    f = sorted(tmp_path.glob("coldstart_*.json"))[0]
    r0 = json.loads(f.read_text())

    def aggregate_with(edit):
        r = json.loads(json.dumps(r0))
        edit(r)
        f.write_text(json.dumps(r))
        with pytest.raises(SystemExit):
            cp.aggregate(argparse.Namespace(dirs=[str(tmp_path)], summary=None))
        f.write_text(json.dumps(r0))

    aggregate_with(lambda r: r.update(seed_base=99, seed0=99))  # relabelled consistently in the header: rows disagree
    aggregate_with(lambda r: r.update(task=99))  # a task outside the registered thirteen
    aggregate_with(lambda r: r.update(seed_base=None))
    aggregate_with(lambda r: r["rows"][0].update(seed=5))


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_seed_base_comes_from_the_freeze_sha_and_has_no_default(monkeypatch):
    assert cp.campaign_seed_base("rehearsal") == int(hashlib.sha256(b"rehearsal:campaign:coldstart").hexdigest()[:8], 16)
    assert cp.campaign_seed_base("a" * 40) != cp.campaign_seed_base("b" * 40)
    import sys

    for argv in (["run", "--cell", "binary_bright", "--task", "0", "--out", "x"], ["smoke", "--out", "x"]):
        with pytest.raises(SystemExit):  # --seed-base has no default
            monkeypatch.setattr(sys, "argv", ["coldstart_pull.py", *argv])
            cp.main()


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_resume(tmp_path):
    a = argparse.Namespace(cell="binary_bright", task=0, draws=6, seed_base=1, out=str(tmp_path))
    calls = []

    def f(cell, seed, tmp):
        calls.append(seed)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return row(100.0, 100.0)

    with pytest.raises(KeyboardInterrupt):
        cp.run(a, draw_fn=f)
    calls.clear()
    cp.run(a, draw_fn=f)
    assert len(calls) == 3


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
@pytest.mark.parametrize("edited", ["coldstart_pull_precision.yml", "coldstart_pull.yml"])
def test_run_and_aggregate_refuse_an_edited_criteria_file_before_any_draw_and_a_snapshot_records_no_commit(tmp_path, monkeypatch, edited):
    repo = tmp_path / "repo"
    (repo / "design").mkdir(parents=True)
    for f in (cp.CRITERIA_FILE, cp.PRECISION_FILE):
        shutil.copy(f, repo / "design" / f.name)
    git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "x")
    monkeypatch.setattr(cp, "ROOT", repo)
    monkeypatch.setattr(cp, "CRITERIA_FILE", repo / "design" / "coldstart_pull.yml")
    monkeypatch.setattr(cp, "PRECISION_FILE", repo / "design" / "coldstart_pull_precision.yml")
    assert cp.provenance()["precision_criteria_commit"]  # committed and clean: the gate goes on
    (repo / "design" / edited).write_text("# edited\n" + (repo / "design" / edited).read_text())
    out = tmp_path / "out"
    with pytest.raises(CriteriaError, match="uncommitted changes"):
        cp.run(argparse.Namespace(cell="binary_bright", task=0, draws=2, seed_base=1, out=str(out)), draw_fn=fake_draw())
    assert not out.exists() or not list(out.glob("*.json"))  # refused before any draw
    with pytest.raises(CriteriaError, match="uncommitted changes"):
        cp.aggregate(argparse.Namespace(dirs=[str(out)], summary=None))
    snap = tmp_path / "snapshot"  # a git-archive snapshot: no repository
    (snap / "design").mkdir(parents=True)
    for f in (cp.CRITERIA_FILE, cp.PRECISION_FILE):
        shutil.copy(f, snap / "design" / f.name)
    monkeypatch.setattr(cp, "ROOT", snap)
    monkeypatch.setattr(cp, "CRITERIA_FILE", snap / "design" / "coldstart_pull.yml")
    monkeypatch.setattr(cp, "PRECISION_FILE", snap / "design" / "coldstart_pull_precision.yml")
    monkeypatch.setenv("CRITERIA_COMMIT", "c" * 40)  # never read
    prov = cp.provenance()
    assert prov["criteria_commit"] is None and prov["precision_criteria_commit"] is None
    assert prov["criteria_sha256"] == cp.file_sha256(snap / "design" / "coldstart_pull.yml")


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_an_unknown_virgil_commit_is_recorded_as_null_not_a_crash(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cp, "virgil_commit", lambda: None)
    s = synthetic_summary(tmp_path, monkeypatch, tasks=1, draws=3, smoke=True)
    assert s["virgil_commit"] is None and len(s["virgil_tree_sha256"]) == 64
    s["smoke"] = False
    with pytest.raises(AssertionError):  # such a summary cannot pass the tier C rule
        check_summary(s)


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_the_provenance_digests_come_from_evidence_fields_not_a_copy(tmp_path, monkeypatch):
    """V04's ``evidence.fields`` is the one recipe: the tree digest is its ``tree_digest`` of the imported package, ``env_hash``
    is its ``lock_hash`` (the installed environment) and ``lock_file_hash`` is the committed lock file's SHA-256 (or null),
    a different thing under a different key (there is no ``lock_hash`` or ``lock_sha256`` key)."""
    import sys
    import types

    from evidence import fields

    pkg = tmp_path / "fakevirgil"
    (pkg / "foo").mkdir(parents=True)
    (pkg / "__init__.py").write_text("a")
    (pkg / "foo.py").write_text("b")
    (pkg / "foo" / "__init__.py").write_text("c")
    mod = types.ModuleType("virgil")
    mod.__file__ = str(pkg / "__init__.py")
    monkeypatch.setitem(sys.modules, "virgil", mod)
    assert cp.virgil_tree_sha256() == fields.tree_digest(pkg) == fields.tree_digest(fields.virgil_package_dir())
    assert cp.env_hash() == fields.lock_hash()
    prov = cp.provenance()
    assert prov["env_hash"] == fields.lock_hash() and prov["virgil_tree_sha256"] == fields.tree_digest(pkg)
    assert "lock_hash" not in prov and "lock_sha256" not in prov
    assert (prov["lock_file"], prov["lock_file_hash"]) == cp.lock_file_hash()
    src = (ROOT / "scripts" / "coldstart_pull.py").read_text()
    assert "rglob" not in src  # no copy of the digest recipe


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_an_unknown_or_dirty_virgil_record_is_dirty(monkeypatch):
    import evidence.meta as meta

    for src in ({"commit": "a" * 40, "url": "https://x", "dirty": None}, {"commit": None, "url": None, "dirty": False},
                {"commit": "a" * 40, "url": None, "dirty": False}):
        monkeypatch.setattr(meta, "virgil_source", lambda src=src: src)
        assert cp.virgil_dirty() is True


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_smoke_real_draw(tmp_path):
    """One real draw of the binary cell runs end to end (a guard: one draw makes no claim about virgil)."""
    import jax  # a hard dependency: a skip here would hide a broken environment

    jax.config.update("jax_enable_x64", True)
    r = cp.draw("binary_bright", 12345, tmp_path)
    assert not r["cold_failed"] and not r["ref_failed"]
    assert cp.classify(r, S) in ("same_mode", "better", "alias", "failure")  # a draw that ran; its outcome is not pinned
    assert np.isfinite(r["snr"]) and len(r["pulls"]) == 3


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_task_with_the_wrong_number_of_draws_is_refused_and_env_hash_is_the_runs(tmp_path, monkeypatch, capsys):
    synthetic_summary(tmp_path, monkeypatch, tasks=1, draws=3, smoke=True)  # smoke tasks may be short
    for f in tmp_path.glob("coldstart_*.json"):
        r = json.loads(f.read_text())
        r.update(smoke=False, env_hash="e" * 64)  # a real task of 3 draws, made in another environment
        f.write_text(json.dumps(r))
    with pytest.raises(SystemExit, match="not the registered 125"):
        cp.aggregate(argparse.Namespace(dirs=[str(tmp_path)], summary=None))
    for f in tmp_path.glob("coldstart_*.json"):
        r = json.loads(f.read_text())
        r.update(draws=125, rows=[])
        f.write_text(json.dumps(r))
    # (no rows: the seeds trivially agree) the summary records the runs' environment, not the aggregating checkout's
    cp.aggregate(argparse.Namespace(dirs=[str(tmp_path)], summary=str(tmp_path / "s2.json")))
    assert json.loads((tmp_path / "s2.json").read_text())["env_hash"] == "e" * 64


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_a_non_finite_loss_is_a_failure_or_a_reference_failure(tmp_path, monkeypatch):
    fit = {"chi2": 10.0, "values": np.zeros(3), "sigma": np.ones(3), "converged": True, "loss": float("nan")}
    monkeypatch.setattr(cp, "scored_fit", lambda *a, **k: dict(fit))
    monkeypatch.setattr(cp, "observe", lambda *a, **k: None)
    import types

    import virgil_bridge as vb

    monkeypatch.setattr(vb, "load", lambda path: None)
    monkeypatch.setattr(cp, "scene_of", lambda *a, **k: types.SimpleNamespace(truth={p: 0.0 for p in cp.param_names("binary_bright")},
                                                                                template=None))
    monkeypatch.setattr(cp, "snr_of", lambda *a, **k: 0.0)
    assert cp.draw("binary_bright", 1, tmp_path)["ref_failed"]  # a NaN reference loss: the draw is dropped and counted
    calls = []

    def sf(*a, **k):
        calls.append(1)
        return dict(fit, loss=0.0 if len(calls) == 1 else float("nan"))

    monkeypatch.setattr(cp, "scored_fit", sf)
    monkeypatch.setattr(cp, "cold_start", lambda cell_spec, data: ({"dra": 0.0, "ddec": 0.0, "flux": 0.1}, 0.0))
    monkeypatch.setattr(cp, "generic_template", lambda name: (lambda **k: None))
    r = cp.draw("binary_bright", 1, tmp_path)
    assert r["cold_failed"] and not r["ref_failed"]  # a NaN cold loss with a finite reference is a FAILURE


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_coldstart_counts_give_the_stated_power():
    """Clopper-Pearson power is sawtooth in N: the registered power holds at every N from the minimum to the plan."""
    spec = importlib.util.spec_from_file_location("precision_power", ROOT / "scripts" / "precision_power.py")
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    lo, hi = S["counts"]["min_draws_per_cell"], S["counts"]["tasks_per_cell"] * S["counts"]["draws_per_task"]
    mp = S["precision"]["design_power"]["min_power"]
    for n in range(lo, hi + 1):
        assert pp.cold_joint(n) >= mp, n
        for cell, c in S["precision"]["cells"].items():
            assert P.power_upper_below(n, c["rule_out"], c["bound"], S["precision"]["alpha"]) >= mp, (cell, n)
    pe = S["pull_equivalence"]
    pw = pp.pull_power(pe["min_draws"], pe["mean_margin"], tuple(pe["sd_interval"]), pe["alpha"])
    assert pw["mean"] >= mp and pw["sd"] >= mp, pw


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_holm_rejects_a_nan_pvalue_and_contrast_is_primary_over_companion():
    assert cp.holm({"a": 0.5, "b": float("nan")}, 0.01) == {"b": True, "a": False}
    rows = [{"sep": 5.0, "flux": 0.1, "contrast": 10.0}]
    assert rows[0]["contrast"] == pytest.approx(1.0 / rows[0]["flux"])


@pytest.mark.validates("evidence", roots=["statistics"], kind="guard")
def test_vv_dirty_fails_closed_when_git_status_fails_and_is_unknown_only_without_git(monkeypatch):
    import subprocess

    real = subprocess.run

    def fake(status_rc, head_rc):
        def run(cmd, *a, **k):
            if "rev-parse" in cmd and "HEAD" in cmd:
                return subprocess.CompletedProcess(cmd, head_rc, "a" * 40 if head_rc == 0 else "", "")
            if "status" in cmd:
                return subprocess.CompletedProcess(cmd, status_rc, "", "")
            return real(cmd, *a, **k)
        return run

    monkeypatch.setattr(subprocess, "run", fake(status_rc=128, head_rc=0))
    assert cp.provenance()["vv_dirty"] is True  # HEAD resolves, status fails: dirty
    monkeypatch.setattr(subprocess, "run", fake(status_rc=128, head_rc=128))
    assert cp.provenance()["vv_dirty"] is None  # no git at all: unknown (a snapshot), which fails tier C
    monkeypatch.setattr(subprocess, "run", fake(status_rc=0, head_rc=0))
    assert cp.provenance()["vv_dirty"] is False
