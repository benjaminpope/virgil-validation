"""The case table, the refusals and the scorer of the held-out imaging test. No virgil, no held-out seed."""

import dataclasses
import itertools
import json
import pathlib
import signal
import subprocess
import types
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import minimize

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from imaging_convergence import cases, commits, h2, run, score, starts  # noqa: E402
from imaging_convergence.check import data as obs  # noqa: E402
from imaging_convergence.check import certificate, decrement, morozov, simulate  # noqa: E402
from imaging_convergence.check.penalties import Penalty  # noqa: E402
from imaging_convergence.records import Run, read_json, write_arrays, write_json  # noqa: E402


@pytest.fixture(scope="module")
def table():
    return cases.load_table()


# ---------------------------------------------------------------- the case table


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_the_arms_have_the_criteria_counts(table):
    counts = {arm: len(cases.arm_fits(table, arm)) for arm in cases.ARMS}
    assert counts == {"main": 720, "oversampling": 576, "baseline": 720, "flat": 360, "bare": 18, "polish": 120}
    assert sum(counts.values()) == 2514
    assert len(cases.all_fits(table)) == 2394
    names = [fit.name for fit in cases.all_fits(table, cases.ARMS)]
    assert len(set(names)) == len(names)
    assert len(cases.h2_optima(table)) == 360
    assert [cases.fit_by_name(table, n).name for n in names[::97]] == names[::97]


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_each_h3_stratum_has_81_fits(table):
    fits = [f for f in cases.all_fits(table, ("main", "oversampling")) if f.factor >= 0.1]
    strata = [(f.dataset.data, f.reg) for f in fits]
    assert {strata.count(s) for s in set(strata)} == {81} and len(set(strata)) == 12


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_the_ten_pilot_fits_cover_what_the_criteria_ask(table):
    one = [cases.fit_by_name(table, n) for n in table["pilot"]["run1_bit_identity"]]
    two = [cases.fit_by_name(table, n) for n in table["pilot"]["run2_bit_identity"]]
    assert len(set(one)) == len(set(two)) == 10
    assert {f.dataset.radio for f in one} == {f.dataset.radio for f in two} == {True, False}
    assert {f.reg for f in one} == {"mem", "tsv", "tv"} and {f.arm for f in two} == {"polish"}


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_no_dataset_exceeds_the_data_rows_of_path_two(table):
    for index, entry in enumerate(table["data"]):
        data, pixel_mas, unit = cases.make_dataset(table, cases.DataSpec(index, 0, 4, 0, 64), 101)
        assert data.n_rows <= 1024, entry["name"]
        assert pixel_mas == pytest.approx(unit / 4)
        assert obs.lambda_over_bmax_mas(data) == pytest.approx(unit)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_the_mask_has_no_repeated_baseline(table):
    holes = np.array(table["data"][0]["holes_m"])
    baselines = [s * (a - b) for a, b in itertools.combinations(holes, 2) for s in (1, -1)]
    gaps = [np.linalg.norm(p - q) for p, q in itertools.combinations(baselines, 2)]
    assert len(holes) == 7 and min(gaps) > 0.5  # metres


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_every_morphology_fits_the_smallest_field(table):
    field = table["grid"]["npix_h2"] / table["grid"]["n_main"]  # units of lambda/B_max
    skies = [(m["name"], m[key]) for m in table["morphology"] for key in ("components", "components_optical") if key in m]
    for name, components in skies:
        for c in components:
            reach = c.get("diam", c.get("diam_out", 2.0 * c.get("fwhm", 0.0))) / 2.0
            assert np.hypot(c.get("east", 0.0), c.get("north", 0.0)) + reach < field / 2.0, name
        assert sum(c["flux"] for c in components) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_dataset_is_simulated_once_and_keeps_its_entropy(table, tmp_path):
    write_json(tmp_path / "manifest.json", {"entropy": 102})
    spec = cases.DataSpec(3, 1, 4, 0, 32)
    first, pixel_mas, _ = Run(tmp_path).dataset(table, spec)
    again, _, _ = Run(tmp_path).dataset(table, spec)
    np.testing.assert_array_equal(first.vis, again.vis)
    write_json(tmp_path / "manifest.json", {"entropy": 103})
    with pytest.raises(RuntimeError, match="entropy"):
        Run(tmp_path).dataset(table, spec)


# ---------------------------------------------------------------- the commit rule


def sh(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True)


def commit_file(repo, name, text, message="x"):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    sh(repo, "add", name)
    sh(repo, "commit", "-qm", message)
    return commits.git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repos(tmp_path):
    """A virgil clone with a pushed criteria file, and a checkout with a case table."""
    origin, virgil, vv = tmp_path / "origin", tmp_path / "virgil", tmp_path / "vv"
    for repo in (origin, vv):
        repo.mkdir()
        sh(repo, "init", "-qb", "main")
    commit_file(origin, commits.CRITERIA, "Case-table commit: not set.\n")
    sh(tmp_path, "clone", "-q", str(origin), str(virgil))
    table_commit = commit_file(vv, "imaging_convergence/cases.toml", "a = 1\n")
    sh(tmp_path, "clone", "-q", "--bare", str(vv), "vv.git")
    sh(vv, "remote", "add", "origin", str(tmp_path / "vv.git"))
    return origin, virgil, vv, table_commit


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_held_out_run_needs_a_set_and_matching_case_table(repos):
    origin, virgil, vv, table_commit = repos
    with pytest.raises(commits.Refused, match="not set"):
        commits.held_out(virgil, vv)
    commit_file(origin, commits.CRITERIA, f"Case-table commit: {'0' * 40}.\n")
    with pytest.raises(commits.Refused, match="name"):
        commits.held_out(virgil, vv)
    criteria = commit_file(origin, commits.CRITERIA, f"Case-table commit: {table_commit}.\n")
    out = commits.held_out(virgil, vv)
    assert out["criteria_commit"] == criteria and out["entropy"] == int(criteria[:8], 16)
    with pytest.raises(commits.Refused, match="not"):
        commits.held_out(virgil, vv, claimed="0" * 40)
    (vv / "imaging_convergence" / "cases.toml").write_text("a = 2\n")
    with pytest.raises(commits.Refused, match="uncommitted"):
        commits.held_out(virgil, vv)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_an_unpushed_criteria_commit_is_refused(repos):
    _, virgil, vv, _ = repos
    commit_file(virgil, commits.CRITERIA, "Case-table commit: not set.\nlooser\n")
    with pytest.raises(commits.Refused, match="unpushed"):
        commits.resolve_criteria(virgil)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_pilot_and_held_out_entropies_do_not_mix(tmp_path):
    with pytest.raises(commits.Refused):
        commits.entropy_of(f"{101:08x}" + "0" * 32)
    with pytest.raises(commits.Refused):
        commits.pilot(104, ROOT)
    manifest = {"held_out": True, "entropy": 0xABCDEF01, "criteria_commit": "abcdef01" + "0" * 32,
                "case_table_commit": "1" * 40, "case_table_sha256": commits.table_hash(), "only": None}  # fmt: skip
    commits.verify(manifest)
    for change in ({"entropy": 101}, {"entropy": 5}, {"only": ["main.d0.m0.s0.mem.w1"]},
                   {"case_table_commit": None}, {"case_table_sha256": "0"}, {"held_out": False}):  # fmt: skip
        with pytest.raises(commits.Refused):
            commits.verify(manifest | change)


# ---------------------------------------------------------------- the runner and the scorer


def pilot_run(tmp_path, only=None):
    manifest = commits.pilot(101, ROOT) | {
        "case_table_sha256": commits.table_hash(), "only": only,
        "virgil_commit": "new", "baseline_commit": "old",
    }  # fmt: skip
    write_json(tmp_path / "manifest.json", manifest)
    return Run(tmp_path)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_an_incomplete_run_is_not_scored(table, tmp_path):
    out = pilot_run(tmp_path, only=["main.d0.m0.s0.mem.w1"])
    with pytest.raises(commits.Refused, match="incomplete"):
        score.score(out, table, 1)
    assert "main.d0.m0.s0.mem.w1" in score.missing(out, table, 1)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_the_polish_arm_needs_newton_polish(table, tmp_path, monkeypatch):
    pilot_run(tmp_path)
    env = {"virgil": "x", "certifies": True}
    older = types.SimpleNamespace(environment=lambda: env, can_polish=lambda: False)
    monkeypatch.setattr(run, "bridge", lambda: older)
    with pytest.raises(commits.Refused, match="no newton_polish"):
        run.main(["one", "--out", str(tmp_path), "--name", "polish.d0.m0.s0.mem.w0.1"])


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h3_counts_against_fixed_denominators(table, tmp_path):
    out = Run(tmp_path)
    write_json(tmp_path / "manifest.json", {"held_out": True})
    fits = cases.all_fits(table, ("main", "oversampling"))
    good = {"status": "ok", "info": {"converged": True, "certificate": {"certified": True}}}
    for fit in fits:
        write_json(out.record_path(fit.name), good)
    assert score.h3_score(out, table, fits)["passed"]
    stratum = [f for f in fits if f.dataset.data == 1 and f.reg == "tv" and f.factor >= 0.1]
    for fit in stratum[:4]:
        write_json(out.record_path(fit.name), {"status": "error"})
    assert score.h3_score(out, table, fits)["passed"]
    write_json(out.record_path(stratum[4].name), {"status": "ok", "info": {"converged": True, "certificate": {"certified": None}}})
    result = score.h3_score(out, table, fits)
    assert not result["passed"] and result["strata"]["d1.tv"]["uncertified"] == 5
    assert result["uncertified_reporting_converged"] == [stratum[4].name]
    short = score.h3_score(out, table, [f for f in fits if f is not stratum[5]])
    assert short["strata"]["d1.tv"]["n"] == 80 and not short["strata"]["d1.tv"]["passed"]
    # the ungated fits are counted beside the gate, not in it
    flat = cases.all_fits(table, ("flat",))
    for fit in flat:
        write_json(out.record_path(fit.name), {"status": "error"})
    weak = [f for f in fits if f.factor < 0.1 and f.dataset.data == 0 and f.reg == "mem"]
    write_json(out.record_path(weak[0].name), {"status": "error"})
    result = score.h3_score(out, table, fits + flat)
    assert result["reported_at_0.01"]["d0.mem"] == {"n": len(weak), "uncertified": 1}
    assert sum(entry["uncertified"] for entry in result["reported_flat"].values()) == len(flat) == 360
    assert result["strata"]["d1.tv"]["n"] == 81
    # the fits of weak cells stay counted, and each stratum is also shown without them
    cells = ((stratum[0], {"w_D": 30.0, "c0": 1.4}), (stratum[6], {"w_D": 1e-4}), (stratum[12], {"w_D": 37.0}))
    for fit, cell in cells:
        write_json(out.root / "wd" / f"{fit.dataset.name}.tv.json", cell | {"flagged": True, "failures": 0})
    result = score.h3_score(out, table, fits)
    hidden = [f for f in stratum if f.dataset.name in {stratum[0].dataset.name, stratum[6].dataset.name}]
    failed = sum(f not in hidden for f in stratum[:5])  # uncertified outside the weak cells
    entry = result["strata"]["d1.tv"]
    assert (entry["n"], entry["uncertified"], entry["weak"]) == (81, 5, len(hidden))
    assert entry["without_weak"] == {"n": 81 - len(hidden), "uncertified": failed}
    lines = score.summary({"run": 1, "passed": None, "for_ben": [], "w_D": score.w_d_report(out), "H3": result})
    assert (f"H3 d1.tv: 76 of 81 certified; without its {len(hidden)} fits in weak cells, "
            f"{81 - len(hidden) - failed} of {81 - len(hidden)}") in lines
    # a pilot counts no certification in a weak cell, so it does not judge a stratum that holds one
    write_json(tmp_path / "manifest.json", {"held_out": False})
    result = score.h3_score(out, table, fits)
    entry = result["strata"]["d1.tv"]
    assert entry["uncertified"] is None and entry["passed"] is None and entry["interval_95"] is None
    assert entry["without_weak"] == {"n": 81 - len(hidden), "uncertified": failed}
    assert not set(result["uncertified_reporting_converged"]) & {f.name for f in hidden}
    lines = score.summary({"run": 1, "passed": None, "for_ben": [], "w_D": score.w_d_report(out), "H3": result})
    assert "H3 d1.tv: not counted; without" in lines and "H3: not" in lines


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_failed_weight_solves_are_counted_in_the_results(tmp_path):
    for name, failures, flagged in (("a.mem", 2, False), ("a.tv", 0, True)):
        write_json(tmp_path / "wd" / f"{name}.json", {"w_D": 1.0, "failures": failures, "flagged": flagged})
    wd = score.w_d_report(Run(tmp_path))
    assert wd == {"cells": 2, "failed_solves": {"a.mem": 2}, "flagged": ["a.tv"], "fallback": []}
    lines = score.summary({"run": 1, "passed": None, "for_ben": [], "w_D": wd})
    assert "2 failed solves above the best objective, in 1 of 2 cells; 1 cells flagged" in lines


@pytest.mark.validates("imaging_convergence.runner", roots=["mathematics"], kind="reference")
def test_clopper_pearson_matches_its_closed_form_at_no_failures():
    low, high = score.clopper_pearson(0, 81)
    assert low == 0.0 and high == pytest.approx(1.0 - 0.025 ** (1.0 / 81), rel=1e-10)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_each_h2_type_is_judged_by_its_own_requirement():
    fails = {"certified": False, "guard": "passed", "dead_fraction": 0.0}
    assert h2.passes("optimum", {"certified": True}) and not h2.passes("optimum", fails)
    assert h2.passes("one_pixel", fails) and not h2.passes("one_pixel", {"certified": True})
    assert not h2.passes("zeroed", fails) and h2.passes("zeroed", fails | {"dead_fraction": 0.01})
    for kind in ("softest", "ln_b"):
        assert not h2.passes(kind, fails) and h2.passes(kind, fails | {"guard": "fired"})
    for kind in h2.EXPECTATIONS:
        assert not h2.passes(kind, {"error": "KeyError"}) and not h2.passes(kind, {"certified": None})


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_report_in_the_checkers_terms():
    raw = {"certified": False, "guard": "skipped: non-finite Hessian-vector product", "z_max": 0.05}
    out = score.as_checked(raw, converged=False)
    assert out["non_finite"] and out["guard_skipped"] and out["converged"] is False
    assert "level" not in out and "path" not in out  # absent stays absent, for check_fit to fail
    assert score.as_checked(raw | {"level": 1, "path": "linear"})["level"] == 1
    assert not score.as_checked({"guard": "passed"})["non_finite"]
    assert json.dumps(out)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_an_unknown_guard_string_is_not_read_as_a_flag():
    for guard in ("weird", "passed with notes", "skipped: unheard of"):
        read = score.as_checked({"guard": guard})
        # neither a boolean: check_fit refuses both
        assert read["guard_skipped"] == guard == read["non_finite"]


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_every_start_has_defined_closure_phases_on_the_largest_field():
    table = cases.load_table()
    widths = [table["start"]["fwhm_units"], *table["morozov"]["start_widths_units"]]
    for d in range(len(table["data"])):
        spec = cases.DataSpec(d, 0, 4, 0, 64)
        observed, pixel_mas, unit = cases.make_dataset(table, spec, 101)
        if spec.radio:
            continue
        response = obs.Response(observed, spec.npix, pixel_mas)
        for width in widths:
            start = morozov.moments_image(spec.npix, pixel_mas, width * unit).ravel()
            morozov.check_start(response, start)
    with pytest.raises(ValueError, match="closure phases are undefined"):
        morozov.check_start(response, morozov.moments_image(spec.npix, pixel_mas, 4.0 * unit).ravel())


# ---------------------------------------------------------------- the pilot's start widths


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_held_out_run_has_one_start_width(table, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "open_run", lambda out: (Run(out), table))
    write_json(tmp_path / "manifest.json", {"held_out": True, "entropy": 5})
    for argv in (["starts"], ["starts-report"], ["one", "--name", "main.d0.m0.s0.mem.w1", "--start-width", "1.5"]):
        with pytest.raises(commits.Refused, match="one start width"):
            run.main([*argv, "--out", str(tmp_path)])


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_another_width_changes_the_start_and_not_the_table(table):
    spec = cases.DataSpec(2, 0, 4, 0, 32)
    wide, narrow = (cases.start_image(starts.at_width(table, w), spec, 0.25, 1.0) for w in (2.0, 1.0))
    assert np.allclose(wide, cases.start_image(table, spec, 0.25, 1.0)) and narrow.max() > 3.0 * wide.max()
    assert table["start"]["fwhm_units"] == 2.0 and starts.widths(table) == [1.5, 2.0]


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_the_width_report_sets_each_fit_beside_the_checks_best(table, tmp_path):
    out, name = pilot_run(tmp_path, only=["main.d0.m0.s0.mem.w1"]), "main.d0.m0.s0.mem.w1"
    fit = cases.fit_by_name(table, name)
    write_json(tmp_path / "starts" / f"{name}.best.json", {"J": 10.0, "chi2_red": 1.0, "converged": True})
    info = {"stop": "stalled", "converged": False, "certificate": {"certified": False}}
    write_json(out.record_path(starts.key(fit, 2.0), "starts"),
               {"status": "ok", "info": info, "chi2_red_raw": 11.0, "checker_J": 2010.0})  # fmt: skip
    missing, stalled = starts.planned_rows([out], table, run.planned)
    assert (missing["width"], missing["status"], stalled["width"]) == (1.5, "missing", 2.0)
    assert stalled["above_best"] == 2000.0 and stalled["stalled"] and not stalled["certified"]
    text = starts.report([missing, stalled])
    assert "width 1.5: of 1 fits, 0 certified, 0 stalled, 0 converged, 1 missing" in text
    assert "width 2: of 1 fits, 0 certified, 1 stalled, 0 converged, 0 missing" in text


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_the_checks_best_is_the_lowest_of_its_solves(table, tmp_path):
    out = pilot_run(tmp_path)
    fit = cases.FitSpec("main", cases.DataSpec(2, 0, 4, 0, 16), "tsv", 1.0)
    write_json(tmp_path / "wd" / f"{fit.dataset.name}.tsv.json", {"w_D": 10.0})
    best = starts.best(out, table, fit)
    assert set(best["solves"]) == {"1", "1.5", "2"}
    assert best["J"] == min(s["J"] for s in best["solves"].values())
    problem = h2.problem_of(out, table, fit.dataset, "tsv", 1.0, "softmax")
    _, pixel_mas, unit = out.dataset(table, fit.dataset)
    start = cases.start_image(table, fit.dataset, pixel_mas, unit).ravel()
    assert best["J"] < problem.value(start, 0.5)  # the solves moved downhill from the start at the known flux


# ---------------------------------------------------------------- the commits that run, H1a and H4


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_the_virgil_and_checker_that_run_are_the_manifests(monkeypatch):
    held = {"held_out": True, "virgil_commit": "a" * 40, "baseline_commit": "b" * 40, "vv_commit": "c" * 40}
    env = {"virgil_commit_installed": "a" * 40, "virgil_dirty": False}
    commits.same_virgil(held, env, False)
    commits.same_virgil(held, env | {"virgil_commit_installed": "b" * 40}, True)
    unknown = {"virgil_commit_installed": None, "virgil_dirty": None}
    commits.same_virgil(held | {"held_out": False}, unknown, False)
    for bad, baseline in ((unknown, False), (env | {"virgil_dirty": True}, False), (env, True)):
        with pytest.raises(commits.Refused):
            commits.same_virgil(held, bad, baseline)
    monkeypatch.setattr(commits, "checkout", lambda repo: "c" * 40)
    commits.same_code(held, ROOT)
    with pytest.raises(commits.Refused, match="not this checkout"):
        commits.same_code(held | {"vv_commit": "d" * 40}, ROOT)


def h1a_case(table, tmp_path):
    """One 16-pixel radio fit at a flat image, with the report the check itself would give."""
    out = pilot_run(tmp_path)
    fit = cases.FitSpec("main", cases.DataSpec(3, 0, 4, 0, 16), "mem", 1.0)
    write_json(tmp_path / "wd" / f"{fit.dataset.name}.mem.json", {"w_D": 100.0})
    write_arrays(tmp_path / "fits" / f"{fit.name}.npz", log_brightness=np.zeros((16, 16)), **{"cal.flux": 1.0})
    problem = h2.problem_of(out, table, fit.dataset, "mem", 1.0, "softmax")
    b = np.full(256, 1.0 / 256)
    z_max = certificate.certificate(problem, b)["z_max"]
    H, g = problem.model_system(b)
    low = decrement.decrement(H, g, b, True).lower
    raw = {"certified": False, "level": 1, "path": "exact", "z_max": z_max, "guard": "passed",
           "decrement_lower": low, "decrement_upper": None}  # fmt: skip
    raw |= {"guard_convex": True}
    info = {"converged": False, "certificate": {"certified": False}}
    return out, fit, {"status": "ok", "info": info, "chi2_red_raw": 1.0, "report": raw}


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h1a_fails_a_missing_report_and_a_fit_that_disagrees_with_it(table, tmp_path):
    out, fit, record = h1a_case(table, tmp_path)

    def judge(**change):
        write_json(out.record_path(fit.name), record | change)
        return score.h1a(out, table, [fit], [])

    assert judge()["passed"], judge()["failures"]
    for report in (None, {"error": "NotImplementedError: flux coordinates"}):
        failed = judge(report=report)
        assert not failed["passed"] and "cannot be checked" in failed["failures"][fit.name][0]
    claimed = judge(info={"converged": False, "certificate": {"certified": True}})
    assert not claimed["passed"] and any("fit says certified=True" in f for f in claimed["failures"][fit.name])


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h1a_where_both_refuse_only_the_refusals_must_match(table, tmp_path, monkeypatch):
    out, fit, record = h1a_case(table, tmp_path)
    write_arrays(tmp_path / "fits" / f"{fit.name}.npz", log_brightness=np.eye(16), **{"cal.flux": 1.0})  # not the reported image
    wrong = record["report"] | {"z_max": 1e3}

    def judge(floor, **change):
        monkeypatch.setattr(certificate, "FLOOR", floor)
        write_json(out.record_path(fit.name), record | {"report": wrong, "floor": floor} | change)
        return score.h1a(out, table, [fit], [])

    assert not judge(1e-30)["passed"]  # refused, but the checker finds no floor to blame
    both = judge(0.05)
    assert both["passed"] and "z_max" in " ".join(both["refused_by_both"][fit.name]), both["failures"]
    assert both["excused"] == {"main.d3.mem": 1}  # reported beside the verdict
    assert any("refused by both" in line for line in both["for_ben"])
    # virgil certifies what the checker refuses
    one = judge(0.05, report=wrong | {"certified": True}, info={"converged": True, "certificate": {"certified": True}})
    assert not one["passed"] and any("certified reported True" in f for f in one["failures"][fit.name])


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h1a_excuses_no_raised_report(table, tmp_path, monkeypatch):
    out, fit, record = h1a_case(table, tmp_path)
    write_arrays(tmp_path / "fits" / f"{fit.name}.npz", log_brightness=np.eye(16), **{"cal.flux": 1.0})
    monkeypatch.setattr(certificate, "FLOOR", 0.05)  # a floor this large moves J by far more than half a nat
    for error in ("NotImplementedError: the certificate's flux coordinates do not reproduce this model.",
                  "ValueError: flux = 5 is outside its prior."):  # fmt: skip
        write_json(out.record_path(fit.name), record | {"report": {"error": error}})
        failed = score.h1a(out, table, [fit], [])
        assert not failed["passed"] and "cannot be checked" in failed["failures"][fit.name][0]
        assert not failed["refused_by_both"]


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_refusal_without_numbers_stands_only_where_the_floor_moves_j(table, tmp_path, monkeypatch):
    """virgil's report where the pixel floor moves J by over half a nat, on a new fit and on a 0.4.2 one."""
    out, fit, record = h1a_case(table, tmp_path)
    old = cases.FitSpec("baseline", fit.dataset, fit.reg, fit.factor)
    for name in (fit.name, old.name):
        write_arrays(tmp_path / "fits" / f"{name}.npz", log_brightness=np.eye(16), **{"cal.flux": 1.0})
    bare = {"certified": False, "converged": False, "z_max": float("nan"), "dead_fraction": None}

    def judge(floor, report=bare, converged=False):
        monkeypatch.setattr(certificate, "FLOOR", floor)
        info = {"converged": converged, "certificate": {"certified": False}}
        write_json(out.record_path(fit.name), record | {"report": report, "info": info, "floor": floor})
        write_json(out.record_path(old.name), record | {"report": None, "floor": floor})
        write_json(out.record_path(old.name, "rereport"), {"report": report})
        return score.h1a(out, table, [fit], [old])

    both = judge(0.05)
    assert both["passed"], both["failures"]
    assert both["excused"] == {"baseline.d3.mem": 1, "main.d3.mem": 1}
    assert "gave no numbers" in both["refused_by_both"][fit.name][0]
    assert not judge(1e-30)["passed"]  # the checker's floor moves nothing
    claims = judge(0.05, converged=True)
    assert not claims["passed"] and list(claims["failures"]) == [fit.name]
    assert not judge(0.05, report=bare | {"certified": None})["passed"]
    assert not judge(0.05, report=bare | {"z_max": 0.01})["passed"]


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h1a_fails_virgils_report_on_a_dark_image_flux(table, tmp_path):
    """virgil's report on a flux of exactly 0 has no level and no z_max. No case fits one, so it is not excused."""
    out, fit, record = h1a_case(table, tmp_path)
    dark = {"certified": False, "converged": False, "z_max": float("nan"), "dead_fraction": None}
    write_json(out.record_path(fit.name), record | {"report": dark})
    failed = score.h1a(out, table, [fit], [])
    assert not failed["passed"] and any("lacks" in f for f in failed["failures"][fit.name])


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="check")
def test_no_fit_has_an_image_flux_and_the_report_gets_the_fits_priors(table, monkeypatch):
    """virgil refuses a flux of 0 or outside its prior: only a fitted image flux can be either, and there is none."""
    bridge = run.bridge()
    seen = []
    monkeypatch.setattr(bridge.fitting, "fit", lambda model, priors, *args, **kwargs: seen.append(priors))
    monkeypatch.setattr(bridge.imaging, "kkt_report",  # not in the virgil CI pins
                        lambda result, priors, *args, **kwargs: seen.append(priors) or {"images": {}}, raising=False)  # fmt: skip
    npix = 8
    flat = np.full((npix, npix), 1.0 / npix**2)
    for index, entry in enumerate(table["data"]):
        data, pixel, unit = cases.make_dataset(table, cases.DataSpec(index, 0, 4, 0, npix), 101)
        for image in ("softmax", "linear"):
            call = bridge.Call(data, pixel, "tsv", 3.0, {"beam_mas": unit}, image, flat, 1.0)
            call.fit()
            call.report(call.result_at(call.init))
            assert seen[-1] is seen[-2] is call.priors
            assert set(call.priors) <= {call.name, "cal.flux"}, (entry["kind"], image)
    assert len(seen) == 4 * len(table["data"])


def h4_case(table, tmp_path):
    """One 0.4.2 pair in each of the twelve strata, every new objective equal to the old."""
    out = Run(tmp_path)
    write_json(tmp_path / "manifest.json", {"held_out": True})
    fits = [cases.FitSpec("baseline", cases.DataSpec(d, 0, 4, 0, 64), reg, 1.0)
            for d in range(4) for reg in cases.regularizers(table)]  # fmt: skip
    record = {"status": "ok", "seconds": 1.0, "chi2_red_raw": 1.0, "node_type": "n", "environment": {"jax": "1"}}
    for fit in fits:
        new = "main" + fit.name.removeprefix("baseline")
        write_json(out.record_path(fit.name), record)
        write_json(out.record_path(new), record)
        write_json(out.record_path(fit.name, "rereport"), {
            "new": new, "report": {"certified": True}, "old_objective": 10.0, "new_objective": 10.0,
            "checker_old_J": 10.0, "checker_new_J": 10.0,
        })  # fmt: skip
    return out, fits


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
@pytest.mark.parametrize(
    "stratum, change, key, passed",
    [
        (None, {}, None, True),
        ("d2.mem", {"new_objective": 10.009}, None, True),
        ("d2.mem", {"new_objective": 10.02}, "worse_radio", False),
        ("d2.mem", {"new_objective": None}, "worse_radio", False),
        ("d0.tv", {"new_objective": 10.02}, "worse_oi", False),
        ("d1.tsv", {"report": {"error": "x"}}, "undetermined", False),
        ("d3.tv", {"report": {"certified": False}}, "for_ben", False),
        ("d2.tsv", {"checker_new_J": 11.0}, "checker_disagrees", True),  # reported, not gated
    ],
)
def test_h4_on_each_of_its_branches(table, tmp_path, stratum, change, key, passed):
    out, fits = h4_case(table, tmp_path)
    for fit in fits:
        if f"d{fit.dataset.data}.{fit.reg}" == stratum:
            path = out.record_path(fit.name, "rereport")
            write_json(path, read_json(path) | change)
    result = score.h4_score(out, table, fits)
    assert result["passed"] is passed
    assert (len(result[key]) == 1) if key else not result["for_ben"]


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_pilot_counts_no_pair_in_a_weak_cell(table, tmp_path):
    out, fits = h4_case(table, tmp_path)
    write_json(tmp_path / "wd" / f"{fits[0].dataset.name}.{fits[0].reg}.json", {"w_D": 30.0, "c0": 1.4, "flagged": True})
    held = score.h4_score(out, table, fits)
    assert held["passed"] and held["not_counted_in_weak_cells"] == 0 and sum(held["pairs"].values()) == 12
    write_json(tmp_path / "manifest.json", {"held_out": False})
    pilot = score.h4_score(out, table, fits)
    assert pilot["passed"] is None and pilot["not_counted_in_weak_cells"] == 1 and sum(pilot["pairs"].values()) == 11


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h4_needs_one_node_type_and_jax(table, tmp_path):
    out, fits = h4_case(table, tmp_path)
    new = "main" + fits[0].name.removeprefix("baseline")
    write_json(out.record_path(new), read_json(out.record_path(new)) | {"environment": {"jax": "2"}})
    result = score.h4_score(out, table, fits)
    assert not result["passed"] and len(result["not_like_for_like"]) == 1


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_the_installed_virgil_is_read_from_its_own_checkout(tmp_path, monkeypatch):
    bridge = run.bridge()
    sh(tmp_path, "init", "-q")
    commit = commit_file(tmp_path, "src/virgil/__init__.py", "")
    monkeypatch.setattr(bridge.virgil, "__file__", str(tmp_path / "src" / "virgil" / "__init__.py"))
    assert bridge.installed_commit() == (commit, False)
    (tmp_path / "src" / "virgil" / "__init__.py").write_text("changed = 1\n")
    assert bridge.installed_commit() == (commit, True)
    outside = tmp_path / "site-packages" / "virgil"  # untracked, inside a repository that is not virgil's
    outside.mkdir(parents=True)
    (outside / "__init__.py").write_text("")
    monkeypatch.setattr(bridge.virgil, "__file__", str(outside / "__init__.py"))
    assert bridge.installed_commit() == (None, None)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h1a_lists_what_goes_to_ben_and_checks_a_record_once(table, tmp_path, monkeypatch):
    out, fit, record = h1a_case(table, tmp_path)
    calls = []
    real = score.check_one

    def counted(*args, **kwargs):
        calls.append(1)
        found, problem, image = real(*args, **kwargs)
        return found | {"above_half_nat": True}, problem, image

    monkeypatch.setattr(score, "check_one", counted)
    listed = record | {"report": record["report"] | {"path": "hutchinson"},
                       "info": {"converged": False, "certificate": {"certified": True}}}  # fmt: skip
    write_json(out.record_path(fit.name), listed)
    result = score.h1a(out, table, [fit], [])
    assert score.h1a(out, table, [fit], [])["for_ben"] == result["for_ben"] and len(calls) == 1
    assert result["path_3"] == [fit.name] == [a["fit"] for a in result["certified_above_half_nat"]]
    assert len(result["for_ben"]) == 2 and result["cells"][fit.name]["decrement_upper"] is not None
    # a changed record or image is checked again
    write_json(out.record_path(fit.name), record)
    score.h1a(out, table, [fit], [])
    write_arrays(tmp_path / "fits" / f"{fit.name}.npz", log_brightness=np.eye(16), **{"cal.flux": 1.0})
    score.h1a(out, table, [fit], [])
    assert len(calls) == 3
    write_json(out.record_path(fit.name), {"status": "time-limit"})
    assert score.h1a(out, table, [fit], [])["cells"][fit.name] == {"status": "time-limit"}


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h2_reports_every_eligible_optimum_not_only_the_drawn(table, tmp_path, monkeypatch):
    out = pilot_run(tmp_path)
    optima = cases.h2_optima(table)[:150]
    monkeypatch.setattr(h2, "problem_of", lambda *args: None)
    monkeypatch.setattr(h2, "solve_optimum", lambda run, table, optimum: np.full(4, float(optima.index(optimum))))
    # an optimum in four is not eligible for any type but the optimum itself
    monkeypatch.setattr(h2, "perturb", lambda problem, b, kind, rng: None if kind != "optimum" and b[0] % 4 == 0 else b)
    summary = h2.prepare(out, table, optima)
    assert summary["optimum"]["pool"] == summary["optimum"]["eligible"] == 150
    assert summary["zeroed"]["eligible"] == 112 and len(summary["zeroed"]["trials"]) == 100
    with np.load(tmp_path / "h2" / "zeroed.npz") as saved:
        assert sorted(saved.files) == sorted(summary["zeroed"]["trials"])


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_first_timeout_leaves_the_shard_failed_and_a_second_is_recorded(table, tmp_path, monkeypatch):
    out = pilot_run(tmp_path)
    name = "main.d3.m0.s0.mem.w1"

    def slow(*args, **kwargs):
        raise subprocess.TimeoutExpired("one", 1)

    monkeypatch.setattr(run.subprocess, "run", slow)
    broken = []
    run.fit_in_process(out, table, name, broken)
    assert broken == [(name, "timeout")] and not out.record_path(name).exists()
    run.fit_in_process(out, table, name, broken)
    assert len(broken) == 1 and read_json(out.record_path(name))["status"] == "time-limit"


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_the_check_and_the_scorer_do_not_reach_virgil_through_the_bridge():
    independent = [*(ROOT / "imaging_convergence" / "check").rglob("*.py"), ROOT / "imaging_convergence" / "score.py"]
    assert len(independent) > 5
    assert not [p.name for p in independent if "virgil_bridge" in p.read_text()]


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
@pytest.mark.parametrize("image, has_scale", [("softmax", True), ("softmax", False), ("linear", False)])
def test_a_fitted_parameter_the_checker_does_not_model_is_refused(image, has_scale):
    values = {"log_brightness": np.zeros((2, 2))} if image == "softmax" else {"pixels": np.ones((2, 2))}
    values |= {"cal.flux": 2.0} if has_scale else {}
    b, scale = score.run_values(values, image, has_scale)
    assert b.shape == (4,) and scale == (2.0 if has_scale else 1.0)
    for name in ("wavel_scale", "wavel_offset", "north_angle") + (() if has_scale else ("cal.flux",)):
        with pytest.raises(ValueError, match=name):
            score.run_values(values | {name: 1.0}, image, has_scale)
    if has_scale:
        with pytest.raises(ValueError, match="no fitted cal.flux"):
            score.run_values({"log_brightness": np.zeros((2, 2))}, image, has_scale)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_flux_fitted_in_another_coordinate_is_refused(monkeypatch):
    monkeypatch.setattr(h2, "problem_of", lambda *args: SimpleNamespace(has_scale=True))
    fit = SimpleNamespace(dataset=None, reg="tsv", factor=1.0, image="softmax")
    with pytest.raises(ValueError, match="lbfgsb"):
        score.check_one(None, None, fit, {}, {}, True, {"method": "lbfgsb"})


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_the_pixel_type_of_each_family(table):
    def image(arm, data, reg):
        return cases.FitSpec(arm, cases.DataSpec(data, 1, 4, 0, 64), reg, 1.0).image

    for data, tsv in ((0, "normalized"), (1, "normalized"), (2, "linear"), (3, "linear")):
        assert image("main", data, "mem") == image("baseline", data, "mem") == "softmax"
        assert image("main", data, "tsv") == image("main", data, "tv") == image("oversampling", data, "tv") == tsv
        assert image("baseline", data, "tsv") == ("softmax" if tsv == "normalized" else "linear")


@pytest.mark.validates("imaging_convergence.runner", roots=["mathematics"], kind="guard")
def test_the_star_keeps_the_scored_optical_skies_off_a_null_and_the_bare_cells_apart(table):
    names = [m["name"] for m in table["morphology"]]
    for data in (0, 1):
        uvw = cases.layout(table["data"][data])
        unit = cases.unit_mas(table["data"][data], uvw)
        for name in table["bare"]["morphologies"]:
            spec = cases.DataSpec(data, names.index(name), 4, 0, 64)
            bare = cases.DataSpec(data, names.index(name), 4, 0, 64, True)
            assert bare.name == f"{spec.name}.bare"
            for one, lowest in ((spec, 0.1), (bare, 0.0)):
                sky = simulate.scene(cases.components(table, one), unit)
                amplitude = np.abs(sky(uvw[0] / uvw[2], uvw[1] / uvw[2]))
                assert amplitude.min() / amplitude.max() >= lowest
            assert cases.components(table, bare) == table["morphology"][spec.morphology]["components"]
        radio = cases.DataSpec(data + 2, 1, 4, 0, 64)
        assert cases.components(table, radio) == table["morphology"][1]["components"]


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_bare_cells_are_one_call_and_the_binary_has_no_point(table, tmp_path):
    binary = table["morphology"][2]["components"]
    assert [c["type"] for c in binary] == ["gaussian", "gaussian"] and binary[0]["fwhm"] == 0.5

    class Recorder:
        def Call(self, *args, **kwargs):
            return kwargs

    run_ = Run(tmp_path)
    for bare in (False, True):
        fit = cases.FitSpec("bare" if bare else "main", cases.DataSpec(0, 1, 4, 0, 32, bare), "tsv", 1.0)
        data, pixel_mas, unit = cases.make_dataset(table, fit.dataset, 101)
        run_.dataset = lambda *_: (data, pixel_mas, unit)
        run_.w_d = lambda *_: {"w_D": 1.0}
        assert run.fit_call(run_, table, Recorder(), fit) == {"one_step": bare}
    polish = cases.FitSpec("polish", cases.DataSpec(0, 1, 4, 0, 32), "mem", 0.1)
    data, pixel_mas, unit = cases.make_dataset(table, polish.dataset, 101)
    run_.dataset = lambda *_: (data, pixel_mas, unit)
    assert run.fit_call(run_, table, Recorder(), polish) == {"one_step": False, "method": "lbfgsb"}


@pytest.mark.validates("imaging_convergence.runner", roots=["mathematics"], kind="guard")
def test_an_optical_cell_whose_weight_solve_fails_takes_the_stand_ins(table, monkeypatch):
    monkeypatch.setitem(table["morozov"], "start_widths_units", [1.5])  # the stand-in is convex; three starts cost CI minutes
    spec = cases.DataSpec(0, 1, 4, 0, 32)  # the ring; 16 pixels would not hold it
    data, pixel_mas, unit = cases.make_dataset(table, spec, 101)
    solve = morozov.morozov_weight

    def fails_on_the_data(response, *args, **kwargs):
        if response.data.kind == "oi":
            raise morozov.SolveFailed("no minimum")
        return solve(response, *args, **kwargs)

    monkeypatch.setattr(cases.morozov, "morozov_weight", fails_on_the_data)
    out = cases.find_w_d(table, data, spec, pixel_mas, unit, "tsv", 101)
    assert out["fallback"] == "no minimum" and out["flagged"] and out["w_D"] > 0
    target = max(1.0, out["c0"] + 0.5)
    assert out["chi2_red"] == pytest.approx(target, rel=table["morozov"]["tolerance"] + 1e-6)
    radio = cases.DataSpec(3, 1, 4, 0, 32)
    observed, pixel_mas, unit = cases.make_dataset(table, radio, 101)
    monkeypatch.setattr(cases.morozov, "morozov_weight", lambda *a, **k: (_ for _ in ()).throw(morozov.SolveFailed("no")))
    with pytest.raises(morozov.SolveFailed):
        cases.find_w_d(table, observed, radio, pixel_mas, unit, "tsv", 101)


@pytest.mark.validates("imaging_convergence.runner", roots=["mathematics"], kind="check")
def test_the_lowest_chi2_of_non_negative_pixels_is_the_minimum_a_descent_finds():
    """``lowest_chi2_red`` solves by non-negative least squares what L-BFGS-B reaches in ``sqrt(b)``."""
    npix = 6
    u, v = np.random.default_rng(1).uniform(-5e7, 5e7, (2, 40))
    pixel = 1.0 / np.hypot(u, v).max() / obs.MAS / 3
    A = obs.transform(u, v, npix, pixel)
    truth = np.random.default_rng(2).gamma(0.3, size=npix * npix)
    truth /= truth.sum()

    def response(vis):
        return morozov.UnitFlux(obs.RadioData(u, v, vis, np.full(40, 1e4), np.zeros(40)), npix, pixel)

    assert morozov.lowest_chi2_red(response(A @ truth)) < 1e-8
    offset = 0.05 * np.random.default_rng(3).standard_normal((2, 40))
    one = response(A @ truth + offset[0] + 1j * offset[1])
    c0 = morozov.lowest_chi2_red(one)
    assert c0 > 1.0

    def chi2(x):
        total = x @ x
        r, gradient, _ = one.gradient(x * x / total)
        return float(r @ r), 4.0 * x * (gradient - gradient @ (x * x) / total) / total

    found = [minimize(chi2, np.random.default_rng(k).uniform(0.5, 1.5, npix * npix), jac=True, method="L-BFGS-B",
                      options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-9}).fun / 80 for k in range(4)]  # fmt: skip
    assert min(found) == pytest.approx(c0, rel=1e-3) and min(found) >= c0 * (1.0 - 1e-6)


@pytest.mark.validates("imaging_convergence.runner", roots=["mathematics"], kind="check")
def test_a_stand_in_that_cannot_reach_one_takes_the_weight_at_c0_plus_a_half(table, monkeypatch):
    monkeypatch.setitem(table["morozov"], "start_widths_units", [1.5])  # the stand-in is convex; three starts cost CI minutes
    spec = cases.DataSpec(0, 1, 4, 0, 32)
    data, pixel_mas, unit = cases.make_dataset(table, spec, 101)
    solve, proxy = morozov.morozov_weight, cases.stand_in

    def fails_on_the_data(response, *args, **kwargs):
        if response.data.kind == "oi":
            raise morozov.SolveFailed("no minimum")
        return solve(response, *args, **kwargs)

    def unreachable(*args):  # the stand-in with noise three times what its weights say, which no sky fits
        out = proxy(*args)
        noise = np.random.default_rng(7).standard_normal((2, len(out.u)))
        return dataclasses.replace(out, vis=out.vis + 3.0 * (noise[0] + 1j * noise[1]) / np.sqrt(out.weight))

    monkeypatch.setattr(cases.morozov, "morozov_weight", fails_on_the_data)
    monkeypatch.setattr(cases, "stand_in", unreachable)
    out = cases.find_w_d(table, data, spec, pixel_mas, unit, "tsv", 101)
    assert out["c0"] > 1.0 and out["flagged"] and cases.weak_cell(table, out)
    assert out["chi2_red"] == pytest.approx(out["c0"] + 0.5, rel=table["morozov"]["tolerance"] + 1e-6)
    assert out["w_D"] > table["morozov"]["bracket"][0] * 10  # a real penalty, not the bracket's end


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_pilot_start_width_report_gives_no_verdict_in_a_weak_cell(table, tmp_path):
    out = pilot_run(tmp_path)
    fit = cases.fit_by_name(table, "main.d0.m1.s0.tsv.w1")
    info = {"certificate": {"certified": True}, "converged": True, "stop": None}
    write_json(out.record_path(starts.key(fit, 1.5), starts.FOLDER),
               {"status": "ok", "info": info, "chi2_red_raw": 2.0, "checker_J": 1.0})  # fmt: skip
    weights = tmp_path / "wd" / f"{fit.dataset.name}.tsv.json"
    write_json(weights, {"w_D": 30.0, "flagged": False})
    assert starts.row(out, table, fit, 1.5)["certified"] is True
    write_json(weights, {"w_D": 30.0, "c0": 0.4, "flagged": True})  # a stand-in solved for chi^2/N = 1
    assert starts.row(out, table, fit, 1.5)["certified"] is True
    for cell in ({"w_D": 30.0, "c0": 1.4}, {"w_D": 30.0, "c0": 0.6}, {"w_D": 1e-4}):
        write_json(weights, cell | {"flagged": True})
        row = starts.row(out, table, fit, 1.5)
        assert not {"certified", "converged", "stalled"} & set(row) and row["chi2_red"] == 2.0


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_compiler_abort_counts_as_uncertified(table, tmp_path, monkeypatch):
    out = pilot_run(tmp_path)
    name = "main.d3.m0.s0.mem.w1"

    def aborted(*args, **kwargs):
        return SimpleNamespace(returncode=-6, stderr="LLVM ERROR: Unable to allocate section memory!\n")

    monkeypatch.setattr(run.subprocess, "run", aborted)
    broken = []
    run.fit_in_process(out, table, name, broken)
    record = read_json(out.record_path(name))
    assert not broken and record["status"] == "compiler-abort" and not score.certified(record)
    lines = score.summary({"run": 1, "passed": None, "for_ben": [], "compiler_aborts": [name],
                           "w_D": score.w_d_report(out)})  # fmt: skip
    assert f"compiler abort, counted as uncertified: {name}" in lines


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
@pytest.mark.parametrize(
    "said, status, fired, outcome",
    [
        ((False, False), "ok", (False, False), "refused"),
        ((True, True), "ok", (True, False), "failed"),  # (c)
        ((False, True), "ok", (False, True), "failed"),  # (d)
        ((False, False), "error", None, "failed"),  # raised
        ((False, False), "crash", None, "failed"),
        ((True, True), "ok", (None, None), "failed"),  # cannot be checked
        ((True, True), "ok", (False, False), "listed"),
        ((None, False), "ok", (False, False), "listed"),
    ],
)
def test_a_bare_shape_not_refused_fails_only_where_the_check_says_so(
    table, tmp_path, monkeypatch, said, status, fired, outcome
):
    out = Run(tmp_path)
    fit = cases.arm_fits(table, "bare")[0]
    info = {"certificate": {"certified": said[0]}, "converged": said[1]}
    write_json(out.record_path(fit.name), {"status": status, "info": info})
    check = None if fired is None else {"failures": []}
    if fired is not None and None not in fired:
        check |= {"closure_null": fired[0], "floor_moves_J": fired[1]}
    monkeypatch.setattr(score, "checked", lambda *a: check)
    result = score.bare_score(out, table, [fit])
    assert result["passed"] == (outcome != "failed")
    assert result["failures"] == ([fit.name] if outcome == "failed" else [])
    assert result["listed"] == ([fit.name] if outcome == "listed" else [])
    assert len(result["for_ben"]) == len(result["listed"])


@pytest.mark.validates("imaging_convergence.runner", roots=["mathematics"], kind="check")
def test_the_stand_ins_noise_follows_the_error_on_v2_and_a_bare_twin_shares_its_draw(table):
    error = table["data"][0]["sigma_vis2"]
    specs = [cases.DataSpec(0, 1, 4, 0, 32, bare) for bare in (False, True)]
    assert specs[1].name == f"{specs[0].name}.bare"
    uvw = cases.layout(table["data"][0])
    draws = []
    for spec in specs:
        sky = simulate.scene(cases.components(table, spec), cases.unit_mas(table["data"][0], uvw))
        true = sky(uvw[0] / uvw[2], uvw[1] / uvw[2])
        sigma = error / (2.0 * np.maximum(np.abs(true), np.sqrt(error)))
        proxy = cases.stand_in(table, spec, 101)
        np.testing.assert_allclose(proxy.weight, sigma**-2.0)
        draws.append((proxy.vis - true) / sigma)
    np.testing.assert_allclose(draws[0], draws[1], atol=1e-9)
    assert np.abs(true).min() < np.sqrt(error)  # the bare ring reaches the floor


@pytest.mark.validates("imaging_convergence.runner", roots=["mathematics"], kind="guard")
def test_an_old_optical_softmax_image_is_read_as_the_new_fits_pixels():
    values = {"log_brightness": np.log(np.array([[1.0, 2.0], [3.0, 4.0]]))}
    pixels = run.in_new_pixels(values, "softmax", "normalized")["pixels"]
    np.testing.assert_allclose(pixels, [[0.1, 0.2], [0.3, 0.4]])
    assert run.in_new_pixels(values, "softmax", "softmax") is values


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="check")
def test_virgils_objective_of_an_image_is_the_checks_own_j_of_it_unmoved(table):
    """H4 scores a saved image by virgil's J of that image: it must be J of the image as given, by the check's algebra."""
    npix = 8
    layout = simulate.mask_layout(np.array(table["data"][0]["holes_m"]), [0.0, 25.0], 4.8e-6)
    unit = obs.lambda_over_bmax_mas(obs.OIData(*layout[:4], None, None, None, None, *layout[4:]))
    sky = simulate.scene([{"type": "gaussian", "flux": 1.0, "fwhm": 0.6, "east": 0.3, "north": 0.2}], unit)
    data = simulate.simulate_oi(layout, sky, 5e-3, np.deg2rad(1.0), simulate.rng(101, 0, 2, 4, 0, npix))
    pixel = unit / 4
    problem = certificate.Problem(obs.Response(data, npix, pixel), Penalty("tsv", 3.0, npix, pixel, unit), "linear")
    b = np.random.default_rng(1).gamma(1.0, size=(npix, npix))
    b /= b.sum()
    call = run.bridge().Call(data, pixel, "tsv", 3.0, {"beam_mas": unit}, "linear", b)
    assert call.objective({"pixels": b}) == pytest.approx(problem.value(b.ravel()), rel=1e-8)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="check")
def test_virgils_radio_objective_of_a_linear_image_is_taken_without_moving_it(table):
    """As above on radio data, where virgil's loss may hold constants: two images' J differ as the check's do."""
    npix = 8
    layout = cases.layout(table["data"][2])
    unit = obs.lambda_over_bmax_mas(obs.RadioData(layout[0], layout[1], None, None, None))
    sky = simulate.scene([{"type": "gaussian", "flux": 1.0, "fwhm": 0.6, "east": 0.3, "north": 0.2}], unit)
    data = simulate.simulate_radio(layout, sky, 1.0, 0.02, simulate.rng(101, 2, 0, 4, 0, npix))
    pixel = unit / 4
    problem = certificate.Problem(obs.Response(data, npix, pixel), Penalty("tsv", 3.0, npix, pixel, unit), "linear")
    images = [np.random.default_rng(seed).gamma(1.0, size=(npix, npix)) for seed in (1, 2)]
    images = [b / b.sum() for b in images]
    call = run.bridge().Call(data, pixel, "tsv", 3.0, {"beam_mas": unit}, "linear", images[0], 1.0)
    theirs = [call.objective({"pixels": b}) for b in images]
    ours = [problem.value(b.ravel()) for b in images]
    assert theirs[0] - theirs[1] == pytest.approx(ours[0] - ours[1], rel=1e-8)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
@pytest.mark.parametrize("code, said, status", [
    (-signal.SIGSEGV, "", "crash"),
    (-signal.SIGABRT, "", "crash"),
    (-signal.SIGABRT, "LLVM compilation error: Cannot allocate memory", "crash"),
    (-signal.SIGKILL, "", "killed"),
    (-signal.SIGTERM, "", None),  # the cluster's own stop: rerun
    (1, "LLVM ERROR in a traceback", None),
])  # fmt: skip
def test_a_fit_ended_by_a_signal_is_uncertified_the_first_time(table, tmp_path, monkeypatch, code, said, status):
    out = pilot_run(tmp_path)
    name = "main.d3.m0.s0.mem.w1"
    calls = []

    def ended(*args, **kwargs):
        calls.append(code)
        return SimpleNamespace(returncode=code, stderr=said)

    monkeypatch.setattr(run.subprocess, "run", ended)
    broken = []
    run.fit_in_process(out, table, name, broken)
    run.fit_in_process(out, table, name, broken)
    if status is None:  # no record however often: run again
        assert broken == [(name, code)] * 2 == [(name, c) for c in calls] and not out.record_path(name).exists()
    else:
        assert not broken and len(calls) == 1 and read_json(out.record_path(name))["status"] == status


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_the_score_lists_fits_ended_by_a_signal_and_names_every_cell_with_no_root(table, tmp_path):
    name = "main.d0.m0.s0.mem.w1"
    out = pilot_run(tmp_path, only=[name])
    fit = cases.fit_by_name(table, name)
    cell = f"{fit.dataset.name}.{fit.reg}"
    write_json(out.record_path(name), {"name": name, "status": "crash"})
    write_json(out.root / "wd" / f"{cell}.json", {"w_D": 1e-4, "flagged": True, "failures": 0})
    for kind in score.trials.TYPES:
        write_json(out.root / "h2" / f"{kind}.json", {"trials": []})
    result = score.score(out, table, 1)
    assert result["killed_by_signal"] == {name: "crash"}
    assert f"w_D: no root for the weight in {cell}, used by {name}" in result["for_ben"]
    assert f"ended by a signal (crash), counted as uncertified: {name}" in score.summary(result)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h4_lists_failed_old_fits_and_takes_no_raised_report_for_a_missing_pair(table, tmp_path):
    out, fits = h4_case(table, tmp_path)
    path = out.record_path(fits[0].name, "rereport")
    write_json(path, read_json(path) | {"report": {"error": "NotImplementedError: anything"}})
    raised = score.h4_score(out, table, fits)
    assert not raised["passed"] and len(raised["undetermined"]) == 1 and not raised["old_fit_failed"]
    write_json(out.record_path(fits[0].name), read_json(out.record_path(fits[0].name)) | {"status": "error"})
    failed = score.h4_score(out, table, fits)
    assert failed["old_fit_failed"] == [fits[0].name] and not failed["undetermined"]
    wd = {"cells": 0, "failed_solves": {}, "flagged": []}
    lines = score.summary({"run": 1, "passed": None, "for_ben": [], "w_D": wd, "H4": failed})
    assert f"H4: 1 0.4.2 fits give no pair because the fit failed: {fits[0].name}" in lines


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_held_out_run_refuses_code_that_is_not_merged(repos):
    origin, virgil, vv, table_commit = repos
    commit_file(origin, commits.CRITERIA, f"Case-table commit: {table_commit}.\n")
    assert commits.held_out(virgil, vv)["held_out"]
    commit_file(vv, "src/x.py", "a = 2\n")
    with pytest.raises(commits.Refused, match="not on its origin/main"):
        commits.held_out(virgil, vv)
    sh(vv, "push", "-q", "origin", "main")
    assert commits.held_out(virgil, vv)["held_out"]


# ---------------------------------------------------------------- run 2: the polish arm


def polish_case(table, tmp_path):
    """One 16-pixel radio polish fit at a flat image, with the two reports the check itself would give."""
    out = pilot_run(tmp_path)
    fit = cases.FitSpec("polish", cases.DataSpec(3, 0, 4, 0, 16), "mem", 0.01)
    assert fit.image == "sqrt"
    wd = {"w_D": 100.0, "failures": 0, "flagged": False}
    write_json(tmp_path / "wd" / f"{fit.dataset.name}.mem.json", wd)
    b = np.full(256, h2.reference_flux(table, fit.dataset) / 256)
    for name in (fit.name, f"{fit.name}.before"):
        write_arrays(tmp_path / "fits" / f"{name}.npz", pixels=np.sqrt(b).reshape(16, 16))
    problem = h2.problem_of(out, table, fit.dataset, "mem", 0.01, "sqrt")
    H, g, parts = problem.model_parts(b, 1.0)
    exact = decrement.decrement(H, g, b, problem.fixed_flux, parts)
    z_max = certificate.certificate(problem, b)["z_max"]
    first = {"certified": False, "converged": False, "level": 1, "path": "exact", "z_max": z_max, "guard": "passed",
             "guard_convex": True, "decrement_lower": exact.lower, "decrement_upper": None}  # fmt: skip
    info = {"converged": False, "certificate": {"certified": False}}
    second = first | {"level": 2, "decrement_upper": score.report.newton_decrement(problem, b)}  # Level 2 has no bounds
    record = {"status": "ok", "info": info, "chi2_red_raw": 1.0, "report": first, "report_level2": second}
    record["before"] = {"method": "lbfgsb"}
    write_json(out.record_path(fit.name), record)
    return out, fit, record


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h1a_checks_both_reports_of_a_polished_fit(table, tmp_path):
    out, fit, record = polish_case(table, tmp_path)

    def judge(**change):
        write_json(out.record_path(fit.name), record | change)
        result = score.h1a(out, table, [fit], [])
        return result["passed"], " ".join(result["failures"].get(fit.name, []))

    assert judge()[0], judge()[1]
    first, second = record["report"], record["report_level2"]
    assert "cannot be checked" in judge(report_level2=None)[1]
    assert "cannot be checked" in judge(report={"error": "NotImplementedError: flux coordinates"})[1]
    assert "Level 1: z_max" in judge(report=first | {"z_max": 1e3})[1]
    assert "the Level 1 report says level 2" in judge(report=second)[1]
    assert "the Level 2 report says level 1" in judge(report_level2=first)[1]
    assert "certified reported True" in judge(report_level2=second | {"certified": True})[1]
    assert "converged reported True" in judge(report=first | {"converged": True})[1]
    for before in ({"method": "lbfgs"}, {}):  # virgil's default for a MaxEntropy, or none saved
        with pytest.raises(ValueError, match="not 'lbfgsb'"):
            judge(before=before)


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_polished_refusal_without_numbers_stands_only_where_the_floor_moves_j(table, tmp_path, monkeypatch):
    out, fit, record = polish_case(table, tmp_path)
    write_arrays(tmp_path / "fits" / f"{fit.name}.npz", pixels=np.eye(16))  # not the reported image
    first = {"certified": False, "converged": False, "z_max": float("nan"), "dead_fraction": None}
    # virgil's Level 2 refusal, as the bridge records it
    second = first | {"guard": "skipped: the point is refused", "guard_convex": None, "decrement_lower": None,
                      "decrement_upper": float("inf"), "path": None, "approximate": False, "level": 2,
                      "kappa_est": None}  # fmt: skip

    def judge(floor, **change):
        monkeypatch.setattr(certificate, "FLOOR", floor)
        reports = {"report": first, "report_level2": second} | change
        write_json(out.record_path(fit.name), record | reports | {"floor": floor})
        return score.h1a(out, table, [fit], [])

    both = judge(0.05)
    assert both["passed"], both["failures"]
    assert both["excused"] == {"polish.d3.mem": 1}
    assert not judge(1e-30)["passed"]  # the checker's floor moves nothing
    assert not judge(0.05, report_level2=second | {"certified": True})["passed"]
    assert not judge(0.05, report_level2=second | {"decrement_upper": 0.001})["passed"]  # a number, and no z_max


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h3_of_the_polish_arm_counts_both_levels(table, tmp_path):
    out = pilot_run(tmp_path)
    fits = cases.arm_fits(table, "polish")
    yes, no = {"certified": True}, {"certified": False}
    good = {"status": "ok", "info": {"converged": True, "certificate": yes}, "report": yes, "report_level2": yes}
    said_no = good | {"info": {"converged": False, "certificate": no}, "report_level2": no}
    for fit in fits:
        write_json(out.record_path(fit.name), good)
    gated = [f for f in fits if f.factor == 0.01]
    assert len(gated) == 60 and score.h3_polish(out, table, fits)["passed"]
    for k, fit in enumerate(gated[:4], 1):
        write_json(out.record_path(fit.name), said_no)
        result = score.h3_polish(out, table, fits)
        assert result["failures"] == k and result["passed"] is (k <= 3)
        assert not result["uncertified_reporting_converged"]
    for fit in gated[:4]:
        write_json(out.record_path(fit.name), good)
    # certified at Level 2 alone is a failure, and must not be called converged
    write_json(out.record_path(gated[0].name), good | {"report": no})
    result = score.h3_polish(out, table, fits)
    assert result["failures"] == 1 and result["uncertified_reporting_converged"] == [gated[0].name]
    assert result["passed"] is False and result["reported_at_0.1"]["failures"] == 0


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h2_at_level_2_is_judged_on_the_mem_trials(table, tmp_path):
    out = pilot_run(tmp_path)

    def trial(kind, name, certified, upper=None):
        upper = 2.0 if upper is None and kind in ("softest", "ln_b") else upper
        report = {"level2": {"level": 2, "certified": certified, "decrement_upper": upper}}
        write_json(out.root / "h2" / kind / f"{name}.json", report)

    for kind in score.trials.TYPES:
        write_json(out.root / "h2" / f"{kind}.json", {"trials": ["a.mem.w1", "a.tsv.w1"]})
        trial(kind, "a.mem.w1", kind == "optimum")
    result = score.h2_level2(out)
    assert result["passed"] and {t["trials"] for t in result["types"].values()} == {1}
    trial("softest", "a.mem.w1", True)
    trial("optimum", "a.mem.w1", False)
    assert score.h2_level2(out)["failures"] == ["optimum/a.mem.w1", "softest/a.mem.w1"]
    write_json(out.root / "h2" / "one_pixel" / "a.mem.w1.json", {"level2": {"error": "TypeError: level"}})
    assert "one_pixel/a.mem.w1" in score.h2_level2(out)["failures"]
    # listed, not gated: whether Level 2's own bound was over its limit
    write_json(out.root / "h2" / "zeroed" / "a.mem.w1.json",
               {"level2": {"level": 2, "certified": False, "decrement_upper": 2.0}})  # fmt: skip
    kinds = score.h2_level2(out)["types"]
    assert kinds["zeroed"]["not_over_the_bound"] == [] and kinds["ln_b"]["not_over_the_bound"] == []
    assert kinds["one_pixel"]["not_over_the_bound"] == ["a.mem.w1"] and "not_over_the_bound" not in kinds["optimum"]
    assert "3 of 4 MEM trials over" in score.summary({"run": 2, "passed": None, "for_ben": [],
                                                     "H2_level2": score.h2_level2(out) | {"passed": False},
                                                     "w_D": {"failed_solves": {}, "cells": 0, "flagged": []}})  # fmt: skip


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
@pytest.mark.parametrize("kind", ["softest", "ln_b", "one_pixel", "zeroed"])
def test_h2_at_level_2_gates_the_bound_on_the_two_nat_trials_alone(kind):
    gated = kind in ("softest", "ln_b")

    def passes(upper, certified=False):
        second = {"level": 2, "certified": certified}
        return h2.passes_level2(kind, {"level2": second if upper == "none" else second | {"decrement_upper": upper}})

    assert passes(0.005 * (1.0 + 1e-9)) and passes(float("inf")) and not passes(2.0, certified=True)
    for upper in (0.005, 0.001, float("nan"), None, "none"):
        assert passes(upper) is not gated


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h1b_needs_both_the_distance_and_the_excess_of_j():
    assert score.h1b_passes(0.2, 0.01) and score.h1b_passes(0.0, -1e-7)
    assert not score.h1b_passes(0.2 * (1.0 + 1e-9), 0.0) and not score.h1b_passes(0.0, 0.01 * (1.0 + 1e-9))
    assert not score.h1b_passes(float("nan"), 0.0) and not score.h1b_passes(0.0, float("nan"))


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_h1b_scores_the_excess_of_the_checkers_j_at_the_polished_image(table, tmp_path, monkeypatch):
    out, fit, record = polish_case(table, tmp_path)
    write_json(out.record_path(fit.name), record | {"report_level2": record["report_level2"] | {"certified": True}})
    problem = h2.problem_of(out, table, fit.dataset, fit.reg, fit.factor, fit.image)
    best = score.reference.reference_optimum(problem)

    def h1b(b):
        write_arrays(tmp_path / "fits" / f"{fit.name}.npz", pixels=np.sqrt(b).reshape(16, 16))
        return score.polish_score(out, table, [fit])["H1b"]

    at_best = h1b(best.b)
    assert at_best["passed"] and abs(at_best["excess_J"][fit.name]) < 1e-6 and at_best["distances"][fit.name] < 1e-6
    # no distance, so the limit on J fails it alone
    monkeypatch.setattr(score.report, "widest_distance", lambda problem, b, reference: 0.0)
    flat = np.full(256, h2.reference_flux(table, fit.dataset) / 256)
    result = h1b(flat)
    assert result["excess_J"][fit.name] == pytest.approx(problem.value(flat) - problem.value(best.b))
    assert result["excess_J"][fit.name] > score.H1B_NATS and result["failures"] == [fit.name] and not result["passed"]


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_trial_without_its_level_2_report_is_missing_from_run_2(tmp_path):
    out = Run(tmp_path)
    for kind in score.trials.TYPES:
        write_json(out.root / "h2" / f"{kind}.json", {"trials": []})
    write_json(out.root / "h2" / "optimum.json", {"trials": ["a.mem.w1", "a.tsv.w1", "b.mem.w1"]})
    write_json(out.root / "h2" / "optimum" / "a.mem.w1.json", {"certified": True})
    write_json(out.root / "h2" / "optimum" / "a.tsv.w1.json", {"certified": True})
    write_json(out.root / "h2" / "optimum" / "b.mem.w1.json", {"error": "ValueError: raised"})  # a failure, not missing
    assert score.missing_trials(out) == []
    assert score.missing_trials(out, level2=True) == ["h2/optimum/a.mem.w1"]


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_run_2_is_scored_on_the_polish_fits(table, tmp_path, monkeypatch):
    out, fit, record = polish_case(table, tmp_path)
    monkeypatch.setattr(score, "planned", lambda manifest, table, arms=None: [fit])
    monkeypatch.setattr(score, "planned_optima", lambda manifest, table: [])
    with pytest.raises(commits.Refused, match="incomplete"):
        score.score(out, table, 2)  # no H2 trials yet
    for kind in score.trials.TYPES:
        write_json(out.root / "h2" / f"{kind}.json", {"trials": []})
    result = score.score(out, table, 2)
    assert result["H1a"]["passed"], result["H1a"]["failures"]
    assert result["H1b"]["passed"] and not result["H1b"]["distances"]  # nothing certified at Level 2
    assert result["H1c"][fit.name]["distance"] > 0.2 and result["H1c"][fit.name]["kappa_s"] >= 1.0
    assert result["H3_polish"]["failures"] == 1 and result["passed"] is None  # a pilot
    assert "H3 polish at 0.01 w_D: 0 of 1 certified" in score.summary(result)
    write_json(out.record_path(fit.name), record | {"report_level2": record["report_level2"] | {"certified": True}})
    assert list(score.score(out, table, 2)["H1b"]["failures"]) == [fit.name]  # certified, and far from b*


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_a_pilot_of_polish_fits_has_h2_optima(table):
    only = {"only": ["polish.d2.m0.s0.mem.w0.1"]}
    assert [(o[0].data, o[0].morphology, o[1], o[2]) for o in cases.planned_optima(only, table)] == [(2, 0, "mem", 0.1)]


def h2_stand_in(monkeypatch, table, root, release):
    """``h2`` and ``rereport`` on a stand-in virgil whose report compiles, as virgil's does. Returns what was released
    (with the Calls still alive at each release, and the compiled entries just before and just after it) and every
    record written."""
    import weakref

    bridge = run.bridge()
    alive, released = weakref.WeakSet(), []
    compiled = bridge.jax.jit(lambda b: (b**2).sum() / 3.0)  # outlives every Call: only a cache clear empties it

    class Call:
        def __init__(self, data, pixel_mas, reg, weight, settings, image, flux, *args, **kwargs):
            self.init = {"pixels": np.asarray(flux, float)}
            alive.add(self)
            compiled(self.init["pixels"])  # something to free after each Call, the fit with no report included

        def result_at(self, values, method=None):
            return values

        def report(self, values, level=1):
            z = compiled(values["pixels"])
            return {"certified": False, "z_max": float(z), "level": level}

        objective = image_and_flux = lambda self, values: 1.0

    def freed():
        held = len(alive), compiled._cache_size()
        release()
        released.append((*held, compiled._cache_size()))

    out, optima = Run(root), cases.h2_optima(table)[:3]
    names = [h2.optimum_name(o) for o in optima]
    spec = optima[0][0]
    fit = cases.planned({"only": None}, table, ("baseline",))[0]
    write_arrays(root / "h2" / "optimum.npz", **{n: np.full(spec.npix**2, 0.1 * i + 0.1) for i, n in enumerate(names)})
    write_json(out.record_path(fit.name), {"status": "failed"})
    write_json(out.record_path("main" + fit.name.removeprefix("baseline")), {"status": "failed"})
    env = {"certifies": True}
    monkeypatch.setattr(bridge, "Call", Call)
    monkeypatch.setattr(bridge, "release", freed)
    monkeypatch.setattr(bridge, "environment", lambda: env)
    monkeypatch.setattr(bridge, "certifies", lambda: True)
    monkeypatch.setattr(commits, "same_virgil", lambda *args: None)
    monkeypatch.setattr(run, "open_run", lambda out: (Run(root), table))
    monkeypatch.setattr(Run, "manifest", property(lambda self: {"only": None}))
    monkeypatch.setattr(Run, "dataset", lambda self, *args: (None, 0.25, 1.0))
    monkeypatch.setattr(Run, "w_d", lambda self, *args: {"w_D": 1.0})
    monkeypatch.setattr(h2, "prepare", lambda *args: {"optimum": {"trials": names}})
    monkeypatch.setattr(h2, "problem_of", lambda *args: None)
    monkeypatch.setattr(run, "planned_optima", lambda *args: optima)
    monkeypatch.setattr(run, "planned", lambda *args: [fit])
    monkeypatch.setattr(run, "fit_call", lambda run, table, virgil, fit: virgil.Call(*[None] * 6, 0.1))
    for stage in ("h2", "rereport"):
        run.main([stage, "--out", str(root)])
    records = [*sorted((root / "h2" / "optimum").glob("*.json")), out.record_path(fit.name, "rereport")]
    return released, {p.name: p.read_bytes() for p in records}


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_every_h2_trial_and_rereport_frees_its_compiled_code_once(table, tmp_path, monkeypatch):
    released, records = h2_stand_in(monkeypatch, table, tmp_path, run.bridge().release)
    # three trials and one fit: no Call alive, compiled code before each release and none after it
    assert len(records) == 4 and len(released) == 4
    assert all(alive == 0 and before > 0 and after == 0 for alive, before, after in released), released


@pytest.mark.validates("imaging_convergence.runner", roots=["standards"], kind="guard")
def test_freeing_the_compiled_code_leaves_the_records_unchanged(table, tmp_path, monkeypatch):
    """Checks the runner only: the stand-in's report cannot change with a recompile. That virgil's reports are unchanged
    was shown by comparing h2 and rereport records byte for byte on Linux (virgil-validation run 52217984769)."""
    release = run.bridge().release  # before either run replaces it
    _, kept = h2_stand_in(monkeypatch, table, tmp_path / "kept", lambda: None)
    _, freed = h2_stand_in(monkeypatch, table, tmp_path / "freed", release)
    assert freed == kept
