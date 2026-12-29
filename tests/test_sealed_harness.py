"""The sealed end-to-end harness (crosscheck.sealed) on a toy Gaussian problem, without virgil.

One parameter, mu ~ N(0, 1), and four points with unit noise, so the posterior is known in closed form. The harness
must pass the correct fit and catch each planted fault, refuse a second scored run of a seed, resume an interrupted run
without fitting a case twice, and count as failed any fit that leaves out what the criteria rely on.
"""

import gzip
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest
import yaml

from crosscheck import sealed

# closed-form posteriors, exact rates and rank calibration; then the record keeping (git, sha256, the log, isolation)
statistical = pytest.mark.validates("crosscheck.sealed", roots=["mathematics", "statistics"], kind="reference")
standards = pytest.mark.validates("crosscheck.sealed", roots=["standards"], kind="reference")

N = 200  # cases per arm
SEED = 20261224
SIGNED = "A. Test 2026-01-01"
PRIOR = [statistics.NormalDist().inv_cdf((i + 1) / 100) for i in range(99)]

# The fit sees its two arguments and the data file. It prints 199 posterior quantiles. A "break" number in the data makes
# the case misbehave; TOY_VIRGIL names the file it says it imported virgil from.
FIT = """
import json, os, statistics, sys, time
path, case = sys.argv[1:]
data = json.load(open(path))
var = 1 / (1 + len(data["y"]) / data["sigma"] ** 2)
post = statistics.NormalDist(var * sum(data["y"]) / data["sigma"] ** 2, var ** 0.5)
draws = [post.inv_cdf((i + 1) / 200) for i in range(199)]
checks = {"fit": "pass"}
if os.environ.get("TOY_VIRGIL"):
    virgil = data.get("virgil", os.environ["TOY_VIRGIL"])
else:
    virgil = None
number = data.get("break")
if number == 0:
    sys.exit("boom")
if number == 1:
    draws[5] = float("nan")
if number == 3:
    checks["fit"] = "FAIL"
if number == 4:
    time.sleep(60)
if number == 5:
    print("warming up")  # chatter before the result is allowed
if number == 6:
    checks["fit"] = "warn"
if number == 7:
    draws = [0.5] * 199
if number == 8:
    draws = [draws[i % 10] for i in range(199)]
if number == 9:
    checks = {}
if number != 2:  # number 2 answers nothing
    print(json.dumps({"draws": {"mu": draws}, "virgil": virgil, "diagnostics": {"checks": checks}}))
"""


def criteria(n=N, **changes):
    bands = {"pull_spread": [0.8, 1.25], "pull_mean": 0.25, "coverage_68": [0.58, 0.78], "max_outlier_rate": 0.05}
    return {
        "family": "toy", "signed_by": None, "seed": SEED, "fit_timeout_s": 60, "draws": 99, "rank_bins": 20,
        "rank_tests": ["chi2_bins", "mean_rank", "coverage_68", "coverage_95"], "family_alpha": 0.01,
        "rate_alpha": 0.05, "max_failure_rate": 0.05, "max_flag_rate": 0.05, "required_checks": [], "faults": [],
        "parameters": {"mu": {"prior_std": 1.0, "max_width_ratio": 0.6}},
        "arms": {"matched": {"scored": n, "trial": n}, "realistic": {"scored": n, "trial": n, "bands": bands}},
        **changes,
    }


def simulate(rng, arm, path):
    mu = rng.normal()
    noise = 1.1 if arm == "realistic" else 1.0  # the realistic arm has more noise than the fit assumes
    path.write_text(json.dumps({"y": list(mu + noise * rng.normal(size=4)), "sigma": 1.0}))
    return {"mu": float(mu)}


def redraw(change):
    """A fault that replaces every case's draws of mu by ``change(draws)``."""
    def damage(results):
        for result in results.values():
            if "draws" in result:
                result["draws"]["mu"] = change(result["draws"]["mu"])
        return results

    return damage


def halve(draws):
    mean = statistics.fmean(draws)
    return [mean + 0.5 * (x - mean) for x in draws]


FAULTS = {
    "halved_errors": redraw(halve),
    "prior_as_posterior": redraw(lambda draws: PRIOR),
    "dropped_cases": lambda results: {case: r for case, r in results.items() if not case.endswith("7")},
    "biased": redraw(lambda draws: [x + 0.3 for x in draws]),
}


def set_up(folder, crit, name="toy"):
    """(criteria file, fit command) in ``folder``."""
    (folder / f"{name}.yml").write_text(yaml.safe_dump(crit, sort_keys=False))
    (folder / "fit.py").write_text(FIT)
    return folder / f"{name}.yml", [sys.executable, "-I", "-S", folder / "fit.py"]


def lines_of(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def write_lines(log, entries):
    log.write_text("".join(json.dumps(entry) + "\n" for entry in entries))


def without_cases(entries, dropped):
    return [e for e in entries if not (e["event"] == "case" and e["case"] in dropped)]


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """One trial run of the correct fit with the four faults, shared by the tests below (400 short fits)."""
    folder = tmp_path_factory.mktemp("toy")
    path, fit = set_up(folder, criteria(faults=list(FAULTS)))
    run_id = sealed.run(path, simulate, fit, folder / "run", folder / "log.jsonl", faults=FAULTS, root=folder)
    summary = sealed.score(path, folder / "run", folder / "log.jsonl", run_id, faults=FAULTS, root=folder,
                           out=folder / "summary.json")
    return folder, path, run_id, summary


def rescore(toy, log, **kwargs):
    folder, path, run_id, _ = toy
    return sealed.score(path, folder / "run", log, run_id, **{"faults": FAULTS, "root": folder, **kwargs})


@statistical
def test_correct_code_passes_and_the_run_is_a_trial(toy):
    folder, _, run_id, summary = toy
    assert summary["passed"], {arm: result["reasons"] for arm, result in summary["arms"].items()}
    assert summary["label"] == "trial under proposed criteria" and summary["criteria_commit"] is None
    assert summary["retried"] == {} and summary["never_fitted"] == 0
    for arm in summary["arms"].values():
        assert arm["n"] == N and arm["failed_cases"] == {} and arm["parameters"]["mu"]["width_ratio"] < 0.5
    assert len(summary["arms"]["matched"]["rank_p_values"]) == 4 and summary["arms"]["realistic"]["rank_p_values"] == {}
    assert json.loads((folder / "summary.json").read_text()) == summary
    start, *log = lines_of(folder / "log.jsonl")
    assert start["event"] == "start" and start["run_id"] == run_id
    assert [e["event"] for e in log] == ["attempt", "case"] * 2 * N  # each attempt is logged before its fit


@standards
def test_the_log_keeps_the_picked_draws_and_summaries_and_the_truths_are_saved_once(toy):
    folder = toy[0]
    start, _, first, *_ = lines_of(folder / "log.jsonl")
    assert len(first["result"]["draws"]["mu"]) == 99 and first["result"]["summary"]["mu"]["n"] == 199
    assert max(len(line) for line in (folder / "log.jsonl").read_text().splitlines()[1:]) < 5000
    content = (folder / "run" / "truth" / "truths.json.gz").read_bytes()
    assert sealed._sha(content) == start["truths_sha256"] and len(json.loads(gzip.decompress(content))) == 2 * N


@pytest.mark.parametrize("fault,arm,reason", [
    ("halved_errors", "matched", "mu:coverage_68: ranks not uniform"),
    ("halved_errors", "realistic", "mu: pull_spread outside its band"),
    ("prior_as_posterior", "matched", "mu: not sharper than the prior allows"),
    ("prior_as_posterior", "realistic", "mu: not sharper than the prior allows"),
    ("dropped_cases", "matched", "failures"),
    ("dropped_cases", "realistic", "failures"),
    ("biased", "matched", "mu:mean_rank: ranks not uniform"),
    ("biased", "realistic", "mu: pull_mean outside its band"),
])
@statistical
def test_a_planted_fault_is_caught_for_its_own_reason(toy, fault, arm, reason):
    found = toy[3]["faults"][fault]
    assert found["caught"] is True
    assert reason in found["reasons"][arm], found["reasons"]


@statistical
def test_a_prior_posterior_is_calibrated_and_only_the_sharpness_limit_sees_it(toy):
    reasons = toy[3]["faults"]["prior_as_posterior"]["reasons"]
    assert all(found == ["mu: not sharper than the prior allows"] for found in reasons.values()), reasons


@statistical
def test_a_fault_that_is_not_caught_fails_the_run(toy):
    summary = rescore(toy, toy[0] / "log.jsonl", faults={**FAULTS, "halved_errors": lambda results: results})
    assert all(arm["passed"] for arm in summary["arms"].values())
    assert summary["faults"]["halved_errors"]["caught"] is False and not summary["passed"]


@standards
def test_an_incomplete_run_is_scored_only_when_declared_abandoned(toy, tmp_path):
    dropped = [f"matched-{i:04d}" for i in range(30)]
    log = tmp_path / "log.jsonl"
    write_lines(log, without_cases(lines_of(toy[0] / "log.jsonl"), dropped))
    with pytest.raises(sealed.SealedError, match="30 cases have no result"):
        rescore(toy, log)
    sealed.abandon(log, toy[2], "the machine was lost")
    summary = rescore(toy, log)
    matched = summary["arms"]["matched"]
    assert not summary["passed"] and matched["n"] == N and sorted(matched["failed_cases"]) == dropped
    assert matched["rates"]["failures"]["count"] == 30 and "failures" in matched["reasons"]
    assert summary["label"].endswith("abandoned") and summary["never_fitted"] == 30
    # a fault is not "caught" by a run that fails without it
    assert all(found["caught"] is None for found in summary["faults"].values())
    with pytest.raises(sealed.SealedError, match="abandoned"):
        sealed.resume(toy[1], simulate, toy[0] / "run", log, toy[2], root=toy[0])


@standards
def test_an_abandoned_run_never_passes_even_if_little_is_missing(toy, tmp_path):
    log = tmp_path / "log.jsonl"
    write_lines(log, without_cases(lines_of(toy[0] / "log.jsonl"), ["matched-0001"]))
    sealed.abandon(log, toy[2], "one case short")
    summary = rescore(toy, log)
    assert all(arm["passed"] for arm in summary["arms"].values()) and summary["passed"] is False


@standards
def test_an_interrupted_run_resumes_only_the_cases_without_a_result(tmp_path, monkeypatch):
    path, fit = set_up(tmp_path, criteria(n=4))
    log, real, fits = tmp_path / "log.jsonl", subprocess.Popen, []

    def dies_in_the_third_fit(argv, *args, **kwargs):  # the harness also starts git, which goes through
        if [str(a) for a in argv[: len(fit)]] == [str(a) for a in fit]:
            fits.append(argv)
            if len(fits) == 3:
                raise KeyboardInterrupt
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", dies_in_the_third_fit)
    with pytest.raises(KeyboardInterrupt):
        sealed.run(path, simulate, fit, tmp_path / "run", log, root=tmp_path)
    monkeypatch.setattr(subprocess, "Popen", real)
    run_id = lines_of(log)[0]["run_id"]
    with log.open("a") as f:
        f.write('{"event": "case", "run_')  # a line torn by the crash
    with pytest.raises(sealed.SealedError, match="6 cases have no result"):
        sealed.score(path, tmp_path / "run", log, run_id, root=tmp_path)
    sealed.resume(path, simulate, tmp_path / "run", log, run_id, root=tmp_path)
    done = [e["case"] for e in lines_of(log) if e["event"] == "case"]  # every line reads again
    assert len(done) == len(set(done)) == 8
    summary = sealed.score(path, tmp_path / "run", log, run_id, root=tmp_path)
    assert summary["retried"] == {"matched-0002": 2} and summary["never_fitted"] == 0


@pytest.mark.parametrize("what,match", [
    ("criteria", "other criteria"), ("command", "not the one the run started with"), ("data", "changed after"),
    ("truths", "the truths are not those"),
])
@standards
def test_resume_refuses_anything_that_changed(tmp_path, what, match):
    path, fit = set_up(tmp_path, criteria(n=2))
    log = tmp_path / "log.jsonl"
    run_id = sealed.run(path, simulate, fit, tmp_path / "run", log, root=tmp_path)
    write_lines(log, without_cases(lines_of(log), ["matched-0001"]))
    if what == "criteria":
        path.write_text(yaml.safe_dump(criteria(n=2, family_alpha=0.02), sort_keys=False))
    if what == "command":
        (tmp_path / "fit.py").write_text(FIT + "\n# edited")
    if what == "data":
        (tmp_path / "run" / "data" / "matched-0000.json").write_text("{}")
    if what == "truths":
        (tmp_path / "run" / "truth" / "truths.json.gz").write_bytes(gzip.compress(b"{}"))
    with pytest.raises(sealed.SealedError, match=match):
        sealed.resume(path, simulate, tmp_path / "run", log, run_id, root=tmp_path)
    assert len(lines_of(log)) == 1 + 2 * 4 - 1  # nothing was fitted
    with pytest.raises(sealed.SealedError, match=match if what != "command" else "no result"):
        sealed.score(path, tmp_path / "run", log, run_id, root=tmp_path)  # a trial too


@pytest.mark.parametrize("what", ["fit command", "data"])
@standards
def test_a_log_line_that_does_not_match_its_hashes_is_refused(toy, tmp_path, what):
    entries = lines_of(toy[0] / "log.jsonl")
    entries[2]["command_sha256" if what == "fit command" else "data_sha256"] = "0" * 64
    write_lines(tmp_path / "log.jsonl", entries)
    with pytest.raises(sealed.SealedError, match=what):
        rescore(toy, tmp_path / "log.jsonl")


@standards
def test_a_case_logged_twice_is_refused(toy, tmp_path):
    entries = lines_of(toy[0] / "log.jsonl")
    write_lines(tmp_path / "log.jsonl", [*entries, entries[2]])
    with pytest.raises(sealed.SealedError, match="logged twice"):
        rescore(toy, tmp_path / "log.jsonl")


@standards
def test_an_earlier_run_folder_is_never_overwritten(toy):
    folder, path, *_ = toy
    with pytest.raises(FileExistsError):
        sealed.run(path, simulate, [sys.executable, folder / "fit.py"], folder / "run", folder / "log.jsonl",
                   faults=FAULTS, root=folder)


def breaking_simulator():
    """``simulate`` that numbers the cases of each arm in the data, for the fit to break on."""
    seen = {}

    def breaking(rng, arm, path):
        truth = simulate(rng, arm, path)
        seen[arm] = seen.get(arm, -1) + 1
        path.write_text(json.dumps({**json.loads(path.read_text()), "break": seen[arm]}))
        return truth

    return breaking


@standards
def test_a_fit_that_leaves_out_what_the_criteria_rely_on_is_a_failed_fit(tmp_path):
    path, fit = set_up(tmp_path, criteria(n=10, fit_timeout_s=5, required_checks=["fit"], flag_warnings=["fit"]))
    run_id = sealed.run(path, breaking_simulator(), fit, tmp_path / "run", tmp_path / "log.jsonl", root=tmp_path)
    summary = sealed.score(path, tmp_path / "run", tmp_path / "log.jsonl", run_id, root=tmp_path)
    why = {0: "boom", 1: "different finite draws", 2: "IndexError", 3: "pass, warn or fail",
           4: "timeout: no answer within 5 s", 7: "different finite draws", 8: "different finite draws",
           9: "required checks absent"}
    for name, arm in summary["arms"].items():
        failed = {int(case.split("-")[1]): reason for case, reason in arm["failed_cases"].items()}
        assert sorted(failed) == sorted(why) and arm["n"] == 10, failed
        assert all(part in failed[case] for case, part in why.items()), failed
        assert arm["timeouts"] == [f"{name}-0004"] and arm["warnings"] == {"fit": 1}
        assert arm["rates"]["failures"]["count"] == 8 and arm["rates"]["flags"]["count"] == 1 and not arm["passed"]


@standards
def test_a_timeout_takes_what_the_fit_started_with_it(tmp_path):
    (tmp_path / "data.json").write_text("{}")
    start = time.time()
    fitted = sealed._fit(["/bin/sh", "-c", "sleep 9; echo x"], tmp_path / "data.json", ".json", 1)
    assert fitted["result"]["timeout"] and time.time() - start < 5


@pytest.mark.parametrize("key,value,why", [
    ("fit_timeout_s", None, "fit_timeout_s"), ("fit_timeout_s", 0, "fit_timeout_s"),
    ("fit_timeout_s", "30 min", "fit_timeout_s"), ("required_checks", None, "required_checks"),
    ("flag_warnings", ["grid_edge"], "a fit could leave them out"),
    ("convergence", {"max_r_hat": 1.05, "min_ess": 100}, "max_divergence_fraction"),
])
@standards
def test_criteria_that_leave_a_rule_open_are_refused(tmp_path, key, value, why):
    path, fit = set_up(tmp_path, criteria(n=2, **{key: value}))
    with pytest.raises(sealed.SealedError, match=why):
        sealed.run(path, simulate, fit, tmp_path / "run", tmp_path / "log.jsonl", root=tmp_path)


@pytest.mark.parametrize("arm,why", [
    ({"max_wrong_unflagged_rate": 0.05}, "no wrong_if"),
    ({"wrong_if": [{"parameters": ["mu"]}]}, "a wrong_if rule is"),
    ({"score": "rates", "max_flag_rate": None}, "rates need max_flag_rate"),
    ({"ranks_on": "unflagged cases"}, "ranks_on is all or unflagged"),
    ({"ranks_on": "unflagged"}, "needs min_unflagged"),
    ({"false_detection": {"parameter": "mu", "below": 0, "check": "fit"}}, "reported_only"),
    ({"false_detection": {"parameter": "mu", "below": 0, "check": "x", "reported_only": True}}, "not required"),
    ({"parameters": ["nu"]}, "do not define"),
    ({"score": "pulls"}, "need bands"),
])
@standards
def test_an_arm_with_a_limit_but_not_what_it_needs_is_refused(tmp_path, arm, why):
    path, fit = set_up(tmp_path, criteria(n=2, required_checks=["fit"],
                                          arms={"a": {"scored": 2, "trial": 2, **arm}}))
    with pytest.raises(sealed.SealedError, match=why):
        sealed.run(path, simulate, fit, tmp_path / "run", tmp_path / "log.jsonl", root=tmp_path)


@pytest.mark.parametrize("where", ["argument", "relative", "environment", "symlink"])
@standards
def test_a_truth_path_never_reaches_a_fit(tmp_path, monkeypatch, where):
    path, fit = set_up(tmp_path, criteria(n=2))
    truth = tmp_path / "run" / "truth" / "truths.json.gz"
    if where == "environment":
        monkeypatch.setenv("TOY_ANSWERS", str(truth))
    elif where == "symlink":
        (tmp_path / "alias").symlink_to(tmp_path)
        monkeypatch.setenv("TOY_WORK", str(tmp_path / "alias" / "run"))
    else:
        fit = [*fit, f"--truth={truth}" if where == "argument" else "../truth/truths.json.gz"]
    with pytest.raises(sealed.SealedError, match="truth"):
        sealed.run(path, simulate, fit, tmp_path / "run", tmp_path / "log.jsonl", root=tmp_path)
    assert not (tmp_path / "run").exists() and not (tmp_path / "log.jsonl").exists()


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def new_repo(path):
    """An empty repository that commits without the machine's identity, hooks or signing."""
    path.mkdir()
    git(path, "init", "-q")
    for key, value in (("user.name", "t"), ("user.email", "t@example.com"), ("commit.gpgsign", "false"),
                       ("core.hooksPath", str(path / ".git" / "hooks"))):
        git(path, "config", key, value)
    return path


def commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", "change")


def remote(repo, *, pushes=True):
    """A bare repository as ``origin``; with ``pushes``, every commit goes there as it is made."""
    bare = repo.with_name(repo.name + "-origin.git")
    git(repo.parent, "init", "-q", "--bare", bare.name)
    git(repo, "remote", "add", "origin", str(bare))
    if pushes:
        hook = repo / ".git" / "hooks" / "post-commit"
        hook.write_text("#!/bin/sh\ngit push -q -f origin HEAD\n")
        hook.chmod(0o755)


@standards
def test_a_seed_is_scored_once_and_the_ledger_is_committed_first(tmp_path, monkeypatch):
    repo, virgil = new_repo(tmp_path / "repo"), new_repo(tmp_path / "virgil")
    (virgil / "virgil.py").write_text("")  # stands for the virgil checkout the fit imports
    commit(virgil)
    remote(repo)
    monkeypatch.setenv("TOY_VIRGIL", str(virgil / "virgil.py"))
    signed = criteria(n=3, signed_by=SIGNED)
    path, fit = set_up(repo, criteria(n=3))
    ledger, hook = repo / "design" / "e2e" / "ledger.jsonl", repo / ".git" / "hooks" / "pre-commit"
    log = tmp_path / "log.jsonl"

    def scored(name, criteria_file=path, log=log):
        return sealed.run(criteria_file, simulate, fit, tmp_path / name, log, mode="scored", root=repo)

    def score(name, run_id, log=log):
        return sealed.score(path, tmp_path / name, log, run_id, root=repo)

    def change(crit=None):
        if crit:
            path.write_text(yaml.safe_dump(crit, sort_keys=False))
        commit(repo)

    change()
    with pytest.raises(sealed.SealedError, match="not signed"):
        scored("unsigned")
    path.write_text(yaml.safe_dump(signed, sort_keys=False))
    with pytest.raises(SystemExit, match="uncommitted changes"):
        scored("uncommitted")
    change(signed)
    monkeypatch.delenv("TOY_VIRGIL")
    with pytest.raises(sealed.SealedError, match="unmodified virgil"):
        scored("no_virgil")
    monkeypatch.setenv("TOY_VIRGIL", str(virgil / "virgil.py"))
    (virgil / "virgil.py").write_text("edited")
    with pytest.raises(SystemExit, match="unmodified"):
        scored("dirty_virgil")
    (virgil / "virgil.py").write_text("")
    hook.write_text(f"#!/bin/sh\ncp '{log}' '{tmp_path / 'seen'}'\nexit 1\n")  # the log, as the ledger is committed
    hook.chmod(0o755)
    with pytest.raises(sealed.SealedError, match="could not be committed"):
        scored("refused_commit")
    assert not ledger.exists() and git(repo, "status", "--porcelain") == ""
    assert [entry["event"] for entry in lines_of(tmp_path / "seen")] == ["start"]  # logged first
    hook.unlink()
    log.unlink()
    (tmp_path / "shut").mkdir(mode=0o500)
    with pytest.raises(PermissionError):
        scored("unwritable", log=tmp_path / "shut" / "log.jsonl")
    assert not ledger.exists()  # the seed is not spent

    before = git(repo, "rev-parse", "HEAD")
    run_id = scored("first")
    assert git(repo, "status", "--porcelain") == "" and git(repo, "rev-parse", "HEAD~1") == before
    assert json.loads(ledger.read_text())["run_id"] == run_id
    summary = score("first", run_id)
    assert summary["label"] == "scored" and summary["harness_commit"] == before
    assert summary["virgil"]["commit"] == git(virgil, "rev-parse", "HEAD")
    assert summary["scoring_commit"] == git(repo, "rev-parse", "HEAD")

    refused = dict(match="made once")
    with pytest.raises(sealed.SealedError, **refused):
        scored("second", log=tmp_path / "another.jsonl")
    shutil.copy(path, repo / "renamed.yml")
    change()
    with pytest.raises(sealed.SealedError, **refused):
        scored("renamed", criteria_file=repo / "renamed.yml", log=tmp_path / "another.jsonl")
    ledger.unlink()
    with pytest.raises(sealed.SealedError, match="uncommitted changes"):
        scored("deleted", log=tmp_path / "another.jsonl")
    change()  # the history of the ledger still lists the run
    with pytest.raises(sealed.SealedError, **refused):
        scored("deleted_and_committed", log=tmp_path / "another.jsonl")
    git(repo, "reset", "-q", "--hard", before)  # so does the reflog, once the commit is thrown away
    with pytest.raises(sealed.SealedError, **refused):
        scored("reset", log=tmp_path / "another.jsonl")

    (repo / "fit.py").write_text(FIT + "\n# edited")
    with pytest.raises(sealed.SealedError, match="unmodified harness"):
        score("first", run_id)
    change(criteria(n=3, signed_by=SIGNED, family_alpha=0.02))
    with pytest.raises(sealed.SealedError, match="other criteria"):
        score("first", run_id)
    change(criteria(n=3, signed_by=SIGNED, seed=SEED + 1))
    other = tmp_path / "other.jsonl"
    later = score("new_seed", scored("new_seed", log=other), log=other)
    assert later["label"] == "scored, repeated family, criteria changed after a scored run"
    assert later["repeated_family"] == [run_id]


@pytest.mark.parametrize("what,match", [("harness", "not the one the run started with"), ("virgil", "another virgil"),
                                        (None, None)])
@standards
def test_a_scored_run_resumes_only_with_the_same_harness_and_virgil(tmp_path, monkeypatch, what, match):
    repo, virgil = new_repo(tmp_path / "repo"), new_repo(tmp_path / "virgil")
    (virgil / "virgil.py").write_text("")
    commit(virgil)
    remote(repo)
    monkeypatch.setenv("TOY_VIRGIL", str(virgil / "virgil.py"))
    path, fit = set_up(repo, criteria(n=3, signed_by=SIGNED))
    commit(repo)
    log = tmp_path / "log.jsonl"
    run_id = sealed.run(path, simulate, fit, tmp_path / "run", log, mode="scored", root=repo)
    write_lines(log, without_cases(lines_of(log), ["realistic-0002"]))
    if what == "harness":
        (repo / "src").mkdir()
        (repo / "src" / "more.py").write_text("")
        commit(repo)
    if what == "virgil":
        commit(virgil)
    if what:
        with pytest.raises(sealed.SealedError, match=match):
            sealed.resume(path, simulate, tmp_path / "run", log, run_id, root=repo)
    else:
        sealed.resume(path, simulate, tmp_path / "run", log, run_id, root=repo)
        summary = sealed.score(path, tmp_path / "run", log, run_id, root=repo)
        assert summary["never_fitted"] == 0 and summary["retried"] == {"realistic-0002": 2}


@pytest.mark.parametrize("value,signed", [
    ("A. Test 2026-01-01", True), ("A. Test", False), ("2026-01-01", False), ("A. Test 2026-13-01", False),
    ("A. Test 2999-01-01", False), (None, False), (True, False),
])
@standards
def test_a_signature_is_a_name_and_a_date(value, signed):
    assert sealed._signed(value) is signed


# Looks for the truth from where it runs: its own folder, and everything below the temporary root it was given.
SPY = """
import json, os, sys
path, case = sys.argv[1:]
found = [f for _, _, files in os.walk(os.environ["TOY_ROOT"]) for f in files if "truth" in f]
here, above = os.getcwd(), []
while here.startswith(os.environ["TOY_ROOT"]) and here != os.environ["TOY_ROOT"]:
    above.append(sorted(os.listdir(here)))
    here = os.path.dirname(here)
told = " ".join([path, case, *os.environ.values(), *os.environ])
print(json.dumps({"draws": {"mu": [i / 99 for i in range(99)]},
                  "diagnostics": {"found": found, "listed": above, "told": "%d" in told or "toy_run" in told}}))
""" % SEED


@standards
def test_a_fit_is_given_no_way_to_the_truth_or_the_seed(tmp_path, monkeypatch):
    root = (tmp_path / "tmp").resolve()
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    monkeypatch.setenv("TOY_ROOT", str(root))
    path, _ = set_up(tmp_path, criteria(n=3))
    (tmp_path / "spy.py").write_text(SPY)
    sealed.run(path, simulate, [sys.executable, "-I", "-S", tmp_path / "spy.py"], tmp_path / "toy_run",
               tmp_path / "log.jsonl", root=tmp_path)
    for entry in lines_of(tmp_path / "log.jsonl"):
        if entry["event"] == "case":
            assert entry["result"]["diagnostics"] == {"found": [], "listed": [["data.json"]], "told": False}


@standards
def test_data_that_hold_the_seed_are_refused(tmp_path):
    path, fit = set_up(tmp_path, criteria(n=2))

    def leaking(rng, arm, data):
        data.write_text(json.dumps({"seed": SEED}))
        return {"mu": 0.0}

    with pytest.raises(sealed.SealedError, match="hold the seed"):
        sealed.run(path, leaking, fit, tmp_path / "run", tmp_path / "log.jsonl", root=tmp_path)
    assert not (tmp_path / "log.jsonl").exists()


@standards
def test_two_versions_of_virgil_in_one_run_are_refused(tmp_path, monkeypatch):
    path, fit = set_up(tmp_path, criteria(n=2))
    monkeypatch.setenv("TOY_VIRGIL", str(tmp_path / "one.py"))

    def two(rng, arm, data):
        truth = simulate(rng, arm, data)
        if arm == "realistic":
            data.write_text(json.dumps({**json.loads(data.read_text()), "virgil": str(tmp_path / "two.py")}))
        return truth

    run_id = sealed.run(path, two, fit, tmp_path / "run", tmp_path / "log.jsonl", root=tmp_path)
    with pytest.raises(sealed.SealedError, match="more than one virgil"):
        sealed.score(path, tmp_path / "run", tmp_path / "log.jsonl", run_id, root=tmp_path)


def rated(edit=None, n=40, **arm):
    """One arm of ``n`` cases with exact posteriors of width 1 about the truth, scored after ``edit`` changes them."""
    crit = criteria(n=n, convergence={"max_r_hat": 1.05, "min_ess": 100, "max_divergence_fraction": 0.01},
                    flag_warnings=["detection"],
                    required_checks=["detection"], max_failure_rate=0.1, max_flag_rate=1.0)  # 0 of 40: below 0.08
    crit["parameters"] = {name: {"prior_std": 10.0, "max_width_ratio": 0.5} for name in ("x", "flux")}
    spec = {"scored": n, "trial": n, "score": "rates", "parameters": ["x"], **arm}
    crit["arms"] = {"a": spec}
    ids = [f"a-{i:04d}" for i in range(n)]
    truths = {case: {"x": 0.0, "flux": float(i % 4), "size": 2.0} for i, case in enumerate(ids)}
    results = {case: {"draws": {"x": PRIOR}, "size": 2.0, "diagnostics": {
        "r_hat": {"x": 1.0}, "ess": {"x": 500}, "divergence_fraction": 0.01,
        "checks": {"detection": "warn" if truths[case]["flux"] == 0 else "pass"}}} for case in ids}
    if edit:
        edit(ids, results)
    return sealed._score_arm(crit, spec, ids, truths, results)


def every(count, change):
    def edit(ids, results):
        for case in ids[1:4 * count:4]:  # cases with a companion
            change(results[case])

    return edit


@pytest.mark.parametrize("rule,change", [
    ({"parameters": ["x"], "beyond": 1.0}, lambda r: r.update(draws={"x": [v + 3 for v in PRIOR]})),
    ({"result": "size", "beyond_relative": 0.1}, lambda r: r.update(size=2.3)),
])
@statistical
def test_wrong_and_unflagged_answers_are_limited(rule, change):
    limit = {"wrong_if": [rule], "max_wrong_unflagged_rate": 0.1}
    assert rated(**limit)["reasons"] == []
    found = rated(every(8, change), **limit)
    assert found["rates"]["wrong_unflagged"]["count"] == 8 and found["reasons"] == ["wrong_unflagged"]


@standards
def test_a_result_without_the_value_a_rule_reads_is_a_failed_fit():
    limit = {"wrong_if": [{"result": "size", "beyond_relative": 0.1}], "max_wrong_unflagged_rate": 0.1}
    found = rated(every(6, lambda r: r.pop("size")), **limit)
    assert len(found["failed_cases"]) == 6 and "failures" in found["reasons"]


@pytest.mark.parametrize("change", [
    lambda r: r["diagnostics"].update(r_hat={"x": 1.4}), lambda r: r["diagnostics"].pop("r_hat"),
    lambda r: r["diagnostics"].update(ess={"x": 5}), lambda r: r["diagnostics"].update(checks={}),
    lambda r: r["diagnostics"].update(checks={"detection": "ok"}), lambda r: r.pop("diagnostics"),
    lambda r: r["diagnostics"].update(divergence_fraction=0.011), lambda r: r["diagnostics"].pop("divergence_fraction"),
    lambda r: r["diagnostics"].update(divergence_fraction=float("nan")),
])
@standards
def test_missing_or_bad_diagnostics_fail_the_case(change):
    found = rated(every(6, change))
    assert len(found["failed_cases"]) == 6 and "failures" in found["reasons"]


@statistical
def test_false_detections_are_counted_from_the_checks_and_reported_without_a_verdict():
    rule = {"parameter": "flux", "below": 0.5, "check": "detection", "status": "pass"}

    def claim(ids, results):
        for result in results.values():
            result["diagnostics"]["checks"] = {"detection": "pass"}

    reported = rated(claim, false_detection={**rule, "reported_only": True})
    assert reported["reasons"] == []
    assert reported["rates"]["false_detections"] == {"count": 10, "n": 10, "passed": None}


@statistical
def test_flags_are_limited():
    honest = rated(max_flag_rate=0.5)
    assert honest["rates"]["flags"]["count"] == 10 and honest["warnings"] == {"detection": 10} and honest["reasons"] == []
    assert rated(max_flag_rate=0.3)["reasons"] == ["flags"]


@statistical
def test_a_few_wide_cases_fail_though_the_median_width_passes():
    widen = every(8, lambda r: r.update(draws={"x": [8 * v for v in PRIOR]}))
    assert rated(widen, score="ranks")["parameters"]["x"]["width_ratio"] < 0.5
    assert rated(max_wide_rate=0.1)["reasons"] == []
    found = rated(widen, max_wide_rate=0.1)
    assert found["rates"]["wide"]["count"] == 8 and found["rates"]["wide"]["n"] == 30 and found["reasons"] == ["wide"]


@statistical
def test_a_rate_of_no_cases_does_not_pass_a_limit():
    """Clopper-Pearson with n = 0 is the whole interval 0 to 1."""
    empty = sealed._rate(0, 0, 0.05, 0.05)
    assert empty["passed"] is False and empty["interval"] == [0.0, 1.0]
    assert sealed._rate(0, 0, None, 0.05)["passed"] is True  # no limit, nothing to fail

    def flag_all(ids, results):
        for result in results.values():
            result["diagnostics"]["checks"] = {"detection": "fail"}

    assert "wide" in rated(flag_all, max_wide_rate=0.1)["reasons"]  # nothing unflagged is left to be narrow


@statistical
def test_ranks_on_unflagged_cases_need_enough_of_them():
    def flag_all(ids, results):
        for result in results.values():
            result["diagnostics"]["checks"] = {"detection": "fail"}

    rule = {"score": "ranks", "ranks_on": "unflagged", "min_unflagged": 20}
    assert rated(**rule)["parameters"]["x"]["n"] == 30
    found = rated(flag_all, **rule)
    assert "too few unflagged cases" in found["reasons"] and "nothing to score" in found["reasons"]


@statistical
def test_an_arm_scores_its_own_parameters_and_a_rates_arm_tests_no_error_bars():
    def widen(ids, results):
        for result in results.values():
            result["draws"] = {"x": [30 * v for v in PRIOR], "flux": PRIOR}

    rates_only = rated(widen)
    assert list(rates_only["parameters"]) == ["x"] and rates_only["rank_p_values"] == {} and rates_only["reasons"] == []
    assert rates_only["reported_only"]["flux"]["n"] == 40  # given, not scored
    assert rated(widen, score="ranks")["reasons"] == ["x: not sharper than the prior allows"]


@statistical
def test_fits_that_share_one_sampler_seed_do_not_share_their_monte_carlo_error():
    """The pipelines sample every case with seed 0: the posterior draws of a case are its mean plus its width times
    the same numbers. Correct code must then fail about as rarely as alpha says. 300 campaigns of 190 cases, each with
    its own shared numbers; scoring evenly spaced draws of the same pools fails far more often."""
    crit, campaigns, n = {"draws": 99, "parameters": {"x": {}}, "arms": {}}, 300, 190
    rank = sealed._rank_test()
    spaced = np.linspace(0, 3999, 99).round().astype(int)
    failed = {"random": 0, "spaced": 0}
    for campaign in range(campaigns):
        rng = np.random.default_rng([SEED, campaign])
        shared = rng.standard_normal(4000)
        truths = rng.standard_normal(n)
        means = (truths + rng.standard_normal(n)) / 2  # one datum of unit noise, prior N(0, 1)
        ranks = {"random": [], "spaced": []}
        for case, (truth, mean) in enumerate(zip(truths, means)):
            draws = mean + 0.5 ** 0.5 * shared
            kept = sealed._thin({"draws": {"x": draws}}, ["x"], crit, [SEED, sealed.THINNING, 0, case])
            ranks["random"].append((np.array(kept["draws"]["x"]) < truth).sum())
            ranks["spaced"].append((draws[spaced] < truth).sum())
        for how, found in ranks.items():
            p_values = rank(np.array(found), 99, 20, ["mean_rank", "coverage_68"])
            failed[how] += bool(sealed.holm(p_values, 2, 0.01))
    assert failed["random"] / campaigns <= 0.03 and failed["spaced"] / campaigns >= 0.08, failed


@standards
def test_trial_cases_share_no_seed_with_scored_cases():
    crit = criteria()
    trial, scored = ({tuple(key) for _, _, key in sealed.cases(crit, mode)} for mode in ("trial", "scored"))
    assert len(trial) == len(scored) == 2 * N and not trial & scored


@standards
def test_the_faults_are_the_ones_listed_and_at_most_five(tmp_path):
    names = [f"f{i}" for i in range(6)]
    path, fit = set_up(tmp_path, criteria(n=2, faults=names))
    for faults in ({name: dict for name in names}, {}):
        with pytest.raises(sealed.SealedError, match="plant the faults"):
            sealed.run(path, simulate, fit, tmp_path / "run", tmp_path / "log.jsonl", faults=faults, root=tmp_path)


@statistical
def test_a_rehearsal_passes_a_perfect_fit_and_catches_each_planted_fault(tmp_path):
    faults = {name: FAULTS[name] for name in ("halved_errors", "prior_as_posterior", "dropped_cases")}
    path, _ = set_up(tmp_path, criteria(faults=list(faults), fit_timeout_s=None))  # no fit is run
    found = sealed.rehearse(path, simulate, 777777, faults=faults, root=tmp_path)
    assert found["passed"], found
    assert all(fault["caught"] is True for fault in found["faults"].values())
    nothing = sealed.rehearse(path, simulate, 777777, faults={**faults, "halved_errors": lambda r: r}, root=tmp_path)
    assert not nothing["passed"] and nothing["faults"]["halved_errors"]["caught"] is False
    with pytest.raises(sealed.SealedError, match="never a registered one"):
        sealed.rehearse(path, simulate, SEED, faults=faults, root=tmp_path)


@standards
def test_one_resume_at_a_time_holds_a_log(tmp_path, monkeypatch):
    path, fit = set_up(tmp_path, criteria(n=2))
    log, real, refused = tmp_path / "log.jsonl", subprocess.Popen, []
    run_id = sealed.run(path, simulate, fit, tmp_path / "run", log, root=tmp_path)
    write_lines(log, without_cases(lines_of(log), ["matched-0000", "matched-0001"]))

    def a_second_resume_during_the_first(argv, *args, **kwargs):
        if [str(a) for a in argv[: len(fit)]] == [str(a) for a in fit] and not refused:
            with pytest.raises(sealed.SealedError, match="another run or resume") as found:
                sealed.resume(path, simulate, tmp_path / "run", log, run_id, root=tmp_path)
            with pytest.raises(sealed.SealedError, match="another run or resume"):
                sealed.abandon(log, run_id, "while it is still fitting")
            refused.append(found)
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", a_second_resume_during_the_first)
    sealed.resume(path, simulate, tmp_path / "run", log, run_id, root=tmp_path)
    assert refused
    assert sealed.score(path, tmp_path / "run", log, run_id, root=tmp_path)["never_fitted"] == 0  # no case twice


@pytest.mark.parametrize("what", ["command", "data"])
@standards
def test_no_case_is_attempted_once_the_command_or_the_data_change(tmp_path, monkeypatch, what):
    path, fit = set_up(tmp_path, criteria(n=2))
    log, real = tmp_path / "log.jsonl", subprocess.Popen

    def changed_during_the_first_fit(argv, *args, **kwargs):
        if [str(a) for a in argv[: len(fit)]] == [str(a) for a in fit]:
            changed = tmp_path / "fit.py" if what == "command" else tmp_path / "run" / "data" / "matched-0001.json"
            changed.write_text(changed.read_text() + " ")
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", changed_during_the_first_fit)
    with pytest.raises(sealed.SealedError, match="changed during the run"):
        sealed.run(path, simulate, fit, tmp_path / "run", log, root=tmp_path)
    assert [entry["case"] for entry in lines_of(log) if entry["event"] == "attempt"] == ["matched-0000"]


@standards
def test_a_run_is_not_scored_by_another_harness(tmp_path):
    repo = new_repo(tmp_path / "repo")
    (repo / "src").mkdir()
    (repo / "src" / "one.py").write_text("")
    path, fit = set_up(repo, criteria(n=2))
    commit(repo)
    log = tmp_path / "log.jsonl"
    run_id = sealed.run(path, simulate, fit, tmp_path / "run", log, root=repo)
    sealed.score(path, tmp_path / "run", log, run_id, root=repo)
    (repo / "src" / "one.py").write_text("# committed after the fits")
    commit(repo)
    with pytest.raises(sealed.SealedError, match="not the one the run started with"):
        sealed.score(path, tmp_path / "run", log, run_id, root=repo)


@standards
def test_no_scored_fit_starts_before_the_ledger_entry_is_on_a_remote_branch(tmp_path, monkeypatch):
    repo, virgil = new_repo(tmp_path / "repo"), new_repo(tmp_path / "virgil")
    (virgil / "virgil.py").write_text("")
    commit(virgil)
    monkeypatch.setenv("TOY_VIRGIL", str(virgil / "virgil.py"))
    path, fit = set_up(repo, criteria(n=2, signed_by=SIGNED))
    commit(repo)
    remote(repo, pushes=False)
    log = tmp_path / "log.jsonl"
    with pytest.raises(sealed.SealedError, match="no remote branch"):
        sealed.run(path, simulate, fit, tmp_path / "run", log, mode="scored", root=repo)
    run_id = lines_of(log)[0]["run_id"]
    assert [entry["event"] for entry in lines_of(log)] == ["start"]
    with pytest.raises(sealed.SealedError, match="no remote branch"):
        sealed.resume(path, simulate, tmp_path / "run", log, run_id, root=repo)
    git(repo, "push", "-q", "origin", "HEAD")
    sealed.resume(path, simulate, tmp_path / "run", log, run_id, root=repo)
    assert sealed.score(path, tmp_path / "run", log, run_id, root=repo)["never_fitted"] == 0
