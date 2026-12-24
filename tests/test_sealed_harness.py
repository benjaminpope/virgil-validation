"""The sealed end-to-end harness (crosscheck.sealed) on a toy Gaussian problem, without virgil.

One parameter, mu ~ N(0, 1), and four points with unit noise, so the posterior is known in closed form. The harness
must pass the correct fit and catch: error bars halved, a posterior equal to the prior, failures dropped, biased
data, a truth path handed to a fit, and a scored run of criteria that are not signed.
"""

import json
import os
import statistics
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import yaml

from crosscheck import sealed

pytestmark = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")

N = 200  # cases per arm
SEED = 20261224
SIGNED = "A. Test 2026-01-01"
PRIOR = [statistics.NormalDist().inv_cdf((i + 1) / 100) for i in range(99)]

# The fit sees its two arguments and the data file. It prints 99 posterior quantiles. A "break" number in the data makes
# the case crash, hang, give no number or answer nothing; TOY_VIRGIL names the file it says it imported virgil from.
FIT = """
import json, os, statistics, sys, time
path, case = sys.argv[1:]
data = json.load(open(path))
var = 1 / (1 + len(data["y"]) / data["sigma"] ** 2)
post = statistics.NormalDist(var * sum(data["y"]) / data["sigma"] ** 2, var ** 0.5)
result = {"draws": {"mu": [post.inv_cdf((i + 1) / 100) for i in range(99)]}, "converged": True}
if os.environ.get("TOY_VIRGIL"):
    result["virgil"] = data.get("virgil", os.environ["TOY_VIRGIL"])
if "break" in data:
    number = data["break"]
    if number == 0:
        sys.exit("boom")
    if number == 1:
        result["draws"]["mu"][5] = float("nan")
    if number == 2:
        result = None
    if number == 3:
        result["converged"] = False
    if number == 4:
        time.sleep(60)
    if number == 5:
        print("warming up")  # chatter before the result is allowed
    if number == 6:
        result["flags"] = ["odd"]
if result is not None:
    print(json.dumps(result))
"""


def criteria(n=N, **changes):
    bands = {"pull_spread": [0.8, 1.25], "pull_mean": 0.25, "coverage_68": [0.58, 0.78], "max_outlier_rate": 0.05}
    return {
        "family": "toy", "signed_by": None, "seed": SEED, "fit_timeout_s": 60, "draws": 99, "rank_bins": 20,
        "rank_tests": ["chi2_bins", "mean_rank", "coverage_68", "coverage_95"], "family_alpha": 0.01,
        "rate_alpha": 0.05, "max_failure_rate": 0.05, "max_flag_rate": 0.05, "faults": [],
        "parameters": {"mu": {"prior_std": 1.0, "max_width_ratio": 0.6}},
        "arms": {"matched": {"scored": n, "trial": n}, "realistic": {"scored": n, "trial": n, "bands": bands}},
        **changes,
    }


def simulate(rng, arm, path):
    mu = rng.normal()
    noise = 1.1 if arm == "realistic" else 1.0  # the realistic arm has more noise than the fit assumes
    path.write_text(json.dumps({"y": list(mu + noise * rng.normal(size=4)), "sigma": 1.0}))
    return {"mu": float(mu)}


def shift(path):
    data = json.loads(path.read_text())
    path.write_text(json.dumps({**data, "y": [y + 0.5 for y in data["y"]]}))


def redraw(change):
    """An output fault that replaces every case's draws of mu by ``change(draws)``."""
    def damage(results):
        for result in results.values():
            result["draws"]["mu"] = change(result["draws"]["mu"])
        return results

    return damage


def halve(draws):
    mean = statistics.fmean(draws)
    return [mean + 0.5 * (x - mean) for x in draws]


FAULTS = {
    "halved_errors": ("output", redraw(halve)),
    "prior_as_posterior": ("output", redraw(lambda draws: PRIOR)),
    "dropped_cases": ("output", lambda results: {case: r for case, r in results.items() if not case.endswith("7")}),
    "shifted_data": ("data", shift),
}


def set_up(folder, crit):
    """(criteria file, fit command) in ``folder``."""
    (folder / "toy.yml").write_text(yaml.safe_dump(crit, sort_keys=False))
    (folder / "fit.py").write_text(FIT)
    return folder / "toy.yml", [sys.executable, "-I", "-S", folder / "fit.py"]


def lines_of(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """One trial run of the correct fit with the four faults, shared by the tests below (about 800 short fits)."""
    folder = tmp_path_factory.mktemp("toy")
    path, fit = set_up(folder, criteria(faults=list(FAULTS)))
    run_id = sealed.run(path, simulate, fit, folder / "run", folder / "log.jsonl", faults=FAULTS, root=folder)
    summary = sealed.score(path, simulate, folder / "run", folder / "log.jsonl", run_id, faults=FAULTS, root=folder,
                           out=folder / "summary.json")
    return folder, path, run_id, summary


def test_correct_code_passes_and_the_run_is_a_trial(toy):
    folder, _, run_id, summary = toy
    assert summary["passed"], {arm: result["reasons"] for arm, result in summary["arms"].items()}
    assert summary["label"] == "trial under proposed criteria" and summary["criteria_commit"] is None
    for arm in summary["arms"].values():
        assert arm["n"] == N and arm["failed_cases"] == {} and arm["parameters"]["mu"]["width_ratio"] < 0.5
    assert len(summary["arms"]["matched"]["rank_p_values"]) == 4 and summary["arms"]["realistic"]["rank_p_values"] == {}
    assert json.loads((folder / "summary.json").read_text()) == summary
    log = lines_of(folder / "log.jsonl")
    assert log[0]["event"] == "start" and log[0]["run_id"] == run_id
    assert sum(e["fault"] is None for e in log[1:]) == sum(e["fault"] == "shifted_data" for e in log[1:]) == 2 * N


@pytest.mark.parametrize("fault,arm,reason", [
    ("halved_errors", "matched", "mu:coverage_68: ranks not uniform"),
    ("halved_errors", "realistic", "mu: pull_spread outside its band"),
    ("prior_as_posterior", "matched", "mu: not sharper than the prior allows"),
    ("prior_as_posterior", "realistic", "mu: not sharper than the prior allows"),
    ("dropped_cases", "matched", "failures"),
    ("dropped_cases", "realistic", "failures"),
    ("shifted_data", "matched", "mu:mean_rank: ranks not uniform"),
    ("shifted_data", "realistic", "mu: pull_mean outside its band"),
])
def test_a_planted_fault_is_caught_for_its_own_reason(toy, fault, arm, reason):
    found = toy[3]["faults"][fault]
    assert found["caught"] is True
    assert reason in found["reasons"][arm], found["reasons"]


def test_a_prior_posterior_is_calibrated_and_only_the_sharpness_limit_sees_it(toy):
    reasons = toy[3]["faults"]["prior_as_posterior"]["reasons"]
    assert all(found == ["mu: not sharper than the prior allows"] for found in reasons.values()), reasons


def test_lines_cut_from_the_log_stay_in_the_denominator(toy, tmp_path):
    folder, path, run_id, _ = toy
    lines = (folder / "log.jsonl").read_text().splitlines()
    dropped = [f"matched-{i:04d}" for i in range(30)]
    kept = [line for line in lines if not (json.loads(line).get("case") in dropped and json.loads(line)["fault"] is None)]
    (tmp_path / "log.jsonl").write_text("\n".join(kept) + "\n")
    summary = sealed.score(path, simulate, folder / "run", tmp_path / "log.jsonl", run_id, faults=FAULTS, root=folder)
    matched = summary["arms"]["matched"]
    assert not summary["passed"] and matched["n"] == N and sorted(matched["failed_cases"]) == dropped
    assert matched["rates"]["failures"]["count"] == 30 and "failures" in matched["reasons"]
    assert matched["parameters"]["mu"]["n"] == N - 30 and matched["parameters"]["mu"]["failed"] == 30
    # a fault is not "caught" by a run that fails without it
    assert all(found["caught"] is None for found in summary["faults"].values())


def test_a_case_logged_twice_is_refused(toy, tmp_path):
    folder, path, run_id, _ = toy
    lines = (folder / "log.jsonl").read_text().splitlines()
    (tmp_path / "log.jsonl").write_text("\n".join([*lines, lines[1]]) + "\n")
    with pytest.raises(sealed.SealedError, match="logged twice"):
        sealed.score(path, simulate, folder / "run", tmp_path / "log.jsonl", run_id, faults=FAULTS, root=folder)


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


def test_crashes_timeouts_and_non_numbers_are_failures_and_are_listed(tmp_path):
    path, fit = set_up(tmp_path, criteria(n=8, fit_timeout_s=5))
    run_id = sealed.run(path, breaking_simulator(), fit, tmp_path / "run", tmp_path / "log.jsonl", root=tmp_path)
    summary = sealed.score(path, simulate, tmp_path / "run", tmp_path / "log.jsonl", run_id, root=tmp_path)
    for name, arm in summary["arms"].items():
        failed = {int(case.split("-")[1]): why for case, why in arm["failed_cases"].items()}
        assert sorted(failed) == [0, 1, 2, 3, 4] and arm["n"] == 8
        assert "boom" in failed[0] and "finite" in failed[1] and "IndexError" in failed[2]
        assert failed[3] == "not converged" and failed[4] == "timeout: no answer within 5 s"
        assert arm["timeouts"] == [f"{name}-0004"]
        assert arm["rates"]["failures"]["count"] == 5 and arm["rates"]["flags"]["count"] == 1
        assert arm["self_reported"] == {"convergence": 3, "flags": 3}
        assert not arm["passed"]


@pytest.mark.parametrize("limit", [None, 0, "30 min"])
def test_criteria_without_a_fit_timeout_are_refused(tmp_path, limit):
    crit = criteria(n=2, fit_timeout_s=limit)
    if limit is None:
        del crit["fit_timeout_s"]
    path, fit = set_up(tmp_path, crit)
    with pytest.raises(sealed.SealedError, match="fit_timeout_s"):
        sealed.run(path, simulate, fit, tmp_path / "run", tmp_path / "log.jsonl", root=tmp_path)


@pytest.mark.parametrize("where", ["argument", "relative", "environment"])
def test_a_truth_path_never_reaches_a_fit(tmp_path, monkeypatch, where):
    path, fit = set_up(tmp_path, criteria(n=2))
    truth = tmp_path / "run" / "truth" / "truths.json"
    if where == "environment":
        monkeypatch.setenv("TOY_ANSWERS", str(truth))
    else:
        fit = [*fit, f"--truth={truth}" if where == "argument" else "../truth/truths.json"]
    with pytest.raises(sealed.SealedError, match="truth"):
        sealed.run(path, simulate, fit, tmp_path / "run", tmp_path / "log.jsonl", root=tmp_path)
    assert not (tmp_path / "run").exists() and not (tmp_path / "log.jsonl").exists()


def git(repo, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com"}
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)


def test_only_committed_and_signed_criteria_make_a_scored_run_and_only_once(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    path, fit = set_up(repo, criteria(n=3))
    (repo / "virgil.py").write_text("")  # stands for the virgil checkout the fit imports
    monkeypatch.setenv("TOY_VIRGIL", str(repo / "virgil.py"))
    ledger = repo / "toy.ledger.jsonl"

    def scored(name, log="log.jsonl"):
        return sealed.run(path, simulate, fit, tmp_path / name, tmp_path / log, mode="scored", root=repo)

    def commit(crit=None):
        if crit:
            path.write_text(yaml.safe_dump(crit, sort_keys=False))
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "criteria")

    def score(name, run_id, log="log.jsonl"):
        return sealed.score(path, simulate, tmp_path / name, tmp_path / log, run_id, root=repo)

    commit(criteria(n=3))
    with pytest.raises(sealed.SealedError, match="not signed"):
        scored("unsigned")
    path.write_text(yaml.safe_dump(criteria(n=3, signed_by=SIGNED), sort_keys=False))
    with pytest.raises(SystemExit, match="uncommitted changes"):
        scored("uncommitted")
    commit(criteria(n=3, signed_by=SIGNED))
    monkeypatch.delenv("TOY_VIRGIL")
    with pytest.raises(sealed.SealedError, match="unmodified virgil"):
        scored("no_virgil")
    monkeypatch.setenv("TOY_VIRGIL", str(repo / "virgil.py"))
    (repo / "virgil.py").write_text("edited")
    with pytest.raises(SystemExit, match="unmodified"):
        scored("dirty_virgil")
    (repo / "virgil.py").write_text("")
    assert not (tmp_path / "log.jsonl").exists() and not ledger.exists()

    run_id = scored("first")
    summary = score("first", run_id)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert summary["label"] == "scored" and summary["virgil"]["commit"] == summary["harness_commit"] == head
    assert [entry["run_id"] for entry in summary["scored_runs"]] == [run_id]
    with pytest.raises(sealed.SealedError, match="commit toy.ledger.jsonl first"):
        scored("second", log="another.jsonl")
    commit()
    with pytest.raises(sealed.SealedError, match="made once"):
        scored("third", log="another.jsonl")
    ledger.unlink()  # the history of the ledger still lists the run
    commit()
    with pytest.raises(sealed.SealedError, match="made once"):
        scored("fourth", log="another.jsonl")
    commit(criteria(n=3, signed_by=SIGNED, family_alpha=0.02))  # new criteria, the same cases
    with pytest.raises(sealed.SealedError, match="made once"):
        scored("same_seed", log="another.jsonl")
    with pytest.raises(sealed.SealedError, match="other criteria"):
        score("first", run_id)
    commit(criteria(n=3, signed_by=SIGNED, seed=SEED + 1))
    later = score("changed", scored("changed", log="another.jsonl"), log="another.jsonl")
    assert later["label"] == "scored, criteria changed after a scored run"
    assert later["criteria_changed_after_a_scored_run"] and len(later["scored_runs"]) == 2


@pytest.mark.parametrize("value,signed", [
    ("A. Test 2026-01-01", True), ("A. Test", False), ("2026-01-01", False), ("A. Test 2026-13-01", False),
    ("A. Test 2999-01-01", False), (None, False), (True, False),
])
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
print(json.dumps({"draws": {"mu": [i / 99 for i in range(99)]}, "found": found, "listed": above,
                  "seed_told": "%d" in told}))
""" % SEED


def test_a_fit_cannot_find_the_truth_or_the_seed(tmp_path, monkeypatch):
    root = (tmp_path / "tmp").resolve()
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    monkeypatch.setenv("TOY_ROOT", str(root))
    path, _ = set_up(tmp_path, criteria(n=3))
    (tmp_path / "spy.py").write_text(SPY)
    run_dir = root / "run"  # inside the temporary root, so the search walks over it
    run_id = sealed.run(path, simulate, [sys.executable, "-I", "-S", tmp_path / "spy.py"], run_dir,
                        tmp_path / "log.jsonl", root=tmp_path)
    for entry in lines_of(tmp_path / "log.jsonl")[1:]:
        assert entry["result"]["found"] == [] and entry["result"]["listed"] == [["data.json"]]
        assert entry["result"]["seed_told"] is False
    assert not (run_dir / "truth").exists()  # written only at scoring
    sealed.score(path, simulate, run_dir, tmp_path / "log.jsonl", run_id, root=tmp_path)
    assert (run_dir / "truth" / "truths.json").is_file()


def test_data_that_hold_the_seed_are_refused(tmp_path):
    path, fit = set_up(tmp_path, criteria(n=2))

    def leaking(rng, arm, data):
        data.write_text(json.dumps({"seed": SEED}))
        return {"mu": 0.0}

    with pytest.raises(sealed.SealedError, match="holds the seed"):
        sealed.run(path, leaking, fit, tmp_path / "run", tmp_path / "log.jsonl", root=tmp_path)
    assert not (tmp_path / "log.jsonl").exists()


@pytest.mark.parametrize("what", ["truths", "data", "result", "fit command"])
def test_anything_changed_after_it_was_hashed_is_refused(tmp_path, what):
    fault = {"edit_the_fit": ("data", lambda data: (tmp_path / "fit.py").write_text(FIT + "\n# edited"))}
    faults = fault if what == "fit command" else {}
    path, fit = set_up(tmp_path, criteria(n=2, faults=list(faults)))
    log = tmp_path / "log.jsonl"
    run_id = sealed.run(path, simulate, fit, tmp_path / "run", log, faults=faults, root=tmp_path)
    simulator = simulate
    if what == "truths":
        def simulator(rng, arm, data):
            return {"mu": simulate(rng, arm, data)["mu"] + 0.1}
    if what == "data":
        (tmp_path / "run" / "data" / "matched-0000.json").write_text("{}")
    if what == "result":
        entries = lines_of(log)
        entries[1]["result"]["draws"]["mu"][0] += 0.1
        log.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    with pytest.raises(sealed.SealedError, match=what):
        sealed.score(path, simulator, tmp_path / "run", log, run_id, faults=faults, root=tmp_path)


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
        sealed.score(path, simulate, tmp_path / "run", tmp_path / "log.jsonl", run_id, root=tmp_path)


def test_a_fault_that_is_not_caught_fails_the_run(toy):
    folder, path, run_id, _ = toy
    faults = {**FAULTS, "halved_errors": ("output", lambda results: results)}  # planted nothing
    summary = sealed.score(path, simulate, folder / "run", folder / "log.jsonl", run_id, faults=faults, root=folder)
    assert all(arm["passed"] for arm in summary["arms"].values())
    assert summary["faults"]["halved_errors"]["caught"] is False and not summary["passed"]


def rated(score_arm=None, n=40, **arm):
    """One arm of ``n`` cases with exact posteriors of width 1 about the truth, scored after ``score_arm`` edits them."""
    crit = criteria(n=n, convergence={"max_r_hat": 1.05, "min_ess": 100}, flag_warnings=["detection"],
                    max_failure_rate=0.1, max_flag_rate=1.0)  # 0 of 40 bounds the rate at 0.07
    crit["parameters"] = {name: {"prior_std": 10.0, "max_width_ratio": 0.5} for name in ("x", "flux")}
    spec = {"scored": n, "trial": n, "score": "rates", "parameters": ["x"], **arm}
    ids = [f"a-{i:04d}" for i in range(n)]
    truths = {case: {"x": 0.0, "flux": float(i % 4)} for i, case in enumerate(ids)}
    results = {case: {"draws": {"x": PRIOR}, "diagnostics": {"r_hat": {"x": 1.0}, "ess": {"x": 500},
                      "checks": {"detection": "warn" if truths[case]["flux"] == 0 else "pass"}}} for case in ids}
    if score_arm:
        score_arm(ids, results)
    return sealed._score_arm(crit, spec, ids, truths, results)


def every(count, change):
    def edit(ids, results):
        for case in ids[1:4 * count:4]:  # cases with a companion
            change(results[case])

    return edit


def test_wrong_and_unflagged_answers_are_limited():
    rule = {"wrong_if": [{"parameters": ["x"], "beyond": 1.0}], "max_wrong_unflagged_rate": 0.1}
    far = every(8, lambda r: r.update(draws={"x": [v + 3 for v in PRIOR]}))
    assert rated(**rule)["reasons"] == [] and "wrong_unflagged" in rated(far, **rule)["reasons"]
    assert rated(far, **rule)["rates"]["wrong_unflagged"]["count"] == 8


def test_false_detections_and_flags_are_limited_and_counted_from_the_stored_checks():
    rule = {"false_detection": {"parameter": "flux", "below": 0.5, "check": "detection"}, "max_false_detections": 1}

    def claim(ids, results):
        for result in results.values():
            result["diagnostics"]["checks"] = {"detection": "pass"}

    assert rated(**rule)["reasons"] == [] and rated(claim, **rule)["reasons"] == ["false_detections"]
    assert rated(claim, **rule)["rates"]["false_detections"] == {"count": 10, "n": 10, "limit": 1, "passed": False}
    honest = rated(max_flag_rate=0.5)
    assert honest["rates"]["flags"]["count"] == 10 and honest["warnings"] == {"detection": 10} and honest["reasons"] == []
    assert rated(max_flag_rate=0.3)["reasons"] == ["flags"] and honest["self_reported"] == {"convergence": 0, "flags": 0}


def test_stored_diagnostics_outweigh_what_the_fit_says_of_itself():
    stuck = every(6, lambda r: (r.update(converged=True), r["diagnostics"].update(r_hat={"x": 1.4})))
    found = rated(stuck)
    assert len(found["failed_cases"]) == 6 and "failures" in found["reasons"]
    assert all("stored diagnostics" in why for why in found["failed_cases"].values())


def test_ranks_on_unflagged_cases_need_enough_of_them():
    def flag_all(ids, results):
        for result in results.values():
            result["diagnostics"]["checks"] = {"grid": "fail"}

    rule = {"score": "ranks", "ranks_on": "unflagged cases only", "min_unflagged": 20}
    assert rated(**rule)["parameters"]["x"]["n"] == 30
    found = rated(flag_all, **rule)
    assert "too few unflagged cases" in found["reasons"] and "nothing to score" in found["reasons"]


def test_an_arm_scores_its_own_parameters_and_a_rates_arm_tests_no_error_bars():
    def widen(ids, results):
        for result in results.values():
            result["draws"] = {"x": [30 * v for v in PRIOR]}

    rates_only = rated(widen)
    assert list(rates_only["parameters"]) == ["x"] and rates_only["rank_p_values"] == {} and rates_only["reasons"] == []
    assert rated(widen, score="ranks")["reasons"] == ["x: not sharper than the prior allows"]


@pytest.mark.parametrize("arm,why", [
    ({"max_wrong_unflagged_rate": 0.05}, "no wrong_if"),
    ({"max_false_detections": 2}, "no false_detection"),
    ({"parameters": ["nu"]}, "do not define"),
    ({"score": "pulls"}, "need bands"),
])
def test_criteria_that_name_a_limit_but_not_its_rule_are_refused(tmp_path, arm, why):
    path, fit = set_up(tmp_path, criteria(n=2, arms={"a": {"scored": 2, "trial": 2, **arm}}))
    with pytest.raises(sealed.SealedError, match=why):
        sealed.run(path, simulate, fit, tmp_path / "run", tmp_path / "log.jsonl", root=tmp_path)


def test_fits_that_share_one_sampler_seed_do_not_share_their_monte_carlo_error():
    """The pipelines sample every case with seed 0: the posterior draws of a case are its mean plus its width times
    the same numbers. Correct code must then fail about as rarely as alpha says. 300 campaigns of 190 cases, each with
    its own shared numbers; scoring evenly spaced draws of the same pools, as before, fails far more often."""
    crit, campaigns, n = {"draws": 99}, 300, 190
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
            offsets, _ = sealed._offsets({"draws": {"x": draws}}, {"x": truth}, {"x": {}}, crit,
                                         [SEED, sealed.THINNING, 0, case])
            ranks["random"].append((offsets["x"] < 0).sum())
            ranks["spaced"].append((draws[spaced] < truth).sum())
        for how, found in ranks.items():
            p_values = rank(np.array(found), 99, 20, ["mean_rank", "coverage_68"])
            failed[how] += bool(sealed.holm(p_values, 2, 0.01))
    assert failed["random"] / campaigns <= 0.03 and failed["spaced"] / campaigns >= 0.08, failed


def test_a_periodic_parameter_is_compared_the_short_way_round():
    result = {"draws": {"pa": [0.5, 1.0, 1.5]}}
    offsets, _ = sealed._offsets(result, {"pa": 359.0}, {"pa": {"period": 360.0}}, {"draws": 3}, [SEED, 3, 0, 0])
    assert sorted(offsets["pa"].tolist()) == [1.5, 2.0, 2.5]


def test_trial_cases_share_no_seed_with_scored_cases():
    crit = criteria()
    trial, scored = ({tuple(key) for _, _, key in sealed.cases(crit, mode)} for mode in ("trial", "scored"))
    assert len(trial) == len(scored) == 2 * N and not trial & scored


def test_the_faults_are_the_ones_listed_and_at_most_five(tmp_path):
    names = [f"f{i}" for i in range(6)]
    path, fit = set_up(tmp_path, criteria(n=2, faults=names))
    for faults in ({name: ("output", dict) for name in names}, {}):
        with pytest.raises(sealed.SealedError, match="plant the faults"):
            sealed.run(path, simulate, fit, tmp_path / "run", tmp_path / "log.jsonl", faults=faults, root=tmp_path)
