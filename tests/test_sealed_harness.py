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

import pytest
import yaml

from crosscheck import sealed

pytestmark = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")

N = 200  # cases per arm
PRIOR = [statistics.NormalDist().inv_cdf((i + 1) / 100) for i in range(99)]

# The fit sees its two arguments and the data file. It prints 99 posterior quantiles. BREAK, when a test appends it to
# the command (it then comes before the data path), makes some cases crash, hang, give no number or answer nothing.
FIT = """
import json, statistics, sys, time
*options, path, case = sys.argv[1:]
data = json.load(open(path))
var = 1 / (1 + len(data["y"]) / data["sigma"] ** 2)
post = statistics.NormalDist(var * sum(data["y"]) / data["sigma"] ** 2, var ** 0.5)
result = {"draws": {"mu": [post.inv_cdf((i + 1) / 100) for i in range(99)]}, "converged": True}
if options == ["BREAK"]:
    number = int(case.split("-")[1])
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
        "family": "toy", "signed_by": None, "seed": 20261224, "draws": 99, "rank_bins": 20,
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


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """One trial run of the correct fit with the four faults, shared by the tests below (about 800 short fits)."""
    folder = tmp_path_factory.mktemp("toy")
    path, fit = set_up(folder, criteria(faults=list(FAULTS)))
    run_id = sealed.run(path, simulate, fit, folder / "run", folder / "log.jsonl", faults=FAULTS, root=folder)
    summary = sealed.score(path, folder / "run", folder / "log.jsonl", run_id, faults=FAULTS, root=folder,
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
    log = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]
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
    summary = sealed.score(path, folder / "run", tmp_path / "log.jsonl", run_id, faults=FAULTS, root=folder)
    matched = summary["arms"]["matched"]
    assert not summary["passed"] and matched["n"] == N and sorted(matched["failed_cases"]) == dropped
    assert matched["rates"]["failures"]["count"] == 30 and "failures" in matched["reasons"]
    # a fault is not "caught" by a run that fails without it
    assert all(found["caught"] is None for found in summary["faults"].values())


def test_a_case_logged_twice_is_refused(toy, tmp_path):
    folder, path, run_id, _ = toy
    lines = (folder / "log.jsonl").read_text().splitlines()
    (tmp_path / "log.jsonl").write_text("\n".join([*lines, lines[1]]) + "\n")
    with pytest.raises(sealed.SealedError, match="logged twice"):
        sealed.score(path, folder / "run", tmp_path / "log.jsonl", run_id, faults=FAULTS, root=folder)


def test_an_earlier_run_folder_is_never_overwritten(toy):
    folder, path, *_ = toy
    with pytest.raises(FileExistsError):
        sealed.run(path, simulate, [sys.executable, folder / "fit.py"], folder / "run", folder / "log.jsonl",
                   faults=FAULTS, root=folder)


def test_crashes_timeouts_and_non_numbers_are_failures_and_are_listed(tmp_path):
    path, fit = set_up(tmp_path, criteria(n=8))
    run_id = sealed.run(path, simulate, [*fit, "BREAK"], tmp_path / "run", tmp_path / "log.jsonl", root=tmp_path,
                        timeout=5)
    for arm in sealed.score(path, tmp_path / "run", tmp_path / "log.jsonl", run_id, root=tmp_path)["arms"].values():
        failed = {int(case.split("-")[1]): why for case, why in arm["failed_cases"].items()}
        assert sorted(failed) == [0, 1, 2, 3, 4] and arm["n"] == 8
        assert "boom" in failed[0] and "finite" in failed[1] and "IndexError" in failed[2]
        assert failed[3] == "not converged" and "Timeout" in failed[4]
        assert arm["rates"]["failures"]["count"] == 5 and arm["rates"]["flags"]["count"] == 1
        assert not arm["passed"]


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


def test_only_committed_and_signed_criteria_make_a_scored_run_and_only_once(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    path, fit = set_up(repo, criteria(n=3))
    virgil = {"commit": "0" * 40, "dirty": False}

    def scored(name, virgil=virgil):
        return sealed.run(path, simulate, fit, tmp_path / name, tmp_path / "log.jsonl", mode="scored", root=repo,
                          virgil=virgil)

    def commit(crit):
        path.write_text(yaml.safe_dump(crit, sort_keys=False))
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "criteria")

    commit(criteria(n=3))
    with pytest.raises(sealed.SealedError, match="not signed"):
        scored("unsigned")
    path.write_text(yaml.safe_dump(criteria(n=3, signed_by="a test"), sort_keys=False))
    with pytest.raises(SystemExit, match="uncommitted changes"):
        scored("uncommitted")
    commit(criteria(n=3, signed_by="a test"))
    with pytest.raises(sealed.SealedError, match="unmodified"):
        scored("dirty_virgil", virgil={"commit": "0" * 40, "dirty": True})
    assert not (tmp_path / "log.jsonl").exists()
    run_id = scored("first")
    summary = sealed.score(path, tmp_path / "first", tmp_path / "log.jsonl", run_id, root=repo)
    assert summary["label"] == "scored" and len(summary["criteria_commit"]) == len(summary["harness_commit"]) == 40
    assert summary["virgil_commit"] == "0" * 40 and summary["harness_dirty"] is False
    with pytest.raises(sealed.SealedError, match="made once"):
        scored("second")
    commit(criteria(n=3, signed_by="someone else"))
    with pytest.raises(sealed.SealedError, match="other criteria"):
        sealed.score(path, tmp_path / "first", tmp_path / "log.jsonl", run_id, root=repo)


def test_a_periodic_parameter_is_compared_the_short_way_round():
    result = {"draws": {"pa": [0.5, 1.0, 1.5]}}
    offsets = sealed._offsets(result, {"pa": 359.0}, {"pa": {"period": 360.0}}, 3)
    assert offsets["pa"].tolist() == [1.5, 2.0, 2.5]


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
