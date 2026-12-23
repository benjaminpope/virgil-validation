"""scripts/fetch_ci_evidence.sh and ``ref-evidence-*`` artefacts, against a stub ``gh`` that applies the
script's own ``--jq`` filters: the default mode ignores them, and ``--commit`` / ``--run`` give the evidence of
one virgil commit or nothing."""

import json
import os
import pathlib
import stat
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "fetch_ci_evidence.sh"
SHA, OTHER = "a" * 40, "b" * 40
HEAD = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
VV, VIRGIL = "o/r", "benjaminpope/virgil"
GUARD = pytest.mark.validates("evidence", roots=["mathematics"], kind="guard")

STUB = r"""
import json, os, pathlib, subprocess, sys

a = sys.argv[1:]
data = json.loads(pathlib.Path(os.environ["FAKE_GH"]).read_text())
def opt(flag, default=None):
    return a[a.index(flag) + 1] if flag in a else default
def jq(value):
    sys.exit(subprocess.run(["jq", "-r", opt("--jq")], input=json.dumps(value), text=True).returncode)
def artefacts(repo):
    return [{"name": name, "expired": False, "created_at": r["createdAt"],
             "workflow_run": {"id": r["databaseId"], "head_sha": r["headSha"]}, "files": files}
            for r in data.get(repo, []) for name, files in r["artefacts"].items()]

if a[:2] == ["run", "list"]:
    runs = [r for r in data.get(opt("-R"), []) if opt("-e") in (None, r["event"]) and opt("--commit") in (None, r["headSha"])]
    jq(sorted(runs, key=lambda r: r["createdAt"], reverse=True)[: int(opt("-L"))])
elif a[0] == "api":
    path = next(x for x in a if x.startswith("repos/")).split("?")[0].split("/")
    if path[-1] == "jobs":
        run = next(r for r in data["/".join(path[1:3])] if str(r["databaseId"]) == path[5])
        jq({"jobs": [{"name": n} for n in run.get("jobs", [])]})
    found = artefacts("/".join(path[1:3]))
    if path[4] == "runs":
        found = [x for x in found if str(x["workflow_run"]["id"]) == path[5]]
    jq({"artifacts": found})
else:
    found = [x for x in artefacts(opt("-R")) if str(x["workflow_run"]["id"]) == a[2] and x["name"] == opt("-n")]
    out = pathlib.Path(opt("-D"))
    out.mkdir(parents=True)
    for name, text in found[0]["files"].items():
        (out / name).write_text(text)
"""


def run_of(number, day, event, artefacts, sha=SHA, conclusion="success", status="completed"):
    return {"databaseId": number, "createdAt": f"2026-12-{day:02d}T00:00:00Z", "headSha": sha, "event": event,
            "status": status, "conclusion": conclusion, "artefacts": artefacts}


def ours(number, day, virgil=SHA, errors="", prefix="ref-evidence", head=HEAD, dirty=False, markexpr=""):
    """A validation run's artefact: evidence.jsonl at ``virgil``."""
    header = {"record": "run", "virgil": {"commit": virgil, "dirty": dirty},
              "invocation": {"markexpr": markexpr, "keyword": "", "deselected": 0}}
    files = {"evidence.jsonl": json.dumps(header) + "\n", "collection_errors.txt": errors}
    return run_of(number, day, "workflow_dispatch", {f"{prefix}-workflow_dispatch-{number}": files}, sha=head)


def theirs(number, day, event, tests, sha=SHA, conclusion="success", failure=""):
    """A virgil run's artefact: the JUnit file, holding ``tests``."""
    cases = "".join(
        f'<testcase classname="t" name="{t}"><properties><property name="validates" '
        f"""value='{{"nodes": ["virgil.x"]}}'/></properties>{failure}</testcase>""" for t in tests)
    files = {"junit-evidence.xml": f"<testsuites><testsuite>{cases}</testsuite></testsuites>"}
    return run_of(number, day, event, {"virgil-evidence-ubuntu": files}, sha=sha, conclusion=conclusion)


@pytest.fixture
def fetch(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    gh = bindir / "gh"
    gh.write_text(f"#!{sys.executable}\n{STUB}")
    gh.chmod(gh.stat().st_mode | stat.S_IXUSR)

    def run(*args, vv=(), virgil=()):
        (tmp_path / "gh.json").write_text(json.dumps({VV: list(vv), VIRGIL: list(virgil)}))
        env = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}", "GITHUB_REPOSITORY": VV,
               "FAKE_GH": str(tmp_path / "gh.json"), "FULL_MAX_AGE_DAYS": "36500"}
        out = tmp_path / "ci"
        return subprocess.run(["bash", str(SCRIPT), *args, str(out)], env=env, capture_output=True, text=True), out

    return run


def commits(path):
    header = json.loads(path.read_text().splitlines()[0])
    return header["virgil"]["commit"]


@GUARD
def test_the_default_mode_ignores_a_newer_ref_evidence_run(fetch):
    weekly = ours(40, 14, virgil=OTHER, prefix="evidence")
    push = {**ours(30, 13, virgil=OTHER, prefix="evidence"), "event": "push"}
    proc, out = fetch(vv=[push, weekly, ours(90, 20)])
    assert proc.returncode == 0, proc.stderr
    assert commits(out / "full" / "evidence.jsonl") == OTHER
    assert json.loads((out / "full.source.json").read_text())["run_id"] == 40
    assert "run 90 tested a named virgil_ref; ignoring it" in proc.stderr
    assert not (out / "latest.jsonl").exists()


@GUARD
def test_a_named_commit_with_only_a_nightly_run_gives_both_files_at_that_commit(fetch):
    vv = [ours(50, 10), ours(90, 20, virgil=OTHER, head="c" * 40)]  # the newer run is from another vv commit
    virgil = [theirs(7, 11, "schedule", ["fast", "integration"]), theirs(8, 21, "schedule", ["fast"], sha=OTHER)]
    for args in (["--commit", SHA], ["--run", "50"]):
        proc, out = fetch(*args, vv=vv, virgil=virgil)
        assert proc.returncode == 0, proc.stderr
        assert commits(out / "latest.jsonl") == commits(out / "virgil.jsonl") == SHA
        assert len((out / "virgil.jsonl").read_text().splitlines()) == 3  # header and two tests
        assert json.loads((out / "latest.source.json").read_text())["run_id"] == 50
        assert json.loads((out / "virgil.source.json").read_text())["run_id"] == 7


@GUARD
def test_a_named_commit_with_nothing_fails_and_writes_nothing(fetch):
    vv, virgil = [ours(90, 20, head="c" * 40)], [theirs(8, 21, "schedule", ["fast"], sha=OTHER)]
    proc, out = fetch("--commit", SHA, vv=vv, virgil=virgil)
    assert proc.returncode != 0
    assert f"no dispatched run at this checkout's HEAD {HEAD}" in proc.stderr
    assert not out.exists()
    proc, out = fetch("--commit", SHA, vv=[ours(50, 10)], virgil=virgil)
    assert proc.returncode != 0
    assert "no virgil run of this commit has evidence" in proc.stderr
    assert not out.exists()


@GUARD
def test_incomplete_evidence_of_a_named_commit_is_refused(fetch):
    nightly = theirs(7, 11, "schedule", ["fast", "integration"])
    push = theirs(6, 10, "push", ["fast"])
    proc, out = fetch("--commit", SHA, vv=[ours(50, 10)], virgil=[push])
    assert proc.returncode != 0 and "a push run leaves out the integration tests" in proc.stderr
    assert not out.exists()
    proc, out = fetch("--commit", SHA, vv=[ours(50, 10, errors="tests/test_x.py\n")], virgil=[nightly])
    assert proc.returncode != 0 and "could not be collected" in proc.stderr
    assert not out.exists()
    proc, out = fetch("--commit", SHA, vv=[ours(50, 10)], virgil=[push, nightly, theirs(9, 12, "schedule", ["fast"])])
    assert proc.returncode == 0, proc.stderr
    assert json.loads((out / "virgil.source.json").read_text())["run_id"] == 7


@GUARD
def test_an_older_run_never_stands_in_for_the_newest_at_head(fetch):
    good, virgil = ours(50, 10), [theirs(7, 11, "schedule", ["fast"])]
    for newest, why in (
        (ours(90, 20, errors="tests/test_x.py\n"), "could not be collected"),
        (ours(90, 20, virgil=OTHER), f"ran virgil {OTHER}"),
        (run_of(90, 20, "workflow_dispatch", {}, sha=HEAD, conclusion="cancelled"), "no ref-evidence artefact"),
        (run_of(90, 20, "workflow_dispatch", {}, sha=HEAD, status="in_progress"), "is in_progress"),
    ):
        proc, out = fetch("--commit", SHA, vv=[good, newest], virgil=virgil)
        assert proc.returncode != 0 and why in proc.stderr, proc.stderr
        assert not out.exists()


@GUARD
def test_a_dirty_or_filtered_run_and_a_cancelled_or_crashed_virgil_run_are_refused(fetch):
    nightly = theirs(7, 11, "schedule", ["fast"])
    crash = '<failure message="worker gw0 crashed while running"/>'
    for vv, virgil, why in (
        (ours(50, 10, dirty=True), nightly, "not recorded as clean"),
        (ours(50, 10, markexpr="not slow"), nightly, "not the whole suite"),
        (ours(50, 10), theirs(7, 11, "schedule", ["fast"], conclusion="cancelled"), "concluded cancelled"),
        (ours(50, 10), theirs(7, 11, "schedule", ["fast"], failure=crash), "worker crashed"),
    ):
        proc, out = fetch("--commit", SHA, vv=[vv], virgil=[virgil])
        assert proc.returncode != 0 and why in proc.stderr, proc.stderr
        assert not out.exists()


@GUARD
def test_a_short_sha_is_refused_and_a_refusal_leaves_no_stale_file(fetch):
    vv, virgil = [ours(50, 10)], [theirs(7, 11, "schedule", ["fast"])]
    proc, out = fetch("--commit", SHA[:12], vv=vv, virgil=virgil)
    assert proc.returncode != 0 and "full 40-hex" in proc.stderr
    proc, out = fetch("--commit", SHA, vv=vv, virgil=virgil)
    assert proc.returncode == 0, proc.stderr
    proc, out = fetch("--commit", SHA, vv=vv)
    assert proc.returncode != 0
    assert list(out.iterdir()) == []


@GUARD
def test_a_newer_failed_virgil_run_of_the_commit_stops_the_fetch(fetch):
    good = theirs(7, 11, "schedule", ["fast"])
    for newer in (theirs(8, 12, "workflow_dispatch", ["fast"], conclusion="failure"),
                  run_of(8, 12, "schedule", {}, conclusion="timed_out")):  # no artefact either
        proc, out = fetch("--commit", SHA, vv=[ours(50, 10)], virgil=[good, newer])
        assert proc.returncode != 0 and "is newer than run 7" in proc.stderr, proc.stderr
        assert not out.exists()
    older = theirs(6, 9, "schedule", ["fast"], conclusion="failure")
    cancelled = run_of(8, 12, "schedule", {}, conclusion="cancelled")
    proc, out = fetch("--commit", SHA, vv=[ours(50, 10)], virgil=[older, good, cancelled])
    assert proc.returncode == 0, proc.stderr
    assert "concluded cancelled" in proc.stderr


@GUARD
def test_a_manual_virgil_run_counts_only_if_it_ran_the_full_tier(fetch):
    manual = {**theirs(7, 11, "workflow_dispatch", ["fast"]), "jobs": ["ubuntu-26.04 py3.12 1/4"]}
    proc, out = fetch("--commit", SHA, vv=[ours(50, 10)], virgil=[manual])
    assert proc.returncode != 0 and "not the full suite" in proc.stderr, proc.stderr
    assert not out.exists()
    manual["jobs"].append("macos-26 py3.12 1/4")
    proc, out = fetch("--commit", SHA, vv=[ours(50, 10)], virgil=[manual])
    assert proc.returncode == 0, proc.stderr
