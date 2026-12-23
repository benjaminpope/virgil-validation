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


def run_of(number, day, event, artefacts, sha=SHA):
    return {"databaseId": number, "createdAt": f"2026-12-{day:02d}T00:00:00Z", "headSha": sha, "event": event,
            "status": "completed", "conclusion": "success", "artefacts": artefacts}


def ours(number, day, virgil=SHA, errors="", prefix="ref-evidence"):
    """A validation run's artefact: evidence.jsonl at ``virgil``."""
    header = {"record": "run", "virgil": {"commit": virgil, "dirty": False},
              "invocation": {"markexpr": "", "keyword": "", "deselected": 0}}
    files = {"evidence.jsonl": json.dumps(header) + "\n", "collection_errors.txt": errors}
    return run_of(number, day, "workflow_dispatch", {f"{prefix}-workflow_dispatch-{number}": files}, sha="c" * 40)


def theirs(number, day, event, tests, sha=SHA):
    """A virgil run's artefact: the JUnit file, holding ``tests``."""
    cases = "".join(
        f'<testcase classname="t" name="{t}"><properties><property name="validates" '
        f"""value='{{"nodes": ["virgil.x"]}}'/></properties></testcase>""" for t in tests)
    files = {"junit-evidence.xml": f"<testsuites><testsuite>{cases}</testsuite></testsuites>"}
    return run_of(number, day, event, {"virgil-evidence-ubuntu": files}, sha=sha)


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
    vv = [ours(50, 10), ours(90, 20, virgil=OTHER)]  # the newer run tested another commit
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
    vv, virgil = [ours(90, 20, virgil=OTHER)], [theirs(8, 21, "schedule", ["fast"], sha=OTHER)]
    proc, out = fetch("--commit", SHA, vv=vv, virgil=virgil)
    assert proc.returncode != 0
    assert f"no complete ref-evidence for virgil {SHA}" in proc.stderr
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
