"""VR-1 V04: the provenance and per-test fields of an evidence file (rules N1, N9, N10), and scripts/check_skips.py.

Record only: nothing here reads a field to decide a verdict."""
import hashlib
import json
import pathlib
import sys

import pytest

from evidence import fields

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import check_skips  # noqa: E402

pytest_plugins = ["pytester"]
GUARD = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")


def _records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


INNER = '''
import pathlib, subprocess, sys
import pytest
import frank  # at collection: loaded for every test, executed only by those that call it

@pytest.fixture(scope="module")
def shared():
    frank.f()  # runs in the setup of the first test that asks for it

@pytest.fixture
def needs():
    pytest.skip("setup reason")

@pytest.mark.validates("pmoired.model", roots=["pmoired", "mathematics"], kind="control")
def test_never_loads_pmoired():
    assert 1 + 1 == 2

@pytest.mark.validates("virgil.x", roots=["frank"])
def test_loads_frank():
    frank.f()

@pytest.mark.validates("virgil.x", roots=["frank"])
def test_calls_frank_again():
    frank.f()

@pytest.mark.validates("virgil.x", roots=["frank"])
def test_fixture_first(shared):
    pass

@pytest.mark.validates("virgil.x", roots=["frank"])
def test_fixture_second(shared):
    pass

@pytest.mark.validates("virgil.x", roots=["mathematics"])
def test_runs_virgil():
    import virgil.models  # first import in the process: its module code runs now

@pytest.mark.validates("virgil.x", roots=["mathematics"])
def test_runs_no_virgil():
    sum([1, 2])

@pytest.mark.validates("virgil.x", roots=["candid"])
def test_run():
    subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("candid_worker.py"))], check=True)

@pytest.mark.validates("virgil.x", roots=["fouriever"])
def test_popen():
    subprocess.Popen([sys.executable, "-c", "pass"]).wait()  # not a worker script: not recorded

@pytest.mark.validates("virgil.x", roots=["candid"])
def test_nothing_started():
    pass

@pytest.mark.validates("virgil.x", roots=["mathematics"])
def test_setup_skip(needs):
    pass

@pytest.mark.validates("virgil.x", roots=["mathematics"])
def test_call_skip():
    pytest.skip("call reason")

@pytest.mark.validates("virgil.x", roots=["mathematics"])
def test_deselected():
    pass
'''


@pytest.fixture(scope="module")
def inner(tmp_path_factory):
    """One subprocess run of INNER under the plugin: (header, {test name: record})."""
    import os
    import subprocess

    d = tmp_path_factory.mktemp("inner")
    (d / "test_inner.py").write_text(INNER)
    (d / "frank.py").write_text("def f():\n    return 1\n")  # a stand-in root package
    (d / "candid_worker.py").write_text("print('ok')\n")
    env = {**os.environ, "PYTHONPATH": str(pathlib.Path(fields.__file__).resolve().parents[1]), "PYTEST_ADDOPTS": ""}
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-k", "not test_deselected", "--evidence", "ev.jsonl"],
                   cwd=d, env=env, check=False, capture_output=True)
    header, *records = _records(d / "ev.jsonl")
    return header, {r["test"].split("::")[-1]: r for r in records}


# --- N9: a root is claimed only if it ran ---

@GUARD
def test_a_control_that_declares_pmoired_and_never_loads_it_shows_the_root_unseen(inner):
    rec = inner[1]["test_never_loads_pmoired"]
    assert rec["roots"] == ["pmoired", "mathematics"]
    assert "pmoired" not in rec["roots_seen"]
    assert fields.roots_unseen(rec) == ["pmoired"]  # mathematics has no package: neither seen nor unseen
    assert rec["outcome"] == "passed" and rec["skip_reason"] is None


@GUARD
def test_a_root_counts_as_seen_when_its_code_executes_not_when_it_is_imported(inner):
    recs = inner[1]
    assert "frank" in recs["test_loads_frank"]["roots_seen"] and fields.roots_unseen(recs["test_loads_frank"]) == []
    # imported at collection and by test_loads_frank, but this test never runs it: not seen
    assert recs["test_never_loads_pmoired"]["roots_seen"] == []
    assert recs["test_nothing_started"]["roots_seen"] == [] and recs["test_runs_no_virgil"]["roots_seen"] == []
    # an already-imported module that a later test executes is seen again
    assert "frank" in recs["test_calls_frank_again"]["roots_seen"]


@GUARD
def test_a_module_scoped_fixture_is_credited_to_the_first_test_that_runs_it(inner):
    recs = inner[1]
    assert "frank" in recs["test_fixture_first"]["roots_seen"]
    assert recs["test_fixture_second"]["roots_seen"] == []  # a known limit, stated in fields.py


@GUARD
def test_virgil_files_are_the_files_whose_functions_executed(inner):
    recs = inner[1]
    assert "virgil/models.py" in recs["test_runs_virgil"]["virgil_files"]
    assert recs["test_runs_no_virgil"]["virgil_files"] == []
    assert recs["test_loads_frank"]["virgil_files"] == []  # not the cumulative sys.modules
    assert recs["test_runs_virgil"]["virgil_files_complete"] is True
    # a test that starts a subprocess cannot say what the subprocess ran
    assert recs["test_run"]["virgil_files_complete"] is False and recs["test_popen"]["virgil_files_complete"] is False
    assert recs["test_run"]["workers"] == ["candid_worker.py"] and "candid_worker.py" in recs["test_run"]["roots_seen"]


@GUARD
def test_a_worker_started_through_subprocess_is_recorded_by_basename(inner):
    recs = inner[1]
    assert "candid_worker.py" in recs["test_run"]["roots_seen"] and fields.roots_unseen(recs["test_run"]) == []
    assert "candid_worker.py" not in recs["test_popen"]["roots_seen"]  # a plain command is not a worker
    assert recs["test_popen"]["workers"] == [] and fields.roots_unseen(recs["test_popen"]) == ["fouriever"]
    assert fields.roots_unseen(recs["test_nothing_started"]) == ["candid"]


@GUARD
def test_nothing_is_guessed_when_monitoring_is_unavailable(monkeypatch):
    monkeypatch.setenv("VV_NO_MONITORING", "1")
    assert fields.start_monitoring() is False
    assert fields.roots_seen({"x_worker.py"}, None) is None and fields.virgil_files(None) is None
    assert fields.roots_unseen({"roots": ["pmoired"], "roots_seen": None}) is None


@GUARD
def test_every_external_bridge_worker_has_a_root():
    root = pathlib.Path(__file__).resolve().parents[1] / "src" / "external_bridge"
    workers = {p.name for p in root.glob("*_worker.py")}
    assert workers == set(fields.WORKER_ROOTS)
    assert set(fields.WORKER_ROOTS.values()) <= set(fields.ROOT_MODULES)
    assert fields.root_is_seen("casa", ["m87_casa_worker.py"]) and not fields.root_is_seen("casa", ["candid_worker.py"])


@GUARD
def test_the_subprocess_patch_is_undone():
    import subprocess

    real_run, real_init = subprocess.run, subprocess.Popen.__init__
    started = set()
    with fields.watch_workers(started):
        assert subprocess.run is not real_run
    assert subprocess.run is real_run and subprocess.Popen.__init__ is real_init


# --- N10: skip reasons, at setup and at call ---

@GUARD
def test_skip_reason_is_recorded_for_setup_call_and_collection_skips(inner, pytester):
    recs = inner[1]
    assert recs["test_setup_skip"]["skip_reason"] == "setup reason"
    assert recs["test_call_skip"]["skip_reason"] == "call reason"
    assert recs["test_never_loads_pmoired"]["skip_reason"] is None
    pytester.makepyfile(test_gone='import pytest\npytest.importorskip("nope_not_here")\n'
                                  'pytestmark = pytest.mark.validates("x", roots=["mathematics"])\n\ndef test_a():\n    pass\n')
    pytester.runpytest_subprocess("--evidence", "ev2.jsonl", "test_gone.py")
    (rec,) = _records(pytester.path / "ev2.jsonl")[1:]
    assert rec["phase"] == "collection" and "nope_not_here" in rec["skip_reason"]


# --- N1: header ---

@GUARD
def test_header_carries_digests_and_the_deselected_count(inner):
    header = inner[0]
    assert header["deselected"] == 1 == header["invocation"]["deselected"]
    assert header["lock_hash"] == fields.lock_hash()
    assert header["virgil_tree_digest"] == fields.tree_digest(fields.virgil_package_dir())
    assert {"seed_offset", "shard", "virgil_files", "virgil_files_complete", "workers"} <= set(inner[1]["test_loads_frank"])


@GUARD
def test_tree_digest_follows_content_and_paths_not_timestamps(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "a.py").write_text("x = 1\n")
    (pkg / "sub" / "b.py").write_text("y = 2\n")
    (pkg / "data.txt").write_text("ignored")
    d0 = fields.tree_digest(pkg)
    assert d0 == fields.tree_digest(pkg) and len(d0) == 64
    (pkg / "data.txt").write_text("still ignored")
    assert fields.tree_digest(pkg) == d0
    (pkg / "a.py").write_text("x = 2\n")
    d1 = fields.tree_digest(pkg)
    assert d1 != d0
    (pkg / "a.py").write_text("x = 1\n")
    assert fields.tree_digest(pkg) == d0
    (pkg / "sub" / "b.py").rename(pkg / "sub" / "c.py")  # same bytes, new path
    assert fields.tree_digest(pkg) != d0
    expected = hashlib.sha256()
    for rel, text in (("a.py", "x = 1\n"), ("sub/c.py", "y = 2\n")):
        expected.update(rel.encode() + b"\0" + str(len(text)).encode() + b"\0" + text.encode())
    assert fields.tree_digest(pkg) == expected.hexdigest()
    assert fields.tree_digest(None) is None


@GUARD
def test_lock_hash_and_vlti_sha_follow_what_is_installed(tmp_path, monkeypatch):
    import subprocess
    from importlib import metadata

    lines = []
    for d in metadata.distributions():
        if d.metadata["Name"]:
            info = json.loads(d.read_text("direct_url.json") or "{}")
            name = d.metadata["Name"].lower().replace("_", "-").replace(".", "-")
            lines.append(f"{name}=={d.version}@{(info.get('vcs_info') or {}).get('commit_id') or ''}")
    assert fields.lock_hash() == hashlib.sha256("\n".join(sorted(set(lines))).encode()).hexdigest()

    repo = tmp_path / "a b"  # a space, percent-encoded in the URL
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    git("init", "-q")
    (repo / "f.txt").write_text("x")
    git("add", "f.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "m")
    head = git("rev-parse", "HEAD")

    class Dist:
        def read_text(self, name):
            return json.dumps({"url": "file://" + str(repo).replace(" ", "%20")})

    monkeypatch.setattr(metadata, "distribution", lambda name: Dist())
    assert fields.vlti_sha() == head
    (repo / "f.txt").write_text("edited")
    assert fields.vlti_sha() == head + "-dirty"

    class Pep610(Dist):
        def read_text(self, name):
            return json.dumps({"url": "https://example/x.git", "vcs_info": {"commit_id": "abc"}})

    monkeypatch.setattr(metadata, "distribution", lambda name: Pep610())
    assert fields.vlti_sha() == "abc"


@GUARD
def test_roots_cover_the_other_peoples_code_roots_and_every_worker_maps_to_one():
    import yaml

    roots = yaml.safe_load((pathlib.Path(__file__).resolve().parents[1] / "trust" / "roots.yml").read_text())["roots"]
    theirs = {r["id"] for r in roots if r["class"] == "other-peoples-code"}
    assert theirs <= set(fields.ROOT_MODULES)  # every one can be seen or unseen
    assert fields.WORKER_ROOTS["basis_worker.py"] == "basis"


@GUARD
def test_a_worker_is_credited_once_started_and_not_when_the_launch_raises(tmp_path):
    import subprocess
    import sys

    ok, bad = tmp_path / "ok_worker.py", tmp_path / "bad_worker.py"
    ok.write_text("")
    bad.write_text("raise SystemExit(3)")
    started = set()
    with fields.watch_workers(started):
        subprocess.run([sys.executable, str(ok)], check=True)
        subprocess.run([sys.executable, str(bad)])
        subprocess.run([sys.executable, "-c", "pass", "detection_campaign.py"])  # not a worker
        with pytest.raises(OSError):
            subprocess.run(["/no/such/interpreter", str(tmp_path / "gone_worker.py")])
    assert started == {"ok_worker.py", "bad_worker.py"}  # a failed worker ran; a launch that raised did not


@GUARD
def test_tree_digest_orders_paths_as_git_does(tmp_path):
    for rel in ("foo/bar.py", "foo-bar.py", "foo.py"):
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text(rel)
    expected = hashlib.sha256()
    for rel in ("foo-bar.py", "foo.py", "foo/bar.py"):  # ASCII order of the strings, as git ls-tree
        expected.update(rel.encode() + b"\0" + str(len(rel)).encode() + b"\0" + rel.encode())
    assert fields.tree_digest(tmp_path) == expected.hexdigest()


@GUARD
def test_seed_offset_and_shard_come_from_the_environment(monkeypatch):
    monkeypatch.delenv("VV_SEED_OFFSET", raising=False)
    monkeypatch.delenv("VV_SHARD", raising=False)
    assert fields.seed_offset() == 0 and fields.shard() is None
    monkeypatch.setenv("VV_SEED_OFFSET", "7")
    monkeypatch.setenv("VV_SHARD", "2/8")
    assert fields.seed_offset() == 7 and fields.shard() == "2/8"
    monkeypatch.setenv("VV_SEED_OFFSET", "")
    assert fields.seed_offset() == 0
    monkeypatch.setenv("VV_SEED_OFFSET", "x")
    with pytest.raises(ValueError):
        fields.seed_offset()


@GUARD
def test_executed_files_cover_a_function_called_and_not_one_that_is_not(tmp_path):
    if not fields.monitoring_available():
        pytest.skip("sys.monitoring needs Python 3.12")
    src = tmp_path / "mod_under_watch.py"
    src.write_text("def called():\n    return 1\n\ndef not_called():\n    return 2\n")
    outer = fields.executed_files()  # the plugin is recording this test; step out and in with our own window
    fields.start_monitoring()
    ns = {}
    exec(compile(src.read_text(), str(src), "exec"), ns)
    ns["called"]()
    files = fields.executed_files()
    assert str(src) in files
    fields.start_monitoring()  # restart clears: nothing of the earlier window remains
    assert str(src) not in fields.executed_files()
    del outer


# --- scripts/check_skips.py ---

def _evidence(tmp_path, *rows):
    path = tmp_path / "ev.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [{"record": "run"}, *rows]) + "\n")
    return path


def _list(tmp_path, *rows):
    import yaml

    path = tmp_path / "skips.yml"
    path.write_text(yaml.safe_dump(list(rows)))
    return path


def _skip(test, reason="", outcome="skipped", **kw):
    return {"record": "test", "test": test, "outcome": outcome, "skip_reason": reason, "kind": "check",
            "objects": ["virgil.x"], "roots": ["mathematics"], **kw}


ROW = {"test": "tests/test_a.py::test_one", "category": "not-in-TAG", "reason": "main only", "message": "main-only"}


@GUARD
def test_a_skip_outside_the_list_fails_and_a_listed_one_passes(tmp_path, capsys):
    allow = _list(tmp_path, ROW)
    listed = _evidence(tmp_path, _skip("tests/test_a.py::test_one", "a main-only feature"))
    assert check_skips.main([str(listed), "--allowlist", str(allow)]) == 0
    other = _evidence(tmp_path, _skip("tests/test_a.py::test_one", "a main-only feature"),
                      _skip("tests/test_b.py::test_two", "whatever"))
    assert check_skips.main([str(other), "--allowlist", str(allow)]) == 1
    assert "UNLISTED SKIP tests/test_b.py::test_two" in capsys.readouterr().out


@GUARD
def test_a_listed_test_skipping_for_another_reason_fails(tmp_path):
    allow = _list(tmp_path, ROW)
    ev = _evidence(tmp_path, _skip("tests/test_a.py::test_one", "ruff is not installed"))
    assert check_skips.main([str(ev), "--allowlist", str(allow)]) == 1


@GUARD
def test_a_record_with_no_recorded_reason_is_covered_by_nothing(tmp_path):
    allow = _list(tmp_path, ROW)
    ev = _evidence(tmp_path, {k: v for k, v in _skip("tests/test_a.py::test_one").items() if k != "skip_reason"})
    assert check_skips.main([str(ev), "--allowlist", str(allow)]) == 1
    assert check_skips.main([str(_evidence(tmp_path, _skip("tests/test_a.py::test_one", ""))), "--allowlist", str(allow)]) == 1


@GUARD
def test_passing_tests_need_no_row_and_stale_rows_never_fail(tmp_path, capsys):
    allow = _list(tmp_path, ROW)
    ev = _evidence(tmp_path, _skip("tests/test_a.py::test_one", outcome="passed"))
    assert check_skips.main([str(ev), "--allowlist", str(allow)]) == 0
    assert "stale row" in capsys.readouterr().out


@GUARD
def test_malformed_rows_and_truncated_evidence_are_errors(tmp_path):
    for bad in ({**ROW, "category": "flaky"}, {**ROW, "test": "tests/*.py::test_*"}, {**ROW, "reason": ""},
                {k: v for k, v in ROW.items() if k != "category"}, {k: v for k, v in ROW.items() if k != "message"},
                {**ROW, "test": "tests/test_a.py::test_one[0]*"}, {**ROW, "test": "tests/test_a.py::test_["},
                {**ROW, "test": "tests/test_a.py::test"}):
        with pytest.raises(ValueError):
            check_skips.load_allowlist(_list(tmp_path, bad))
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError):
        check_skips.read_evidence(empty)
    check_skips.load_allowlist(_list(tmp_path, {**ROW, "test": "tests/test_a.py::test_one[*]"}))  # * in ids is fine
    check_skips.load_allowlist(_list(tmp_path, {**ROW, "test": "tests/test_a.py::TestSuite::test_case"}))  # a class


@GUARD
def test_nodes_whose_only_check_of_a_root_was_skipped_are_listed(tmp_path, capsys):
    allow = _list(tmp_path, ROW)
    ev = _evidence(
        tmp_path,
        _skip("tests/test_a.py::test_one", "main-only", objects=["virgil.a"], roots=["casa", "mathematics"]),
        _skip("tests/test_c.py::test_c", outcome="passed", objects=["virgil.a"], roots=["mathematics"]),
        _skip("tests/test_d.py::test_d", "x", kind="control", objects=["virgil.b"], roots=["casa"]),
        _skip("tests/test_e.py::test_e", "x", kind="reference", objects=["virgil.c"], roots=["literature", "self-consistency"]),
        _skip("tests/test_f.py::test_f", "x", objects=["virgil.d"], roots=["frap"]),
        _skip("tests/test_g.py::test_g", outcome="failed", objects=["virgil.d"], roots=["frank"]),
    )
    check_skips.main([str(ev), "--allowlist", str(allow)])
    out = capsys.readouterr().out
    assert "ONLY SKIPPED virgil.a: casa" in out and "mathematics" not in out.split("ONLY SKIPPED virgil.a:")[1].split("\n")[0]
    assert "virgil.b" not in out  # a control is not a check of the node
    assert "ONLY SKIPPED virgil.c: literature" in out and "virgil.c: literature, self" not in out  # reference counts
    assert "ONLY SKIPPED virgil.d: frank" in out  # frap is frank; a failed sibling does not hide it


@GUARD
def test_the_committed_list_is_well_formed():
    rows = check_skips.load_allowlist(check_skips.ALLOWLIST)
    assert rows and {r["category"] for r in rows} <= set(check_skips.CATEGORIES)
