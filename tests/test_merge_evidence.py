"""VR-1 V03: sharding (src/evidence/shard.py) and scripts/merge_evidence.py.

A small project is run serially and in two shards, in subprocesses; the merged shard evidence must equal the serial
evidence record for record (apart from ``shard`` and ``duration_s``). Controls: a missing shard, a duplicated shard,
a mixed header and a manifest from another run each make the merge refuse."""
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(ROOT / "src"))
from evidence import shard as shardmod  # noqa: E402

merge_evidence = _load("merge_evidence", ROOT / "scripts" / "merge_evidence.py")

TESTS = {
    "test_a.py": '''
import pytest
@pytest.mark.validates("virgil.a", roots=["mathematics"])
def test_one(): pass
@pytest.mark.validates("virgil.a", roots=["mathematics"])
@pytest.mark.parametrize("x", [1, 2, 3])
def test_param(x): assert x
@pytest.mark.validates("virgil.a", roots=["mathematics"])
def test_skipped(): pytest.skip("on purpose")
''',
    "test_b.py": '''
import pytest
pytestmark = [pytest.mark.validates("virgil.b", roots=["mathematics"]),
              pytest.mark.validates("virgil.b2", roots=["statistics"])]  # two claims: two records, one id
def test_two_claims(): pass
def test_other(): pass
''',
    "test_c.py": '''
import pytest
@pytest.mark.validates("virgil.c", roots=["mathematics"])
def test_c(): pass
''',
    # a module that skips itself at import: recorded from the file, in the shard that owns it
    "test_d_skips_at_import.py": '''
import pytest
pytest.importorskip("no_such_module_for_vv_shard_test")
@pytest.mark.validates("virgil.d", roots=["mathematics"])
def test_d(): pass
''',
    # not in the table: goes to the last shard
    "test_e_unlisted.py": '''
import pytest
@pytest.mark.validates("virgil.e", roots=["mathematics"])
def test_e(): pass
''',
}
TABLE = "files:\n  test_a.py: 30\n  test_b.py: 20\n  test_c.py: 20\n  test_d_skips_at_import.py: 1\n"


def _records(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines()]


def _run(d, *args):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTEST_ADDOPTS": "", "VV_SHARD": ""}
    from importlib import metadata
    registered = any(e.name == "shard" for e in metadata.entry_points(group="pytest11"))
    plugin = [] if registered else ["-p", "evidence.shard"]  # an environment installed before the entry point existed
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *plugin, "--shard-table", str(d / "shards.yml"), *args]
    return subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("sharded")
    (d / "pytest.ini").write_text("[pytest]\n")
    for name, text in TESTS.items():
        (d / name).write_text(text)
    (d / "shards.yml").write_text(TABLE)
    _run(d, "--collect-only", "--shard-manifest", "manifest.json")
    _run(d, "--evidence", "serial.jsonl")
    for k in (1, 2):
        _run(d, "--shard", f"{k}/2", "--evidence", f"s{k}.jsonl")
    return d


def _normal(records):
    return [{k: v for k, v in r.items() if k not in ("shard", "duration_s")} for r in records]


# --- packing ---

def test_pack_is_greedy_longest_first_and_deterministic():
    plan = shardmod.pack({"a": 30, "b": 20, "c": 20, "d": 1}, 2)
    assert plan == {"a": 1, "b": 2, "c": 2, "d": 1}  # a (30) alone; b, c (40) together; d (1) on the lighter
    assert shardmod.pack({"a": 30, "b": 20, "c": 20, "d": 1}, 2) == plan
    assert shardmod.loads({"a": 30, "b": 20, "c": 20, "d": 1}, 2) == [31, 40]


def test_a_file_missing_from_the_table_goes_to_the_last_shard():
    plan = shardmod.pack({"a": 5}, 4)
    assert shardmod.shard_of("a", plan, 4) == 1
    assert shardmod.shard_of("new_file.py", plan, 4) == 4


@pytest.mark.parametrize("bad", ["0/2", "3/2", "x", "1/0", "1-2"])
def test_a_malformed_shard_is_refused(bad):
    with pytest.raises(ValueError):
        shardmod.parse_shard(bad)


def test_the_committed_table_packs_every_listed_test_file_into_eight_shards():
    durations = shardmod.load_durations()
    assert durations and all(name.startswith("tests/test_") for name in durations)
    assert max(shardmod.loads(durations, 8)) < 45 * 60
    assert set(shardmod.pack(durations, 8).values()) == set(range(1, 9))


# --- sharded = serial ---

def test_shards_partition_the_tests_and_merge_equal_to_the_serial_run(runs):
    d = runs
    out = d / "merged.jsonl"
    rc = merge_evidence.main([str(out), str(d / "s1.jsonl"), str(d / "s2.jsonl"), "--manifest", str(d / "manifest.json")])
    assert rc == 0
    (hs, *serial), (hm, *merged) = _records(d / "serial.jsonl"), _records(out)
    assert _normal(merged) == _normal(serial)  # records, and their order, equal to a serial run's
    # a: 5 records, b: 2 tests x 2 claims, c, d (a collection skip) and e: 1 each
    assert len(serial) == 12 and any(r.get("phase") == "collection" for r in serial)
    assert hm["deselected"] == hs["deselected"] == 0 and hm["invocation"]["deselected"] == 0  # sharding deselects nothing
    assert hm["virgil_tree_digest"] == hs["virgil_tree_digest"]
    assert [m["shard"] for m in hm["merged"]] == ["1/2", "2/2"]
    assert all(len(m["sha256"]) == 64 for m in hm["merged"])


def test_each_record_carries_its_shard_and_no_test_runs_in_both(runs):
    d = runs
    by_shard = {k: {r["test"] for r in _records(d / f"s{k}.jsonl")[1:]} for k in (1, 2)}
    assert not by_shard[1] & by_shard[2]
    assert {r["shard"] for r in _records(d / "s1.jsonl")[1:]} == {"1/2"}
    # the packing: test_a (30) alone; test_b and test_c together; the unlisted file in the last shard
    assert {t.split("::")[0] for t in by_shard[1]} == {"test_a.py", "test_d_skips_at_import.py"}
    assert {t.split("::")[0] for t in by_shard[2]} == {"test_b.py", "test_c.py", "test_e_unlisted.py"}


def test_the_manifest_lists_every_id_of_a_serial_run(runs):
    ids = json.loads((runs / "manifest.json").read_text())["ids"]
    assert {r["test"] for r in _records(runs / "serial.jsonl")[1:]} == set(ids)


# --- controls: the merge must refuse ---

def _merge(d, tmp_path, *inputs, manifest="manifest.json"):
    return merge_evidence.main([str(tmp_path / "out.jsonl"), *map(str, inputs), "--manifest", str(d / manifest)])


def test_control_a_missing_shard_fails_the_merge(runs, tmp_path, capsys):
    assert _merge(runs, tmp_path, runs / "s1.jsonl") == 1
    assert "absent from the merge" in capsys.readouterr().err
    assert not (tmp_path / "out.jsonl").exists()


def test_control_a_duplicated_shard_fails_the_merge(runs, tmp_path, capsys):
    assert _merge(runs, tmp_path, runs / "s1.jsonl", runs / "s1.jsonl", runs / "s2.jsonl") == 1
    err = capsys.readouterr().err
    assert "test id in" in err and "appears in both" in err


def test_control_a_mixed_header_fails_the_merge(runs, tmp_path, capsys):
    header, *records = _records(runs / "s2.jsonl")
    for field, mutate in (("virgil_tree_digest", lambda h: h.update(virgil_tree_digest="0" * 64)),
                          ("validation_commit", lambda h: h.update(validation_commit="f" * 40)),
                          ("virgil.commit", lambda h: h["virgil"].update(commit="e" * 40)),
                          ("virgil.dirty", lambda h: h["virgil"].update(dirty=not h["virgil"].get("dirty"))),
                          ("validation_dirty", lambda h: h.update(validation_dirty=not h.get("validation_dirty")))):
        h = json.loads(json.dumps(header))
        mutate(h)
        bad = tmp_path / "bad.jsonl"
        bad.write_text("\n".join(json.dumps(x) for x in [h, *records]) + "\n")
        assert _merge(runs, tmp_path, runs / "s1.jsonl", bad) == 1
        assert f"{field} differs" in capsys.readouterr().err


def test_control_a_manifest_from_another_collection_fails_the_merge(runs, tmp_path, capsys):
    ids = json.loads((runs / "manifest.json").read_text())["ids"]
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"ids": [*ids, "test_f.py::test_new"]}))
    assert merge_evidence.main([str(tmp_path / "o.jsonl"), str(runs / "s1.jsonl"), str(runs / "s2.jsonl"),
                                "--manifest", str(other)]) == 1
    assert "test_f.py::test_new" in capsys.readouterr().err


def test_a_file_without_a_header_is_refused(runs, tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"record": "test", "test": "x"}) + "\n")
    assert _merge(runs, tmp_path, bad) == 1
    assert "no run header" in capsys.readouterr().err


# --- the fast lane of tests.yml (scripts/ci_lane.py) ---

ci_lane = _load("ci_lane", ROOT / "scripts" / "ci_lane.py")


@pytest.mark.parametrize("files, expected", [
    ([("A", "tests/test_new.py"), ("A", "tests/test_new2.py")], ("fast", ["tests/test_new.py", "tests/test_new2.py"])),
    ([("A", "docs/new.md")], ("full", [])),  # tests read docs/
    ([("A", "oidb/trackb/new.json")], ("full", [])),
    ([("A", "tests/test_x.py"), ("A", "docs/new.md")], ("full", [])),
    ([("M", "tests/test_old.py")], ("full", [])),  # a modified test
    ([("D", "docs/old.md")], ("full", [])),  # a deletion
    ([("A", "tests/conftest.py")], ("full", [])),  # new collection config
    ([("A", "tests/test_x.py"), ("A", "src/evidence/new.py")], ("full", [])),  # new file on the surface
    ([("A", "tests/helper_new.py")], ("full", [])),  # a helper on the surface
    ([("A", "pytest.ini")], ("full", [])),
    ([("A", "pyproject.toml")], ("full", [])),
    ([], ("full", [])),
])
def test_the_fast_lane_is_only_for_new_files_outside_the_protected_surface(files, expected):
    assert ci_lane.lane(files) == expected


def test_a_file_that_holds_another_header_or_two_shards_is_refused(runs, tmp_path, capsys):
    lines = (runs / "s1.jsonl").read_text() + (runs / "s2.jsonl").read_text()  # two files concatenated
    cat = tmp_path / "cat.jsonl"
    cat.write_text(lines)
    assert _merge(runs, tmp_path, cat) == 1
    assert "not a test record" in capsys.readouterr().err
    header, *records = _records(runs / "s1.jsonl")
    records[0] = {**records[0], "shard": "2/2"}
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text("\n".join(json.dumps(x) for x in [header, *records]) + "\n")
    assert _merge(runs, tmp_path, mixed, runs / "s2.jsonl") == 1
    assert "more than one shard" in capsys.readouterr().err


def test_vv_shard_is_restored_after_a_sharded_run(runs):
    d = runs
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTEST_ADDOPTS": "", "VV_SHARD": ""}
    code = ("import pytest, os; rc = pytest.main(['-q', '-p', 'no:cacheprovider', '--shard', '1/2', '--shard-table', 'shards.yml',"
            " '--collect-only']); print('VV_SHARD=' + repr(os.environ.get('VV_SHARD')))")
    out = subprocess.run([sys.executable, "-c", code], cwd=d, env=env, capture_output=True, text=True).stdout
    assert "VV_SHARD=''" in out


def test_a_shard_that_wrote_nothing_is_not_merged_silently(runs, tmp_path, capsys):
    empty = tmp_path / "empty.jsonl"  # a header and no record: a shard that crashed, or owned nothing
    empty.write_text(json.dumps(_records(runs / "s2.jsonl")[0]) + "\n")
    assert _merge(runs, tmp_path, runs / "s1.jsonl", empty) == 1
    err = capsys.readouterr().err
    assert "shards without records" in err


@pytest.mark.parametrize("path", ["tests/test_data.json", "tests/fixtures/test_x.py", "tests/test_a b.py", "tests/test_x.txt"])
def test_the_fast_lane_takes_only_plain_new_test_modules(path):
    assert ci_lane.lane([("A", path)]) == ("full", [])


@pytest.mark.parametrize("text", ["files: [1, 2]\n", "files:\n  a.py: -1\n", "files:\n  a.py: .nan\n", "files:\n  a.py: x\n"])
def test_a_malformed_durations_table_is_a_usage_error(tmp_path, text):
    table = tmp_path / "t.yml"
    table.write_text(text)
    with pytest.raises(ValueError):
        shardmod.load_durations(table)
