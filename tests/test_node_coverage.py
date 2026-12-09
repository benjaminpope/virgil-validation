"""VR-1 V06: scripts/node_coverage.py.

A toy package has a function with an untested keyword branch. Coverage is measured in a subprocess with one context per
test (the contexts pytest-cov gives, ``<test id>|run``). Control: the branch that only a ``kind="guard"`` test, a failed
test, or a test of another node reaches is reported unexecuted; the branch a passing check of the node reaches is not.
"""
import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

import coverage  # noqa: E402,F401  (a dependency of vv: pyproject.toml)

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")

spec = importlib.util.spec_from_file_location("node_coverage", ROOT / "scripts" / "node_coverage.py")
node_coverage = importlib.util.module_from_spec(spec)
sys.modules["node_coverage"] = node_coverage
spec.loader.exec_module(node_coverage)

TOY = '''\
def scale(x, *, mode="a"):
    if mode == "a":
        return x * 2
    if mode == "b":
        return x * 3
    return x


class Box:
    unit = 1

    def get(self, flag=False):
        if flag:
            return 2
        return 1


def other():
    return 0
'''
INIT = "from .toy import scale, Box, other\n"
# lines of toy.py: 1 def, 2 if a, 3 return a, 4 if b, 5 return b, 6 return x; class at 9, get at 12, 13 if flag, 14 return 2, 15 return 1
DRIVER = '''
import sys
sys.path.insert(0, sys.argv[1])
import coverage
cov = coverage.Coverage(data_file=sys.argv[2], source=[sys.argv[1] + "/toyvirgil"])
cov.start()
import toyvirgil
from toyvirgil import toy
def ctx(name):
    cov.switch_context(name + "|run")
ctx("t.py::check_default"); toy.scale(1); toy.Box().get()
ctx("t.py::guard_b"); toy.scale(1, mode="b"); toy.Box().get(flag=True)
ctx("t.py::failed_c"); toy.scale(1, mode="c")
ctx("t.py::other_node"); toy.other(); toy.scale(1, mode="b")
cov.stop(); cov.save()
'''


def rec(test, objects, kind="check", outcome="passed"):
    return {"record": "test", "test": test, "objects": objects, "kind": kind, "outcome": outcome, "roots": ["mathematics"]}


@pytest.fixture()
def run(tmp_path):
    pkg = tmp_path / "toyvirgil"
    pkg.mkdir()
    (pkg / "toy.py").write_text(TOY)
    (pkg / "__init__.py").write_text(INIT)
    (tmp_path / "driver.py").write_text(DRIVER)
    data = tmp_path / ".coverage"
    subprocess.run([sys.executable, str(tmp_path / "driver.py"), str(tmp_path), str(data)], check=True)
    ev = tmp_path / "evidence.jsonl"
    ev.write_text("\n".join(json.dumps(r) for r in [
        {"record": "header"},
        rec("t.py::check_default", ["toyvirgil.scale", "toyvirgil.Box"]),
        rec("t.py::guard_b", ["toyvirgil.scale", "toyvirgil.Box"], kind="guard"),
        rec("t.py::failed_c", ["toyvirgil.scale"], outcome="failed"),
        rec("t.py::other_node", ["toyvirgil.other"]),
    ]) + "\n")
    graph = tmp_path / "graph.yml"
    graph.write_text("nodes:\n  toyvirgil.scale: {}\n  toyvirgil.Box: {}\n  toyvirgil.other: {}\n  toyvirgil.toy.Box.get: {}\n"
                     "  toyvirgil.missing: {}\n  toyvirgil.toy.scale.inner: {}\n  elsewhere.x: {}\n")
    return tmp_path, data, ev, graph


def test_untested_keyword_branch_is_unexecuted(run):
    tmp, data, ev, graph = run
    s = node_coverage.compute(tmp / "toyvirgil", [data], [ev], graph)
    scale = s["nodes"]["toyvirgil.scale"]
    # the default call reaches lines 2 and 3 only; the `mode="b"` branch (4-5) and the fall-through (6) are not run by
    # a passing check (the guard and the failed test reach them but do not count)
    assert scale["unexecuted_ranges"] == [[4, 6]]
    assert (scale["statements"], scale["executed"], scale["tests"]) == (5, 2, 1)
    assert scale["fraction"] == pytest.approx(0.4)


def test_class_and_method_nodes(run):
    tmp, data, ev, graph = run
    s = node_coverage.compute(tmp / "toyvirgil", [data], [ev], graph)
    box = s["nodes"]["toyvirgil.Box"]
    # import-time lines (the header, `unit = 1` and the method header) are not counted; the flag branch is unexecuted
    assert box["unexecuted_ranges"] == [[14, 14]]
    assert box["statements"] == 3
    get = s["nodes"]["toyvirgil.toy.Box.get"]
    assert get["tests"] == 0 and get["fraction"] == 0.0  # no check names that method: all its lines unexecuted


def test_other_node_and_unresolved(run):
    tmp, data, ev, graph = run
    s = node_coverage.compute(tmp / "toyvirgil", [data], [ev], graph)
    assert s["nodes"]["toyvirgil.other"]["fraction"] == 1.0
    assert s["unresolved"] == ["toyvirgil.missing", "toyvirgil.toy.scale.inner"]
    assert "elsewhere.x" not in s["unresolved"] and s["counts"] == {"nodes": 6, "resolved": 4, "unresolved": 2}


def test_cli_writes_summary_and_prints_caveat(run, capsys):
    tmp, data, ev, graph = run
    out = tmp / "coverage_summary.json"
    node_coverage.main(["--data", str(data), "--evidence", str(ev), "--package", str(tmp / "toyvirgil"),
                        "--graph", str(graph), "--out", str(out)])
    printed = capsys.readouterr().out
    assert "both branches of a `cond`" in printed and "toyvirgil.scale" in printed and "unexecuted: 4-6" in printed
    loaded = json.loads(out.read_text())
    assert loaded["schema"] == "node_coverage/1" and loaded["nodes"]["toyvirgil.scale"]["fraction"] == pytest.approx(0.4)
    assert loaded["shards_read"] == 1


def test_partial_shard_set_is_refused(run):
    tmp, data, ev, graph = run
    with pytest.raises(SystemExit, match="1 coverage shards given, 8 expected"):
        node_coverage.main(["--data", str(data), "--evidence", str(ev), "--package", str(tmp / "toyvirgil"),
                            "--graph", str(graph), "--out", str(tmp / "o.json"), "--expect-shards", "8"])
    assert not (tmp / "o.json").exists()
