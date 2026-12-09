"""Line coverage of each trust-graph node by its own checks (VR-1 package V06).

For every virgil node of ``trust/graph.yml`` this takes the lines of its source span (the ``def`` or ``class`` named by
the node id) and reports the fraction of those lines that were executed by a test that (1) is ``kind="check"``,
(2) validates that node (the node is among the ``objects`` of its claim) and (3) passed. It lists the line ranges that no
such test executed. There is no threshold and no verdict: the numbers and the ranges are the output.

Inputs (all produced by one run of the suite at TAG)::

    pytest --cov=virgil --cov-context=test --cov-report= --evidence evidence.jsonl      # writes .coverage
    python scripts/node_coverage.py --data .coverage --evidence evidence.jsonl \\
        --package PATH/TO/src/virgil --out coverage_summary.json

``--data`` and ``--evidence`` may be repeated (one pair per shard); contexts are test node ids, so shards simply add up.
A coverage context is ``<test id>|<phase>`` (pytest-cov); the phase (setup, run, teardown) is dropped, so a line run by a
fixture of the test counts as run by the test. The package may be any copy of the virgil source of the commit that was
measured: coverage files are matched to it by their path after the last ``/virgil/``.

Output ``coverage_summary.json`` (schema ``node_coverage/1``)::

    {"schema": "node_coverage/1", "caveat": "...", "package": "...",
     "counts": {"nodes": N, "resolved": R, "unresolved": U},
     "unresolved": ["virgil.x.y", ...],
     "nodes": {"virgil.x.y": {"file": "x.py", "span": [first, last], "statements": n, "executed": k, "fraction": k/n,
                              "unexecuted_ranges": [[first, last], ...], "tests": number of qualifying tests}, ...}}

``statements`` counts the executable lines of the span except those run at import time (the ``def``/``class`` headers,
decorators and, for a class, the statements directly in its body), because the suite imports every module whatever the
test. ``fraction`` is null when ``statements`` is 0. A range is the first line of the first unexecuted statement to the
first line of the last one in a run of consecutive unexecuted statements. A node with no qualifying test has fraction 0
(``tests`` 0), which is a statement about its checks, not about the node.

Caveat, printed with the numbers: under JAX tracing both branches of a ``cond`` (and every branch of a ``switch``) are
traced, so their lines count as executed even if one branch never ran on data. Conversely JAX caches a trace per process,
so the Python lines of a jitted function are credited to the first test that traced it; a node whose check ran after
another test traced the function reads too low. For jitted code a fraction is neither an upper bound nor independent of
test order and shard layout. Lines run in a subprocess are not seen at all.

``shards_read`` and ``shards_expected`` are in the summary; ``--expect-shards N`` refuses to write a summary from any other
number of ``--data`` files, so a missing shard cannot pass for a full run.
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import sys

import yaml

SCHEMA = "node_coverage/1"
CAVEAT = ("Under JAX tracing both branches of a `cond` (and every branch of a `switch`) count as executed, which pushes "
          "fractions of jitted code up. JAX caches a trace for the whole process, so the Python lines of a jitted function "
          "go to the first test that traced it (per shape and static arguments), which can push a node's fraction down when "
          "an earlier test, guard or other node's check traced it first. For jitted code a fraction is therefore neither a "
          "bound nor independent of test order and shard layout. Code run in a subprocess is not measured. Import-time lines "
          "(def/class headers, decorators, class-body statements) are excluded. No threshold and no verdict.")


# ------------------------------------------------------------------------------------------------ source spans
def _module_files(pkg, parts):
    """Candidate (file, rest-of-name) for dotted ``parts`` (without the package name), longest module first."""
    for i in range(len(parts), 0, -1):
        base = pkg.joinpath(*parts[:i])
        for f in (base.with_suffix(".py"), base / "__init__.py"):
            if f.is_file():
                yield f, parts[i:]
    f = pkg / "__init__.py"
    if f.is_file():
        yield f, parts


def _find(body, quals):
    """The top-level (or nested, by qualified name) def/class node named by ``quals``, or None."""
    node = None
    for q in quals:
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == q:
                node = n
                body = n.body
                break
        else:
            return None
    return node


def resolve(pkg, node_id, _depth=0):
    """(file relative to ``pkg``, ast node, tree) of the def/class a node id names, or None. Follows ``from .x import name``
    re-exports (three levels at most)."""
    parts = node_id.split(".")[1:]  # drop the package name
    for f, rest in _module_files(pkg, parts):
        if not rest:
            continue
        tree = ast.parse(f.read_text())
        node = _find(tree.body, rest)
        if node is not None:
            return f, node
        if _depth < 3:
            for n in tree.body:
                if isinstance(n, ast.ImportFrom) and any((a.asname or a.name) == rest[0] for a in n.names):
                    if n.level:
                        base = f.parent
                        for _ in range(n.level - 1):
                            base = base.parent
                        target = ".".join([pkg.name, *base.relative_to(pkg).parts, *([n.module] if n.module else [])])
                    else:
                        target = n.module or ""
                    if not target.startswith(pkg.name):
                        continue
                    orig = next(a.name for a in n.names if (a.asname or a.name) == rest[0])
                    got = resolve(pkg, ".".join([target, orig] + rest[1:]), _depth + 1)
                    if got:
                        return got
    return None


def import_time_lines(node):
    """Lines of ``node`` that run when the module is imported: its header and decorators and, for a class, its direct body
    statements and the headers of its methods."""
    def header(n):
        first = min([d.lineno for d in n.decorator_list] + [n.lineno])
        return set(range(first, n.lineno + 1))

    lines = header(node)
    if isinstance(node, ast.ClassDef):
        for n in node.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                lines |= header(n)
            else:
                lines |= set(range(n.lineno, (n.end_lineno or n.lineno) + 1))
    return lines


def statements_of(path, _cache={}):
    """The executable statement lines of a file, as coverage.py counts them."""
    if path not in _cache:
        from coverage.python import PythonParser
        p = PythonParser(filename=str(path))
        p.parse_source()
        _cache[path] = set(p.statements)
    return _cache[path]


# --------------------------------------------------------------------------------------------------- evidence
def qualifying_tests(evidence_paths):
    """{node id: set of test ids} over passed ``kind="check"`` claims (one record per claim)."""
    out = {}
    for p in evidence_paths:
        for line in pathlib.Path(p).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("record") != "test" or r.get("kind") != "check" or r.get("outcome") != "passed":
                continue
            for obj in r.get("objects", ()):
                out.setdefault(obj, set()).add(r["test"])
    return out


def graph_nodes(graph_path, prefix):
    g = yaml.safe_load(pathlib.Path(graph_path).read_text())
    return [n for n in g["nodes"] if n.startswith(prefix + ".")]


# ---------------------------------------------------------------------------------------------------- coverage
class Executed:
    """{package-relative file: {line: set(test ids)}} from coverage data files."""

    def __init__(self, data_paths, pkg_name):
        from coverage import CoverageData
        self.by_file = {}
        marker = f"/{pkg_name}/"
        for dp in data_paths:
            d = CoverageData(basename=str(dp))
            d.read()
            for fn in d.measured_files():
                norm = fn.replace("\\", "/")
                if marker not in norm:
                    continue
                rel = norm.rsplit(marker, 1)[1]
                store = self.by_file.setdefault(rel, {})
                for line, ctxs in d.contexts_by_lineno(fn).items():
                    store.setdefault(line, set()).update(c.split("|", 1)[0] for c in ctxs if c)

    def lines_run_by(self, rel, tests):
        return {ln for ln, ctxs in self.by_file.get(rel, {}).items() if ctxs & tests}


def ranges(missing, statements):
    """Collapse the unexecuted statement lines into [first, last] runs of consecutive statements."""
    order = sorted(statements)
    out, cur = [], None
    for ln in order:
        if ln in missing:
            cur = [ln, ln] if cur is None else [cur[0], ln]
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return out


def compute(pkg, data_paths, evidence_paths, graph, prefix=None, expected_shards=None):
    pkg = pathlib.Path(pkg)
    prefix = prefix or pkg.name
    tests = qualifying_tests(evidence_paths)
    ex = Executed(data_paths, pkg.name)
    nodes, unresolved = {}, []
    for nid in graph_nodes(graph, prefix):
        got = resolve(pkg, nid)
        if got is None:
            unresolved.append(nid)
            continue
        f, node = got
        rel = f.relative_to(pkg).as_posix()
        span = (min([d.lineno for d in node.decorator_list] + [node.lineno]), node.end_lineno)
        stmts = {s for s in statements_of(f) if span[0] <= s <= span[1]} - import_time_lines(node)
        mine = tests.get(nid, set())
        run = ex.lines_run_by(rel, mine)
        missing = stmts - run
        nodes[nid] = {"file": rel, "span": list(span), "statements": len(stmts), "executed": len(stmts) - len(missing),
                      "fraction": (len(stmts) - len(missing)) / len(stmts) if stmts else None,
                      "unexecuted_ranges": ranges(missing, stmts), "tests": len(mine)}
    return {"schema": SCHEMA, "caveat": CAVEAT, "package": str(pkg),
            "shards_read": len(data_paths), "shards_expected": expected_shards,
            "counts": {"nodes": len(nodes) + len(unresolved), "resolved": len(nodes), "unresolved": len(unresolved)},
            "unresolved": sorted(unresolved), "nodes": dict(sorted(nodes.items()))}


def render(summary):
    lines = ["CAVEAT: " + summary["caveat"], ""]
    for nid, r in summary["nodes"].items():
        frac = "n/a " if r["fraction"] is None else f"{100 * r['fraction']:5.1f}%"
        rng = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in r["unexecuted_ranges"])
        lines.append(f"{nid}  {frac} ({r['executed']}/{r['statements']} lines, {r['tests']} checks)  {r['file']}  unexecuted: {rng or '-'}")
    c = summary["counts"]
    lines += ["", f"{c['resolved']} of {c['nodes']} nodes resolve to a def or class; unresolved: {', '.join(summary['unresolved']) or '-'}"]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", action="append", required=True, help="coverage data file (repeatable)")
    ap.add_argument("--evidence", action="append", required=True, help="evidence.jsonl of the same run (repeatable)")
    ap.add_argument("--package", required=True, help="the virgil package directory (src/virgil) of the measured commit")
    ap.add_argument("--graph", default=str(pathlib.Path(__file__).resolve().parents[1] / "trust" / "graph.yml"))
    ap.add_argument("--out", default="coverage_summary.json")
    ap.add_argument("--expect-shards", type=int, default=None, help="refuse unless exactly this many --data files are given")
    a = ap.parse_args(argv)
    if a.expect_shards is not None and len(a.data) != a.expect_shards:
        sys.exit(f"node_coverage: {len(a.data)} coverage shards given, {a.expect_shards} expected: refusing a partial summary")
    summary = compute(a.package, a.data, a.evidence, a.graph, expected_shards=a.expect_shards)
    pathlib.Path(a.out).write_text(json.dumps(summary, indent=1) + "\n")
    print(render(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
