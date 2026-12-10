"""Step 1 of VR-1 package V22: match virgil's `formula` nodes to other people's code.

Reads the formula nodes V20 sorted (``trust/node_kinds.json``), and for each one the first line of its
documentation (from virgil's source at the tag, read as text with ``ast`` through ``scripts/node_kinds.py``;
nothing is imported from virgil), and matches "<name tokens> | <first docstring line>" against the committed
table of regular expressions in ``design/external_equivalents.yml`` (``rules``). Each rule names the public
callables of installed packages the node would be compared with. Writes ``trust/external_candidates.json``:
every match, every unmatched node, and whether each named callable resolves in an installed package.

A match is a candidate, not a result: step 2 (``tests/test_external_equivalents.py``) pins the package's
conventions and compares numbers, and ``design/external_equivalents.yml`` (``nodes``) records the verdict
for every formula node.

    python scripts/match_external.py [--virgil ~/code/virgil] [--check]
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import subprocess
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
TABLE = ROOT / "design" / "external_equivalents.yml"
KINDS = ROOT / "trust" / "node_kinds.json"
OUT = ROOT / "trust" / "external_candidates.json"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import node_kinds as nk  # noqa: E402


def name_tokens(name):
    return nk.name_tokens(name)


def match_rules(rules, name, doc_first):
    """The rows of ``rules`` that match a node: case-insensitively against "<name tokens> | <first line>"
    (``name_only`` rows against the name tokens alone). ``name`` may be dotted: its last component counts."""
    tokens = name_tokens(name.split(".")[-1])
    text = f"{tokens} | {doc_first or ''}"
    return [r for r in rules if re.search(r["pattern"], tokens if r.get("name_only") else text, re.I)]


def formula_nodes(root=ROOT):
    """id -> record of the formula nodes of ``trust/node_kinds.json`` (kind formula, or a formula rule fired),
    with the docstring facts of ``trust/external_candidates.json`` when it has been generated."""
    model = json.loads((pathlib.Path(root) / "trust" / "node_kinds.json").read_text())
    ids = {i: n for i, n in model["nodes"].items() if n["kind"] == "formula" or "formula" in n["rules_fired"]}
    cand = pathlib.Path(root) / "trust" / "external_candidates.json"
    facts = json.loads(cand.read_text())["nodes"] if cand.exists() else {}
    return {i: {**n, **{k: facts[i][k] for k in ("doc_first", "has_source_line") if i in facts}} for i, n in ids.items()}


def candidates(root=ROOT):
    """id -> {"rules": [matched rule ids]} recomputed from the committed table and the committed docstring facts."""
    table = yaml.safe_load((pathlib.Path(root) / "design" / "external_equivalents.yml").read_text())
    out = {}
    for i, n in formula_nodes(root).items():
        out[i] = {"rules": [r["id"] for r in match_rules(table["rules"], i, n.get("doc_first", ""))]}
    return out


_PROBE = """
import importlib, json, sys
out = {}
for spec in json.load(sys.stdin):
    mod, _, attr = spec.partition(":")
    try:
        obj = importlib.import_module(mod)
    except Exception:
        out[spec] = "not importable here"
        continue
    for part in filter(None, attr.split(".")):
        if not hasattr(obj, part):
            out[spec] = "absent"
            break
        obj = getattr(obj, part)
    else:
        out[spec] = "present"
print(json.dumps(out))
"""


def callable_statuses(specs):
    """spec -> 'present' if ``module:attr.path`` imports here, 'absent' if the module imports but not the
    attribute, 'not importable here' otherwise (a package in its own environment, or not installed). The
    imports run in a child process: this module is imported by tests, and a dynamic import here would be an
    unresolved one in the test's import graph."""
    done = subprocess.run([sys.executable, "-c", _PROBE], input=json.dumps(sorted(set(specs))),
                          capture_output=True, text=True, check=True)
    return json.loads(done.stdout.strip().splitlines()[-1])


def doc_facts(virgil_repo):
    """id -> (first docstring line, whether a `Source:` line is present), from virgil's source at the tag."""
    rules = yaml.safe_load((ROOT / "design" / "node_kinds.yml").read_text())
    src = nk.Source(virgil_repo, rules["tag"])
    graph = yaml.safe_load((ROOT / "trust" / "graph.yml").read_text())
    out = {}
    for i in formula_nodes():
        hit = nk.resolve(src, i, graph["nodes"].get(i, {}).get("source") or [])
        doc = (ast.get_docstring(hit[1]) or "") if hit else ""
        first = doc.strip().splitlines()[0] if doc.strip() else ""
        out[i] = (first, bool(re.search(rules["formula"]["source_citation"], doc)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--virgil", default=str(pathlib.Path("~/code/virgil").expanduser()), help="a virgil git checkout")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--check", action="store_true", help="exit 1 if a formula node has no disposition in the table")
    args = ap.parse_args(argv)

    table = yaml.safe_load(TABLE.read_text())
    facts = doc_facts(args.virgil)
    nodes, unmatched = {}, []
    status = callable_statuses(c for r in table["rules"] for cs in r["packages"].values() for c in cs if ":" in c)
    for i, (first, has_source) in sorted(facts.items()):
        hits = match_rules(table["rules"], i, first)
        nodes[i] = {
            "doc_first": first, "has_source_line": has_source,
            "rules": [{"id": r["id"], "packages": {p: {c: status[c] if ":" in c else "named, not resolved"
                                                       for c in cs} for p, cs in r["packages"].items()}}
                      for r in hits],
        }
        if not hits:
            unmatched.append(i)
    result = {"table_rules": [r["id"] for r in table["rules"]], "count": len(nodes), "unmatched": unmatched,
              "nodes": nodes}
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    missing = sorted(set(nodes) - set(table["nodes"]))
    print(f"{len(nodes)} formula nodes, {len(nodes) - len(unmatched)} with a candidate, {len(unmatched)} unmatched; "
          f"{len(missing)} without a disposition")
    for i in unmatched:
        print("  unmatched:", i)
    if args.check and missing:
        print("no disposition:", *missing)
        sys.exit(1)


if __name__ == "__main__":
    main()
