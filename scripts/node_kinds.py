"""Sort the single-root nodes of the trust graph by kind (VR-1 package V20).

Kinds: structure, formula, transform, procedure. The rules are in ``design/node_kinds.yml`` and were
committed before this script was first run on the graph. The script reads virgil's source at the tag as
text (``git show TAG:path``) and parses it with ``ast``; it imports and computes nothing from virgil.

    ~/.claude/bin/pyquick .venv/bin/python scripts/node_kinds.py --virgil ~/code/virgil
    ... scripts/node_kinds.py --model trust.json        # deployed verdicts instead of a rebuild

Selection: virgil nodes whose verdict is ``verified`` and whose only strong root is mathematics (see the
``selection`` block of the rules). Without ``--model`` the verdicts are rebuilt with ``scripts/trust.py``
from the committed graph, ledger and evidence.
"""
from __future__ import annotations

import argparse
import ast
import collections
import copy
import hashlib
import json
import pathlib
import re
import subprocess
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
RULES = ROOT / "design" / "node_kinds.yml"


# ----------------------------------------------------------------------------------------------- source
class Source:
    """virgil's source at a tag, read with ``git show``; parsed files are cached."""

    def __init__(self, repo, tag):
        self.repo, self.tag = str(repo), tag
        self._trees = {}

    def git(self, *args):
        return subprocess.run(["git", "-C", self.repo, *args], capture_output=True, text=True, check=True).stdout

    def commit(self):
        return self.git("rev-parse", self.tag + "^{commit}").strip()

    def files(self):
        return [p for p in self.git("ls-tree", "-r", "--name-only", self.tag, "src/virgil").split() if p.endswith(".py")]

    def tree(self, path):
        if path not in self._trees:
            try:
                text = self.git("show", f"{self.tag}:{path}")
            except subprocess.CalledProcessError:
                self._trees[path] = None
            else:
                self._trees[path] = ast.parse(text)
        return self._trees[path]


# ------------------------------------------------------------------------------------------ rule pieces
def name_tokens(name):
    """'GaussianRing' / 'cvis_uniform_disk' -> 'gaussian ring' / 'cvis uniform disk'."""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)
    return re.sub(r"[_\s]+", " ", s).strip().lower()


def imports_of(tree):
    """local name -> dotted module path it is bound to, over every import in the file."""
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                out[(a.asname or a.name).split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            for a in n.names:
                out[a.asname or a.name] = n.module + "." + a.name
    return out


def _is_sequence_or_string(n):
    return _is_string(n) or isinstance(n, (ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp))


def _is_string(n):
    return isinstance(n, ast.JoinedStr) or (isinstance(n, ast.Constant) and isinstance(n.value, str))


def arithmetic_in(span, operators):
    """First arithmetic operator found in ``span`` (annotations skipped), as a short string, else None."""
    ops = {getattr(ast, o) for o in operators}
    found = []

    def visit(n):
        if found:
            return
        if isinstance(n, ast.BinOp) and type(n.op) in ops and not (
            isinstance(n.op, (ast.Mod, ast.Add, ast.Mult)) and (_is_sequence_or_string(n.left) or _is_sequence_or_string(n.right))
        ) and not (isinstance(n.op, ast.Div) and (_is_string(n.left) or _is_string(n.right))):
            found.append(type(n.op).__name__)
            return
        if isinstance(n, ast.AugAssign) and type(n.op) in ops and not _is_sequence_or_string(n.value):
            found.append("Aug" + type(n.op).__name__)
            return
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and not (
            isinstance(n.operand, ast.Constant) and isinstance(n.operand.value, (int, float, complex))
        ):
            found.append("USub")
            return
        for field, value in ast.iter_fields(n):
            if field in ("annotation", "returns"):
                continue
            for c in value if isinstance(value, list) else [value]:
                if isinstance(c, ast.AST):
                    visit(c)

    visit(span)
    return found[0] if found else None


def library_call_in(span, imports, libraries, builtins=(), methods=()):
    """First call into a numerical library (by import), a numeric built-in or an array-method name, else None."""
    libs = set(libraries)
    for n in ast.walk(span):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id in builtins and f.id not in imports:
                return "builtins." + f.id
            if isinstance(f, ast.Attribute) and f.attr in methods:
                return "method." + f.attr
            while isinstance(f, ast.Attribute):
                f = f.value
            if isinstance(f, ast.Name) and f.id in imports and imports[f.id].split(".")[0] in libs:
                return imports[f.id]
    return None


# ----------------------------------------------------------------------------------- resolving a node
def find_span(tree, qual):
    """(def node, chain of parent defs) for the dotted ``qual`` list in ``tree``, or None."""
    body, chain, found = tree.body, [], None
    for name in qual:
        found = None
        for b in body:
            if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and b.name == name:
                found = b
                break
        if found is None:
            return None
        chain.append(found)
        body = found.body
    return found, chain[:-1]


def resolve(src, node_id, source_files):
    """(path, span node, parent chain) for a node id like virgil.models.Image.model_on_grid, or None.

    Order: a def found by dotted name; a method inherited from a base class of the named class; the whole
    module when the id names the module of one of the node's source files.
    """
    parts = node_id.split(".")[1:]
    for path in source_files:
        mod = path[len("src/"):-3].replace("/", ".").removesuffix(".__init__").split(".")[1:]
        tree = src.tree(path)
        if tree is not None and parts[:len(mod)] == mod and len(parts) > len(mod):
            hit = find_span(tree, parts[len(mod):])
            if hit:
                return path, hit[0], hit[1]
    if len(parts) >= 2:
        inherited = _inherited(src, parts)
        if inherited:
            return inherited
    for path in source_files:
        tree = src.tree(path)
        if tree is None:
            continue
        for start in range(len(parts)):
            hit = find_span(tree, parts[start:])
            if hit:
                return path, hit[0], hit[1]
    alias = resolve_alias(src, parts, source_files)
    if alias:
        return alias
    for path in source_files:
        if path[len("src/"):-3].replace("/", ".").removesuffix(".__init__") == node_id:
            tree = copy.copy(src.tree(path))
            if tree is not None:
                tree.name = parts[-1]
                tree.lineno, tree.end_lineno = 1, len(src.git("show", f"{src.tag}:{path}").splitlines())
                return path, tree, []
    return None


def _inherited(src, parts):
    """A method of the named class, defined on one of its bases (names are looked up across the package)."""
    seen, todo = set(), [parts[-2]]
    child = [c for _, c in class_index(src).get(parts[-2], ())][:1]
    while todo:
        cname = todo.pop(0)
        if cname in seen:
            continue
        seen.add(cname)
        for path, cls in class_index(src).get(cname, ()):
            hit = find_span(cls, [parts[-1]])
            if hit:
                return path, hit[0], child + ([cls] if cls not in child else [])
            todo.extend(b.attr if isinstance(b, ast.Attribute) else getattr(b, "id", "") for b in cls.bases)
    return None


def alias_target(tree, name):
    """The name that module-level ``name = <Name>`` or ``name = f("name", <Name>)`` points at, else None."""
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            v = n.value
            if isinstance(v, ast.Name):
                return v.id
            if isinstance(v, ast.Call):
                names = [a.id for a in v.args if isinstance(a, ast.Name)]
                if names:
                    return names[-1]
    return None


def resolve_alias(src, parts, source_files):
    """Resolve a module-level alias to the span of its target (same file); the result carries alias_of."""
    for path in source_files:
        tree = src.tree(path)
        target = alias_target(tree, parts[-1]) if tree is not None else None
        if target:
            hit = find_span(tree, [target])
            if hit:
                return path, hit[0], hit[1] + [("alias", target)]
    return None


def class_index(src):
    """class name -> [(path, ClassDef)] over every file of the package (cached)."""
    if not hasattr(src, "_cls"):
        src._cls = collections.defaultdict(list)
        for path in src.files():
            for n in ast.walk(src.tree(path)):
                if isinstance(n, ast.ClassDef):
                    src._cls[n.name].append((path, n))
    return src._cls


def class_bases(src):
    """class name -> set of base names, over every file of the package."""
    out = collections.defaultdict(set)
    for path in src.files():
        tree = src.tree(path)
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef):
                for b in n.bases:
                    out[n.name].add(b.attr if isinstance(b, ast.Attribute) else getattr(b, "id", ""))
    return out


def descends_from(name, targets, bases):
    """The first of ``targets`` that class ``name`` descends from (not itself), else None."""
    seen, todo = set(), [name]
    while todo:
        c = todo.pop()
        if c in targets and c != name:
            return c
        if c in seen:
            continue
        seen.add(c)
        todo.extend(sorted(bases.get(c, ())))
    return None


# ------------------------------------------------------------------------------------------- classify
def classify_span(span, parents, tree, bases, rules, table=None):
    """(kind, rule, rules_fired) for one resolved node."""
    fired = {}
    doc = ast.get_docstring(span) or ""
    first = doc.strip().splitlines()[0] if doc.strip() else ""

    # transform
    t = rules["transform"]
    targets = set(t["base_classes"])
    hit = None
    if isinstance(span, ast.ClassDef):
        if span.name in targets:
            hit = span.name
            fired["transform"] = f"transform:is-base-class:{hit}"
        else:
            hit = descends_from(span.name, targets, bases)
            if hit:
                fired["transform"] = f"transform:subclass-of:{hit}"
    if hit is None:
        for p in parents:
            if isinstance(p, ast.ClassDef):
                h = p.name if p.name in targets else descends_from(p.name, targets, bases)
                if h:
                    fired["transform"] = f"transform:method-of-subclass:{p.name}"
                    hit = h
                    break
    if hit is None and not parents and isinstance(span, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if re.search(t["function_name"], span.name, re.I):
            fired["transform"] = "transform:function-name"
        elif first and re.search(t["function_doc"], first, re.I):
            fired["transform"] = "transform:function-doc"

    # formula
    f = rules["formula"]
    cited = [ln for ln in doc.splitlines() if re.search(f["source_citation"], ln)]
    if cited and not any(re.search(f.get("source_exclude", r"(?!)"), ln) for ln in cited):
        fired["formula"] = "formula:source-citation"
    else:
        tag = "table" if table is not None else "standin-table"
        for row in table if table is not None else f["table"]:
            text = name_tokens(span.name) + ("" if row.get("name_only") else " | " + first.lower())
            if re.search(row["pattern"], text, re.I):
                fired["formula"] = f"formula:{tag}:{row['id']}"
                break

    # structure
    s = rules["structure"]
    if arithmetic_in(span, s["operators"]) is None and library_call_in(span, imports_of(tree), s["libraries"], s.get("numeric_builtins", ()), s.get("numeric_methods", ())) is None:
        fired["structure"] = "structure:no-arithmetic-no-library"

    for kind in rules["priority"]:
        if kind == "procedure":
            return "procedure", "procedure:default", []
        if kind in fired:
            return kind, fired[kind], [k for k in rules["priority"] if k in fired]
    raise AssertionError("priority list must end in procedure")


def delegated_calls(span, tree):
    """Names a structure node calls that are virgil's own: module-level defs of the file, relative imports,
    and ``self.<method>``. Informational: the structure rule is about the node's own span, and a node that
    delegates here may still hide arithmetic in the callee (a downstream user must not treat it as inert)."""
    local = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    local |= {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level for a in n.names}
    out = set()
    for n in ast.walk(span):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id in local and f.id != getattr(span, "name", None):
                out.add(f.id)
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "self":
                out.add("self." + f.attr)
    return sorted(out)


# -------------------------------------------------------------------------------------------- selection
def select_nodes(model, sel):
    """Ids of the nodes the rules select, sorted."""
    return sorted(
        i for i, n in model["nodes"].items()
        if i.startswith(sel["id_prefix"]) and n["verdict"] == sel["verdict"] and set(n["strong"]) == set(sel["strong_roots"])
    )


def load_model(args):
    if args.model:
        return json.load(open(args.model))
    sys.path.insert(0, str(ROOT / "scripts"))
    import trust  # noqa: E402

    graph = yaml.safe_load(open(ROOT / "trust" / "graph.yml"))
    ledger = yaml.safe_load(open(ROOT / "trust" / "ledger.yml"))
    paths = [ROOT / "trust" / "evidence" / "latest.jsonl", ROOT / "trust" / "evidence" / "virgil.jsonl"]
    runs, records = trust.load_evidence(paths, virgil=pathlib.Path(args.virgil))
    return trust.build(graph, ledger, records, runs, pathlib.Path(args.virgil))


def entry_for(i, graph, src, bases, rules, table=None):
    """The output record of one node."""
    files = graph["nodes"].get(i, {}).get("source") or []
    hit = resolve(src, i, files)
    if hit is None:
        return {"kind": "procedure", "rule": "unresolved", "rules_fired": [], "borderline": False,
                "resolved": False, "source": files}
    path, span, parents = hit
    alias = [p[1] for p in parents if isinstance(p, tuple)]
    parents = [p for p in parents if not isinstance(p, tuple)]
    kind, rule, fired = classify_span(span, parents, src.tree(path), bases, rules, table)
    out = {"kind": kind, "rule": rule, "rules_fired": fired, "borderline": len(fired) > 1,
           "resolved": True, "source": path, "lines": [span.lineno, span.end_lineno]}
    if alias:
        out["alias_of"] = alias[0]
    if kind == "structure":
        out["delegates_to"] = delegated_calls(span, src.tree(path))
    return out


def sort_nodes(model, graph, src, rules, table=None):
    bases = class_bases(src)
    return {i: entry_for(i, graph, src, bases, rules, table) for i in select_nodes(model, rules["selection"])}


def other_nodes(model, graph, src, rules, table=None):
    """The same static sort for every other virgil node of the graph (kind and rule only), so a node that
    becomes single-root at the freeze already has a kind. These are not part of the single-root count."""
    bases = class_bases(src)
    chosen = set(select_nodes(model, rules["selection"]))
    out = {}
    for i in sorted(graph["nodes"]):
        if i.startswith(rules["selection"]["id_prefix"]) and i not in chosen:
            e = entry_for(i, graph, src, bases, rules, table)
            out[i] = {"kind": e["kind"], "rule": e["rule"], "borderline": e["borderline"], "resolved": e["resolved"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--virgil", default=str(pathlib.Path("~/code/virgil").expanduser()), help="a virgil git checkout")
    ap.add_argument("--rules", default=str(RULES))
    ap.add_argument("--table", default=None, help="a formula table (yaml list of {id, pattern}); default: the stand-in in the rules, which V22 replaces")
    ap.add_argument("--model", default=None, help="a trust.json of deployed verdicts, instead of rebuilding them")
    ap.add_argument("--out", default=str(ROOT / "trust" / "node_kinds.json"))
    args = ap.parse_args(argv)

    rules_text = pathlib.Path(args.rules).read_text()
    rules = yaml.safe_load(rules_text)
    src = Source(args.virgil, rules["tag"])
    if src.commit() != rules["tag"]:
        sys.exit(f"{rules['tag']} does not resolve in {args.virgil}")
    table = yaml.safe_load(open(args.table)) if args.table else None
    model = load_model(args)
    graph = yaml.safe_load(open(ROOT / "trust" / "graph.yml"))
    nodes = sort_nodes(model, graph, src, rules, table)

    counts = collections.Counter(n["kind"] for n in nodes.values())
    table_text = pathlib.Path(args.table).read_text() if args.table else None
    evidence_commits = sorted({r.get("virgil") for r in model.get("runs", []) if r.get("virgil")})
    result = {
        "tag": rules["tag"],
        "rules_sha256": hashlib.sha256(rules_text.encode()).hexdigest(),
        "formula_table": {"source": args.table or "design/node_kinds.yml (stand-in for V22's table)",
                          "stand_in": args.table is None,
                          "sha256": hashlib.sha256((table_text or rules_text).encode()).hexdigest()},
        "evidence_virgil_commits": evidence_commits,
        "evidence_matches_tag": evidence_commits == [rules["tag"]] if evidence_commits else None,
        "verdict_source": args.model or "rebuilt by scripts/trust.py from committed graph, ledger and evidence",
        "count": len(nodes),
        "counts": {k: counts.get(k, 0) for k in ("structure", "formula", "transform", "procedure")},
        "borderline": sorted(i for i, n in nodes.items() if n["borderline"]),
        "unresolved": sorted(i for i, n in nodes.items() if not n["resolved"]),
        "nodes": nodes,
        "other_virgil_nodes": other_nodes(model, graph, src, rules, table),
    }
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(result["count"], result["counts"], "borderline", len(result["borderline"]), "unresolved", len(result["unresolved"]))


if __name__ == "__main__":
    main()
