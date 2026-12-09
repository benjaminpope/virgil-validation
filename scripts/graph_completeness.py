"""Completeness of the trust graph (rule N12, package V10).

Three questions, answered from virgil's source at two commits (read with ``git archive``, never installed):

1. **Public API.** Every callable or class defined at the top level of a public module of virgil at TAG
   (no leading underscore anywhere in the dotted path, none in the name) is a node of ``trust/graph.yml``
   or a named row ``{name, reason}`` of ``trust/excluded.yml``. Names, never patterns.
2. **Converse.** Every ``virgil.*`` node resolves at TAG or at PIN. Nodes that resolve at neither are listed.
3. **Edges.** A node whose code reaches another node (through private modules and helpers, which are not
   nodes) must reach it in ``depends``. Bridges (``src/virgil_bridge``) are scanned for the virgil names they
   import. Pairs without a path are listed; ``--write-edges`` appends them as additions.

Usage::

    scripts/graph_completeness.py --check          # the two guards; exit 1 on a failure
    scripts/graph_completeness.py --report         # counts, unresolved nodes, missing edges
    scripts/graph_completeness.py --report --json  # the same, machine readable

virgil is read from ``--virgil-repo`` (default ``~/code/virgil``). TAG and PIN are the commits below.
"""

from __future__ import annotations

import argparse
import ast
import collections
import importlib.util
import json
import pathlib
import subprocess
import sys
import tarfile
import tempfile

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAG = "1ef68e715b90675cc8018523470a8a81d8d89115"  # virgil v0.4.2
PIN = "c24a2026f599aca860de0c486256e3bf1a4774f7"  # the commit the evidence is pinned to
REASONS = ("plotting", "cli", "legacy-shim", "constant-or-exception")
REEXPORT = "re-export-of "

_trees: dict[str, pathlib.Path] = {}


def tree_at(commit: str, repo: pathlib.Path) -> pathlib.Path:
    """``src/`` of ``commit`` extracted into a temporary directory (cached for the process)."""
    if commit not in _trees:
        out = pathlib.Path(tempfile.mkdtemp(prefix="virgil-src-"))
        raw = subprocess.run(
            ["git", "-C", str(repo), "archive", commit, "src/virgil"], check=True, capture_output=True
        ).stdout
        tmp = out / "a.tar"
        tmp.write_bytes(raw)
        with tarfile.open(tmp) as tf:
            tf.extractall(out, filter="data")
        tmp.unlink()
        _trees[commit] = out / "src"
    return _trees[commit]


def _module_parts(src: pathlib.Path, path: pathlib.Path) -> list[str]:
    parts = list(path.relative_to(src).with_suffix("").parts)
    return parts[:-1] if parts[-1] == "__init__" else parts


def public_callables(src: pathlib.Path) -> list[str]:
    """Dotted names of top-level functions and classes, no leading underscore, in public modules."""
    names = []
    for path in sorted((src / "virgil").rglob("*.py")):
        parts = _module_parts(src, path)
        if any(p.startswith("_") for p in parts):
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                names.append(".".join([*parts, node.name]))
    return names


def _bindings(tree: ast.Module) -> dict[str, ast.AST]:
    """Top-level names a module binds (def, class, assignment, import), including inside if/try."""
    out: dict[str, ast.AST] = {}

    def walk(body):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out[n.name] = n
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    for e in ast.walk(t):
                        if isinstance(e, ast.Name):
                            out[e.id] = n
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                out[n.target.id] = n
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    out[(a.asname or a.name).split(".")[0]] = n
            elif isinstance(n, ast.If):
                walk(n.body)
                walk(n.orelse)
            elif isinstance(n, ast.Try):
                walk(n.body)
                for h in n.handlers:
                    walk(h.body)
                walk(n.orelse)
                walk(n.finalbody)

    walk(tree.body)
    return out


def _class_members(cls: ast.ClassDef) -> set[str]:
    members = set()
    for n in cls.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            members.add(n.name)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            members.add(n.target.id)
        elif isinstance(n, ast.Assign):
            members |= {e.id for t in n.targets for e in ast.walk(t) if isinstance(e, ast.Name)}
    return members


class Resolver:
    """Does a dotted node id name something in a virgil source tree?"""

    def __init__(self, src: pathlib.Path):
        self.src = src
        self.mods: dict[str, ast.Module] = {}
        for path in sorted((src / "virgil").rglob("*.py")):
            self.mods[".".join(_module_parts(src, path))] = ast.parse(path.read_text(encoding="utf-8"))
        self._bind = {m: _bindings(t) for m, t in self.mods.items()}
        for m, tree in self.mods.items():  # PEP 562 lazy names and __all__ entries bind a name too
            for n in tree.body:
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_LAZY" for t in n.targets):
                    # PEP 562: ``_LAZY = {name: ".module"}``; the name counts only if that module defines it
                    for k, v in zip(getattr(n.value, "keys", []), getattr(n.value, "values", [])):
                        if isinstance(k, ast.Constant) and isinstance(v, ast.Constant) and isinstance(v.value, str):
                            target = ".".join([*m.split("."), v.value.lstrip(".")]) if v.value.startswith(".") else v.value
                            if target in self.mods and k.value in _bindings(self.mods[target]):
                                self._bind[m].setdefault(k.value, n)

    def _members(self, mod: str, cls: ast.ClassDef, seen: frozenset = frozenset()) -> set[str]:
        """Members of a class including those of base classes defined in the same module."""
        members = _class_members(cls)
        for b in cls.bases:
            base = self._bind[mod].get(b.id) if isinstance(b, ast.Name) else None
            if isinstance(base, ast.ClassDef) and base.name not in seen:
                members |= self._members(mod, base, seen | {cls.name})
        return members

    def resolves(self, node_id: str) -> bool:
        parts = node_id.split(".")
        for split in range(len(parts), 0, -1):
            mod = ".".join(parts[:split])
            if mod not in self.mods:
                continue
            rest = parts[split:]
            if not rest:
                return True
            bound = self._bind[mod].get(rest[0])
            if bound is None:
                return False
            if len(rest) == 1:
                return True
            if isinstance(bound, ast.ClassDef):
                return rest[1] in self._members(mod, bound) and len(rest) == 2
            if isinstance(bound, ast.ImportFrom) and bound.module is not None and bound.level == 0:
                return self.resolves(".".join([bound.module, *(a.name for a in bound.names if (a.asname or a.name) == rest[0]), *rest[1:]]))
            return False  # any other binding has no members we can see: a dotted tail is not a name
        return False


def load_graph() -> dict:
    return yaml.safe_load((ROOT / "trust" / "graph.yml").read_text())["nodes"]


def load_excluded() -> list[dict]:
    path = ROOT / "trust" / "excluded.yml"
    return (yaml.safe_load(path.read_text()) or {}).get("excluded", [])


def completeness(public: list[str], nodes: dict, excluded: list[dict]) -> dict[str, list]:
    """The problems with the first guard (all lists empty when it passes)."""
    names = [row.get("name") for row in excluded]
    problems: dict[str, list] = {
        "unlisted": sorted(n for n in public if n not in nodes and n not in set(names)),
        "malformed": [r for r in excluded if set(r) != {"name", "reason"}],
        "pattern": [n for n in names if not isinstance(n, str) or any(c in n for c in "*?[]")],
        "duplicate": sorted(n for n, c in collections.Counter(names).items() if c > 1),
        "not_public": sorted(n for n in names if isinstance(n, str) and n not in set(public)),
        "also_node": sorted(n for n in names if n in nodes),
        "bad_reason": [],
    }
    for row in excluded:
        reason = str(row.get("reason", ""))
        if reason in REASONS:
            continue
        if reason.startswith(REEXPORT) and reason[len(REEXPORT):] in nodes:
            continue
        problems["bad_reason"].append(row)
    return problems


def unresolved_nodes(nodes: dict, tag: Resolver, pin: Resolver) -> list[str]:
    """``virgil.*`` nodes that resolve at neither TAG nor PIN."""
    return sorted(n for n in nodes if n.startswith("virgil.") and not tag.resolves(n) and not pin.resolves(n))


def only_at_pin(nodes: dict, tag: Resolver, pin: Resolver) -> list[str]:
    return sorted(n for n in nodes if n.startswith("virgil.") and not tag.resolves(n) and pin.resolves(n))


def depends_closure(nodes: dict, start: str) -> set[str]:
    seen, stack = set(), [start]
    while stack:
        for d in (nodes.get(stack.pop()) or {}).get("depends", []) or []:
            if d not in seen:
                seen.add(d)
                stack.append(d)
    return seen


def _reachability(src: pathlib.Path):
    """The AST call/import reachability the existing guard uses (tests/test_trust_graph.py)."""
    spec = importlib.util.spec_from_file_location("_vv_trust_graph_tests", ROOT / "tests" / "test_trust_graph.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod._build_virgil_ast_reachability(src / "virgil")


def direct_node_neighbours(nodes: dict, src: pathlib.Path) -> dict[str, set[str]]:
    """For each virgil node A, the nodes B it reaches without passing through another node
    (private modules, helpers and non-node members are walked through)."""
    expanded, canonical, _ = _reachability(src)
    out: dict[str, set[str]] = {}
    for a in nodes:
        if not a.startswith("virgil."):
            continue
        seen, queue, hits = {a}, collections.deque([a]), set()
        c = canonical(a)
        if c not in seen:
            seen.add(c)
            queue.append(c)
        while queue:
            cur = queue.popleft()
            for nxt in expanded.get(cur, ()):
                for cand in {nxt, canonical(nxt)}:
                    if cand in seen:
                        continue
                    seen.add(cand)
                    if cand in nodes and cand != a:
                        hits.add(cand)
                    else:
                        queue.append(cand)
        out[a] = hits
    return out


def bridge_neighbours(nodes: dict, src: pathlib.Path) -> dict[str, set[str]]:
    """virgil nodes each ``src/virgil_bridge/*.py`` module imports (any scope), by name."""
    expanded, canonical, _ = _reachability(src)
    out: dict[str, set[str]] = {}
    for path in sorted((ROOT / "src" / "virgil_bridge").glob("*.py")):
        mod = "virgil_bridge" if path.stem == "__init__" else f"virgil_bridge.{path.stem}"
        if mod not in nodes:
            continue
        hits: set[str] = set()
        alias: dict[str, str] = {}  # local name of an imported virgil module -> dotted module

        def note(cand: str) -> None:
            for c in {cand, canonical(cand)}:
                if c in nodes:
                    hits.add(c)

        tree = ast.parse(path.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module and n.module.split(".")[0] == "virgil":
                for a in n.names:
                    note(f"{n.module}.{a.name}")
                    alias[a.asname or a.name] = f"{n.module}.{a.name}"
                note(n.module)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.split(".")[0] == "virgil":
                        note(a.name)
                        if a.asname:
                            alias[a.asname] = a.name
        for n in ast.walk(tree):  # ``vm.UniformDisk`` after ``import virgil.models as vm``
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in alias:
                note(f"{alias[n.value.id]}.{n.attr}")
        out[mod] = hits
    return out


def file_pairs(nodes: dict, src: pathlib.Path) -> int:
    """Pairs (A, B) where A's source file imports B's defining module, no path A to B in ``depends`` (the literal
    rule of the spec; file granularity over-reports, so the count is context, not a to-do list)."""
    imports: dict[str, set[str]] = {}
    for mod, tree in Resolver(src).mods.items():
        found = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level:
                base = mod.split(".")
                base = base if mod.endswith("__init__") else base[:-1]
                base = base[: len(base) - (n.level - 1)]
                target = ".".join([*base, *( [n.module] if n.module else [])])
                found.add(target)
                found |= {f"{target}.{a.name}" for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("virgil"):
                found.add(n.module)
                found |= {f"{n.module}.{a.name}" for a in n.names}
        imports[mod] = found
    mods = set(imports)

    def closure(m: str, seen: set[str]) -> set[str]:
        for t in imports.get(m, ()):
            if t in mods and t not in seen:
                seen.add(t)
                if t.rsplit(".", 1)[-1].startswith("_"):
                    closure(t, seen)
        return seen

    def module_of(node_id: str) -> str | None:
        parts = node_id.split(".")
        for split in range(len(parts), 0, -1):
            if ".".join(parts[:split]) in mods:
                return ".".join(parts[:split])
        return None

    count = 0
    virgil_nodes = [n for n in nodes if n.startswith("virgil.")]
    for a in virgil_nodes:
        a_mods = {
            ".".join(p[len("src/"):-3].split("/")).removesuffix(".__init__")
            for p in (nodes[a] or {}).get("source", [])
        }
        reach = set()
        for m in a_mods:
            reach |= closure(m, set())
        reach -= a_mods
        have = depends_closure(nodes, a)
        for b in virgil_nodes:
            if b != a and b not in have and module_of(b) in reach:
                count += 1
    return count


def would_cycle(nodes: dict, a: str, b: str, added: dict[str, set[str]]) -> bool:
    """Would the edge a -> b close a cycle in ``depends`` (counting edges already ``added``)?"""
    seen, stack = set(), [b]
    while stack:
        cur = stack.pop()
        if cur == a:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        stack += list((nodes.get(cur) or {}).get("depends", []) or []) + sorted(added.get(cur, ()))
    return False


def choose_edges(nodes: dict, missing: list[tuple[str, str]]):
    """Split ``missing`` into edges to add and pairs left out, each with the reason.

    Left out: a class and its own member (the member is part of the class, not something it relies on), and an
    edge that would close a cycle in ``depends`` (two nodes that reference each other)."""
    add: list[tuple[str, str]] = []
    skipped: list[tuple[str, str, str]] = []
    added: dict[str, set[str]] = collections.defaultdict(set)
    for a, b in missing:
        if b.startswith(a + ".") or a.startswith(b + "."):
            skipped.append((a, b, "own member"))
        elif would_cycle(nodes, a, b, added):
            skipped.append((a, b, "would close a cycle"))
        else:
            add.append((a, b))
            added[a].add(b)
    return add, skipped


def apply_edges(text: str, edges: list[tuple[str, str]]) -> str:
    """Append ``edges`` to the ``depends:`` of their nodes in the text of graph.yml (comments and layout kept)."""
    import re

    lines = text.split("\n")
    by_node: dict[str, list[str]] = collections.defaultdict(list)
    for a, b in edges:
        by_node[a].append(b)
    start = {}
    for i, line in enumerate(lines):
        m = re.match(r"^  ([A-Za-z0-9_.]+):", line)
        if m and m.group(1) in by_node and m.group(1) not in start:
            start[m.group(1)] = i
    for name in sorted(by_node, key=lambda n: -start[n]):  # bottom up: an insert shifts the lines below it
        deps = by_node[name]
        i = start[name]
        extra = ", ".join(deps)
        head = lines[i]
        inline = re.match(r"^(  \S+: \{)(.*)\}(\s*(?:#.*)?)$", head)
        if inline:  # a one-line mapping, possibly with a trailing comment
            body = inline.group(2)
            empty = re.search(r"depends: \[\s*\]", body)
            if empty:
                body = body.replace(empty.group(0), f"depends: [{extra}]", 1)
            elif "depends: [" in body:
                body = body.replace("depends: [", f"depends: [{extra}, ", 1)
            else:
                body = body.rstrip() + f", depends: [{extra}]"
            lines[i] = inline.group(1) + body + "}" + inline.group(3)
            continue
        j = i + 1
        while j < len(lines) and lines[j].startswith("   "):
            j += 1
        block = range(i + 1, j)
        dep_line = next((k for k in block if lines[k].startswith("    depends:")), None)
        if dep_line is None:
            lines.insert(j, f"    depends: [{extra}]")
            continue
        rest = lines[dep_line].split("depends:", 1)[1].split("#")[0].strip()
        if not rest:  # a dash list under the key
            k = dep_line
            while k + 1 < j and lines[k + 1].lstrip().startswith("- "):
                k += 1
            indent = lines[k][: len(lines[k]) - len(lines[k].lstrip())] if k > dep_line else "      "
            for d in reversed(deps):
                lines.insert(k + 1, f"{indent}- {d}")
            continue
        k = dep_line
        while "]" not in lines[k]:
            k += 1
        close = lines[k].rindex("]")
        before = lines[k][:close].rstrip()
        sep = "" if before.endswith("[") else ","
        lines[k] = before + f"{sep} {extra}" + lines[k][close:]
    return "\n".join(lines)


def verify_edges(old: str, new: str, edges: list[tuple[str, str]]) -> None:
    """The text edit changed nothing but ``depends``: same nodes, same other keys, old depends plus the edges."""
    before, after = yaml.safe_load(old), yaml.safe_load(new)
    assert before.keys() == after.keys(), "top-level keys changed"
    assert before["nodes"].keys() == after["nodes"].keys(), "node set changed"
    added: dict[str, set[str]] = collections.defaultdict(set)
    for a, b in edges:
        added[a].add(b)
    for name, old_node in before["nodes"].items():
        old_node, new_node = old_node or {}, after["nodes"][name] or {}
        rest_old = {k: v for k, v in old_node.items() if k != "depends"}
        rest_new = {k: v for k, v in new_node.items() if k != "depends"}
        assert rest_old == rest_new, f"{name}: a key other than depends changed"
        want = set(old_node.get("depends") or []) | added.get(name, set())
        assert set(new_node.get("depends") or []) == want, f"{name}: depends is not old + edges"
    assert before["pipelines"] == after["pipelines"], "pipelines changed"


PUBLIC_SNAPSHOT = ROOT / "trust" / "public_callables_tag.txt"
RESOLUTION = ROOT / "trust" / "node_resolution.yml"
NOT_ADDED = ROOT / "trust" / "edges_not_added.yml"


def resolution_table(nodes: dict, tag: "Resolver", pin: "Resolver") -> dict[str, str]:
    """Where each ``virgil.*`` node resolves: ``both``, ``tag``, ``pin`` or ``none``."""
    table = {}
    for n in sorted(nodes):
        if n.startswith("virgil."):
            at_tag, at_pin = tag.resolves(n), pin.resolves(n)
            table[n] = "both" if at_tag and at_pin else "tag" if at_tag else "pin" if at_pin else "none"
    return table


def load_not_added() -> list[dict]:
    return (yaml.safe_load(NOT_ADDED.read_text()) or {}).get("not_added", []) if NOT_ADDED.exists() else []


def write_snapshots(repo: pathlib.Path) -> None:
    """The offline copies the tests read (CI has one virgil installed, not both commits)."""
    tag_src, pin_src = tree_at(TAG, repo), tree_at(PIN, repo)
    PUBLIC_SNAPSHOT.write_text("".join(f"{n}\n" for n in sorted(public_callables(tag_src))))
    table = resolution_table(load_graph(), Resolver(tag_src), Resolver(pin_src))
    header = (
        "# Where each virgil.* node resolves, at TAG (v0.4.2) and PIN. Written by\n"
        "# `scripts/graph_completeness.py --snapshot` from virgil's source at the two commits; the tests read it\n"
        "# because CI installs one virgil. `none` is reported (a node virgil has at neither commit).\n"
    )
    RESOLUTION.write_text(header + yaml.safe_dump(table, sort_keys=True, width=200))


def snapshots_are_current(repo: pathlib.Path) -> list[str]:
    tag_src, pin_src = tree_at(TAG, repo), tree_at(PIN, repo)
    stale = []
    want = "".join(f"{n}\n" for n in sorted(public_callables(tag_src)))
    if not PUBLIC_SNAPSHOT.exists() or PUBLIC_SNAPSHOT.read_text() != want:
        stale.append(str(PUBLIC_SNAPSHOT.relative_to(ROOT)))
    table = resolution_table(load_graph(), Resolver(tag_src), Resolver(pin_src))
    have = yaml.safe_load(RESOLUTION.read_text()) if RESOLUTION.exists() else None
    if have != table:
        stale.append(str(RESOLUTION.relative_to(ROOT)))
    return stale


def missing_edges(nodes: dict, src: pathlib.Path) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(missing, listed): pairs with no ``depends`` path, split by whether ``edges_not_added.yml`` names them."""
    listed_pairs = {(r["from"], r["to"]) for r in load_not_added()}
    missing, listed = [], []
    for a, bs in sorted({**direct_node_neighbours(nodes, src), **bridge_neighbours(nodes, src)}.items()):
        have = depends_closure(nodes, a)
        for b in sorted(bs):
            if b not in have:
                (listed if (a, b) in listed_pairs else missing).append((a, b))
    return missing, listed


def build_report(repo: pathlib.Path) -> dict:
    nodes, excluded = load_graph(), load_excluded()
    tag_src, pin_src = tree_at(TAG, repo), tree_at(PIN, repo)
    public = public_callables(tag_src)
    tag, pin = Resolver(tag_src), Resolver(pin_src)
    problems = completeness(public, nodes, excluded)
    missing, listed = missing_edges(nodes, tag_src)
    # a node that exists at PIN only is reached at PIN as well
    pin_missing = []
    pin_nodes = {n: v for n, v in nodes.items() if pin.resolves(n) or not n.startswith("virgil.")}
    for a, bs in sorted(direct_node_neighbours(pin_nodes, pin_src).items()):
        have = depends_closure(nodes, a)
        pin_missing += [(a, b) for b in sorted(bs) if b not in have and (a, b) not in missing]
    return {
        "public_callables": len(public),
        "excluded": len(excluded),
        "nodes_among_public": sum(1 for n in public if n in nodes),
        "unlisted": problems["unlisted"],
        "problems": {k: v for k, v in problems.items() if v},
        "unresolved": unresolved_nodes(nodes, tag, pin),
        "only_at_pin": only_at_pin(nodes, tag, pin),
        "missing_edges": missing,
        "edges_not_added_listed": listed,
        "stale_snapshots": snapshots_are_current(repo),
        "missing_edges_at_pin_only": pin_missing,
        "file_pairs": file_pairs(nodes, tag_src),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--virgil-repo", type=pathlib.Path, default=pathlib.Path("~/code/virgil").expanduser())
    ap.add_argument("--check", action="store_true", help="run the two guards; exit 1 on a failure")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write-edges", action="store_true", help="append the missing edges to trust/graph.yml")
    ap.add_argument("--skip-bridges", action="store_true", help="with --write-edges: leave virgil_bridge.* nodes out")
    ap.add_argument("--snapshot", action="store_true", help="rewrite the offline snapshots the tests read")
    args = ap.parse_args(argv)
    if args.snapshot:
        write_snapshots(args.virgil_repo)
        return 0
    rep = build_report(args.virgil_repo)
    if args.write_edges:
        missing = [(a, b) for a, b in rep["missing_edges"] if not (args.skip_bridges and a.startswith("virgil_bridge"))]
        add, skipped = choose_edges(load_graph(), missing)
        path = ROOT / "trust" / "graph.yml"
        old = path.read_text()
        new = apply_edges(old, add)
        verify_edges(old, new, add)
        path.write_text(new)
        print(f"added {len(add)} edges; left out {len(skipped)}:")
        for item in skipped:
            print("   ", item)
        return 0
    if args.json:
        print(json.dumps(rep, indent=1))
    else:
        print(
            f"{rep['public_callables']} public callables at TAG: {rep['nodes_among_public']} nodes, "
            f"{rep['excluded']} excluded"
        )
        for key in ("problems", "unresolved", "only_at_pin", "missing_edges", "edges_not_added_listed", "stale_snapshots"):
            val = rep[key]
            print(f"{key}: {len(val)}")
            if args.report or key in ("problems", "unresolved"):
                for item in val if isinstance(val, list) else val.items():
                    print("   ", item)
        print(f"file-granularity pairs without a depends path: {rep['file_pairs']}")
    failed = bool(rep["problems"]) or bool(rep["missing_edges"]) or bool(rep["stale_snapshots"])
    return 1 if args.check and failed else 0


if __name__ == "__main__":
    sys.exit(main())
