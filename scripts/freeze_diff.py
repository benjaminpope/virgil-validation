#!/usr/bin/env python
"""Change-freeze classifier (rule N3 of the VR-1 plan).

    freeze_diff.py BASE HEAD [--list FILE] [--strict] [--emit-list]

Prints one row per hunk on the protected surface between two commits and exits non-zero if a row of a
*listed* class is not in the list (``trust/releases/VR-1/prefreeze_changes.yml``).

Protected surface: ``tests/**``, ``src/crosscheck/**``, ``src/external_bridge/**``, ``src/virgil_bridge/**``,
``trust/golden.yml``, ``trust/graph.yml``, ``trust/expected_skips.yml``, ``design/*.yml``, and the
``[tool.pytest.ini_options]`` table of ``pyproject.toml``.

Free classes (the script decides; no list row needed):
    file_added        a file new on the surface (not conftest.py, pytest.ini, tox.ini, setup.cfg or __init__.py)
    test_added        inert function or class definitions added under names the module does not bind: plain
                      decorators only (pytest.mark.*), no pytest_* hook, no fixture, no class-body code; no
                      existing definition's AST changes
    comment_only      the hunk leaves the AST (docstrings stripped) or the parsed YAML unchanged
    node_added        a node added to ``nodes:`` of ``trust/graph.yml``
    depends_added     an entry added to a node's ``depends:``

Listed classes (everything else; each needs a row with a reason and a second reader):
    config_added, file_deleted, file_renamed, file_changed, file_mode_changed, binary_changed
    function_removed, skip_added, parametrize_changed, validates_changed, code_changed
    graph_line_removed, requirement_changed (roots/convention/properties), graph_changed
    golden_changed, skip_list_changed, criteria_changed, fixture_changed, pytest_option_changed

A hunk is classified on its own: it is applied alone to the BASE text and the result compared with the
BASE text. So a docstring hunk and a code hunk of one function are classified separately, and the row
key is (file, hunk_header, class). A free class cannot be listed away: only listed classes are matched.

A list row is ``{commit, file, hunk_header, class, reason, second_reader, ledger}``; the file is a YAML list
of such rows. ``--strict`` also fails on a matched row with no ``reason`` or no ``second_reader``; a second
reader equal to the commit's author always fails. ``--emit-list`` prints a skeleton for the unlisted rows.

Needs only git, PyYAML and the standard library (``tomllib``, Python 3.11 or later).
"""

from __future__ import annotations

import argparse
import ast
import copy
import fnmatch
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field

import yaml

FREE = {"file_added", "test_added", "comment_only", "node_added", "depends_added"}
LISTED = {
    "config_added",
    "file_deleted", "file_renamed", "file_changed", "file_mode_changed", "binary_changed",
    "function_removed", "skip_added", "parametrize_changed", "validates_changed", "code_changed",
    "graph_line_removed", "requirement_changed", "graph_changed",
    "golden_changed", "skip_list_changed", "criteria_changed", "fixture_changed", "pytest_option_changed",
}
SURFACE = ("tests/**", "src/crosscheck/**", "src/external_bridge/**", "src/virgil_bridge/**",
           "trust/golden.yml", "trust/graph.yml", "trust/expected_skips.yml", "design/*.yml", "pyproject.toml")
# an added file of these names changes how existing tests are collected or imported
CONFIG_FILES = {"conftest.py", "pytest.ini", "tox.ini", "setup.cfg", "__init__.py"}
REQUIREMENT_KEYS = {"roots", "convention", "properties"}
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class Row:
    file: str
    hunk_header: str
    cls: str
    commit: str = ""
    status: str = ""  # free | listed | UNLISTED
    problems: list = field(default_factory=list)

    @property
    def free(self):
        return self.cls in FREE

    def key(self):
        return (self.file, self.hunk_header, self.cls)


class GitError(RuntimeError):
    pass


def git(repo, *args, check=True):
    p = subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=repo, capture_output=True)
    if check and p.returncode:
        raise GitError(f"git {' '.join(args)}: {p.stderr.decode(errors='replace').strip()}")
    return p.stdout.decode("utf-8", errors="replace")


def show(repo, rev, path):
    return git(repo, "show", f"{rev}:{path}")


def on_surface(path):
    """True if ``path`` is on the protected surface (``design/*.yml`` is one directory deep)."""
    if path.startswith(("tests/", "src/crosscheck/", "src/external_bridge/", "src/virgil_bridge/")):
        return True
    if path in ("trust/golden.yml", "trust/graph.yml", "trust/expected_skips.yml", "pyproject.toml"):
        return True
    return fnmatch.fnmatchcase(path, "design/*.yml") and path.count("/") == 1


# ---------------------------------------------------------------------------------------------
# hunks
# ---------------------------------------------------------------------------------------------

@dataclass
class Hunk:
    header: str  # the full "@@ -a,b +c,d @@ context" line
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added: list  # the '+' lines, with their newlines


def parse_hunks(patch):
    hunks, cur = [], None
    for line in patch.splitlines():
        m = HUNK_RE.match(line)
        if m:
            a, b, c, d = m.groups()
            cur = Hunk(line, int(a), 1 if b is None else int(b), int(c), 1 if d is None else int(d), [])
            hunks.append(cur)
        elif cur is not None and line.startswith("+"):
            cur.added.append(line[1:] + "\n")
    return hunks


def apply_hunk(old_lines, h):
    """The old text with this hunk alone applied (-U0 hunks are independent of one another)."""
    i = h.old_start if h.old_count == 0 else h.old_start - 1
    return "".join(old_lines[:i] + h.added + old_lines[i + h.old_count:])


# ---------------------------------------------------------------------------------------------
# Python
# ---------------------------------------------------------------------------------------------

DEF = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
FUNC = (ast.FunctionDef, ast.AsyncFunctionDef)


def _strip_docstrings(tree):
    tree = copy.deepcopy(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
                node.body = b[1:] or [ast.Pass()]
    return tree


def _dump(node):
    return ast.dump(node)


def _same(a, b):
    return _dump(a) == _dump(b)


def _class_header(c):
    h = copy.copy(c)
    h.body = []
    return _dump(h)


def _bound_names(tree):
    """Every name the old module binds anywhere (imports, assignments, definitions): a new definition may not reuse one."""
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in n.names}
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, DEF):
            names.add(n.name)
    return names


def _plain_decorator(d):
    """``pytest.mark.*`` (called or not), ``pytest.param``, staticmethod, classmethod, property: no hook, fixture or other import-time effect."""
    core = d.func if isinstance(d, ast.Call) else d
    if isinstance(core, ast.Name):
        return core.id in ("staticmethod", "classmethod", "property")
    chain = []
    while isinstance(core, ast.Attribute):
        chain.append(core.attr)
        core = core.value
    if not isinstance(core, ast.Name):
        return False
    chain = [core.id] + chain[::-1]
    return chain[:2] == ["pytest", "mark"] or chain == ["pytest", "param"]


def _plain_target(t):
    return isinstance(t, ast.Name) or (isinstance(t, (ast.Tuple, ast.List)) and all(_plain_target(e) for e in t.elts))


def _inert_new_def(n):
    """A new definition that does nothing at import beyond binding its (new) name: plain decorators only, not a
    pytest hook, and for a class a body of definitions, a docstring and assignments to plain names."""
    if n.name.startswith("pytest_") or not all(_plain_decorator(d) for d in n.decorator_list):
        return False
    if isinstance(n, ast.ClassDef):
        if n.bases or n.keywords:
            return False
        for m in n.body:
            if isinstance(m, DEF):
                if not _inert_new_def(m):
                    return False
            elif isinstance(m, ast.Pass) or (isinstance(m, ast.Expr) and isinstance(m.value, ast.Constant)):
                continue
            elif isinstance(m, ast.Assign) and all(_plain_target(t) for t in m.targets):
                continue
            elif isinstance(m, ast.AnnAssign) and isinstance(m.target, ast.Name):
                continue
            else:
                return False
    return True


def _defs_added_only(old, new, bound=None):
    """True if ``new`` is ``old`` with new, inert function or class definitions inserted, whose names the old module
    does not bind (so no existing name is shadowed), recursing into classes of the same name and header."""
    old_names = {n.name for n in old if isinstance(n, DEF)}
    bound = old_names | (bound or set())

    def fresh(n):
        return isinstance(n, DEF) and n.name not in bound and _inert_new_def(n)

    j = 0
    for o in old:
        while True:
            if j >= len(new):
                return False
            n = new[j]
            if _same(o, n):
                break
            if (isinstance(o, ast.ClassDef) and isinstance(n, ast.ClassDef) and o.name == n.name
                    and _class_header(o) == _class_header(n) and _defs_added_only(o.body, n.body)):
                break
            if fresh(n):
                j += 1
                continue
            return False
        j += 1
    return all(fresh(n) for n in new[j:])


def _functions(tree):
    out = {}

    def walk(body, prefix):
        for n in body:
            if isinstance(n, DEF):
                q = prefix + n.name
                if isinstance(n, FUNC):
                    out[q] = n
                walk(n.body, q + ".")
            elif isinstance(n, (ast.If, ast.With, ast.Try, ast.For, ast.While)):
                for attr in ("body", "orelse", "finalbody"):
                    walk(getattr(n, attr, []) or [], prefix)
                for hd in getattr(n, "handlers", []):
                    walk(hd.body, prefix)

    walk(tree.body, "")
    return out


def _calls(tree, name):
    """Unparsed calls whose callee ends in ``name`` (``pytest.mark.parametrize(...)``), as a sorted list."""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if fname == name:
                out.append(ast.unparse(n))
    return sorted(out)


def _skip_count(tree):
    n = 0
    for x in ast.walk(tree):
        if isinstance(x, ast.Attribute) and x.attr in ("skip", "skipif", "xfail", "importorskip"):
            n += 1
        elif isinstance(x, ast.Name) and x.id in ("skip", "skipif", "xfail", "importorskip"):
            n += 1
    return n


def classify_python(old_text, new_text):
    try:
        old, new = ast.parse(old_text), ast.parse(new_text)
    except SyntaxError:
        return "code_changed"
    so, sn = _strip_docstrings(old), _strip_docstrings(new)
    if _same(so, sn):
        return "comment_only"
    if _defs_added_only(so.body, sn.body, _bound_names(so)):
        return "test_added"
    fo, fn = _functions(so), _functions(sn)
    if set(fo) - set(fn):
        return "function_removed"
    if _skip_count(sn) > _skip_count(so):
        return "skip_added"
    if _calls(sn, "parametrize") != _calls(so, "parametrize"):
        return "parametrize_changed"
    if _calls(sn, "validates") != _calls(so, "validates"):
        return "validates_changed"
    return "code_changed"


# ---------------------------------------------------------------------------------------------
# YAML and TOML
# ---------------------------------------------------------------------------------------------

def _events(o, n, path, ev):
    """Differences between two parsed YAML values as ('added'|'removed'|'changed', path) events."""
    if isinstance(o, dict) and isinstance(n, dict):
        for k in list(o) + [k for k in n if k not in o]:
            if k not in n:
                ev.append(("removed", path + [k]))
            elif k not in o:
                ev.append(("added", path + [k]))
            else:
                _events(o[k], n[k], path + [k], ev)
    elif isinstance(o, list) and isinstance(n, list):
        if o == n:
            return
        removed = [x for x in o if x not in n]
        added = [x for x in n if x not in o]
        for x in removed:
            ev.append(("removed", path + [x]))
        for x in added:
            ev.append(("added", path + [x]))
        if not removed and not added:
            ev.append(("changed", path))  # reordered or duplicated
    elif o != n:
        ev.append(("changed", path))


def _graph_event_class(kind, path):
    if kind == "removed":
        return "graph_line_removed"
    if path and path[0] == "nodes" and len(path) >= 3 and path[2] in REQUIREMENT_KEYS:
        return "requirement_changed"
    if kind == "added" and path and path[0] == "nodes":
        if len(path) == 2:
            return "node_added"
        if len(path) >= 3 and path[2] == "depends" and len(path) <= 4:
            return "depends_added"
    if any(isinstance(p, str) and p in REQUIREMENT_KEYS for p in path):
        return "requirement_changed"
    return "graph_changed"


YAML_CLASS = {
    "trust/golden.yml": "golden_changed",
    "trust/expected_skips.yml": "skip_list_changed",
}


def classify_yaml(path, old_text, new_text):
    try:
        old, new = yaml.safe_load(old_text), yaml.safe_load(new_text)
    except yaml.YAMLError:
        return "graph_changed" if path == "trust/graph.yml" else YAML_CLASS.get(path, "criteria_changed" if path.startswith("design/") else "fixture_changed")
    ev = []
    _events(old, new, [], ev)
    if not ev:
        return "comment_only"
    if path == "trust/graph.yml":
        classes = [_graph_event_class(k, p) for k, p in ev]
        for c in ("graph_line_removed", "requirement_changed", "graph_changed"):
            if c in classes:
                return c
        return "node_added" if "node_added" in classes else "depends_added"
    if path in YAML_CLASS:
        return YAML_CLASS[path]
    return "criteria_changed" if path.startswith("design/") else "fixture_changed"


def classify_pyproject(old_text, new_text):
    """None if the hunk leaves ``[tool.pytest.ini_options]`` as it was (not on the surface)."""
    try:
        o = tomllib.loads(old_text).get("tool", {}).get("pytest", {}).get("ini_options")
        n = tomllib.loads(new_text).get("tool", {}).get("pytest", {}).get("ini_options")
    except tomllib.TOMLDecodeError:
        return "pytest_option_changed"
    return None if o == n else "pytest_option_changed"


def classify_hunk(path, old_text, h):
    new_text = apply_hunk(old_text.splitlines(keepends=True), h)
    if path == "pyproject.toml":
        return classify_pyproject(old_text, new_text)
    if path.endswith(".py"):
        return classify_python(old_text, new_text)
    if path.endswith((".yml", ".yaml")):
        return classify_yaml(path, old_text, new_text)
    return "fixture_changed"


# ---------------------------------------------------------------------------------------------
# the walk over a commit range
# ---------------------------------------------------------------------------------------------

def _commit_of(repo, base, head, path, h):
    """The newest commit in BASE..HEAD that wrote the hunk's added lines (blame), else the last one touching the file."""
    if h is not None and h.new_count:
        try:
            out = git(repo, "blame", "--line-porcelain", "-L", f"{h.new_start},+{h.new_count}", head, "--", path)
            times, sha = {}, None
            for line in out.splitlines():
                m = re.match(r"^([0-9a-f]{40}) \d+ \d+", line)
                if m:
                    sha = m.group(1)
                elif line.startswith("committer-time ") and sha:
                    times[sha] = int(line.split()[1])
            if times:
                return max(times, key=times.get)
        except GitError:
            pass
    return git(repo, "log", "-1", "--no-merges", "--format=%H", f"{base}..{head}", "--", path, check=False).strip()


def classify(base, head, repo="."):
    """All rows of the protected surface between two revisions."""
    base = git(repo, "rev-parse", "--verify", f"{base}^{{commit}}").strip()
    head = git(repo, "rev-parse", "--verify", f"{head}^{{commit}}").strip()
    status = git(repo, "diff", "--name-status", "-M", "-z", base, head).split("\0")
    entries, i = [], 0
    while i < len(status) and status[i]:
        s = status[i]
        if s[0] in "RC":
            entries.append((s[0], status[i + 1], status[i + 2]))
            i += 3
        else:
            entries.append((s[0], status[i + 1], status[i + 1]))
            i += 2
    rows = []

    def add(file, header, cls, h=None):
        rows.append(Row(file, header, cls, _commit_of(repo, base, head, file, h)))

    for st, old_path, new_path in sorted(entries, key=lambda e: e[2]):
        if not (on_surface(old_path) or on_surface(new_path)):
            continue
        if st == "A" or (st == "R" and not on_surface(old_path)):
            if on_surface(new_path):
                base_name = new_path.rsplit("/", 1)[-1]
                add(new_path, "(file added)", "config_added" if base_name in CONFIG_FILES else "file_added")
            continue
        if st == "D":
            add(old_path, "(file deleted)", "file_deleted")
            continue
        if st == "R":
            add(new_path, f"(renamed from {old_path})", "file_renamed")
            if not on_surface(new_path):
                continue
        elif st != "M":
            add(new_path, f"(status {st})", "file_changed" if st != "T" else "file_mode_changed")
            continue
        patch = git(repo, "diff", "-U0", "-M", base, head, "--", old_path, new_path)
        if "\nBinary files " in "\n" + patch or "GIT binary patch" in patch:
            add(new_path, "(binary)", "binary_changed")
            continue
        hunks = parse_hunks(patch)
        if not hunks:
            if st == "M":
                add(new_path, "(mode change)", "file_mode_changed")
            continue
        old_text = show(repo, base, old_path)
        for h in hunks:
            cls = classify_hunk(new_path, old_text, h)
            if cls is not None:
                add(new_path, h.header, cls, h)
    return rows


# ---------------------------------------------------------------------------------------------
# the list
# ---------------------------------------------------------------------------------------------

def load_list(path):
    with open(path) as f:
        data = yaml.safe_load(f)
    if data is None:
        return []
    if isinstance(data, dict):
        data = data.get("rows", [])
    if not isinstance(data, list):
        raise SystemExit(f"{path}: expected a list of rows")
    return data


def author_of(repo, commit):
    if not commit:
        return set()
    out = git(repo, "log", "-1", "--format=%an%n%ae", commit, check=False).split("\n")
    return {x.strip().lower() for x in out if x.strip()}


def check(rows, listed, repo="."):
    """Mark each row; return (unlisted rows, strict problems, hard problems, stale list rows)."""
    index = {}
    for r in listed:
        index.setdefault((r.get("file"), r.get("hunk_header"), r.get("class")), r)
    unlisted, soft, hard, used = [], [], [], set()
    for row in rows:
        if row.free:
            row.status = "free"
            continue
        r = index.get(row.key())
        if r is None:
            row.status = "UNLISTED"
            unlisted.append(row)
            continue
        row.status = "listed"
        used.add(row.key())
        if not str(r.get("reason") or "").strip():
            soft.append(f"{row.file} {row.hunk_header} [{row.cls}]: no reason")
        sr = r.get("second_reader")
        if not str(sr or "").strip():
            soft.append(f"{row.file} {row.hunk_header} [{row.cls}]: no second_reader")
        elif str(sr).strip().lower() in author_of(repo, row.commit):
            hard.append(f"{row.file} {row.hunk_header} [{row.cls}]: second_reader {sr!r} is the author of {row.commit[:8]}")
    stale = [k for k in index if k not in used]
    return unlisted, soft, hard, stale


def emit_skeleton(rows):
    out = []
    for r in rows:
        out += [f"- commit: {r.commit}", f"  file: {r.file}", f"  hunk_header: {yaml.safe_dump(r.hunk_header).strip()}",
                f"  class: {r.cls}", "  reason: null", "  second_reader: null", "  ledger: null"]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("--list", dest="list_file", help="prefreeze_changes.yml")
    ap.add_argument("--strict", action="store_true", help="a matched row with no reason or second_reader also fails")
    ap.add_argument("--emit-list", action="store_true", help="print a skeleton list row for every unlisted row")
    ap.add_argument("--repo", default=".")
    args = ap.parse_args(argv)
    try:
        rows = classify(args.base, args.head, args.repo)
    except GitError as e:
        print(f"freeze_diff: {e}", file=sys.stderr)
        return 2
    listed = load_list(args.list_file) if args.list_file else []
    unlisted, soft, hard, stale = check(rows, listed, args.repo)
    for r in rows:
        print(f"{r.status:8} {r.cls:20} {r.file}  {r.hunk_header}  {r.commit[:8]}")
    n_free = sum(r.free for r in rows)
    print(f"\n{len(rows)} hunks on the protected surface: {n_free} free, {len(rows) - n_free - len(unlisted)} listed, {len(unlisted)} UNLISTED")
    for s in soft:
        print(f"{'ERROR' if args.strict else 'warning'}: {s}", file=sys.stderr)
    for s in hard:
        print(f"ERROR: {s}", file=sys.stderr)
    for k in stale:
        print(f"warning: list row matches no hunk: {k}", file=sys.stderr)
    if unlisted:
        print("ERROR: rows of a listed class missing from the list (rule N3):", file=sys.stderr)
        for r in unlisted:
            print(f"  {r.cls}: {r.file} {r.hunk_header}", file=sys.stderr)
        if args.emit_list:
            print(emit_skeleton(unlisted))
    return 1 if unlisted or hard or (args.strict and soft) else 0


if __name__ == "__main__":
    sys.exit(main())
