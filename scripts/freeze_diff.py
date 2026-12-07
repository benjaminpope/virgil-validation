#!/usr/bin/env python
"""Change-freeze classifier (rule N3 of the VR-1 plan).

    freeze_diff.py BASE HEAD [--list FILE] [--strict] [--emit-list]

Prints one row per hunk on the protected surface between two commits and exits non-zero if a row of a
*listed* class is not in the list (``trust/releases/VR-1/prefreeze_changes.yml``).

Protected surface: ``tests/**``, ``src/crosscheck/**``, ``src/external_bridge/**``, ``src/virgil_bridge/**``,
``src/evidence/**``, ``trust/golden.yml``, ``trust/graph.yml``, ``trust/expected_skips.yml``, ``design/*.yml``, the
Markdown gate criteria (``design/*criteria*.md`` and the files ``tests/test_gate_criteria.py`` names), root pytest
configuration, and the pytest tables and ``pytest11`` entry points of ``pyproject.toml``.

Free classes (the script decides; no list row needed):
    file_added        a file new on the surface (not a pytest config file, nor a new test module that skips or xfails)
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

A list row is ``{commit, file, hunk_header, class, hunk_sha256, reason, second_reader, ledger}``; the file is a YAML
list of such rows. A row matches a hunk by (file, class, hunk_sha256): the digest is over the hunk's normalised - and +
lines, so an edited hunk needs a new row and a hunk that only moved keeps its row (``hunk_header`` and ``commit`` are
for the reader). Always an error: a row with no digest, a duplicate row, no reason, a second reader naming an author,
committer or Co-Authored-By of any commit in BASE..HEAD that touched the file (or no way to tell who they are).
``--strict`` also fails on a null ``second_reader``. ``--emit-list`` prints a skeleton for the unlisted rows.

A mode change is read from the git modes (blob diffs ignore them): listed, except 644 <-> 755 under ``scripts/``.
A file added after BASE is free only in the commit that creates it (the first commit on HEAD's first-parent history
that adds it); every later change to it is judged against that first version.

Needs only git, PyYAML and the standard library (``tomllib``, Python 3.11 or later).
"""

from __future__ import annotations

import argparse
import ast
import builtins
import copy
import fnmatch
import hashlib
import json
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
CONFIG_FILES = {"conftest.py", "pytest.ini", ".pytest.ini", "tox.ini", "setup.cfg", "__init__.py"}
# pytest configuration at the repository root (a pytest.ini overrides pyproject.toml): on the surface too
ROOT_CONFIG = {"conftest.py", "pytest.ini", ".pytest.ini", "tox.ini", "setup.cfg", "src/conftest.py"}
SPECIAL_FILES = {"trust/golden.yml", "trust/graph.yml", "trust/expected_skips.yml", "pyproject.toml"}
REQUIREMENT_KEYS = {"roots", "convention", "properties"}
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class Row:
    file: str
    hunk_header: str
    cls: str
    commit: str = ""
    digest: str = ""  # sha256 of the hunk's - and + lines
    status: str = ""  # free | listed | UNLISTED
    problems: list = field(default_factory=list)

    @property
    def free(self):
        return self.cls in FREE

    def key(self):
        """What a list row must match: the file, the class and the digest of the hunk's lines (not its position)."""
        return (self.file, self.cls, self.digest)


class GitError(RuntimeError):
    pass


def git(repo, *args, check=True):
    p = subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=repo, capture_output=True)
    if check and p.returncode:
        raise GitError(f"git {' '.join(args)}: {p.stderr.decode(errors='replace').strip()}")
    return p.stdout.decode("utf-8", errors="replace")


def show(repo, rev, path):
    return git(repo, "show", f"{rev}:{path}")


CRITERIA_MD = {"design/trackb_criteria.md", "design/orbit_gate_042.md", "design/contest_informed_criteria.md",
               "design/oidb_binaries_criteria.md"}  # the Markdown criteria files tests/test_gate_criteria.py names


def is_criteria_md(path):
    return path in CRITERIA_MD or (fnmatch.fnmatchcase(path, "design/*criteria*.md") and path.count("/") == 1)


def on_surface(path):
    """True if ``path`` is on the protected surface (``design/*.yml`` and the criteria Markdown are one directory deep)."""
    if path.startswith(("tests/", "src/crosscheck/", "src/external_bridge/", "src/virgil_bridge/", "src/evidence/")):
        return True
    if is_criteria_md(path):
        return True
    if path in ("trust/golden.yml", "trust/graph.yml", "trust/expected_skips.yml", "pyproject.toml") or path in ROOT_CONFIG:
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
    removed: list = field(default_factory=list)

    @property
    def digest(self):
        body = "".join("-" + x.rstrip() + "\n" for x in self.removed) + "".join("+" + x.rstrip() + "\n" for x in self.added)
        return hashlib.sha256(body.encode()).hexdigest()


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
        elif cur is not None and line.startswith("-"):
            cur.removed.append(line[1:] + "\n")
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
    names = set(dir(builtins)) | {"__getattr__", "__dir__"}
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


DANGEROUS = {"setattr", "delattr", "exec", "eval", "compile", "__import__", "open", "globals", "locals", "vars", "monkeypatch"}


def _import_time_exprs(n):
    """Expressions a definition runs when it is imported: decorators, defaults, and (for a class) its body statements."""
    out = list(n.decorator_list)
    if isinstance(n, FUNC):
        out += list(n.args.defaults) + [d for d in n.args.kw_defaults if d is not None]
    else:
        out += [m for m in n.body if not isinstance(m, DEF)]
    return out


def _dangerous(e):
    return any(isinstance(x, ast.Call) and (getattr(x.func, "id", None) in DANGEROUS or getattr(x.func, "attr", None) in DANGEROUS)
               for x in ast.walk(e))


def _inert_new_def(n):
    """A new definition that does nothing at import beyond binding its (new) name: plain decorators only, not a
    pytest hook, and for a class a body of definitions, a docstring and assignments to plain names."""
    if n.name.startswith(("pytest_", "setup", "teardown")) or not all(_plain_decorator(d) for d in n.decorator_list):
        return False
    if any(_dangerous(e) for e in _import_time_exprs(n)):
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

    seen = set()

    def fresh(n):
        ok = isinstance(n, DEF) and n.name not in bound and n.name not in seen and _inert_new_def(n)
        if ok:
            seen.add(n.name)
        return ok

    j = 0
    for o in old:
        while True:
            if j >= len(new):
                return False
            n = new[j]
            if _same(o, n):
                break
            if (isinstance(o, ast.ClassDef) and isinstance(n, ast.ClassDef) and o.name == n.name
                    and _class_header(o) == _class_header(n) and _defs_added_only(o.body, n.body, bound | _bound_names(o))):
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
                out[q] = n
                walk(n.body, q + ".")
            elif isinstance(n, (ast.If, ast.With, ast.Try, ast.For, ast.While)):
                for attr in ("body", "orelse", "finalbody"):
                    walk(getattr(n, attr, []) or [], prefix)
                for hd in getattr(n, "handlers", []):
                    walk(hd.body, prefix)

    walk(tree.body, "")
    return out


def _scoped_calls(tree, names):
    """Multiset of (enclosing definition, unparsed call) for calls whose callee ends in one of ``names``
    (``pytest.mark.parametrize(...)``), decorators included: moving a marker to another test changes it."""
    out = []

    def walk(node, scope):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, DEF):
                for d in ch.decorator_list:
                    visit(d, scope + [ch.name])
                walk(ch, scope + [ch.name])
            else:
                visit(ch, scope)

    def visit(n, scope):
        for x in ast.walk(n):
            if isinstance(x, ast.Call):
                f = x.func
                fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                if fname in names:
                    out.append((".".join(scope), ast.unparse(x)))
            elif isinstance(x, (ast.Attribute, ast.Name)):
                fname = x.attr if isinstance(x, ast.Attribute) else x.id
                if fname in names and not _is_callee(n, x):
                    out.append((".".join(scope), ast.unparse(x)))

    def _is_callee(root, x):
        return any(isinstance(c, ast.Call) and c.func is x for c in ast.walk(root))

    walk(tree, [])
    return sorted(set(out)) if False else sorted(out)


SKIP_NAMES = ("skip", "skipif", "xfail", "importorskip")


def classify_python(old_text, new_text, test_file=True):
    try:
        old, new = ast.parse(old_text), ast.parse(new_text)
    except SyntaxError:
        return "code_changed"
    so, sn = _strip_docstrings(old), _strip_docstrings(new)
    if _same(so, sn):
        return "comment_only"
    fo, fn = _functions(so), _functions(sn)
    if set(fo) - set(fn):
        return "function_removed"
    if _scoped_calls(sn, SKIP_NAMES) != _scoped_calls(so, SKIP_NAMES):
        return "skip_added"
    if _defs_added_only(so.body, sn.body, _bound_names(so)):
        return "test_added" if test_file else "code_changed"
    if _scoped_calls(sn, ("parametrize",)) != _scoped_calls(so, ("parametrize",)):
        return "parametrize_changed"
    if _scoped_calls(sn, ("validates",)) != _scoped_calls(so, ("validates",)):
        return "validates_changed"
    return "code_changed"


# ---------------------------------------------------------------------------------------------
# YAML and TOML
# ---------------------------------------------------------------------------------------------

def _tkey(x):
    """A hashable key that tells 1 from True from 1.0 (YAML ints, bools and floats compare equal in Python)."""
    if isinstance(x, dict):
        return ("dict", tuple(sorted(((repr(_tkey(k)), _tkey(v)) for k, v in x.items()))))
    if isinstance(x, (list, tuple)):
        return ("list", tuple(_tkey(v) for v in x))
    return (type(x).__name__, repr(x))


def _events(o, n, path, ev):
    """Differences between two parsed YAML values as ('added'|'removed'|'changed', path, value) events."""
    if isinstance(o, dict) and isinstance(n, dict):
        for k in list(o) + [k for k in n if k not in o]:
            if k not in n:
                ev.append(("removed", path + [k], o[k]))
            elif k not in o:
                ev.append(("added", path + [k], n[k]))
            else:
                _events(o[k], n[k], path + [k], ev)
    elif isinstance(o, list) and isinstance(n, list):
        if _tkey(o) == _tkey(n):
            return
        rest = [_tkey(x) for x in n]
        removed = []
        for x in o:  # multiset difference, typed
            k = _tkey(x)
            if k in rest:
                rest.remove(k)
            else:
                removed.append(x)
        rest_o = [_tkey(x) for x in o]
        added = []
        for x in n:
            k = _tkey(x)
            if k in rest_o:
                rest_o.remove(k)
            else:
                added.append(x)
        for x in removed:
            ev.append(("removed", path + [x], x))
        for x in added:
            ev.append(("added", path + [x], x))
        if not removed and not added:
            ev.append(("changed", path, n))  # reordered
    elif _tkey(o) != _tkey(n):
        ev.append(("changed", path, n))


def _count_ok(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 1


def _new_node_ok(node):
    """A node added with no ``roots`` (default 1) or integer roots and property counts of at least 1, so it arrives unchecked."""
    if not isinstance(node, dict):
        return False
    if "roots" in node and not _count_ok(node["roots"]):
        return False
    props = node.get("properties")
    if props is not None and not (isinstance(props, dict) and all(_count_ok(v) for v in props.values())):
        return False
    return True


def _graph_event_class(kind, path, value=None):
    if kind == "removed":
        return "graph_line_removed"
    if path and path[0] == "nodes" and len(path) >= 3 and path[2] in REQUIREMENT_KEYS:
        return "requirement_changed"
    if kind == "added" and path and path[0] == "nodes":
        if len(path) == 2:
            return "node_added" if _new_node_ok(value) else "requirement_changed"
        if len(path) == 3 and path[2] == "depends":
            return "depends_added" if isinstance(value, list) and value and all(isinstance(x, str) for x in value) else "graph_changed"
        if len(path) == 4 and path[2] == "depends":
            return "depends_added" if isinstance(value, str) else "graph_changed"
    if any(isinstance(p, str) and p in REQUIREMENT_KEYS for p in path):
        return "requirement_changed"
    return "graph_changed"


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects a duplicate mapping key instead of keeping the last."""


def _no_dup_mapping(loader, node, deep=False):
    seen = set()
    for k, _ in node.value:
        key = loader.construct_object(k, deep=True)
        if key in seen:
            raise yaml.YAMLError(f"duplicate key {key!r}")
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_dup_mapping)


YAML_CLASS = {
    "trust/golden.yml": "golden_changed",
    "trust/expected_skips.yml": "skip_list_changed",
}


def classify_yaml(path, old_text, new_text):
    try:
        old, new = yaml.load(old_text, _StrictLoader), yaml.load(new_text, _StrictLoader)
    except (yaml.YAMLError, TypeError):
        return "graph_changed" if path == "trust/graph.yml" else YAML_CLASS.get(path, "criteria_changed" if path.startswith("design/") else "fixture_changed")
    ev = []
    _events(old, new, [], ev)
    if not ev:
        return "comment_only"
    if path == "trust/graph.yml":
        classes = [_graph_event_class(k, p, v) for k, p, v in ev]
        for c in ("graph_line_removed", "requirement_changed", "graph_changed"):
            if c in classes:
                return c
        return "node_added" if "node_added" in classes else "depends_added"
    if path in YAML_CLASS:
        return YAML_CLASS[path]
    return "criteria_changed" if path.startswith("design/") else "fixture_changed"


def classify_pyproject(old_text, new_text):
    """None if the change leaves ``[tool.pytest]`` (``ini_options`` and pytest's native table) and the ``pytest11`` entry points (the plugins that enforce
    ``validates`` and record evidence) as they were: not on the surface."""
    def tables(text):
        d = tomllib.loads(text)
        return d.get("tool", {}).get("pytest"), d.get("project", {}).get("entry-points", {}).get("pytest11")
    try:
        same = tables(old_text) == tables(new_text)
    except tomllib.TOMLDecodeError:
        return "pytest_option_changed"
    return None if same else "pytest_option_changed"


def is_test_file(path):
    return path.startswith("tests/") and path.rsplit("/", 1)[-1].startswith("test_")


def classify_texts(path, old_text, new_text):
    if is_criteria_md(path):
        return "criteria_changed" if old_text != new_text else "comment_only"
    if path == "pyproject.toml":
        return classify_pyproject(old_text, new_text)
    if path.endswith(".py"):
        return classify_python(old_text, new_text, is_test_file(path))
    if path.endswith((".yml", ".yaml")):
        return classify_yaml(path, old_text, new_text)
    return "fixture_changed"


def classify_hunk(path, old_text, h):
    return classify_texts(path, old_text, apply_hunk(old_text.splitlines(keepends=True), h))


SPECIFIC = {"function_removed", "skip_added", "parametrize_changed", "validates_changed"}


def upgrade(path, old_text, new_text, classes):
    """Hunks are classified alone, so interacting hunks can hide each other (two ``def test_dup``; a body wrapped in
    try/except across two hunks that each fail to parse). Where every hunk of a file is free but the whole file's class is listed, they all take that class; a
    ``code_changed`` hunk takes a more specific whole-file class."""
    whole = classify_texts(path, old_text, new_text)
    if whole is None:  # pyproject.toml: the pytest tables are untouched overall, so no hunk is on the surface
        return [None] * len(classes)
    if whole in FREE:
        return classes
    all_free = all(c is None or c in FREE for c in classes)
    out = []
    for c in classes:
        if c is None:
            out.append(c)
        elif (c in FREE and all_free) or (c == "code_changed" and whole in SPECIFIC):
            out.append(whole)
        else:
            out.append(c)
    return out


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
    return (git(repo, "log", "-1", "--no-merges", "--format=%H", f"{base}..{head}", "--", path, check=False).strip()
            or git(repo, "log", "-1", "--format=%H", f"{base}..{head}", "--", path, check=False).strip())


def added_class(repo, head, path):
    """``file_added``, except a file that changes how existing tests are collected (``config_added``) and a new test
    module that skips or xfails (``skip_added``)."""
    if path.rsplit("/", 1)[-1] in CONFIG_FILES:
        return "config_added"
    if mode_of(repo, head, path) == "120000":  # a symlink's target is not read here, and may lie off the surface
        return "file_changed"
    if path.startswith("tests/") and path.endswith(".py"):
        try:
            if _scoped_calls(ast.parse(show(repo, head, path)), SKIP_NAMES):
                return "skip_added"
        except SyntaxError:
            return "code_changed"
    return "file_added"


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

    def add(file, header, cls, h=None, digest=""):
        rows.append(Row(file, header, cls, _commit_of(repo, base, head, file, h), h.digest if h else digest))

    for st, old_path, new_path in sorted(entries, key=lambda e: e[2]):
        if not (on_surface(old_path) or on_surface(new_path)):
            continue
        if st == "A" or (st == "R" and not on_surface(old_path)):
            if not on_surface(new_path):
                continue
            first = first_version(repo, base, head, new_path)
            add(new_path, "(file added)", added_class(repo, first or head, new_path),
                digest=_ident_digest(repo, first or head, first or head, new_path, new_path, "A"))
            if first and first != head:
                # free only for the commit that creates the file: later changes are judged against that first version
                _hunks(repo, first, head, new_path, new_path, "M", new_path, add)
            continue
        if st == "D":
            add(old_path, "(file deleted)", "file_deleted", digest=_ident_digest(repo, base, base, old_path, old_path, "D"))
            continue
        if st == "R":
            add(new_path, f"(renamed from {old_path})", "file_renamed", digest=_ident_digest(repo, base, head, old_path, new_path, "R"))
        elif st == "T":
            # a type change (file <-> symlink): a row for the change itself, and the blobs are still diffed below, so the
            # content it replaces (deleted tests, graph lines) is judged too
            add(new_path, "(type change)", "file_changed", digest=_ident_digest(repo, base, head, old_path, new_path, st))
        elif st != "M":
            add(new_path, f"(status {st})", "file_changed", digest=_ident_digest(repo, base, head, old_path, new_path, st))
            continue
        # a file moved off the surface, or a special file moved elsewhere, is still judged as what it was
        cpath = old_path if old_path in SPECIAL_FILES or not on_surface(new_path) else new_path
        _hunks(repo, base, head, old_path, new_path, st, cpath, add)
    return rows


def first_version(repo, base, head, path):
    """The first commit on HEAD's first-parent history (main, or the PR's merge into it) that creates ``path`` after BASE."""
    out = git(repo, "log", "--first-parent", "-m", "--diff-filter=A", "--format=%H", "--reverse", f"{base}..{head}", "--", path, check=False).split()
    return out[0] if out else None


def mode_of(repo, rev, path):
    """The git file mode of ``path`` at ``rev`` (``100644``, ``100755``, ``120000``...), or None if the path is absent.
    A real git failure raises (a missing path is exit 0 with no output), so it cannot make both sides None and fail open."""
    out = git(repo, "ls-tree", rev, "--", path).split()
    return out[0] if out else None


def _ident_digest(repo, rev_old, rev_new, old_path, new_path, st):
    """A digest for a row with no hunk: the status and the modes and blob ids it was made from, so an approved row
    does not match a different change of the same file."""
    def ent(rev, path):
        out = git(repo, "ls-tree", rev, "--", path).split()
        return f"{out[0]} {out[2]}" if len(out) >= 3 else "absent"
    body = f"{st}\n{ent(rev_old, old_path)}\n{ent(rev_new, new_path)}\n"
    return hashlib.sha256(body.encode()).hexdigest()


def mode_change_free(path, old_mode, new_mode):
    """A pure 644 <-> 755 change under ``scripts/`` is free; any other mode change is listed."""
    return path.startswith("scripts/") and {old_mode, new_mode} <= {"100644", "100755"}


def _hunks(repo, base, head, old_path, new_path, st, cpath, add):
    # blob diffs ignore modes, so compare them directly (also when the content changed too)
    om, nm = mode_of(repo, base, old_path), mode_of(repo, head, new_path)
    if om != nm and not mode_change_free(cpath, om, nm):  # cpath: a file that left the surface is judged as what it was
        add(new_path, f"(mode change {om} -> {nm})", "file_mode_changed", digest=hashlib.sha256(f"mode {om} -> {nm}\n".encode()).hexdigest())
    patch = git(repo, "diff", "--no-ext-diff", "--no-color", "--diff-algorithm=myers", "-U0", f"{base}:{old_path}", f"{head}:{new_path}")
    if "\nBinary files " in "\n" + patch or "GIT binary patch" in patch:
        add(new_path, "(binary)", "binary_changed")
        return
    hunks = parse_hunks(patch)
    if not hunks:  # no content change: a mode change, if any, was reported above
        return
    old_text, new_text = show(repo, base, old_path), show(repo, head, new_path)
    classes = [classify_hunk(cpath, old_text, h) for h in hunks]
    for h, cls in zip(hunks, upgrade(cpath, old_text, new_text, classes)):
        if cls is not None:
            add(new_path, h.header, cls, h)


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


def authors_of(repo, commits):
    """Lower-case author and committer names and emails and Co-Authored-By trailers of the given commits."""
    toks = set()
    for c in commits:
        lines = git(repo, "log", "-1", "--format=%an%n%ae%n%cn%n%ce%n%b", c, check=False).split("\n")
        toks |= {x.strip().lower() for x in lines[:4] if x.strip()}
        for line in lines[4:]:
            m = re.match(r"(?i)co-authored-by:\s*(.*?)\s*(?:<(.*)>)?\s*$", line.strip())
            if m:
                toks |= {t.strip().lower() for t in m.groups() if t and t.strip()}
    return toks


def contributors(repo, base, head, path, row_commit):
    """Every commit of BASE..HEAD (merges included) that touched the file, with the row's own commit: whoever wrote any
    of them cannot be the second reader of a hunk in it."""
    out = git(repo, "log", "--format=%H", f"{base}..{head}", "--", path, check=False).split() if base and head else []
    return set(out) | ({row_commit} if row_commit else set())


PLACEHOLDERS = {"", "null", "none", "tbd", "todo", "n/a", "na", "unknown", "?", "xxx"}


def _text(v):
    return v.strip() if isinstance(v, str) else ""


def check(rows, listed, repo=".", base=None, head=None):
    """Mark each row; return (unlisted rows, soft problems, hard problems, stale list keys).

    Hard (always fail): a duplicate list key, a reason that is not real text, a second reader who is the commit's author
    (or a Co-Authored-By trailer), a ``hunk_sha256`` that does not match the hunk's lines. Soft (fail under ``--strict``):
    no second reader, no ``hunk_sha256``."""
    index, hard = {}, []
    for r in listed:
        k = (r.get("file"), r.get("class"), str(r.get("hunk_sha256")))
        if r.get("hunk_sha256") is None:
            hard.append(f"{r.get('file')} {r.get('hunk_header')} [{r.get('class')}]: no hunk_sha256 (a row binds the hunk's content)")
        if k in index:
            hard.append(f"{k[0]} {r.get('hunk_header')} [{k[1]}]: duplicate list row (same file, class and hunk digest)")
        index.setdefault(k, r)
    unlisted, soft, used = [], [], set()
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
        where = f"{row.file} {row.hunk_header} [{row.cls}]"
        if _text(r.get("reason")).lower() in PLACEHOLDERS:
            hard.append(f"{where}: no reason")
        sr = _text(r.get("second_reader"))
        if sr.lower() in PLACEHOLDERS:
            soft.append(f"{where}: no second_reader")
        else:
            commits = contributors(repo, base, head, row.file, row.commit)
            toks = authors_of(repo, commits)
            low, norm = sr.lower(), re.sub(r"[^a-z0-9]", "", sr.lower())
            if not commits or not toks:
                hard.append(f"{where}: the author cannot be determined, so the second reader cannot be shown to be someone else")
            elif any(a in low or (len(re.sub(r"[^a-z0-9]", "", a)) >= 4 and re.sub(r"[^a-z0-9]", "", a) in norm) for a in toks if a):
                hard.append(f"{where}: second_reader {sr!r} names an author of a commit that touched the file")
    stale = [k for k in index if k not in used]
    return unlisted, soft, hard, stale


def emit_skeleton(rows):
    out = []
    for r in rows:
        out += [f"- commit: {r.commit}", f"  file: {r.file}", f"  hunk_header: {json.dumps(r.hunk_header)}",
                f"  class: {r.cls}", f"  hunk_sha256: {json.dumps(r.digest)}", "  reason: null", "  second_reader: null", "  ledger: null"]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("--list", dest="list_file", help="prefreeze_changes.yml")
    ap.add_argument("--strict", action="store_true", help="a matched row with no second_reader or no hunk_sha256 also fails (the freeze PR)")
    ap.add_argument("--emit-list", action="store_true", help="print a skeleton list row for every unlisted row")
    ap.add_argument("--repo", default=".")
    args = ap.parse_args(argv)
    try:
        rows = classify(args.base, args.head, args.repo)
    except GitError as e:
        print(f"freeze_diff: {e}", file=sys.stderr)
        return 2
    listed = load_list(args.list_file) if args.list_file else []
    unlisted, soft, hard, stale = check(rows, listed, args.repo, args.base, args.head)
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
