"""The mismatch ledger is internally consistent: a status outside the
vocabulary cannot silently clear a known bug, every upstream or finding test
is cited by an unfixed entry, and an entry with no test says why."""

import ast
import io
import pathlib
import re
import tokenize

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
LEDGER = yaml.safe_load((ROOT / "trust" / "ledger.yml").read_text())
STATUSES = {"open", "to-raise", "raised", "documented", "fixed"}
UNFIXED = {"open", "to-raise", "raised"}
# the only builtins a data helper may name (nothing that can reach a marker: no getattr, eval or globals)
DATA_BUILTINS = {"dict", "enumerate", "float", "int", "len", "list", "range", "set", "sorted", "str", "tuple", "zip"}


KIND_LITERAL = re.compile(r"""["'](upstream|finding)["']""")


def _marker_kind(call):
    """The kind of a validates(...) call if it is upstream or finding, else None."""
    func = call.func
    if not (isinstance(func, ast.Attribute) and func.attr == "validates"):
        return None
    for kw in call.keywords:
        if (kw.arg == "kind" and isinstance(kw.value, ast.Constant)
                and kw.value.value in ("upstream", "finding")):
            return kw.value.value
    return None


def _ast_marker_count(tree):
    """The number of upstream or finding validates(...) calls the syntax-tree scan sees."""
    return sum(1 for n in ast.walk(tree) if isinstance(n, ast.Call) and _marker_kind(n))


def _scan_kind_markers():
    """(found, count): {test id: kind} for every test carrying a validates marker of kind
    upstream or finding (decorators on module-level functions, methods of classes, async
    functions, and module-level pytestmark, which marks every test in the file), and the
    number of such marker calls anywhere in the test files."""
    found, count = {}, 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text())
        count += _ast_marker_count(tree)
        tests = [
            (n, f"tests/{path.name}::{n.name}") for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")
        ]
        module_kinds = [
            _marker_kind(c) for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in n.targets)
            for c in ast.walk(n.value) if isinstance(c, ast.Call) and _marker_kind(c)
        ]
        for node, tid in tests:
            for kind in module_kinds:
                found[tid] = kind
            for dec in node.decorator_list:
                for c in ast.walk(dec):
                    if isinstance(c, ast.Call) and _marker_kind(c):
                        found[tid] = _marker_kind(c)
    return found, count


def _kind_tests():
    return _scan_kind_markers()[0]


def _data_helpers(source):
    """Module-level functions that only build data: they never mention validates, read nothing but their
    own arguments and locals and DATA_BUILTINS, and call nothing but those and methods of their locals, so
    they cannot be wrapping an alias of the marker. A kind= passed to one of them is data, not a marker."""
    def builds_data(fn):
        names = [n for n in ast.walk(fn) if isinstance(n, ast.Name)]
        local = {n.id for n in names if isinstance(n.ctx, ast.Store)}
        own = local | {a.arg for a in ast.walk(fn) if isinstance(a, ast.arg)}
        reads_own = all(n.id in own | DATA_BUILTINS for n in names if isinstance(n.ctx, ast.Load))
        return reads_own and all(
            (isinstance(f, ast.Name) and f.id in DATA_BUILTINS)
            or (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in local)
            for f in (n.func for n in ast.walk(fn) if isinstance(n, ast.Call)))

    return {n.name for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
            and "validates" not in ast.get_source_segment(source, n) and builds_data(n)}


def _token_marker_count(source):
    """The number of ``kind="upstream"``/``"finding"`` keywords in code, counted from the tokens, so
    independently of _marker_kind. Strings and comments are single tokens and so never count; nor does a
    keyword of a data helper of the same file. Every other call counts, whatever it is named: an alias or
    wrapper of the marker that the syntax-tree scan misses makes the two counts differ."""
    skip = (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)
    toks = [t for t in tokenize.generate_tokens(io.StringIO(source).readline) if t.type not in skip]
    helpers = _data_helpers(source)
    callees, count = [], 0  # callees: for each open bracket, the name before it (None if none)
    for i, tok in enumerate(toks):
        if tok.type == tokenize.OP and tok.string in ("(", "[", "{"):
            prev = toks[i - 1] if i else None
            named = tok.string == "(" and prev and prev.type == tokenize.NAME
            method = named and i > 1 and toks[i - 2].string == "."  # ns.rec(...) is not the helper rec
            callees.append(prev.string if named and not method else None)
        elif tok.type == tokenize.OP and tok.string in (")", "]", "}"):
            callees.pop()
        elif (tok.type == tokenize.NAME and tok.string == "kind" and i + 2 < len(toks)
              and toks[i + 1].string == "=" and KIND_LITERAL.fullmatch(toks[i + 2].string)
              and not (callees and callees[-1] in helpers)):
            count += 1
    return count


def _text_marker_count():
    return sum(_token_marker_count(p.read_text()) for p in (ROOT / "tests").glob("test_*.py"))


@pytest.mark.validates("evidence", roots=["standards"], kind="guard")
def test_every_status_is_in_the_vocabulary():
    bad = {e["id"]: e.get("status") for e in LEDGER if e.get("status") not in STATUSES}
    assert not bad, bad


@pytest.mark.slow
@pytest.mark.validates("evidence", roots=["standards"], kind="guard", tier="B")
def test_every_upstream_or_finding_test_is_cited_by_an_unfixed_entry_with_the_matching_ruling():
    problems = []
    for test, kind in _kind_tests().items():
        citing = [e for e in LEDGER if test in (e.get("evidence") or ())]
        if kind == "finding":
            ok = [e for e in citing if e.get("ruling", "") == "virgil"]
        else:
            ok = [e for e in citing if e.get("ruling", "").startswith("external:")]
        ok = [e for e in ok if e["status"] in UNFIXED]
        if not ok:
            problems.append((test, kind, [(e["id"], e["status"], e.get("ruling")) for e in citing]))
    assert not problems, problems


@pytest.mark.validates("evidence", roots=["standards"], kind="guard")
def test_every_fixed_entry_cites_a_test():
    assert not [e["id"] for e in LEDGER if e["status"] == "fixed" and not e.get("evidence")]


@pytest.mark.validates("evidence", roots=["standards"], kind="guard")
def test_an_entry_without_evidence_says_why_it_is_pending():
    bad = [e["id"] for e in LEDGER if not e.get("evidence") and not str(e.get("pending", "")).strip()]
    assert not bad, bad


@pytest.mark.slow
@pytest.mark.validates("evidence", roots=["standards"], kind="guard", tier="B")
def test_the_ast_scan_sees_every_upstream_or_finding_marker():
    """A marker form the scanner cannot see (a new decorator style, say) would let its test
    escape the ledger check silently, so the AST count must equal a count made from the tokens."""
    _, count = _scan_kind_markers()
    assert count == _text_marker_count()


@pytest.mark.parametrize("source, seen_by_ast, seen_by_tokens", [
    ('@pytest.mark.validates("x", kind="finding")\ndef test_a(): pass\n', 1, 1),
    # forms the syntax-tree scan misses: the token count must still see them
    ('mark = pytest.mark.validates\n@mark("x", kind="finding")\ndef test_a(): pass\n', 0, 1),
    ('def known(kind):\n    return pytest.mark.validates("x", kind=kind)\n'
     '@known(kind="upstream")\ndef test_a(): pass\n', 0, 1),
    ('@pytest.mark.validates("x", **dict(kind="finding"))\ndef test_a(): pass\n', 0, 1),
    ('MARK = pytest.mark.validates\ndef bug(obj, kind="check"):\n    return MARK(obj, kind=kind)\n'
     '@bug("x", kind="finding")\ndef test_a(): pass\n', 0, 1),
    ('MARK = pytest.mark.validates\ndef bug(obj, kind="check"):\n    m = MARK\n    return m.__call__(obj, kind=kind)\n'
     '@bug("x", kind="finding")\ndef test_a(): pass\n', 0, 1),
    ('def rec(kind):\n    return {"kind": kind}\n@other.rec("x", kind="finding")\ndef test_a(): pass\n', 0, 1),
    # text that is not a marker: a string, a comment, a data helper
    ('SOURCE = \'@pytest.mark.validates("x", kind="finding")\'  # kind="finding"\n', 0, 0),
    ('def rec(test, kind="check"):\n    return {test: kind}\nrows = [rec("t", kind="finding")]\n', 0, 0),
])
@pytest.mark.validates("evidence", roots=["standards"], kind="control")
def test_a_marker_the_ast_scan_cannot_see_is_still_counted(source, seen_by_ast, seen_by_tokens):
    assert _ast_marker_count(ast.parse(source)) == seen_by_ast
    assert _token_marker_count(source) == seen_by_tokens
