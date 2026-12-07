"""scripts/freeze_diff.py (rule N3 of VR-1): each class of hunk in a synthetic git repository."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("freeze_diff", ROOT / "scripts" / "freeze_diff.py")
fd = importlib.util.module_from_spec(SPEC)
sys.modules["freeze_diff"] = fd
SPEC.loader.exec_module(fd)

pytestmark = pytest.mark.validates("evidence", roots=["standards"], kind="guard")

TEST_PY = '''"""Module docstring."""
import pytest


@pytest.mark.parametrize("x", [1, 2])
@pytest.mark.validates("a.b", roots=["mathematics"])
def test_one(x):
    """Docstring."""
    assert x > 0


def test_two():
    assert 1 + 1 == 2
'''

GRAPH = """# comment
nodes:
  a:
    layer: models
    roots: 2
    depends: [b]
  b:
    layer: models
    convention: [pa]
pipelines:
  p: {}
"""

CRITERIA = "tol: 0.1\n# c\nband: [1, 2]\n"

BASE_FILES = {
    "tests/test_x.py": TEST_PY,
    "src/crosscheck/mod.py": "def f(x):\n    return x\n",
    "trust/graph.yml": GRAPH,
    "trust/expected_skips.yml": "skips: []\n",
    "design/crit.yml": CRITERIA,
    "pyproject.toml": '[tool.pytest.ini_options]\naddopts = "--strict-markers"\n\n[project]\nname = "x"\n',
    "README.md": "hello\n",
}


def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args], cwd=repo, check=True, capture_output=True)


def _run(tmp_path, edit):
    """Commit BASE_FILES, apply ``edit(path)`` and commit; return the rows of the freeze classifier."""
    for rel, text in BASE_FILES.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base")
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()
    edit(tmp_path)
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "change")
    return fd.classify(base, "HEAD", str(tmp_path))


def _sub(rel, old, new):
    def edit(root):
        p = root / rel
        text = p.read_text()
        assert old in text
        p.write_text(text.replace(old, new))
    return edit


def _classes(rows):
    return [r.cls for r in rows]


CASES = {
    # free
    "file_added": (lambda r: (r / "tests" / "test_new.py").write_text("def test_n():\n    pass\n"), "file_added"),
    "test_added": (lambda r: (r / "tests" / "test_x.py").write_text(TEST_PY + "\n\ndef test_three():\n    assert True\n"), "test_added"),
    "docstring_and_comment": (_sub("tests/test_x.py", '"""Docstring."""\n    assert x > 0', "# now a comment\n    assert x > 0"), "comment_only"),
    "node_added": (_sub("trust/graph.yml", "pipelines:", "  c:\n    layer: models\n    roots: 1\npipelines:"), "node_added"),
    "depends_added": (_sub("trust/graph.yml", "depends: [b]", "depends: [b, c]"), "depends_added"),
    # listed
    "new_test_module_that_xfails": (lambda r: (r / "tests" / "test_new.py").write_text("import pytest\n\n\n@pytest.mark.xfail(strict=True)\ndef test_n():\n    pass\n"), "skip_added"),
    "conftest_added": (lambda r: (r / "tests" / "conftest.py").write_text("def helper():\n    pass\n"), "config_added"),
    "test_deleted": (_sub("tests/test_x.py", "def test_two():\n    assert 1 + 1 == 2\n", ""), "function_removed"),
    "parametrize_changed": (_sub("tests/test_x.py", "[1, 2]", "[1]"), "parametrize_changed"),
    "validates_changed": (_sub("tests/test_x.py", '"a.b"', '"a.c"'), "validates_changed"),
    "graph_line_removed": (_sub("trust/graph.yml", "    layer: models\n    roots: 2\n", "    roots: 2\n"), "graph_line_removed"),
    "roots_changed": (_sub("trust/graph.yml", "roots: 2", "roots: 1"), "requirement_changed"),
    "convention_removed": (_sub("trust/graph.yml", "    convention: [pa]\n", ""), "graph_line_removed"),
    "new_skip": (_sub("tests/test_x.py", "def test_two():\n", "@pytest.mark.skip(reason='x')\ndef test_two():\n"), "skip_added"),
    "criteria_value": (_sub("design/crit.yml", "tol: 0.1", "tol: 0.2"), "criteria_changed"),
    "code_changed": (_sub("src/crosscheck/mod.py", "return x", "return x + 1"), "code_changed"),
    "pytest_option": (_sub("pyproject.toml", '"--strict-markers"', '"--strict-markers -x"'), "pytest_option_changed"),
}


@pytest.mark.parametrize("name", list(CASES))
def test_each_class_of_hunk_is_classified_as_specified(tmp_path, name):
    edit, expected = CASES[name]
    rows = _run(tmp_path, edit)
    assert _classes(rows) == [expected], rows
    assert rows[0].free == (expected in fd.FREE)


def test_a_rename_is_a_listed_row(tmp_path):
    def edit(root):
        subprocess.run(["git", "mv", "tests/test_x.py", "tests/test_y.py"], cwd=root, check=True)
    rows = _run(tmp_path, edit)
    assert _classes(rows) == ["file_renamed"] and not rows[0].free


def test_delete_and_re_add_under_a_new_name_lists_the_delete(tmp_path):
    def edit(root):
        (root / "tests" / "test_x.py").unlink()
        (root / "tests" / "test_renamed.py").write_text("def test_other():\n    assert True\n")
    rows = _run(tmp_path, edit)
    assert sorted(_classes(rows)) == ["file_added", "file_deleted"]
    assert [r.cls for r in rows if not r.free] == ["file_deleted"]


def test_a_file_off_the_surface_and_a_non_pytest_pyproject_hunk_are_not_rows(tmp_path):
    def edit(root):
        (root / "README.md").write_text("changed\n")
        _sub("pyproject.toml", 'name = "x"', 'name = "y"')(root)
    assert _run(tmp_path, edit) == []


def test_a_docstring_hunk_and_a_code_hunk_of_one_function_are_separate_rows(tmp_path):
    base = "def f(x):\n    a = 1\n    return x\n"

    def edit(root):
        (root / "src" / "crosscheck" / "mod.py").write_text('def f(x):\n    """Doc."""\n    a = 1\n    return x + 1\n')
    BASE = dict(BASE_FILES)
    BASE_FILES["src/crosscheck/mod.py"] = base
    try:
        rows = _run(tmp_path, edit)
    finally:
        BASE_FILES.update(BASE)
    assert _classes(rows) == ["comment_only", "code_changed"]


def test_the_list_must_hold_every_listed_row_and_never_frees_a_free_one(tmp_path):
    rows = _run(tmp_path, _sub("src/crosscheck/mod.py", "return x", "return x + 1"))
    unlisted, soft, hard, stale = fd.check(rows, [], str(tmp_path))
    assert len(unlisted) == 1 and rows[0].status == "UNLISTED"
    listed = [{"file": rows[0].file, "hunk_header": rows[0].hunk_header, "class": "code_changed", "reason": "r", "second_reader": "someone", "hunk_sha256": rows[0].digest}]
    rows = _run(tmp_path / "again", _sub("src/crosscheck/mod.py", "return x", "return x + 1"))
    unlisted, soft, hard, stale = fd.check(rows, listed, str(tmp_path / "again"))
    assert not unlisted and not soft and not hard and rows[0].status == "listed"
    unlisted, soft, hard, stale = fd.check(rows, [dict(listed[0], reason=None, second_reader=None)], str(tmp_path / "again"))
    assert len(soft) == 1 and len(hard) == 1 and not unlisted  # no second reader (soft); no reason (hard)


def test_a_second_reader_who_is_the_author_is_an_error(tmp_path):
    rows = _run(tmp_path, _sub("src/crosscheck/mod.py", "return x", "return x + 1"))
    listed = [{"file": rows[0].file, "hunk_header": rows[0].hunk_header, "class": "code_changed", "reason": "r", "second_reader": "T"}]
    unlisted, soft, hard, stale = fd.check(rows, listed, str(tmp_path))
    assert len(hard) == 1


def test_the_real_list_parses():
    rows = fd.load_list(Path(__file__).resolve().parents[1] / "trust" / "releases" / "VR-1" / "prefreeze_changes.yml")
    assert rows and all({"commit", "file", "hunk_header", "class", "reason", "second_reader", "ledger"} <= set(r) for r in rows)
    assert all(r["class"] in fd.LISTED for r in rows)


def _insert(rel, text):
    return lambda root: (root / rel).write_text((root / rel).read_text() + text)


@pytest.mark.parametrize("text", [
    "\n\n@pytest.fixture(autouse=True)\ndef _loose(monkeypatch):\n    pass\n",
    "\n\ndef pytest_collection_modifyitems(items):\n    items[:] = []\n",
    "\n\nclass X:\n    import builtins\n    builtins.abs = None\n",
    "\n\nclass X:\n    builtins.abs = None\n",
    "\n\n@some.decorator\ndef test_new():\n    pass\n",
    "\n\ndef test_one():\n    pass\n",  # redefines an existing name
    "\n\ndef setup_module():\n    pass\n",
    "\n\ndef abs(x):\n    return 0\n",
    "\n\ndef __getattr__(name):\n    return 0\n",
    "\n\nclass X:\n    _ = setattr(pytest, 'x', None)\n",
    "\n\ndef test_n(x=setattr(pytest, 'x', 1)):\n    pass\n",
])
def test_a_new_definition_that_can_act_on_existing_tests_is_not_free(tmp_path, text):
    rows = _run(tmp_path, _insert("tests/test_x.py", text))
    assert [r.cls for r in rows if r.free] == [] and rows


def test_a_new_definition_may_not_shadow_an_import(tmp_path):
    def edit(root):
        p = root / "tests" / "test_x.py"
        p.write_text(p.read_text() + "\n\ndef pytest():\n    return 0.44\n")
    rows = _run(tmp_path, edit)
    assert [r.cls for r in rows] == ["code_changed"]


def _with_base(tmp_path, files, edit):
    saved = dict(BASE_FILES)
    BASE_FILES.update(files)
    try:
        return _run(tmp_path, edit)
    finally:
        BASE_FILES.clear()
        BASE_FILES.update(saved)


def test_a_function_added_outside_a_test_module_is_listed(tmp_path):
    rows = _run(tmp_path, _insert("src/crosscheck/mod.py", "\n\ndef g(x):\n    return x\n"))
    assert _classes(rows) == ["code_changed"]


def test_a_new_test_that_is_skipped_is_a_skip_not_a_free_test(tmp_path):
    rows = _run(tmp_path, _insert("tests/test_x.py", "\n\n@pytest.mark.xfail(strict=False)\ndef test_new():\n    pass\n"))
    assert _classes(rows) == ["skip_added"]


def test_weakening_an_xfail_or_moving_a_marker_is_listed(tmp_path):
    base = TEST_PY + "\n\n@pytest.mark.xfail(strict=True)\ndef test_three():\n    pass\n\n\ndef test_four():\n    pass\n"
    rows = _with_base(tmp_path / "a", {"tests/test_x.py": base}, _sub("tests/test_x.py", "strict=True", "strict=False"))
    assert _classes(rows) == ["skip_added"]
    # the validates marker moves from test_one to test_two: the module's calls are unchanged
    def move(root):
        p = root / "tests" / "test_x.py"
        t = p.read_text().replace('@pytest.mark.validates("a.b", roots=["mathematics"])\n', "")
        p.write_text(t.replace("def test_two", '@pytest.mark.validates("a.b", roots=["mathematics"])\ndef test_two'))
    rows = _run(tmp_path / "b", move)
    assert _classes(rows) == ["validates_changed", "validates_changed"] or set(_classes(rows)) == {"validates_changed"}


def test_deleting_a_test_class_is_listed(tmp_path):
    rows = _with_base(tmp_path, {"tests/test_x.py": TEST_PY + "\n\nclass TestSub(Base):\n    pass\n"},
                      _sub("tests/test_x.py", "\n\nclass TestSub(Base):\n    pass\n", ""))
    assert _classes(rows) == ["function_removed"]


def test_two_hunks_that_each_add_the_same_test_name_are_not_free(tmp_path):
    def edit(root):
        p = root / "tests" / "test_x.py"
        p.write_text(p.read_text().replace("def test_two", "def test_dup():\n    pass\n\n\ndef test_two") + "\n\ndef test_dup():\n    pass\n")
    rows = _run(tmp_path, edit)
    assert rows and not any(r.free for r in rows)


def test_a_body_wrapped_in_try_across_two_hunks_is_not_hidden_as_code_changed_or_free(tmp_path):
    base = "def test_a():\n    x = 1\n\n    assert x\n"
    wrapped = "def test_a():\n    try:\n        x = 1\n\n        assert x\n    except Exception:\n        pytest.skip('no')\n"
    rows = _with_base(tmp_path, {"tests/test_x.py": base}, lambda r: (r / "tests" / "test_x.py").write_text(wrapped))
    assert len(rows) >= 2 and set(_classes(rows)) == {"skip_added"}


def test_a_yaml_value_changing_type_is_a_change(tmp_path):
    rows = _run(tmp_path, _sub("design/crit.yml", "tol: 0.1", "tol: true"))
    assert _classes(rows) == ["criteria_changed"]
    rows = _with_base(tmp_path / "b", {"design/crit.yml": "n: 1\n"}, _sub("design/crit.yml", "n: 1", "n: true"))
    assert _classes(rows) == ["criteria_changed"]


def test_a_duplicate_yaml_key_is_not_silently_collapsed(tmp_path):
    rows = _run(tmp_path, _sub("design/crit.yml", "tol: 0.1", "tol: 0.1\ntol: 0.1"))
    assert _classes(rows) == ["criteria_changed"]


def test_a_new_graph_node_with_roots_zero_is_a_requirement_change(tmp_path):
    rows = _run(tmp_path, _sub("trust/graph.yml", "pipelines:", "  c:\n    layer: models\n    roots: 0\npipelines:"))
    assert _classes(rows) == ["requirement_changed"]


def test_a_duplicated_depends_entry_replaced_by_another_is_a_removal(tmp_path):
    rows = _with_base(tmp_path, {"trust/graph.yml": GRAPH.replace("depends: [b]", "depends: [b, b]")},
                      _sub("trust/graph.yml", "depends: [b, b]", "depends: [b, c]"))
    assert "graph_line_removed" in _classes(rows)


def _row(row, **kw):
    d = {"file": row.file, "hunk_header": row.hunk_header, "class": row.cls, "reason": "r", "second_reader": "Someone Else", "hunk_sha256": row.digest}
    d.update(kw)
    return d


def test_the_list_checks_reason_digest_authors_and_duplicates(tmp_path):
    rows = _run(tmp_path, _sub("src/crosscheck/mod.py", "return x", "return x + 1"))
    r = rows[0]
    def hard(**kw):
        return fd.check(rows, [_row(r, **kw)], str(tmp_path))[2]
    assert hard() == []
    assert hard(reason=None) and hard(reason="TBD") and hard(reason=True)
    assert fd.check(rows, [_row(r, hunk_sha256="0" * 64)], str(tmp_path))[0]  # an edited hunk needs a new row: unlisted
    assert hard(hunk_sha256=None)  # a row binds the hunk's content
    assert hard(second_reader="T <t@example.org>") and hard(second_reader="reviewed by t, 2026-12-07")
    assert fd.check(rows, [_row(r), _row(r)], str(tmp_path))[2]


def test_main_exit_codes(tmp_path, capsys):
    rows = _run(tmp_path, _sub("src/crosscheck/mod.py", "return x", "return x + 1"))
    lst = tmp_path / "list.yml"
    base = subprocess.run(["git", "rev-list", "--max-parents=0", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()
    args = [base, "HEAD", "--repo", str(tmp_path), "--list", str(lst)]
    import yaml
    lst.write_text("[]\n")
    assert fd.main(args) == 1
    lst.write_text(yaml.safe_dump([_row(rows[0], second_reader=None)]))
    assert fd.main(args) == 0 and fd.main(args + ["--strict"]) == 1
    lst.write_text(yaml.safe_dump([_row(rows[0])]))
    assert fd.main(args + ["--strict"]) == 0


def test_a_pytest11_entry_point_change_is_on_the_surface_and_a_reformat_is_not(tmp_path):
    base = '[project]\nname = "x"\nclassifiers = [\n  "a",\n\n  "b",\n]\n\n[project.entry-points.pytest11]\nevidence = "evidence.plugin"\n'
    rows = _with_base(tmp_path / "a", {"pyproject.toml": base}, _sub("pyproject.toml", "evidence.plugin", "other.plugin"))
    assert _classes(rows) == ["pytest_option_changed"]
    rows = _with_base(tmp_path / "b", {"pyproject.toml": base}, _sub("pyproject.toml", '  "a",\n\n  "b",\n', '  "a", "b",\n'))
    assert rows == []


def test_a_graph_file_renamed_off_the_surface_is_still_judged_as_the_graph(tmp_path):
    def edit(root):
        subprocess.run(["git", "mv", "trust/graph.yml", "tests/graph_copy.yml"], cwd=root, check=True)
        _sub("tests/graph_copy.yml", "roots: 2", "roots: 1")(root)
    rows = _run(tmp_path, edit)
    assert "requirement_changed" in _classes(rows) and "file_renamed" in _classes(rows)


def test_a_new_method_may_not_overwrite_a_class_attribute(tmp_path):
    base = TEST_PY + "\n\nclass TestK:\n    TOL = 1e-8\n\n    def test_a(self):\n        pass\n"
    rows = _with_base(tmp_path, {"tests/test_x.py": base}, _sub("tests/test_x.py", "    def test_a(self):", "    def TOL(self):\n        return 1\n\n    def test_a(self):"))
    assert rows and not any(r.free for r in rows)


def test_root_pytest_configuration_is_on_the_surface(tmp_path):
    rows = _run(tmp_path, lambda r: (r / "pytest.ini").write_text("[pytest]\naddopts = -x\n"))
    assert _classes(rows) == ["config_added"]


def test_native_pytest_toml_table_is_on_the_surface(tmp_path):
    rows = _with_base(tmp_path, {"pyproject.toml": '[tool.pytest]\naddopts = ["-x"]\n'}, _sub("pyproject.toml", '"-x"', '"-q"'))
    assert _classes(rows) == ["pytest_option_changed"]


def test_a_free_row_is_never_matched_and_a_list_row_for_it_is_stale(tmp_path):
    rows = _run(tmp_path, _insert("tests/test_x.py", "\n\ndef test_three():\n    pass\n"))
    assert _classes(rows) == ["test_added"]
    listed = [_row(rows[0], **{"class": "code_changed"})]
    unlisted, soft, hard, stale = fd.check(rows, listed, str(tmp_path))
    assert rows[0].status == "free" and not unlisted and stale == [(rows[0].file, "code_changed", rows[0].digest)]


def test_the_real_list_covers_the_real_history_of_main_when_it_is_present():
    """BASE..origin/main (not HEAD: a branch's own commits are not main's history); the CI step checks BASE..HEAD."""
    root = Path(__file__).resolve().parents[1]
    base = "35179e7facb5cf572ab0ba08581a30687738457a"
    for rev in (base, "origin/main"):
        if subprocess.run(["git", "cat-file", "-e", rev + "^{commit}"], cwd=root, capture_output=True).returncode:
            return  # a shallow or detached checkout: the CI step (fetch-depth 0) runs this check
    rows = fd.classify(base, "origin/main", str(root))
    listed = fd.load_list(root / "trust" / "releases" / "VR-1" / "prefreeze_changes.yml")
    unlisted, soft, hard, stale = fd.check(rows, listed, str(root), base, "origin/main")
    assert not unlisted and not hard


def _commit(root, msg="c"):
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", msg)


def _repo(tmp_path):
    for rel, text in BASE_FILES.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    _git(tmp_path, "init", "-q", "-b", "main")
    _commit(tmp_path, "base")
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()


def test_a_file_added_on_main_is_free_only_in_the_commit_that_creates_it(tmp_path):
    base = _repo(tmp_path)
    (tmp_path / "tests" / "test_new.py").write_text("def test_n():\n    assert 1\n")
    _commit(tmp_path)
    assert _classes(fd.classify(base, "HEAD", str(tmp_path))) == ["file_added"]
    (tmp_path / "tests" / "test_new.py").write_text("def test_n():\n    assert 2\n")
    _commit(tmp_path)
    assert _classes(fd.classify(base, "HEAD", str(tmp_path))) == ["file_added", "code_changed"]


def test_a_golden_file_created_after_base_is_judged_against_its_first_version(tmp_path):
    base = _repo(tmp_path)  # trust/golden.yml is not in BASE_FILES; trust/expected_skips.yml follows the same path
    (tmp_path / "trust" / "golden.yml").write_text("v: 1\n")
    _commit(tmp_path)
    (tmp_path / "trust" / "golden.yml").write_text("v: 2\n")
    _commit(tmp_path)
    assert _classes(fd.classify(base, "HEAD", str(tmp_path))) == ["file_added", "golden_changed"]


def test_a_file_created_and_edited_inside_a_merged_branch_is_free(tmp_path):
    base = _repo(tmp_path)
    _git(tmp_path, "checkout", "-q", "-b", "feature")
    (tmp_path / "tests" / "test_new.py").write_text("def test_n():\n    assert 1\n")
    _commit(tmp_path, "add")
    (tmp_path / "tests" / "test_new.py").write_text("def test_n():\n    assert 2\n")
    _commit(tmp_path, "edit")
    _git(tmp_path, "checkout", "-q", "main")
    (tmp_path / "other.txt").write_text("x\n")
    _commit(tmp_path, "main moves")
    _git(tmp_path, "merge", "--no-ff", "-q", "-m", "merge", "feature")
    assert _classes(fd.classify(base, "HEAD", str(tmp_path))) == ["file_added"]


@pytest.mark.parametrize("path", ["design/trackb_criteria.md", "design/new_thing_criteria.md", "design/orbit_gate_042.md", "src/evidence/plugin.py"])
def test_markdown_criteria_and_the_evidence_package_are_on_the_surface(tmp_path, path):
    saved = dict(BASE_FILES)
    BASE_FILES[path] = "| tol | 0.1 |\n\nline\n" if path.endswith(".md") else "def f():\n    return 1\n"
    try:
        rows = _run(tmp_path, _sub(path, "0.1" if path.endswith(".md") else "return 1", "0.2" if path.endswith(".md") else "return 2"))
    finally:
        BASE_FILES.clear()
        BASE_FILES.update(saved)
    assert _classes(rows) == (["criteria_changed"] if path.endswith(".md") else ["code_changed"])


def test_a_row_survives_a_move_of_its_hunk_but_not_an_edit_of_it(tmp_path):
    base = "\n".join(f"line{i}" for i in range(30)) + "\n"
    rows = _with_base(tmp_path / "a", {"design/crit.yml": "a: 1\nb: 2\n"}, lambda r: (r / "design" / "crit.yml").write_text("a: 1\nb: 3\n"))
    r = rows[0]
    row = _row(r)
    moved = [_row(r, hunk_header="@@ -99 +99 @@")]
    assert fd.check(rows, moved, str(tmp_path / "a"))[0] == []  # header is for the reader
    rows2 = _with_base(tmp_path / "b", {"design/crit.yml": "a: 1\nb: 2\n"}, lambda r_: (r_ / "design" / "crit.yml").write_text("a: 1\nb: 4\n"))
    assert fd.check(rows2, [row], str(tmp_path / "b"))[0]  # a different edit of the same line: unlisted


def test_a_reader_named_by_handle_or_with_no_commit_to_check_against_is_an_error(tmp_path):
    rows = _run(tmp_path, _sub("src/crosscheck/mod.py", "return x", "return x + 1"))
    # the commit's author name is "t": a handle with punctuation still matches once normalised (len >= 4 tokens)
    _git(tmp_path, "commit", "--amend", "-q", "--author=Jane Doe <jd@example.org>", "-m", "change")
    rows = fd.classify(subprocess.run(["git", "rev-list", "--max-parents=0", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip(), "HEAD", str(tmp_path))
    assert fd.check(rows, [_row(rows[0], second_reader="reviewed by @jane-doe")], str(tmp_path), None, None)[2]
    rows[0].commit = ""
    assert fd.check(rows, [_row(rows[0])], str(tmp_path), None, None)[2]  # nobody to compare with: undeterminable


def _merge_branch(root, name, files, edits=None):
    """A feature branch that writes ``files`` (path -> text), one commit per file, then one commit per ``edits`` entry
    (path -> new text) to files it created, merged --no-ff into main after main has moved, so main's first-parent
    history holds only the merge."""
    _git(root, "checkout", "-q", "-b", name)
    for i, (rel, text) in enumerate(files.items()):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
        _commit(root, f"{name} {i}")
    for i, (rel, text) in enumerate((edits or {}).items()):
        (root / rel).write_text(text)
        _commit(root, f"{name} edit {i}")
    _git(root, "checkout", "-q", "main")
    (root / "other.txt").write_text(name + "\n")
    _commit(root, f"main moves for {name}")
    _git(root, "merge", "--no-ff", "-q", "-m", f"merge {name}", name)


def test_edits_by_a_later_merged_pr_are_classified_against_the_first_version_on_main(tmp_path):
    base = _repo(tmp_path)
    _merge_branch(tmp_path, "pr1", {"tests/test_new.py": "def test_n():\n    assert 1\n"})
    # a second PR, with its own commits, edits the file after it landed on main
    _git(tmp_path, "checkout", "-q", "-b", "pr2")
    (tmp_path / "tests" / "test_new.py").write_text("def test_n():\n    assert 2\n")
    _commit(tmp_path, "pr2 edit")
    _git(tmp_path, "checkout", "-q", "main")
    _git(tmp_path, "merge", "--no-ff", "-q", "-m", "merge pr2", "pr2")
    rows = fd.classify(base, "HEAD", str(tmp_path))
    assert _classes(rows) == ["file_added", "code_changed"]


def test_a_new_file_edited_inside_its_pr_and_left_alone_after_is_one_free_row_with_no_mode_row(tmp_path):
    """The creating PR's own later commit is part of 'file added'; an unmerged branch's edit is not on main; no '(mode change)' row."""
    base = _repo(tmp_path)
    _merge_branch(tmp_path, "pr1", {"tests/test_new.py": "def test_n():\n    assert 1\n"},
                  edits={"tests/test_new.py": "def test_n():\n    assert 2\n"})  # an edit inside the creating PR
    _git(tmp_path, "checkout", "-q", "-b", "pr1b")
    (tmp_path / "tests" / "test_new.py").write_text("def test_n():\n    assert 3\n")
    _commit(tmp_path, "edit inside a second branch")
    _git(tmp_path, "checkout", "-q", "main")
    _merge_branch(tmp_path, "pr3", {"unrelated/x.txt": "x\n"})
    rows = fd.classify(base, "HEAD", str(tmp_path))
    assert [r.cls for r in rows] == ["file_added"]  # pr1b was never merged


def test_a_pure_mode_change_is_listed_unless_it_is_644_755_under_scripts(tmp_path):
    base = _repo(tmp_path)
    (tmp_path / "tests" / "test_x.py").chmod(0o755)
    _commit(tmp_path)
    rows = fd.classify(base, "HEAD", str(tmp_path))
    assert _classes(rows) == ["file_mode_changed"] and "100644 -> 100755" in rows[0].hunk_header
    assert fd.mode_change_free("scripts/tool.py", "100644", "100755")
    assert not fd.mode_change_free("scripts/tool.py", "100644", "120000")
    assert not fd.mode_change_free("tests/test_x.py", "100644", "100755")


def test_a_mode_change_together_with_a_content_change_is_not_hidden(tmp_path):
    base = _repo(tmp_path)
    p = tmp_path / "src" / "crosscheck" / "mod.py"
    p.write_text("def f(x):\n    return x + 1\n")
    p.chmod(0o755)
    _commit(tmp_path)
    assert sorted(_classes(fd.classify(base, "HEAD", str(tmp_path)))) == ["code_changed", "file_mode_changed"]


def test_a_file_created_after_base_with_an_unchanged_mode_has_no_mode_row(tmp_path):
    """The old code reported '(mode change)' for any file whose first version equalled HEAD's content."""
    base = _repo(tmp_path)
    for name in ("a", "b"):
        _merge_branch(tmp_path, name, {f"tests/test_{name}.py": "def test_n():\n    assert 1\n"})
    assert _classes(fd.classify(base, "HEAD", str(tmp_path))) == ["file_added", "file_added"]


def test_a_moved_hunk_keeps_its_row_when_the_context_before_it_changes_on_main(tmp_path):
    """The row binds the hunk's own lines: lines inserted above it later on main change its header but not its digest."""
    base = _repo(tmp_path)
    p = tmp_path / "src" / "crosscheck" / "mod.py"
    p.write_text("def f(x):\n    return x * 2\n")
    _commit(tmp_path)
    first = fd.classify(base, "HEAD", str(tmp_path))
    p.write_text("# new comment\n# another\ndef f(x):\n    return x * 2\n")
    _commit(tmp_path)
    second = fd.classify(base, "HEAD", str(tmp_path))
    digest = [r.digest for r in first if r.cls == "code_changed"]
    assert digest and digest == [r.digest for r in second if r.cls == "code_changed"]


def test_the_freeze_check_is_its_own_job_so_it_cannot_skip_the_tests():
    import yaml
    wf = yaml.safe_load((Path(__file__).resolve().parents[1] / ".github" / "workflows" / "tests.yml").read_text())
    jobs = wf["jobs"]
    assert any("freeze_diff.py" in str(s.get("run", "")) and "--strict" in str(s.get("run", "")) for s in jobs["freeze"]["steps"])
    assert not any("freeze_diff" in str(s.get("run", "")) for s in jobs["validate"]["steps"])
    for other in ("validate", "report"):
        assert "freeze" not in jobs[other].get("needs", [])  # nothing makes the suite wait on it
    fz = jobs["freeze"]
    assert "if" not in fz and "continue-on-error" not in fz  # the job always runs and fails as a job
    step = next(x for x in fz["steps"] if "freeze_diff.py" in str(x.get("run", "")))
    assert "if" not in step
    # non-fatal only for a manual run: pull requests, pushes and the schedule fail on it
    assert step["continue-on-error"] == "${{ github.event_name == 'workflow_dispatch' }}"
    assert "35179e7facb5cf572ab0ba08581a30687738457a HEAD" in step["run"]
    assert "--list trust/releases/VR-1/prefreeze_changes.yml" in step["run"] and "--strict" in step["run"]


def test_a_file_moved_off_the_surface_is_judged_as_what_it_was_for_its_mode(tmp_path):
    """tests/test_x.py -> scripts/x.py with chmod +x: the scripts/ exemption must not apply to the new path."""
    base = _repo(tmp_path)
    _git(tmp_path, "mv", "tests/test_x.py", "scripts_x.py")
    (tmp_path / "scripts").mkdir()
    _git(tmp_path, "mv", "scripts_x.py", "scripts/x.py")
    (tmp_path / "scripts" / "x.py").chmod(0o755)
    _commit(tmp_path)
    assert "file_mode_changed" in _classes(fd.classify(base, "HEAD", str(tmp_path)))


def test_a_type_change_to_a_symlink_and_an_added_symlink_are_listed_not_hidden(tmp_path):
    base = _repo(tmp_path)
    (tmp_path / "src" / "crosscheck" / "mod.py").unlink()
    (tmp_path / "src" / "crosscheck" / "mod.py").symlink_to("/etc/hostname")
    (tmp_path / "tests" / "test_link.py").symlink_to("/etc/hostname")
    _commit(tmp_path)
    rows = fd.classify(base, "HEAD", str(tmp_path))
    by = {}
    for r in rows:
        by.setdefault(r.file, []).append(r.cls)
    assert by["tests/test_link.py"] == ["file_changed"]
    # the replaced file is both a listed type change and judged on the content it lost
    assert "file_changed" in by["src/crosscheck/mod.py"] and "file_mode_changed" in by["src/crosscheck/mod.py"]
    assert {"function_removed", "code_changed"} & set(by["src/crosscheck/mod.py"])


def test_replacing_a_test_module_by_a_symlink_reports_the_removed_functions(tmp_path):
    base = _repo(tmp_path)
    (tmp_path / "tests" / "test_x.py").unlink()
    (tmp_path / "tests" / "test_x.py").symlink_to("/etc/hostname")
    _commit(tmp_path)
    classes = _classes(fd.classify(base, "HEAD", str(tmp_path)))
    assert "file_mode_changed" in classes and "file_changed" in classes and not set(classes) <= fd.FREE


def test_a_signed_off_mode_row_round_trips_through_the_skeleton_and_does_not_cover_another_mode_change(tmp_path):
    import yaml
    base = _repo(tmp_path)
    (tmp_path / "tests" / "test_x.py").chmod(0o755)
    _commit(tmp_path)
    rows = fd.classify(base, "HEAD", str(tmp_path))
    listed = yaml.safe_load(fd.emit_skeleton(rows))
    for r in listed:
        r["reason"], r["second_reader"] = "a reason", "Someone Else"
    unlisted, soft, hard, stale = fd.check(rows, listed, str(tmp_path), base, "HEAD")
    assert not unlisted and not hard and not soft
    # the same file turned into a symlink instead is a different change: the approved 644 -> 755 row does not match it
    (tmp_path / "tests" / "test_x.py").unlink()
    (tmp_path / "tests" / "test_x.py").symlink_to("/etc/hostname")
    _commit(tmp_path)
    rows2 = fd.classify(base, "HEAD", str(tmp_path))
    unlisted2, *_ = fd.check(rows2, listed, str(tmp_path), base, "HEAD")
    assert any(r.cls == "file_mode_changed" for r in unlisted2)


def test_rows_without_a_hunk_carry_a_digest_that_binds_the_change_and_the_skeleton_quotes_it(tmp_path):
    base = _repo(tmp_path)
    (tmp_path / "tests" / "test_x.py").chmod(0o755)
    _commit(tmp_path)
    r1 = fd.classify(base, "HEAD", str(tmp_path))[0]
    assert r1.cls == "file_mode_changed" and len(r1.digest) == 64
    import yaml
    assert yaml.safe_load(fd.emit_skeleton([r1]))[0]["hunk_sha256"] == r1.digest
    # the digest is of the recorded modes, so it differs from that of any other change of the file
    assert r1.digest != fd._ident_digest(str(tmp_path), base, "HEAD", "tests/test_x.py", "tests/test_x.py", "M")
    (tmp_path / "tests" / "test_x.py").chmod(0o644)
    _commit(tmp_path)
    assert fd.classify(base, "HEAD", str(tmp_path)) == []


def test_a_git_failure_in_mode_lookup_raises_instead_of_failing_open(tmp_path):
    _repo(tmp_path)
    with pytest.raises(fd.GitError):
        fd.mode_of(str(tmp_path), "no-such-revision", "tests/test_x.py")
