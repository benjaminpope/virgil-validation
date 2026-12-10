"""Toy test of scripts/drift_report.py: a two-commit repository with one listed hunk, explained or a debt."""
import importlib.util
import pathlib
import subprocess

import pytest

pytestmark = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
SCRIPTS =pathlib.Path(__file__).resolve().parents[1] / "scripts"


def _load():
    spec = importlib.util.spec_from_file_location("drift_report", SCRIPTS / "drift_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(repo, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo, check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "trust").mkdir()
    (tmp_path / "tests/test_x.py").write_text("def test_a():\n    assert 1 == 1\n")
    (tmp_path / "trust/ledger.yml").write_text("- id: T1\n  title: x\n  decision: 'the check is loosened to two'\n  evidence: []\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base")
    (tmp_path / "tests/test_x.py").write_text("def test_a():\n    assert 1 == 2 - 1\n")
    _git(tmp_path, "commit", "-qam", "edit")
    return tmp_path


def _run(repo, expl):
    dr = _load()
    path = repo / "expl.yml"
    path.write_text(expl)
    base, head = _git(repo, "rev-parse", "HEAD~1"), _git(repo, "rev-parse", "HEAD")
    rows, results = dr.build(base, head, str(repo), str(path))
    return dr, rows, results, dr.render(base, head, rows, results)


def test_unexplained_hunk_is_a_debt_and_counts_add_up(repo):
    dr, rows, results, text = _run(repo, "[]")
    assert len(results) == 1 and results[0][0].cls == "code_changed" and not results[0][1]
    assert "1 hunks on the protected surface, 0 free, 1 listed (of which 0 explained and 1 debts)" in text


def test_a_checked_quote_explains_it(repo):
    _, _, results, text = _run(repo, "- {file: tests/test_x.py, entry: T1, quote: 'is loosened to two'}\n")
    assert results[0][1] == ["T1"] and "0 debts" in text


def test_a_quote_not_in_the_entry_is_refused(repo):
    with pytest.raises(SystemExit):
        _run(repo, "- {file: tests/test_x.py, entry: T1, quote: 'a guess'}\n")
