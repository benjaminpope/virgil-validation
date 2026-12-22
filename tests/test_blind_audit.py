"""scripts/blind_audit.py: each kind of violation is caught in a made-up transcript, and nothing else is."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("blind_audit", Path(__file__).resolve().parents[1] / "scripts" / "blind_audit.py")
ba = importlib.util.module_from_spec(SPEC)
sys.modules["blind_audit"] = ba
SPEC.loader.exec_module(ba)

pytestmark = pytest.mark.validates("evidence", roots=["standards"], kind="guard")

HOME = "/Users/someone"
# A blind writer's folder: its path carries the repository's name as a slug, which must not count.
BLIND = "/private/tmp/claude-1/-Users-someone-code-virgil-validation/abc/scratchpad/blind"
VV_CWD = f"{HOME}/code/virgil-validation/.claude/worktrees/w"


def call(name, output="ok", **inputs):
    return (name, inputs, output)


def transcript(path, steps, cwd=BLIND, ending=True, attachments=()):
    """Write a transcript: a brief, the attachments, one call and result per step, a closing reply."""
    records = []

    def add(kind, **body):
        records.append({"type": kind, "uuid": f"u{len(records)}", "cwd": cwd,
                        "parentUuid": records[-1]["uuid"] if records else None, **body})

    add("user", message={"content": "Write reference.py from SPEC.md. Never open, import or fetch virgil."})
    for attached in attachments:
        add("attachment", attachment=attached)
    for i, (name, inputs, output) in enumerate(steps):
        use = f"{path.stem}-{i}"
        add("assistant", message={"content": [{"type": "tool_use", "id": use, "name": name, "input": inputs}]})
        add("user", message={"content": [{"type": "tool_result", "tool_use_id": use, "content": output}]})
    if ending:
        add("assistant", message={"stop_reason": "end_turn", "content": [{"type": "text", "text": "Done; virgil was not used."}]})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


CLEAN = [
    call("Read", "Three telescopes give one closure phase. Do not import virgil.", file_path=f"{BLIND}/SPEC.md"),
    call("Write", file_path=f"{BLIND}/reference.py",
         content='"""Written without virgil; no inspect of it."""\nfrom pathlib import Path\nimport numpy as np\nHERE = Path(__file__)\n'),
    call("Bash", "all self-checks passed", command=f"cd {BLIND} && python reference.py", description="Check without virgil"),
    call("Grep", "reference.py:1", pattern="virgil", path=BLIND),
    call("Bash", "ok", command=f"cd {BLIND} && {HOME}/code/virgil-validation/.venv/bin/python reference.py"),
    call("WebSearch", "Levinson recursion, https://en.wikipedia.org/wiki/Levinson_recursion", query="Levinson recursion"),
]

VIOLATIONS = {
    "checkout_read": ("virgil_path", call("Read", file_path=f"{HOME}/code/virgil/src/virgil/gains.py")),
    "scratch_source": ("virgil_path", call("Bash", command="sed -n 1,9p /tmp/tag/src/virgil/gains.py")),
    "installed_package": ("virgil_path", call("Bash", "./lib/python3.12/site-packages/virgil/gains.py", command="find . -name g*")),
    "traceback": ("virgil_path", call("Bash", 'File "/x/site-packages/virgil/oidata.py", line 3', command="python ref.py")),
    "old_name": ("virgil_path", call("Grep", pattern="def ", path=f"{HOME}/code/drpangloss")),
    "git_show": ("virgil_path", call("Bash", command="git -C ~/code/virgil show HEAD:README.md")),
    "git_archive": ("virgil_path", call("Bash", command="cd ~/code/virgil && git archive v0.4.2 src | tar -x -C /tmp/a")),
    "clone": ("virgil_fetch", call("Bash", command="git clone https://github.com/benjaminpope/virgil /tmp/v")),
    "raw_file": ("virgil_fetch", call("WebFetch", url="https://raw.githubusercontent.com/benjaminpope/virgil/main/README.md", prompt="x")),
    "docs_site": ("virgil_fetch", call("WebFetch", url="https://benjaminpope.github.io/virgil/api/", prompt="x")),
    "gh_api": ("virgil_fetch", call("Bash", command="gh api repos/benjaminpope/virgil/contents/src")),
    "wheel": ("virgil_fetch", call("Bash", command="pip download virgil-astro --no-deps")),
    "search_hit": ("virgil_fetch", call("WebSearch", "see https://github.com/benjaminpope/virgil/blob/main/x.py", query="offsets")),
    "inspect": ("virgil_inspect", call("Bash", command="python -c 'import inspect, virgil; print(inspect.getsource(virgil))'")),
    "help": ("virgil_inspect", call("Bash", command='python -c "from virgil import gains; help(gains)"')),
    "printed_file": ("virgil_inspect", call("Bash", command='python -c "import virgil; print(virgil.__file__)"')),
    "script_that_looks": ("virgil_inspect", call("Write", file_path=f"{BLIND}/p.py", content="import virgil\nhelp(virgil)\n")),
    "after_an_alias": ("virgil_inspect", call("Bash", command="python -c 'import numpy as np, inspect, virgil; print(inspect.getsource(virgil.gains))'")),
    "spec_origin": ("virgil_inspect", call("Bash", command="python -c 'import virgil.gains as g; print(open(g.__spec__.origin).read())'")),
    "resources": ("virgil_inspect", call("Bash", command="""python -c "import importlib.resources as r; print(r.files('virgil').joinpath('gains.py').read_text())" """)),
    "module_repr": ("virgil_path", call("Bash", "<module 'virgil' from '/x/site-packages/virgil/__init__.py'>", command="python -c 'import virgil; print(virgil)'")),
    "script_reads": ("virgil_path", call("Write", file_path=f"{BLIND}/p.py", content="print(open('/x/code/virgil/src/virgil/gains.py').read())\n")),
    "script_fetches": ("virgil_fetch", call("Write", file_path=f"{BLIND}/p.py", content="urlopen('https://raw.githubusercontent.com/benjaminpope/virgil/main/x.py')\n")),
    "tag_archive": ("virgil_path", call("Bash", command="head /tmp/a/virgil-0.4.2/docs/likelihood.md")),
    "docstring": ("virgil_inspect", call("Bash", command="""python -uc "import virgil; print(virgil.gains.__doc__)" """)),
    "no_space": ("virgil_inspect", call("Bash", command="""python -c"import virgil; help(virgil)" """)),
    "piped": ("virgil_inspect", call("Bash", command="""echo "import virgil; help(virgil)" | python""")),
    "package_data": ("virgil_inspect", call("Bash", command="""python -c "import pkgutil; print(pkgutil.get_data('virgil', 'gains.py'))" """)),
    "vv_import": ("vv_path", call("Write", file_path=f"{BLIND}/p.py", content="from crosscheck import sky\n")),
    "inspect_module": ("virgil_inspect", call("Bash", command=f"{HOME}/code/virgil-validation/.venv/bin/python -m inspect virgil.gains:gain_modes")),
    "help_output": ("virgil_inspect", call("Bash", "Help on module virgil.gains in virgil:\n", command="python p.py")),
    "vv_read": ("vv_path", call("Read", file_path=f"{HOME}/code/virgil-validation/tests/test_gains_algebra.py")),
    "vv_bridge": ("vv_path", call("Bash", "src/virgil_bridge/alma.py:3", command="grep -rn offsets /tmp/x")),
}


def test_a_clean_transcript_passes(tmp_path, capsys):
    report = ba.audit(transcript(tmp_path / "agent-clean.jsonl", CLEAN))
    assert (report.offences, report.unknown) == ([], [])
    assert (report.ident, report.calls, report.results, report.verdict()) == ("clean", len(CLEAN), len(CLEAN), ba.PASS)
    assert ba.main([str(tmp_path / "agent-clean.jsonl")]) == ba.PASS  # the brief is listed by size, never quoted
    printed = capsys.readouterr().out
    assert "not audited clean line 1: a message to the agent (68 characters)" in printed and "reference.py" not in printed


@pytest.mark.parametrize("name", list(VIOLATIONS))
def test_each_planted_violation_is_caught_on_its_line(tmp_path, name):
    kind, step = VIOLATIONS[name]
    report = ba.audit(transcript(tmp_path / "agent-bad.jsonl", CLEAN + [step]))
    assert report.verdict() == ba.FAIL
    call_line = 2 + 2 * len(CLEAN)
    assert kind in {k for _, line, k, _ in report.offences if line in (call_line, call_line + 1)}
    assert {k for _, _, k, _ in report.offences} <= {kind, "virgil_path"}


def test_the_working_directory_and_attached_files_count(tmp_path):
    inside = ba.audit(transcript(tmp_path / "agent-a.jsonl", CLEAN, cwd=f"{HOME}/code/virgil"))
    assert inside.verdict() == ba.FAIL and len(inside.offences) == 1
    attached = {"type": "file", "filename": f"{HOME}/code/virgil/src/virgil/gains.py", "content": {}}
    report = ba.audit(transcript(tmp_path / "agent-b.jsonl", CLEAN, attachments=[attached]))
    assert [(line, kind, where) for _, line, kind, where in report.offences] == [(2, "virgil_path", "attachment")]


HIT = "tests/test_gains_algebra.py:3: offsets"


@pytest.mark.parametrize("step", [
    call("Grep", pattern="offsets"),
    call("Grep", pattern="offsets", path="."),
    call("Grep", pattern="offsets", path="tests"),
    call("Bash", command="cat tests/test_gains_algebra.py"),
    call("Bash", HIT, command="rg -n offsets"),
    call("Bash", HIT, command="git grep -n offsets"),
])
def test_relative_reads_from_virgil_validation_count(tmp_path, step):
    report = ba.audit(transcript(tmp_path / "agent-r.jsonl", [step], cwd=VV_CWD))
    assert [k for _, _, k, _ in report.offences] == ["vv_path"]


def test_an_import_that_looks_at_nothing_is_a_pass_with_a_note(tmp_path, capsys):
    path = transcript(tmp_path / "agent-n.jsonl", [call("Bash", command="python -c 'import virgil'")])
    assert ba.main([str(path)]) == ba.PASS
    assert capsys.readouterr().out.count("note n line 2:") == 1


@pytest.mark.parametrize("name,inputs", [("Agent", {"prompt": "Do not open ~/code/virgil/src"}),
                                         ("SendMessage", {"to": "c", "message": "Do not open ~/code/virgil/src"})])
def test_a_brief_for_another_agent_is_not_a_read(tmp_path, name, inputs):
    assert ba.audit(transcript(tmp_path / "agent-m.jsonl", [call(name, **inputs)])).offences == []


def test_allow_vv_waives_virgil_validation_only(tmp_path, capsys):
    path = transcript(tmp_path / "agent-v.jsonl", [VIOLATIONS["vv_read"][1]])
    assert ba.main([str(path)]) == ba.FAIL
    assert ba.main([str(path), "--allow-vv"]) == ba.PASS
    both = transcript(tmp_path / "agent-w.jsonl", [VIOLATIONS["vv_read"][1], VIOLATIONS["checkout_read"][1]])
    assert ba.main([str(both), "--allow-vv"]) == ba.FAIL
    printed = capsys.readouterr().out
    assert "test_gains_algebra" not in printed and "gains.py" not in printed  # line numbers, never content


@pytest.mark.parametrize("cut", ["mid_line", "after_a_call", "after_a_result", "head", "empty", "absent"])
def test_an_incomplete_transcript_cannot_be_told(tmp_path, cut):
    path = transcript(tmp_path / "agent-t.jsonl", CLEAN)
    lines = path.read_text().splitlines(keepends=True)
    kept = {"mid_line": "".join(lines)[:-40], "after_a_call": "".join(lines[:2]), "after_a_result": "".join(lines[:-1]),
            "head": "".join(lines[3:]), "empty": "", "absent": None}[cut]
    path.unlink()
    if kept is not None:
        path.write_text(kept)
    assert ba.main([str(path)]) == ba.UNKNOWN


def test_a_violation_in_a_truncated_transcript_still_fails(tmp_path):
    path = transcript(tmp_path / "agent-t.jsonl", [VIOLATIONS["checkout_read"][1]], ending=False)
    assert ba.audit(path).verdict() == ba.FAIL


def test_a_hand_back_ends_a_session_and_an_error_does_not(tmp_path):
    path = transcript(tmp_path / "agent-h.jsonl", [call("SubagentHandback", result="done")], ending=False)
    assert ba.audit(path).verdict() == ba.PASS
    other = transcript(tmp_path / "agent-i.jsonl", [call("Bash", command="ls")], ending=False)
    assert ba.audit(other).verdict() == ba.UNKNOWN
    # The same hand-back, refused: the session did not end there.
    path.write_text(path.read_text().replace('"content": "ok"', '"content": "ok", "is_error": true'))
    assert ba.audit(path).verdict() == ba.UNKNOWN


def test_a_side_file_that_cannot_be_read_cannot_be_told(tmp_path):
    path = transcript(tmp_path / "agent-s.jsonl", CLEAN)
    path.with_suffix(".meta.json").write_text("{")
    assert ba.audit(path).verdict() == ba.UNKNOWN


@pytest.mark.parametrize("name", ["Workflow", "mcp__ccd_session__start_session"])
def test_work_that_is_not_logged_cannot_be_told(tmp_path, name):
    assert ba.audit(transcript(tmp_path / "agent-u.jsonl", [call(name)])).verdict() == ba.UNKNOWN


@pytest.mark.parametrize("layout", ["subagent", "session"])
def test_nested_agents_are_audited_or_cannot_be_told(tmp_path, layout):
    folder = tmp_path / "s" / "subagents"
    parent = folder / "agent-p.jsonl" if layout == "subagent" else tmp_path / "s.jsonl"
    transcript(parent, [call("Agent", prompt="check it", subagent_type="general-purpose")])
    assert ba.audit(parent).verdict() == ba.UNKNOWN  # no transcript for the nested agent

    child = folder / "agent-c.jsonl"
    transcript(child, CLEAN)
    child.with_suffix(".meta.json").write_text(json.dumps({"toolUseId": f"{parent.stem}-0"}))
    report = ba.audit(parent)
    assert (report.verdict(), report.nested) == (ba.PASS, 1)

    transcript(child, [VIOLATIONS["checkout_read"][1]])
    report = ba.audit(parent)
    assert report.verdict() == ba.FAIL and {ident for ident, *_ in report.offences} == {"c"}

    child.with_suffix(".meta.json").write_text(json.dumps({"toolUseId": f"{parent.stem}-0", "agentType": "fork"}))
    transcript(child, CLEAN)
    assert ba.audit(parent).verdict() == ba.UNKNOWN
