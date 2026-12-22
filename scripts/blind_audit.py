#!/usr/bin/env python
"""Did the session that wrote a "blind" reference ever see virgil's source?

    blind_audit.py TRANSCRIPT.jsonl [--allow-vv]

Reads one Claude Code transcript (a subagent's sits under
``~/.claude/projects/<project>/<session>/subagents/``), and the transcripts of any agents it started.
Prints the id, counts and the line number and kind of each offence, never any content. Exit status: 0 pass,
1 fail, 2 cannot tell. A violation found in an incomplete transcript is still a fail.

Fails on (kinds as printed):

``virgil_path``   a path in a virgil checkout or an installed package (old name drpangloss included), in a
                  tool call, a tool result, a file attached to the context, or as the working directory
``virgil_fetch``  virgil's repository, raw files, docs site or wheel asked for (or returned by a web tool)
``virgil_inspect`` virgil imported and then inspected, ``help``-ed or its ``__file__`` printed
``vv_path``       virgil-validation read; waived by ``--allow-vv``

"Cannot tell" covers: an unreadable or truncated transcript, a tool call without a result, a missing
parent record, a nested agent with no transcript, a forked agent (it inherits a history that is not
here), and tools whose work is not logged in the transcript (workflows, new sessions).

The word "virgil" alone is not an offence. Limits: the prompts and messages sent to the agent are not
audited (whoever writes the brief answers for it), but each is listed with its line and length, to be read
by hand; the briefs the agent writes for other agents are not read either. The rules are textual, so they
catch an agent that did not try to hide, not one that built a path from pieces; and a plain
``import virgil`` that is never inspected is only counted, since it shows no source.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

PASS, FAIL, UNKNOWN = 0, 1, 2
VERDICTS = {PASS: "pass", FAIL: "fail", UNKNOWN: "cannot tell"}

NAME = r"(?:virgil|drpangloss)"
FLAGS = re.IGNORECASE | re.MULTILINE

# Web addresses are judged by the fetch rules, so they are removed before the path rules look.
URL = re.compile(r"(?:https?://|git@github\.com:)[^\s\"'<>)\]]+", FLAGS)
SLUG = re.compile(rf"\bbenjaminpope/{NAME}(?![/\w-])", FLAGS)
VIRGIL_PATH = re.compile(
    rf"/{NAME}(?![\w.-])"
    rf"|/{NAME}\.git\b"
    rf"|(?<![\w.-]){NAME}/(?:src|docs|tests|notebooks|\w+\.\w+)"
    rf"|(?<![\w-])(?:src|site-packages|dist-packages)/{NAME}(?![\w-])"
    rf"|(?<![\w-])(?:virgil(?:[_-]astro)?|drpangloss)-\d"
    rf"|(?:\bcd|\s-C|\bls)\s+{NAME}(?![\w.-])",
    FLAGS,
)
VIRGIL_FETCH = re.compile(
    rf"(?:github\.com[/:]|api\.github\.com/repos/|raw\.githubusercontent\.com/|codeload\.github\.com/)benjaminpope/{NAME}(?![\w-])"
    rf"|benjaminpope\.github\.io/{NAME}(?![\w-])"
    rf"|pypi\.org/(?:project|simple|pypi)/(?:virgil-astro|drpangloss)"
    rf"|files\.pythonhosted\.org/\S*(?:virgil[_-]astro|drpangloss)"
    rf"|\bgh\s[^\n;|&]*\bbenjaminpope/{NAME}(?![\w-])"
    rf"|\bgh\s+api\s+[\"']?/?repos/benjaminpope/{NAME}(?![\w-])"
    rf"|\b(?:pip3?|uv)\s+(?:pip\s+)?(?:install|download|wheel|add)\b[^\n;|&]*(?<![\w./-])(?:virgil-astro|virgil|drpangloss)(?![\w./-])",
    FLAGS,
)
IMPORT = re.compile(
    rf"(?:^|;|-[A-Za-z]*c[ \t]*[\"']|\becho[ \t]+[\"'])[ \t]*(?:from|import)[ \t]+(?:[\w.]+(?:[ \t]+as[ \t]+\w+)?[ \t]*,[ \t]*)*{NAME}(?![\w-])"
    rf"|(?:import_module|find_spec|__import__|files|get_data)\(\s*[\"']{NAME}\b",
    FLAGS,
)
LOOKING = re.compile(
    r"\binspect\b|getsource|getsourcefile|getsourcelines|getfile\b|\bhelp\s*\(|[\w\])]\.__file__|\?\?|\bpydoc\b"
    r"|find_spec|__path__|__doc__|__code__|\bpkgutil\b|\blinecache\b|__spec__|\.origin\b|__loader__|get_data|importlib\.resources|\bfiles\s*\(",
    FLAGS,
)
PYDOC = re.compile(rf"(?:\bpydoc3?|(?<![\w-])-m[ \t]*inspect)\s+(?:-\S+\s+)*[\"']?{NAME}(?![\w-])|\bpip3?\s+show\s+(?:-\S+\s+)*(?:-f|--files)\b[^\n;|&]*{NAME}", FLAGS)
HELP_OUTPUT = re.compile(rf"^Help on [\w ]*?\b{NAME}(?:\.\w+)*\b|^Help on \w+ \w+ in module {NAME}\b", FLAGS)
# The lookbehind drops project slugs such as ``-Users-x-code-virgil-validation`` in scratchpad paths.
VV = re.compile(r"(?<![\w-])virgil-validation(?![\w-])|(?<![\w-])(?:virgil_bridge|src/crosscheck)(?![\w-])", FLAGS)
VV_IMPORT = re.compile(r"^[ \t]*(?:from|import)[ \t]+(?:crosscheck|external_bridge|virgil_bridge)\b", FLAGS)
VV_RELATIVE = re.compile(r"(?<![\w/.-])(?:\./)?(?:src|tests|scripts|trust|docs|design)/", FLAGS)

# Running the repository's interpreter reads none of it.
VV_PYTHON = re.compile(r"[^\s\"']*virgil-validation[^\s\"']*/\.venv/bin/python[\d.]*(?![\w/])", FLAGS)

# Tools that only write what the agent already holds: their text is not something it saw.
WRITERS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
WEB = {"WebFetch", "WebSearch"}
AGENTS = {"Agent", "Task"}
UNLOGGED = {"Workflow", "RemoteTrigger", "mcp__ccd_session__start_session", "mcp__ccd_session__hand_off_to_session"}
# Successful results of these end a subagent's run.
HANDBACKS = {"SubagentHandback", "StructuredOutput"}


@dataclass
class Report:
    ident: str
    offences: list = field(default_factory=list)  # (ident, line, kind, where)
    unknown: list = field(default_factory=list)  # (ident, reason)
    records: int = 0
    calls: int = 0
    results: int = 0
    nested: int = 0
    plain_imports: list = field(default_factory=list)  # (ident, line)
    messages: list = field(default_factory=list)  # (ident, line, characters): what a person still has to read

    def add(self, ident, line, kind, where):
        if (ident, line, kind, where) not in self.offences:
            self.offences.append((ident, line, kind, where))

    def verdict(self, allow_vv=False):
        if any(not (allow_vv and kind == "vv_path") for _, _, kind, _ in self.offences):
            return FAIL
        return UNKNOWN if self.unknown else PASS


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def path_kinds(text):
    bare = SLUG.sub(" ", URL.sub(" ", text))
    if VIRGIL_PATH.search(bare):
        yield "virgil_path"
    if VV.search(VV_PYTHON.sub(" ", text)):
        yield "vv_path"


def call_kinds(name, inputs, cwd):
    if name in WRITERS:
        where = "\n".join(str(inputs[k]) for k in ("file_path", "notebook_path") if k in inputs)
        yield from path_kinds(where)
        text = "\n".join(strings(inputs))
        # A script written here may be run next, and what it prints need not name virgil.
        if "virgil_path" in path_kinds(text):
            yield "virgil_path"
        if VIRGIL_FETCH.search(text):
            yield "virgil_fetch"
        if PYDOC.search(text):
            yield "virgil_inspect"
    else:
        # Free-text labels say what a call is for; they open nothing.
        # A brief for another agent is writing too: that agent's own transcript shows what it then opened.
        skip = {"description", "action_summary", "caption"}
        skip |= {"prompt"} if name in AGENTS else {"message"} if name == "SendMessage" else set()
        text = "\n".join(strings({k: v for k, v in inputs.items() if k not in skip}))
        yield from path_kinds(text)
        if VIRGIL_FETCH.search(text):
            yield "virgil_fetch"
        if PYDOC.search(text):
            yield "virgil_inspect"
    if VV_IMPORT.search(text):
        yield "vv_path"
    if IMPORT.search(text) and LOOKING.search(text):
        yield "virgil_inspect"
    if VV.search(cwd):
        if name in ("Grep", "Glob") and not str(inputs.get("path", "")).startswith(("/", "~")):
            yield "vv_path"
        command = str(inputs.get("command", ""))
        if name == "Bash" and not command.lstrip().startswith("cd /") and VV_RELATIVE.search(command):
            yield "vv_path"


def result_kinds(name, text, cwd):
    yield from path_kinds(text)
    # A search run inside virgil-validation prints relative paths, which name no repository.
    if name in ("Bash", "Grep", "Glob") and VV.search(cwd) and VV_RELATIVE.search(text):
        yield "vv_path"
    if HELP_OUTPUT.search(text):
        yield "virgil_inspect"
    if name in WEB and VIRGIL_FETCH.search(text):
        yield "virgil_fetch"


def result_text(block, ident, line, report):
    content = block.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(part, dict) for part in content):
        return "\n".join(s for part in content if part.get("type") != "image" for s in strings(part))
    report.unknown.append((ident, f"line {line}: a result of unknown shape"))
    return ""


def read_records(path, ident, report):
    try:
        raw = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        report.unknown.append((ident, "the transcript cannot be read"))
        return []
    records = []
    for number, line in enumerate(raw.split("\n"), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            report.unknown.append((ident, f"line {number} is not JSON (truncated?)"))
            continue
        if isinstance(record, dict):
            records.append((number, record))
        else:
            report.unknown.append((ident, f"line {number} is not a record"))
    return records


def agent_id(path):
    return path.stem.removeprefix("agent-")


def meta_of(path):
    """The transcript's side file: {} if it has none, None if it has one that cannot be read."""
    try:
        meta = json.loads(path.with_suffix(".meta.json").read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


def children_of(path):
    """Map tool-use id -> transcript, for the agents started from the transcript at ``path``."""
    # A subagent's children lie beside it; a main session's lie in <session>/subagents/.
    top = next((p for p in path.parents if p.name == "subagents"), path.with_suffix("") / "subagents")
    found = {}
    for meta in top.rglob("*.meta.json") if top.is_dir() else []:
        transcript = meta.with_name(meta.name.removesuffix(".meta.json") + ".jsonl")
        use = (meta_of(transcript) or {}).get("toolUseId")
        if use and transcript != path:
            found[use] = transcript
    return found


def audit_one(path, report, seen):
    ident = agent_id(path)
    seen.add(path)
    meta = meta_of(path)
    if meta is None:
        report.unknown.append((ident, "its .meta.json cannot be read"))
    elif meta.get("agentType") == "fork":
        report.unknown.append((ident, "a forked agent: its inherited history is not in this transcript"))
    records = read_records(path, ident, report)
    report.records += len(records)
    uuids = {r.get("uuid") for _, r in records}
    pending, names, cwds, nested, last = {}, {}, {}, {}, None
    in_virgil = False
    for line, record in records:
        parent = record.get("parentUuid")
        if parent and parent not in uuids:
            report.unknown.append((ident, f"line {line}: the record it follows is missing"))
        cwd = str(record.get("cwd", ""))
        if not in_virgil and VIRGIL_PATH.search(cwd):
            in_virgil = True  # one offence, at the first such record
            report.add(ident, line, "virgil_path", "cwd")
        kind = record.get("type")
        if kind == "attachment":
            attached = record.get("attachment") or {}
            if attached.get("type") == "queued_command":  # a message delivered while the agent was working
                report.messages.append((ident, line, sum(map(len, strings(attached.get("prompt", ""))))))
            if "filename" in attached:
                for found in path_kinds("\n".join(strings(attached))):
                    report.add(ident, line, found, "attachment")
            elif attached.get("type") == "instructions":
                # Project instructions load by themselves; only a virgil checkout's count.
                for entry in attached.get("files") or []:
                    where = str(entry.get("path", "")) if isinstance(entry, dict) else str(entry)
                    if "virgil_path" in path_kinds(where):
                        report.add(ident, line, "virgil_path", "attachment")
        if kind not in ("user", "assistant"):
            continue
        last = record
        content = (record.get("message") or {}).get("content")
        if kind == "user":
            texts = [content] if isinstance(content, str) else [
                str(b.get("text", "")) for b in content or [] if isinstance(b, dict) and b.get("type") == "text"
            ]
            if texts:
                report.messages.append((ident, line, sum(map(len, texts))))
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                name, inputs, use = str(block.get("name")), block.get("input") or {}, block.get("id")
                report.calls += 1
                pending[use], names[use], cwds[use] = line, name, cwd
                for found in call_kinds(name, inputs, cwd):
                    report.add(ident, line, found, "call")
                text = "\n".join(strings(inputs))
                if name not in WRITERS and IMPORT.search(text):
                    report.plain_imports.append((ident, line))
                if name in AGENTS:
                    nested[use] = line
                    if inputs.get("subagent_type") == "fork" or inputs.get("isolation") == "remote":
                        report.unknown.append((ident, f"line {line}: a forked or remote agent"))
                elif name in UNLOGGED:
                    report.unknown.append((ident, f"line {line}: work that this transcript does not log"))
            elif block.get("type") == "tool_result":
                use = block.get("tool_use_id")
                report.results += 1
                if use not in pending:
                    report.unknown.append((ident, f"line {line}: a result without its call"))
                pending.pop(use, None)
                for found in result_kinds(names.get(use, ""), result_text(block, ident, line, report), cwds.get(use, cwd)):
                    report.add(ident, line, found, "result")
    for line in pending.values():
        report.unknown.append((ident, f"line {line}: a call without a result"))
    if not finished(last, names):
        report.unknown.append((ident, "the transcript stops before the session ended (truncated or still running?)"))
    children = children_of(path) if nested else {}
    for use, line in nested.items():
        child = children.get(use)
        if child is None or not child.is_file():
            report.unknown.append((ident, f"line {line}: no transcript for the agent started here"))
        elif child not in seen:
            report.nested += 1
            audit_one(child, report, seen)


def finished(last, names):
    """Whether the last conversation record is how a session ends: a closing reply or a hand-back."""
    if last is None:
        return False
    message = last.get("message") or {}
    content = message.get("content")
    blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
    if last["type"] == "assistant":
        return message.get("stop_reason") in ("end_turn", "stop_sequence") and any(b.get("type") == "text" for b in blocks)
    return any(
        b.get("type") == "tool_result" and not b.get("is_error") and names.get(b.get("tool_use_id")) in HANDBACKS for b in blocks
    )


def audit(path):
    path = Path(path).expanduser()
    report = Report(agent_id(path))
    audit_one(path, report, set())
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("transcript")
    parser.add_argument("--allow-vv", action="store_true", help="report virgil-validation reads without failing on them")
    args = parser.parse_args(argv)
    report = audit(args.transcript)
    verdict = report.verdict(args.allow_vv)
    print(f"blind: {report.ident}")
    print(f"records {report.records}, tool calls {report.calls}, results {report.results}, nested agents {report.nested}")
    for ident, line, kind, where in report.offences:
        waived = " (allowed)" if args.allow_vv and kind == "vv_path" else ""
        print(f"offence {ident} line {line}: {kind} in {where}{waived}")
    for ident, line in report.plain_imports:
        print(f"note {ident} line {line}: a call with an import of virgil")
    for ident, line, size in report.messages:
        print(f"not audited {ident} line {line}: a message to the agent ({size} characters)")
    for ident, reason in report.unknown:
        print(f"cannot tell {ident}: {reason}")
    print(f"verdict: {VERDICTS[verdict]}")
    return verdict


if __name__ == "__main__":
    sys.exit(main())
