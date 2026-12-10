#!/usr/bin/env python
"""Drift report (VR-1 package V24): listed-class hunks between two commits, each tied to the entry that explains it.

    drift_report.py BASE HEAD [-o FILE] [--repo DIR]

Runs ``freeze_diff.classify`` (same module, same classification) and keeps every row that is not free. A hunk is
*explained* only by a row of ``trust/audit/drift_explanations.yml`` (``--explanations``): ``{file, entry, quote}`` plus an
optional ``commit`` prefix, ``header`` substring or ``class`` to narrow it. ``entry`` is a ledger id or
``definition_changes.md:LINE``, and ``quote`` must occur verbatim in that entry, so no hunk is explained from a guess;
a row whose entry or quote does not check is an error. Every other listed hunk is a debt. For a debt the report also
shows *hints*: entries that name the file (path or dotted module) or the commit. A hint is not an explanation (an entry
may name a file only as the place an error arose), so a person reads it before writing a row.

Needs git, PyYAML and the standard library; imports ``freeze_diff`` from this directory.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

import yaml

MIN_QUOTE_WORDS = 5
HERE = os.path.dirname(os.path.abspath(__file__))


def load_freeze_diff():
    spec = importlib.util.spec_from_file_location("freeze_diff", os.path.join(HERE, "freeze_diff.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["freeze_diff"] = mod
    spec.loader.exec_module(mod)
    return mod


def _strings(value, skip=()):
    """Every string in a YAML value, as one text."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() if k not in skip for s in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


def load_ledger(path):
    with open(path) as fh:
        entries = yaml.safe_load(fh) or []
    out = []
    for e in entries:
        fields = [t for k, v in e.items() if k != "evidence" for t in _strings(v)]
        out.append({"id": str(e["id"]), "words": " ".join(fields), "fields": fields,
                    "evidence": " ".join(_strings(e.get("evidence")))})
    return out


def load_definition_rows(path):
    """One entry per table row of definition_changes.md: (``definition_changes.md:LINE``, text)."""
    out = []
    if not os.path.exists(path):
        return out
    for n, line in enumerate(open(path).read().splitlines(), 1):
        if line.startswith("|") and not re.match(r"^\|\s*(-+|virgil PR)", line):
            out.append({"id": f"definition_changes.md:{n}", "words": line, "fields": [line], "evidence": ""})
    return out


def names(file, commit):
    """Strings that tie an entry to a hunk: the path, the dotted module (under src/), the commit's 8 digits."""
    keys = [file]
    if file.startswith("src/") and file.endswith(".py"):
        keys.append(file[4:-3].replace("/", "."))
    if commit:
        keys.append(commit[:8])
    return keys


def pure_deletion(row):
    """A hunk that adds no lines: freeze_diff cannot blame it, so its commit is only the last one that touched the file."""
    m = re.search(r"\+\d+,0 @@", row.hunk_header)
    return bool(m)


def hints(row, entries):
    """Entries that name the row's file or commit (candidates for a person to read, never explanations)."""
    keys = names(row.file, "" if pure_deletion(row) else row.commit)
    return [e["id"] for e in entries if any(k in e["words"] for k in keys)]


def load_explanations(path, entries):
    """The curated rows; each ``entry`` must exist and each ``quote`` must occur verbatim in it."""
    if not path or not os.path.exists(path):
        return []
    by_id = {e["id"]: e for e in entries}
    out = yaml.safe_load(open(path)) or []
    for x in out:
        e = by_id.get(str(x["entry"]))
        if e is None:
            raise SystemExit(f"drift_report: explanation for {x['file']} cites unknown entry {x['entry']}")
        q = " ".join(x["quote"].split())
        if len(q.split()) < MIN_QUOTE_WORDS:
            raise SystemExit(f"drift_report: the quote for {x['file']} has fewer than {MIN_QUOTE_WORDS} words: {q!r}")
        if x["file"] in q:
            raise SystemExit(f"drift_report: the quote for {x['file']} contains the file path, which is a name, not an explanation: {q!r}")
        if not any(q in " ".join(f.split()) for f in e["fields"]):  # one field of the entry's own words; never the test ids
            raise SystemExit(f"drift_report: the quote for {x['file']} is not within one field of entry {x['entry']}: {q!r}")
    return out


def matches(x, row):
    return (x["file"] == row.file and (not x.get("commit") or row.commit.startswith(str(x["commit"])))
            and (not x.get("header") or x["header"] in row.hunk_header) and (not x.get("class") or x["class"] == row.cls))


def build(base, head, repo, explanations=None, fd=None):
    fd = fd or load_freeze_diff()
    rows = fd.classify(base, head, repo)
    entries = load_ledger(os.path.join(repo, "trust/ledger.yml")) + load_definition_rows(
        os.path.join(repo, "trust/definition_changes.md"))
    expl = load_explanations(explanations, entries)
    count = [0] * len(expl)
    results = []
    for r in rows:
        if r.free:
            continue
        hit = set()
        for i, x in enumerate(expl):
            if matches(x, r):
                count[i] += 1
                hit.add(str(x["entry"]))
        results.append((r, sorted(hit), [] if hit else hints(r, entries)))
    for i, x in enumerate(expl):  # a row covers a known, fixed set of hunks: none is a dead row, and no header may not fan out
        if count[i] == 0:
            raise SystemExit(f"drift_report: explanation row {i + 1} ({x['file']}, entry {x['entry']}) matches no listed hunk")
        if count[i] > 1 and not x.get("header"):
            raise SystemExit(f"drift_report: explanation row {i + 1} ({x['file']}, entry {x['entry']}) has no header and matches {count[i]} hunks")
    return rows, results


def render(base, head, rows, results):
    n_free = sum(r.free for r in rows)
    debts = [x for x in results if not x[1]]
    by_cls = defaultdict(list)
    for x in results:
        by_cls[x[0].cls].append(x)
    L = [f"# Drift report: {base[:8]} to {head[:8]}", "",
         "Generated by `scripts/drift_report.py`; a report, not a gate. A hunk is *explained* only by a row of "
         "`trust/audit/drift_explanations.yml`, which cites a ledger id or a `definition_changes.md` line and quotes the "
         "words of that entry that cover the hunk (the script checks the quote). Every other listed hunk is a debt. "
         "A commit marked * is a pure-deletion hunk, which freeze_diff cannot blame: it names the last commit that touched the file, "
         "which may not be the one that removed the lines, and commit hints are not offered for it. "
         "\"Hints\" are entries that merely name the file or commit: not explanations, to be read before any is accepted.", "",
         f"freeze_diff totals: {len(rows)} hunks on the protected surface, {n_free} free, {len(results)} listed "
         f"(of which {len(results) - len(debts)} explained and {len(debts)} debts).", "",
         "## Counts by class", "", "| class | hunks | explained | debts |", "| --- | ---: | ---: | ---: |"]
    for c in sorted(by_cls):
        xs = by_cls[c]
        d = sum(1 for x in xs if not x[1])
        L.append(f"| {c} | {len(xs)} | {len(xs) - d} | {d} |")
    L.append(f"| **total** | {len(results)} | {len(results) - len(debts)} | {len(debts)} |")
    L += ["", f"## Debts ({len(debts)}): listed hunks no entry explains", ""]
    L += _table(debts)
    L += ["", f"## Explained ({len(results) - len(debts)})", ""]
    for c in sorted(by_cls):
        xs = [x for x in by_cls[c] if x[1]]
        if xs:
            L += [f"### {c} ({len(xs)} of {len(by_cls[c])})", ""] + _table(xs) + [""]
    return "\n".join(L) + "\n"


def _table(xs):
    if not xs:
        return ["None."]
    L = ["| file | hunk header | class | commit | explained by / hints | explained |", "| --- | --- | --- | --- | --- | --- |"]
    for r, hit, pinned in sorted(xs, key=lambda x: (x[0].cls, x[0].file, x[0].hunk_header)):
        by = ", ".join(hit) if hit else ("hints only: " + ", ".join(pinned) if pinned else "none")
        L.append(f"| `{r.file}` | `{r.hunk_header.replace('|', '/')}` | {r.cls} | {r.commit[:8]}{'*' if pure_deletion(r) else ''} | {by} | {'yes' if hit else '**no (debt)**'} |")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("-o", "--output")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--explanations", default="trust/audit/drift_explanations.yml")
    a = ap.parse_args(argv)
    full = lambda x: subprocess.check_output(["git", "rev-parse", x], cwd=a.repo, text=True).strip()
    base, head = full(a.base), full(a.head)
    rows, results = build(base, head, a.repo, os.path.join(a.repo, a.explanations))
    text = render(base, head, rows, results)
    if a.output:
        with open(a.output, "w") as fh:
            fh.write(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
