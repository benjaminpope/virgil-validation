#!/usr/bin/env python
"""Fail when a skipped check is not on the allow-list; print the roots a skip leaves unchecked (VR-1 rule N10).

    scripts/check_skips.py EVIDENCE.jsonl [--allowlist trust/expected_skips.yml]

``EVIDENCE.jsonl`` is what ``pytest --evidence`` writes. A skipped record is a claim nothing checked. It is
allowed only if ``trust/expected_skips.yml`` lists its test id with a category from the closed set (see that
file). The check also prints every node for which a skipped check is the only check of one of its required
roots: a skip that, were it counted as a pass, would be the sole evidence for that root.

Exit status 1 when any skip is not listed (or a row is malformed). Rows that match no skip are printed as stale
and never fail. Written after PR #280 (B5), whose per-job lists it replaces by one list.
"""

import argparse
import json
import pathlib
import re
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALLOWLIST = ROOT / "trust" / "expected_skips.yml"
CATEGORIES = ("not-in-TAG", "package-unavailable-on-runner", "campaign-summary-absent", "needs-gpu", "retired")


def load_allowlist(path):
    """The rows of the list, each with its compiled pattern; a malformed row is an error."""
    rows = yaml.safe_load(pathlib.Path(path).read_text()) or []
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a list of rows")
    for row in rows:
        missing = [k for k in ("test", "category", "reason") if not str(row.get(k) or "").strip()]
        if missing:
            raise ValueError(f"{path}: row {row.get('test')!r} lacks {missing}")
        file_part, sep, name_part = str(row["test"]).partition("::")
        func = name_part.split("[", 1)[0]
        if not sep or "*" in file_part or not file_part.endswith(".py") or "*" in func or not func.startswith("test"):
            raise ValueError(f"{path}: row {row['test']!r} is too loose: name one test (path.py::test_name); "
                             "* is allowed only inside the [parameter ids]")
        if row["category"] not in CATEGORIES:
            raise ValueError(f"{path}: row {row['test']!r}: category {row['category']!r} is not one of {list(CATEGORIES)}")
        row["_pattern"] = re.compile("".join(".*" if c == "*" else re.escape(c) for c in row["test"]))
    return rows


def read_evidence(path):
    """The test records of an evidence file; an empty or headerless file is an error, not 'nothing skipped'."""
    kinds, tests = set(), []
    for line in pathlib.Path(path).read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            kinds.add(rec.get("record"))
            if rec.get("record") == "test":
                tests.append(rec)
    if not {"run", "test"} <= kinds:
        raise ValueError(f"{path}: not a complete evidence file (it needs a run header and at least one test record)")
    return tests


def skip_reason(rec):
    return rec.get("skip_reason") or rec.get("reason") or ""


def covers(row, rec):
    """The row's pattern matches the test id and, if the record has a reason and the row a message, the reason
    contains the message."""
    if not row["_pattern"].fullmatch(rec["test"]):
        return False
    need, got = row.get("message"), skip_reason(rec)
    return not (need and got) or need.lower() in got.lower()


def check(tests, rows):
    """(uncovered skipped records, stale rows)."""
    skipped = {}
    for rec in tests:
        if rec.get("outcome") == "skipped":
            skipped.setdefault(rec["test"], rec)
    uncovered = [r for r in skipped.values() if not any(covers(row, r) for row in rows)]
    stale = [row for row in rows if not any(covers(row, r) for r in skipped.values())]
    return uncovered, stale


def only_skipped_roots(tests):
    """{node: [roots]} for each node a skipped check is the only check of, for a root of that check.

    A node is an object a record claims; a root is among the record's declared roots. Only claims of
    ``kind="check"`` are counted: a control or a finding is not a check of the node."""
    by = {}
    for rec in tests:
        if rec.get("kind", "check") != "check":
            continue
        for node in rec.get("objects", ()):
            for root in rec.get("roots", ()):
                by.setdefault((node, root), []).append(rec.get("outcome"))
    out = {}
    for (node, root), outcomes in sorted(by.items()):
        if outcomes and all(o == "skipped" for o in outcomes):
            out.setdefault(node, []).append(root)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("evidence", help="evidence.jsonl from pytest --evidence")
    ap.add_argument("--allowlist", default=str(ALLOWLIST))
    args = ap.parse_args(argv)
    rows = load_allowlist(args.allowlist)
    tests = read_evidence(args.evidence)
    uncovered, stale = check(tests, rows)
    for rec in uncovered:
        print(f"UNLISTED SKIP {rec['test']}: {skip_reason(rec) or '(no reason recorded)'}")
    for row in stale:
        print(f"stale row (matches no skip): {row['test']}")
    for node, roots in only_skipped_roots(tests).items():
        print(f"ONLY SKIPPED {node}: {', '.join(roots)}")
    print(f"{len(uncovered)} unlisted skip(s), {len(stale)} stale row(s)")
    return 1 if uncovered else 0


if __name__ == "__main__":
    sys.exit(main())
