#!/usr/bin/env python
"""Fail when a skipped check is not on the allow-list; print the roots a skip leaves unchecked (VR-1 rule N10).

    scripts/check_skips.py EVIDENCE.jsonl [--allowlist trust/expected_skips.yml]

``EVIDENCE.jsonl`` is what ``pytest --evidence`` writes. A skipped record is a claim nothing checked. It is
allowed only if ``trust/expected_skips.yml`` lists its test id with a category from the closed set (see that
file). The check also prints every node for which a skipped check is the only check of one of its required
roots: a skip that, were it counted as a pass, would be the sole evidence for that root.

Exit status 1 when any skip is not listed (or a row is malformed; a skip with no recorded reason is unlisted). Rows that match no skip are printed as stale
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
NODEID = re.compile(r"[^*\[\]]+\.py::(?:Test\w*::)*test_\w+(?:\[[^\]]*\])?")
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
        if not str(row.get("message") or "").strip():
            raise ValueError(f"{path}: row {row['test']!r} lacks a message (the text the recorded skip reason must contain)")
        if not NODEID.fullmatch(str(row["test"])):
            raise ValueError(f"{path}: row {row['test']!r} is too loose: name one test (path.py::[Class::]test_name); "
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
    """The row's pattern matches the test id and the recorded reason contains the row's message. A record with no
    reason (older evidence, or ``skip("")``) is covered by nothing: a skip is listed for a cause, and the cause
    must be on record."""
    if not row["_pattern"].fullmatch(rec["test"]):
        return False
    need, got = row["message"], skip_reason(rec)
    return bool(need) and bool(got) and need.lower() in got.lower()


def check(tests, rows):
    """(uncovered skipped records, stale rows)."""
    skipped = {}
    for rec in tests:
        if rec.get("outcome") == "skipped":
            skipped.setdefault(rec["test"], rec)
    uncovered = [r for r in skipped.values() if not any(covers(row, r) for row in rows)]
    stale = [row for row in rows if not any(covers(row, r) for r in skipped.values())]
    return uncovered, stale


ROOT_ALIAS = {"frap": "frank", "render": "mathematics"}  # as scripts/trust.py
WEAK_ROOTS = {"self-consistency"}
CHECK_KINDS = {"check", "reference"}  # the kinds that agree with a node (scripts/trust.py AGREEING_FOR_REFERENCES)


def only_skipped_roots(tests):
    """{node: [roots]}: for each node, the roots for which a skip is among its checks and none of its checks passed.

    Only claims of kind check or reference count (a control or a finding is not a check of the node); the weak
    root ``self-consistency`` is ignored; roots are aliased as scripts/trust.py does and ``golden:*`` is ``golden``.
    A sibling check that failed does not hide the root: nothing passed."""
    by = {}
    for rec in tests:
        if rec.get("kind", "check") not in CHECK_KINDS:
            continue
        for node in rec.get("objects", ()):
            for root in rec.get("roots", ()):
                root = "golden" if root.startswith("golden:") else ROOT_ALIAS.get(root, root)
                if root not in WEAK_ROOTS:
                    by.setdefault((node, root), []).append(rec.get("outcome"))
    out = {}
    for (node, root), outcomes in sorted(by.items()):
        if "skipped" in outcomes and "passed" not in outcomes:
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
