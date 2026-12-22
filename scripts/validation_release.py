#!/usr/bin/env python
"""The readout and the record of the VR-1 validation release (package V11).

    validation_release.py manifest --tag T --pin P --base B --manifest-tag F --manifest-pin F ... --out freeze.yml
    validation_release.py collect  DIR... --virgil-repo V [--out collected.json]
    validation_release.py readout  DIR... --virgil-repo V [--out-dir .] [--triage triage.json]

``manifest`` writes ``trust/releases/VR-1/freeze.yml`` at the freeze. ``collect`` gathers the artefacts of the batch and
lists every refusal. ``readout`` runs ``collect`` and writes ``trust/releases/VR-1/record.json``, ``docs/release/vr1.md``
and ``docs/release/trust_numbers.tex``. The schema and the rules are in ``docs/release/README.md``.

What the readout is (rules N1, N2, N6, N10, N11, N14, N15 of design/validation_release_2026-12/PLAN.md):

* Mechanical. Verdicts come from ``scripts/trust.py``'s ``build``; this module maps them to the words of the record
  (``STATE``, ``PIPELINE_STATE``) and implements no pass rule of its own.
* A function of ``vr1-results`` and the inputs it reads from ``git show vr1-freeze:<path>``. No timestamps, sorted keys:
  the same inputs give a byte-identical record. TR's rulings live in ``triage.json``, never in ``record.json``.
* Refusals are listed, never silent: every one is a member of ``Refusal`` and appears in ``honesty.refused_artefacts``.
"""

from __future__ import annotations

import argparse
import collections
import enum
import fnmatch
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import check_skips  # noqa: E402
import trust  # noqa: E402
from evidence import fields  # noqa: E402

RECORD = "VR-1"
FREEZE_YML = "trust/releases/VR-1/freeze.yml"
PREFREEZE_YML = "trust/releases/VR-1/prefreeze_changes.yml"
PLATFORM = "linux-x86_64, CPU, Python 3.12, float64"
# the files the readout reads, all through `git show vr1-freeze:<path>` (B3); the optional ones may be absent
INPUTS_REQUIRED = (FREEZE_YML, PREFREEZE_YML, "trust/graph.yml", "trust/ledger.yml", "trust/expected_skips.yml",
                   "trust/golden.yml")
INPUTS_OPTIONAL = ("trust/node_kinds.json", "trust/excluded.yml", "trust/node_resolution.yml",
                   "trust/public_callables_tag.txt", "trust/evidence/latest.jsonl")


class Refusal(str, enum.Enum):
    """The closed set of things the readout refuses. Each has a synthetic defect in tests/test_validation_release.py."""
    TREE_DIGEST_MISMATCH = "tree-digest-mismatch"            # header digest differs from `git cat-file` blobs of TAG / PIN (N1, B2)
    CRITERIA_DIGEST_MISMATCH = "criteria-digest-mismatch"    # summary criteria hash differs from the criteria file at vr1-freeze
    SHARD_HASH_NOT_IN_MANIFEST = "shard-hash-not-in-manifest"  # a shard file whose sha256 the merged header does not list
    SHARD_MISSING = "shard-missing"                          # the merged header lists a shard no file matches
    DESELECTED_NONZERO = "deselected-nonzero"                # N10
    MIXED_SHAS = "mixed-shas"                                # a virgil or vv sha other than the one expected
    LOCK_FILE_MISMATCH = "lock-file-mismatch"                # the lock file at vr1-freeze is not the frozen one (B2)
    LOCK_ENV_MISMATCH = "lock-env-mismatch"                  # the installed-environment hash is not the frozen one for the stage
    SEED_MISMATCH = "seed-mismatch"                          # a seed that does not recompute from the freeze sha (N6)
    SEED_SOURCE_MISSING = "seed-source-missing"              # the header does not say where its seeds came from (S4)
    TASK_MISSING = "task-missing"                            # a campaign summary with incomplete tasks
    MANIFEST_MISMATCH = "manifest-mismatch"                  # the collected-id manifest is not the frozen one (B4)
    TEST_IDS_EXTRA = "test-ids-extra"                        # evidence holds ids the manifest does not
    ARGV_MISMATCH = "argv-mismatch"                          # pytest was invoked differently from the frozen release argv (B4)
    DUPLICATE_TEST_ID = "duplicate-test-id"
    HEADER_MISSING = "header-missing"                        # no run header on the first line
    ARTEFACT_AMBIGUOUS = "artefact-ambiguous"                # two files of one name in the artefact directories
    ARTEFACT_ABSENT = "artefact-absent"                      # the evidence of TAG, or a required input, is missing
    UNLISTED_SKIP = "unlisted-skip"                          # N10
    UNLISTED_XFAIL = "unlisted-xfail"                        # S1: an xfailed check that no allow-list row covers
    CAMPAIGN_SUMMARY_ABSENT = "campaign-summary-absent"      # B5: a registered campaign's tier C test skipped for that category
    CAMPAIGN_LABEL_MISMATCH = "campaign-label-mismatch"      # S5: a three-way label that does not recompute from its interval
    VV_DIRTY = "vv-dirty"                                    # B6: fails closed: anything but an explicit false
    VV_COMMIT_MISSING = "vv-commit-missing"
    RESULTS_DIFF_STRAYS = "results-diff-strays"              # N2: vr1-results changes a file, or adds one freeze.yml does not name
    INPUT_UNREADABLE = "input-unreadable"                    # B3: a reference input is not at vr1-freeze
    RUN_HEAD_MISMATCH = "run-head-mismatch"                  # B6: the GitHub run was not at the freeze or results sha
    RUN_UNFETCHABLE = "run-unfetchable"                      # B6: no `gh api` record of a run that made evidence
    OZSTAR_ARCHIVE_MISMATCH = "ozstar-archive-mismatch"      # B6: the job's archive commit is not the freeze sha
    OZSTAR_STATE = "ozstar-state"                            # B6: a job that did not end COMPLETED
    KINDS_STALE = "kinds-stale"                              # S3: node_kinds.json differs from V20's script output
    EXCLUDED_STALE = "excluded-stale"                        # S3: excluded.yml differs from V10's script output
    FREEZE_DIFF_NONZERO = "freeze-diff-nonzero"              # S7: freeze_diff.py BASE vr1-freeze --strict did not exit 0
    COLLECTION_ERRORS = "collection-errors"                  # a test module that could not be imported
    CRITERIA_COMMIT_MISMATCH = "criteria-commit-mismatch"    # the summary's criteria_commit is not the commit of the criteria file at vr1-freeze
    VIRGIL_DIRTY = "virgil-dirty"                            # a campaign summary whose virgil checkout was not explicitly clean
    MISSING_CHECK_UNATTRIBUTED = "missing-check-unattributed"  # a frozen test id with no record, belonging to no node the freeze evidence names
    INPUT_ABSENT = "input-absent"                            # a core input (V05 sweep, V06 coverage, V12 wheel, V20 kinds) is missing; --rehearsal lists it instead


# Refusals that stop the record: the verdicts cannot be trusted at all. The rest exclude one artefact or one campaign.
FATAL_SCOPES = {"global", "tag"}

# B1. The record's states, keyed on trust.VERDICTS (a test imports it and fails on a verdict with no row) and on the closed
# set of pipeline outcomes. A hand-written graph state passes through trust.build unchanged and is mapped to "not run".
STATE = {verdict: label for verdict, (label, _) in trust.VERDICTS.items()}  # every label is the engine's own
PIPELINE_STATE = {
    "validated": "validated",
    "failing": "failing",
    "passes": "passes, steps unverified",
    "not run": "not run",
}
NOT_RUN = "not run"
NOT_IN_TAG = "not in 0.4.2"


def final_state(verdict, undecided=False, not_run=False):
    """B1 precedence: failing > bug > not run > the rest. ``not_run``: a check skipped outside the allow-list or missing."""
    if verdict not in STATE:
        raise KeyError(f"no state for the engine verdict {verdict!r}: add it to STATE")
    if verdict == "failing":
        return STATE["failing"]
    if verdict == "bug":
        return STATE["bug"] + (", undecided" if undecided else "")
    if not_run:
        return NOT_RUN
    return STATE[verdict]


def pipeline_state(status, gate=None, steps_unverified=()):
    """The record's state of a pipeline: validated; failed gate at <commit>, not rerun; failing; passes (steps named);
    not run; any other hand-written graph state as ``not run (declared: <state>)``."""
    if status == "failing":
        return PIPELINE_STATE["failing"]
    if gate and gate.get("outcome") == "failed" and status != "validated":
        return f"failed gate at {gate.get('commit')}, not rerun"
    if status == "passes":
        return PIPELINE_STATE["passes"] + (f" ({', '.join(sorted(steps_unverified))})" if steps_unverified else "")
    if status in PIPELINE_STATE:
        return PIPELINE_STATE[status]
    return f"not run (declared: {status})"


# ------------------------------------------------------------------------------------------------------------- git


class GitError(Exception):
    pass


def git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if r.returncode:
        raise GitError(f"git {' '.join(args)}: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout


def rev(repo, ref):
    return git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()


def show(repo, ref, path):
    """Bytes of ``path`` at ``ref``, or None when it is not there."""
    try:
        return git(repo, "cat-file", "blob", f"{ref}:{path}")
    except GitError:
        return None


def blob_sha(repo, ref, path):
    try:
        return git(repo, "rev-parse", "--verify", f"{ref}:{path}").decode().strip()
    except GitError:
        return None


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def tree_digest_at(repo, ref, package="src/virgil"):
    """The recipe of ``evidence.fields.tree_digest`` (path NUL length NUL bytes, over the ``.py`` files sorted by path
    relative to the package), applied to the blobs of ``git ls-tree -r ref package`` (B2). None when ``package`` is not there."""
    names = [n for n in git(repo, "ls-tree", "-r", "--name-only", "-z", ref, package).decode().split("\0") if n]
    files = sorted((n[len(package) + 1:], n) for n in names if n.endswith(".py") and "__pycache__" not in n.split("/"))
    if not files:
        return None
    h = hashlib.sha256()
    for rel, full in files:
        data = git(repo, "cat-file", "blob", f"{ref}:{full}")
        h.update(rel.encode() + b"\0" + str(len(data)).encode() + b"\0" + data)
    return h.hexdigest()


def exists_at(repo, ref, path):
    return blob_sha(repo, ref, path) is not None


# ------------------------------------------------------------------------------------------------- small helpers


def derive_seed(seed_source, label):
    """N6: ``int(sha256(seed_source + ':' + label)[:8], 16)``, label ``sweep:<k>`` or ``campaign:<name>``."""
    return int(sha256(f"{seed_source}:{label}".encode())[:8], 16)


def normalise_argv(argv):
    """The release argv without the arguments that differ per shard or per machine: ``--shard K/N``, ``--evidence PATH``,
    ``--junitxml``, ``--shard-manifest PATH`` (with or without ``=``)."""
    out, skip = [], False
    for a in argv or []:
        if skip:
            skip = False
            continue
        if a in ("--shard", "--evidence", "--junitxml", "--shard-manifest"):
            skip = True
            continue
        if a.startswith(("--shard=", "--evidence=", "--junitxml=", "--shard-manifest=")):
            continue
        out.append(a)
    return out


def ids_digest(ids):
    return sha256("\n".join(sorted(ids)).encode())


def dump_json(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def load_yaml_bytes(data):
    return yaml.safe_load(data.decode()) if data is not None else None


class Collector:
    """Accumulates the refusals of one collect run. A refusal has a scope (global, tag, pin, tierc, campaign:<name>) that
    says what the readout drops, and a subject (what it is about)."""

    def __init__(self, rehearsal=False):
        self.refusals, self.absent, self.rehearsal = [], [], rehearsal

    def require(self, what, why):
        """A core input is missing: a refusal in release mode, a listed absence under ``--rehearsal``."""
        if self.rehearsal:
            self.note_absent(what, why)
        else:
            self.refuse(Refusal.INPUT_ABSENT, "global", what, why)

    def refuse(self, code, scope, subject, detail):
        self.refusals.append({"code": Refusal(code).value, "scope": scope, "subject": subject, "detail": detail})

    def note_absent(self, what, why):
        if not any(a["what"] == what for a in self.absent):
            self.absent.append({"what": what, "why": why})

    def finish(self):
        self.refusals.sort(key=lambda r: (r["code"], r["scope"], r["subject"], r["detail"]))
        self.absent.sort(key=lambda a: a["what"])


# ------------------------------------------------------------------------------------------------------ manifest


def cmd_manifest(args):
    """Write freeze.yml: the shas, the criteria blobs, the registered campaigns, the seed rule and labels, the lock, the
    frozen test-id sets and release argv, and everything the readout would otherwise have to take on trust (B2 to B6, S7)."""
    repo = args.repo
    tag, pin, base = rev(args.virgil_repo, args.tag), rev(args.virgil_repo, args.pin), rev(repo, args.base)
    extras = yaml.safe_load(open(args.frozen_extras)) if args.frozen_extras else {}
    tests = {}
    for ref, path in (("tag", args.manifest_tag), ("pin", args.manifest_pin)):
        ids = json.load(open(path))["ids"]
        if len(set(ids)) != len(ids):
            raise SystemExit(f"{path}: duplicate ids")
        tests[ref] = {"count": len(ids), "sha256": ids_digest(ids)}
    campaigns = [dict(c) for c in extras.get("campaigns", [])]
    for c in campaigns:
        c["criteria_blob"] = blob_sha(repo, "HEAD", c["criteria"])
        if c["criteria_blob"] is None:
            raise SystemExit(f"campaign {c['name']}: criteria file {c['criteria']} not committed")
    lock = dict(extras.get("lock", {}))
    if lock.get("file"):
        data = show(repo, "HEAD", lock["file"])
        if data is None:
            raise SystemExit(f"lock file {lock['file']} not committed")
        lock["file_sha256"] = sha256(data)
    # the locks of the external-code environments (scripts/ext_lock.sh), by env name; absent when the checkout has none
    ext = {}
    for path in git(repo, "ls-tree", "--name-only", "HEAD").decode().split("\n"):
        m = re.fullmatch(r"requirements-ext-(.+)\.txt", path)
        if m:
            ext[m.group(1)] = sha256(show(repo, "HEAD", path))
    if ext:
        lock["ext"] = dict(sorted(ext.items()))
    out = {
        "record": RECORD, "tag": tag, "pin": pin, "base": base, "vlti": extras.get("vlti"),
        "lock": lock, "tests": tests, "argv": {k: normalise_argv(v) for k, v in extras.get("argv", {}).items()},
        "campaigns": sorted(campaigns, key=lambda c: c["name"]),
        # the freeze sha does not exist until the tag is pushed (N6): the rule and the labels are frozen, the values are derived
        "seeds": {"rule": "int(sha256(seed_source + ':' + label)[:8], 16)", "sweep_count": extras.get("sweep_count", 20),
                  "labels": [f"sweep:{k}" for k in range(extras.get("sweep_count", 20))]
                  + [f"campaign:{c['name']}" for c in sorted(campaigns, key=lambda c: c["name"])]},
        "results_allowed": sorted(extras.get("results_allowed", [])),
        "ci": extras.get("ci", {}), "survivors": extras.get("survivors"),
        "wheel": extras.get("wheel", {"version": "0.4.2"}),
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(yaml.safe_dump(out, sort_keys=True))
    print(f"manifest: wrote {args.out}")
    return 0


# ------------------------------------------------------------------------------------- V05 sweep and V06 coverage inputs

SWEEP_SUMMARY_KEYS = {"tests", "locked", "flagged", "worst_pass_fraction", "ci", "unreached", "all_skipped", "stage2_tests", "unclassified", "offsets", "source"}
SWEEP_ROW_KEYS = {"id", "class", "alpha", "objects", "n", "failures", "stage1", "pass_fraction", "ci", "flagged", "reasons"}
COVERAGE_NODE_KEYS = {"file", "span", "statements", "executed", "fraction", "unexecuted_ranges", "tests"}


def read_v05_v06(col, key, path, seed_source):
    """Parse ``sweep.json`` (scripts/seed_sweep.py analyse) or ``coverage_summary.json`` (scripts/node_coverage.py) in their real
    formats. A file of another shape is refused as unreadable and nothing is read from it; no number is defaulted."""
    path = pathlib.Path(path)
    try:
        data = json.loads(path.read_text())
        if key == "sweep":
            ok = (isinstance(data, dict) and SWEEP_SUMMARY_KEYS <= set(data["summary"]) and isinstance(data["locked"], list)
                  and all(SWEEP_ROW_KEYS <= set(r) and {"n", "failures"} <= set(r["stage1"]) for r in data["tests"]))
        else:
            ok = (data.get("schema") == "node_coverage/1" and isinstance(data["unresolved"], list)
                  and all(COVERAGE_NODE_KEYS <= set(r) for r in data["nodes"].values()))
    except (ValueError, KeyError, TypeError, AttributeError):
        ok = False
    if not ok:
        col.refuse(Refusal.INPUT_UNREADABLE, "global", key, f"{path.name} is not in the format of {'scripts/seed_sweep.py analyse' if key == 'sweep' else 'scripts/node_coverage.py'}")
        return None
    if key == "coverage" and (data.get("shards_expected") is None or data.get("shards_read") != data["shards_expected"]):
        col.refuse(Refusal.INPUT_UNREADABLE, "global", key, f"coverage summary read {data.get('shards_read')} shards, {data.get('shards_expected')} expected "
                   "(a summary written without --expect-shards cannot show that no shard is missing)")
        return None
    if key == "sweep" and data["summary"]["source"] != seed_source:
        col.refuse(Refusal.SEED_MISMATCH, "global", key, f"sweep seed source {data['summary']['source']!r}, expected {seed_source!r}")
        return None
    return data


def sweep_test_row(r):
    """One swept test: classification, stage-one and stage-two offsets with outcomes, pass fraction with its interval, flag and reasons."""
    s1 = r["stage1"]
    return {"id": r["id"], "class": r["class"], "alpha": r["alpha"], "objects": sorted(r["objects"]),
            "stage1": {"offsets": s1["n"], "failures": s1["failures"]},
            "stage2": {"offsets": r["n"] - s1["n"], "failures": r["failures"] - s1["failures"]},
            "pass_fraction": r["pass_fraction"], "ci": r["ci"], "flagged": r["flagged"], "reasons": r["reasons"]}


def sweep_block(data):
    """The record's ``sweep``: the sweep's own counts, every swept test, the locked tests (named, not judged), what the sweep could not reach."""
    if data is None:
        return None
    return {"summary": data["summary"], "tests": [sweep_test_row(r) for r in sorted(data["tests"], key=lambda r: r["id"])],
            "locked": sorted(data["locked"]), "unreached": sorted(r["id"] for r in data["unreached"]), "unclassified": sorted(data["unclassified"])}


def node_sweep(block, node_id):
    """Per-node ``sweep``: tests of the node, flagged among them, worst pass fraction with its interval. ``locked`` is null: the sweep
    output lists locked tests by name and does not map them to nodes."""
    if block is None:
        return None
    mine = [t for t in block["tests"] if node_id in t["objects"]]
    if not mine:
        return None
    rows = [t for t in mine if t["pass_fraction"] is not None]
    worst = min(rows, key=lambda t: t["pass_fraction"]) if rows else None
    return {"tests": len(mine), "locked": None, "flagged": sum(t["flagged"] for t in mine),
            "worst_pass_fraction": worst["pass_fraction"] if worst else None, "ci": worst["ci"] if worst else None}


def coverage_block(data):
    if data is None:
        return None
    return {"caveat": data["caveat"], "counts": data["counts"], "unresolved": sorted(data["unresolved"]),
            "shards_read": data.get("shards_read"), "shards_expected": data.get("shards_expected")}


def node_coverage(data, node_id):
    """Per-node ``coverage`` (no threshold, no verdict). None for an unresolved node or when V06 is absent."""
    r = (data or {}).get("nodes", {}).get(node_id)
    if r is None:
        return None
    return {"lines": r["statements"], "executed_by_own_checks": r["executed"], "fraction": r["fraction"],
            "unexecuted_ranges": r["unexecuted_ranges"], "checks": r["tests"]}


# ------------------------------------------------------------------------------------------------------ collect

ARTEFACT_NAMES = {
    "evidence-tag.jsonl": "evidence_tag", "evidence-pin.jsonl": "evidence_pin",
    "manifest-tag.json": "manifest_tag", "manifest-pin.json": "manifest_pin",
    "wheel_check.txt": "wheel_check", "node_kinds_output.json": "kinds_output", "graph_report.json": "graph_report", "sweep.json": "sweep",
    "coverage_summary.json": "coverage",
    "collection_errors-tag.txt": "collection_errors_tag", "collection_errors-pin.txt": "collection_errors_pin",
}


def discover(dirs, col):
    """{kind: path} over the artefact directories. ``evidence.jsonl`` inside a directory named ``tierc`` is the tier C
    evidence; inside ``suite-<ref>-shard-<k>`` it is a shard file; ``run-*.json``, ``virgil-ci-*.json`` and ``ozstar-*.json``
    are lists. Two files of one name are refused."""
    found, shards, lists = {}, [], collections.defaultdict(list)
    for d in dirs:
        for p in sorted(pathlib.Path(d).rglob("*")):
            if not p.is_file():
                continue
            kind = ARTEFACT_NAMES.get(p.name)
            if p.name == "evidence.jsonl" and p.parent.name == "tierc":
                kind = "evidence_tierc"
            elif p.name == "evidence.jsonl" and re.fullmatch(r"suite-(tag|pin)-shard-\d+", p.parent.name):
                shards.append(p)
                continue
            elif re.fullmatch(r"run-.*\.json", p.name):
                lists["runs"].append(p)
                continue
            elif re.fullmatch(r"virgil-ci-.*\.json", p.name):
                lists["virgil_ci"].append(p)
                continue
            elif re.fullmatch(r"ozstar-.*\.json", p.name):
                lists["ozstar"].append(p)
                continue
            if kind is None:
                continue
            if kind in found:
                col.refuse(Refusal.ARTEFACT_AMBIGUOUS, "global", kind, f"{found[kind]} and {p}")
            else:
                found[kind] = p
    found["shards"] = shards
    found.update(lists)
    return found


def read_evidence(path, scope, col):
    """(header, records, file sha256), or None when the file has no run header (refused)."""
    data = pathlib.Path(path).read_bytes()
    try:
        lines = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    except ValueError as e:
        col.refuse(Refusal.HEADER_MISSING, scope, pathlib.Path(path).name, f"not JSON lines: {e}")
        return None
    if not lines or lines[0].get("record") != "run":
        col.refuse(Refusal.HEADER_MISSING, scope, pathlib.Path(path).name, "no run header on the first line")
        return None
    records = [r for r in lines[1:] if r.get("record") == "test"]
    seen, dup = set(), set()
    for r in records:
        (dup if r["test"] in seen else seen).add(r["test"])
    for t in sorted(dup):
        col.refuse(Refusal.DUPLICATE_TEST_ID, scope, t, f"appears twice in {pathlib.Path(path).name}")
    for r in records:
        r["source_file"] = pathlib.Path(path).name  # S6
    return lines[0], records, sha256(data)


class Frozen:
    """Everything read from vr1-freeze (B3): the inputs, their blob shas, and freeze.yml."""

    def __init__(self, repo, freeze_ref, col):
        self.repo, self.ref = repo, freeze_ref
        self.sha = rev(repo, freeze_ref)
        self.blobs, self.raw = {}, {}
        for path in INPUTS_REQUIRED + INPUTS_OPTIONAL:
            data = show(repo, freeze_ref, path)
            if data is None:
                if path in INPUTS_REQUIRED:
                    col.refuse(Refusal.INPUT_UNREADABLE, "global", path, f"not at {freeze_ref}")
                continue
            self.raw[path] = data
            self.blobs[path] = blob_sha(repo, freeze_ref, path)
        self.cfg = load_yaml_bytes(self.raw.get(FREEZE_YML)) or {}
        self.tag, self.pin, self.base = self.cfg.get("tag"), self.cfg.get("pin"), self.cfg.get("base")
        self.campaigns = self.cfg.get("campaigns") or []

    def yaml(self, path):
        return load_yaml_bytes(self.raw[path]) if path in self.raw else None

    def tmpfile(self, tmp, path):
        p = pathlib.Path(tmp) / pathlib.Path(path).name
        p.write_bytes(self.raw[path])
        return p


def check_n2(repo, freeze, results_ref, col):
    """N2 (amended): vr1-results descends from vr1-freeze and only *adds* files freeze.yml names."""
    results = rev(repo, results_ref)
    if subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", freeze.sha, results]).returncode:
        col.refuse(Refusal.RESULTS_DIFF_STRAYS, "global", results_ref, f"{results_ref} is not a descendant of {freeze.ref}")
        return results
    rows = git(repo, "diff", "--name-status", "-z", freeze.sha, results).decode().split("\0")
    allowed = freeze.cfg.get("results_allowed") or []
    i = 0
    while i < len(rows) and rows[i]:
        status, path = rows[i], rows[i + 1]
        i += 3 if status[0] in "RC" else 2
        if status[0] in "RC":
            path = rows[i - 1]
        if status != "A" or not any(fnmatch.fnmatch(path, g) for g in allowed):
            col.refuse(Refusal.RESULTS_DIFF_STRAYS, "global", path, f"status {status}; not an added file named in freeze.yml")
    return results


def check_ext_envs(col, fz, scope, name, header, stage):
    """The external-code environments. The lock *files* are checked against freeze.yml (header ``ext_lock_hashes``, which only
    shows which files the checkout held); what ran is the header's ``ext_envs``, the installed packages of each ``.venv-<env>``
    compared with its lock when the header was written: any environment that is not exactly its lock (a stale venv, a
    wrong torch build, an unreadable interpreter) is refused. A header without ``ext_envs`` says nothing about the environments."""
    frozen_ext = (fz.cfg.get("lock") or {}).get("ext")
    if frozen_ext is not None and header.get("ext_lock_hashes") != frozen_ext:
        col.refuse(Refusal.LOCK_FILE_MISMATCH, scope, name, f"stage {stage}: the external-environment lock-file hashes of the header differ from the frozen ones")
    # every environment a frozen lock names must be reported, and be its lock: a header without ext_envs is refused
    reported = header.get("ext_envs") or {}
    expected = {k.removesuffix("-cu126") for k in (frozen_ext or {})}
    for env in sorted(expected - set(reported)):
        col.refuse(Refusal.LOCK_ENV_MISMATCH, scope, name, f"stage {stage}: the header reports nothing for the external environment {env}")
    for env, info in sorted(reported.items()):
        if info.get("matches_lock") is not True:
            col.refuse(Refusal.LOCK_ENV_MISMATCH, scope, name,
                       f"stage {stage}: .venv-{env} is not its lock ({info.get('lock')}): {info.get('error') or ''} extra {info.get('extra')}, missing {info.get('missing')}")


def check_header(col, fz, scope, name, header, expect_virgil, expect_vv, stage, tree_digest, seed_source):
    """N1, N10, N6 and the provenance rules on one evidence header."""
    virgil = header.get("virgil") or {}
    if virgil.get("commit") != expect_virgil:
        col.refuse(Refusal.MIXED_SHAS, scope, name, f"virgil commit {virgil.get('commit')!r}, expected {expect_virgil}")
    if header.get("validation_commit") != expect_vv:
        col.refuse(Refusal.MIXED_SHAS, scope, name, f"vv commit {header.get('validation_commit')!r}, expected {expect_vv}")
    check_ext_envs(col, fz, scope, name, header, stage)
    if fz.cfg.get("vlti") and header.get("vlti_sha") != fz.cfg["vlti"]:
        col.refuse(Refusal.MIXED_SHAS, scope, name, f"virgil-vlti {header.get('vlti_sha')!r}, expected {fz.cfg['vlti']}")
    if header.get("validation_dirty") is not False or virgil.get("dirty") is not False:
        col.refuse(Refusal.VV_DIRTY, scope, name,
                   f"validation_dirty={header.get('validation_dirty')!r}, virgil.dirty={virgil.get('dirty')!r}: only an explicit false passes")
    if header.get("virgil_tree_digest") != tree_digest:
        col.refuse(Refusal.TREE_DIGEST_MISMATCH, scope, name,
                   f"header {str(header.get('virgil_tree_digest'))[:12]}, recomputed from git {str(tree_digest)[:12]}")
    want = ((fz.cfg.get("lock") or {}).get("env") or {}).get(stage)
    if want is None or header.get("lock_hash") != want:
        col.refuse(Refusal.LOCK_ENV_MISMATCH, scope, name, f"stage {stage}: header {str(header.get('lock_hash'))[:12]}, frozen {str(want)[:12]}")
    inv = header.get("invocation") or {}
    if header.get("deselected") != 0 or inv.get("deselected") != 0:
        col.refuse(Refusal.DESELECTED_NONZERO, scope, name, f"deselected={header.get('deselected')!r}, invocation.deselected={inv.get('deselected')!r}")
    frozen_argv = (fz.cfg.get("argv") or {}).get("tierc" if stage == "tierc" else "suite")
    argvs = [inv.get("argv")] + [m.get("argv") for m in header.get("merged") or []]
    for argv in argvs:
        if argv is None or normalise_argv(argv) != frozen_argv:
            col.refuse(Refusal.ARGV_MISMATCH, scope, name, f"{argv!r} differs from the frozen release argv {frozen_argv!r}")
            break
    if header.get("seed_source") is None:
        col.refuse(Refusal.SEED_SOURCE_MISSING, scope, name, "the header has no seed_source")
    elif header["seed_source"] != seed_source:
        col.refuse(Refusal.SEED_MISMATCH, scope, name, f"seed_source {header['seed_source']!r}, expected {seed_source!r}")


def check_records(col, fz, scope, name, records, allowlist_rows, expect_virgil, seed_source):
    """N10 and S1: skips and xfails against the allow-list; N6: seed offsets; stamped commits."""
    uncovered, _ = check_skips.check(records, allowlist_rows)
    for r in uncovered:
        col.refuse(Refusal.UNLISTED_SKIP, scope, r["test"], f"skipped outside the allow-list: {check_skips.skip_reason(r)[:120]!r}")
    for r in records:
        if r.get("outcome") == "xfailed" and r.get("kind", "check") == "check":
            if not any(check_skips.covers(row, r) for row in allowlist_rows):  # the skip rule: the id and the recorded reason
                col.refuse(Refusal.UNLISTED_XFAIL, scope, r["test"], "an xfailed check not covered by an allow-list row (id and reason)")
        sc = r.get("virgil_commit")
        if sc and sc != expect_virgil:
            col.refuse(Refusal.MIXED_SHAS, scope, r["test"], f"stamped with virgil {sc[:12]}, expected {expect_virgil[:12]}")
    allowed = {0} | {derive_seed(seed_source, f"sweep:{k}") for k in range(fz.cfg.get("seeds", {}).get("sweep_count", 20))}
    bad = sorted({r.get("seed_offset") for r in records if r.get("seed_offset") not in allowed and r.get("seed_offset") is not None})
    if bad:
        col.refuse(Refusal.SEED_MISMATCH, scope, name, f"seed offsets {bad[:3]} do not recompute from the seed source")


def check_suite_file(col, fz, scope, ref, found, virgil_repo, vv_sha, seed_source, allow_rows):
    """One merged suite evidence file (tag or pin) with its manifest and shard files. Returns (header, records) or None."""
    key = f"evidence_{ref}"
    if key not in found:
        col.refuse(Refusal.ARTEFACT_ABSENT, scope, f"evidence-{ref}.jsonl", "not among the artefacts")
        return None
    got = read_evidence(found[key], scope, col)
    if got is None:
        return None
    header, records, _ = got
    expect = fz.tag if ref == "tag" else fz.pin
    digest = tree_digest_at(virgil_repo, expect)
    name = f"evidence-{ref}.jsonl"
    check_header(col, fz, scope, name, header, expect, vv_sha, f"suite-{ref}", digest, seed_source)
    check_records(col, fz, scope, name, records, allow_rows, expect, seed_source)
    # the manifest (B4)
    seen = {r["test"] for r in records}
    tests = {"expected": (fz.cfg.get("tests") or {}).get(ref, {}).get("count"), "seen": len(seen), "missing": [], "extra": []}
    if f"manifest_{ref}" in found:
        ids = json.load(open(found[f"manifest_{ref}"]))["ids"]
        frozen = (fz.cfg.get("tests") or {}).get(ref) or {}
        if len(ids) != frozen.get("count") or ids_digest(ids) != frozen.get("sha256"):
            col.refuse(Refusal.MANIFEST_MISMATCH, scope, f"manifest-{ref}.json",
                       f"{len(ids)} ids (sha {ids_digest(ids)[:12]}), frozen {frozen.get('count')} ids (sha {str(frozen.get('sha256'))[:12]})")
        tests["missing"], tests["extra"] = sorted(set(ids) - seen), sorted(seen - set(ids))
        if tests["extra"]:
            col.refuse(Refusal.TEST_IDS_EXTRA, scope, name, f"{len(tests['extra'])} ids not in the manifest, e.g. {tests['extra'][0]}")
    else:
        col.refuse(Refusal.ARTEFACT_ABSENT, scope, f"manifest-{ref}.json", "the collected-id manifest is not among the artefacts")
    # shard files against the merged header (N1)
    listed = {m.get("sha256") for m in header.get("merged") or []}
    files = [p for p in found["shards"] if p.parent.name.startswith(f"suite-{ref}-")]
    if files:
        hashes = {}
        for p in files:
            digest_ = sha256(p.read_bytes())
            hashes[digest_] = p
            if digest_ not in listed:
                col.refuse(Refusal.SHARD_HASH_NOT_IN_MANIFEST, scope, p.parent.name, "sha256 is not among the merged header's shards")
        for m in header.get("merged") or []:
            if m.get("sha256") not in hashes:
                col.refuse(Refusal.SHARD_MISSING, scope, str(m.get("shard") or m.get("file")), "listed in the merged header, no such file")
    else:
        col.note_absent(f"shard-files-{ref}", "no per-shard files among the artefacts: the shard hashes were not checked against files")
    ce = found.get(f"collection_errors_{ref}")
    if ce and pathlib.Path(ce).read_text().strip():
        col.refuse(Refusal.COLLECTION_ERRORS, scope, f"collection_errors-{ref}.txt", pathlib.Path(ce).read_text().split("\n")[0][:120])
    return header, records, tests, digest, [m.get("sha256") for m in header.get("merged") or []]


def recompute_labels(summary):
    """S5: the three-way labels of a pull summary's ``precision`` block (where ``pull_campaign.equivalence``
    writes it) recomputed with the frozen script's ``interval_verdict``; returns (rows, mismatches). Rows: {id, outcome,
    statistic, interval}. A summary without the block cannot be checked: that is a mismatch, never a pass."""
    eq = summary.get("precision")
    if not isinstance(eq, dict) or "cells" not in eq:
        return [], ["the summary has no `precision` block: its three-way labels cannot be recomputed"]
    import pull_campaign  # the frozen script's own function, not a copy
    m, (slo, shi) = eq["mean_margin"], eq["sd_interval"]
    rows, bad = [], []
    for cell, entry in sorted((eq.get("cells") or {}).items()):
        for param, p in sorted((entry.get("params") or {}).items()):
            for stat, ci_key, lab_key, (lo, hi) in (("bias", "bias_ci", "bias_verdict", (-m, m)), ("width", "width_ci", "width_verdict", (slo, shi))):
                ci = p.get(ci_key)
                got = pull_campaign.interval_verdict(ci, lo, hi)
                rid = f"{cell}/{param}/{stat}"
                if got != p.get(lab_key):
                    bad.append(f"{rid}: summary says {p.get(lab_key)!r}, interval gives {got!r}")
                rows.append({"id": rid, "outcome": got, "statistic": p.get(stat), "interval": ci})
    return rows, bad


def check_campaigns(col, fz, repo, results_sha, results_ref, tierc, seed_source, archive_commits=frozenset()):
    """B5, S5, B6: one row per registered campaign. ``tierc`` is {test id: record} from the tier C evidence."""
    rows = []
    for c in fz.campaigns:
        scope, name = f"campaign:{c['name']}", c["name"]
        row = {"name": name, "state": "not run", "criteria_commits": [], "seed_base": None, "vv_commit": None, "design_hash": None,
               "tier_c": {"test": c.get("tier_c_test"), "outcome": None}, "tests": [], "reason": None}
        n0 = len(col.refusals)
        data = show(repo, results_sha, c["summary"])
        rec = tierc.get(c.get("tier_c_test"))
        if rec is not None:
            row["tier_c"]["outcome"] = {"passed": "pass", "failed": "fail", "error": "fail", "skipped": "skipped"}.get(rec.get("outcome"), rec.get("outcome"))
        if rec is not None and rec.get("outcome") == "skipped":
            for row_ in check_skips_rows_cache(fz):
                if check_skips.covers(row_, rec) and row_["category"] == "campaign-summary-absent":
                    col.refuse(Refusal.CAMPAIGN_SUMMARY_ABSENT, scope, c.get("tier_c_test"),
                               "skipped at the tier C stage for want of the summary of a registered campaign")
        if data is None:
            row["reason"] = "no summary file at vr1-results"
        else:
            s = json.loads(data)
            row["design_hash"] = s.get("design_hash")
            row["vv_commit"] = s.get("vv_commit")
            row["criteria_commits"] = [x for x in [s.get("criteria_commit")] if x]
            row["seed_base"] = s.get("seed_base")
            crit = show(repo, fz.sha, c["criteria"])
            if crit is None or s.get("criteria_sha256") != sha256(crit):
                col.refuse(Refusal.CRITERIA_DIGEST_MISMATCH, scope, c["criteria"], f"summary {str(s.get('criteria_sha256'))[:12]}, file at freeze {sha256(crit or b'')[:12]}")
            crit_commit = git(repo, "log", "-n1", "--format=%H", fz.sha, "--", c["criteria"]).decode().strip()
            if s.get("criteria_commit") != crit_commit:
                col.refuse(Refusal.CRITERIA_COMMIT_MISMATCH, scope, c["criteria"], f"summary criteria_commit {str(s.get('criteria_commit'))[:12]}, commit of the file at the freeze {crit_commit[:12]}")
            if s.get("virgil_dirty") is not False:
                col.refuse(Refusal.VIRGIL_DIRTY, scope, name, f"virgil_dirty={s.get('virgil_dirty')!r}: only an explicit false passes")
            if s.get("virgil_commit") != fz.tag:
                col.refuse(Refusal.MIXED_SHAS, scope, name, f"summary virgil_commit {s.get('virgil_commit')!r}, expected {fz.tag}")
            # a git-archive (OzSTAR) run has no vv_commit and a null vv_dirty: the OzSTAR job record's archive commit stands in
            archive = not s.get("vv_commit") and fz.sha in archive_commits
            if not s.get("vv_commit") and not archive:
                col.refuse(Refusal.VV_COMMIT_MISSING, scope, name, "the summary does not say which vv commit made it, and no ozstar-*.json archive_commit is the freeze")
            elif s.get("vv_commit") and s["vv_commit"] != fz.sha:
                col.refuse(Refusal.MIXED_SHAS, scope, name, f"summary vv_commit {s['vv_commit']!r}, expected {fz.sha}")
            if s.get("vv_dirty") is not False and not (archive and s.get("vv_dirty") is None):
                col.refuse(Refusal.VV_DIRTY, scope, name, f"vv_dirty={s.get('vv_dirty')!r}: only an explicit false passes")
            if s.get("incomplete_tasks"):
                col.refuse(Refusal.TASK_MISSING, scope, name, f"incomplete_tasks={s['incomplete_tasks']!r}")
            want = derive_seed(seed_source, f"campaign:{name}")
            if s.get("seed_base") != want:
                col.refuse(Refusal.SEED_MISMATCH, scope, name, f"seed_base {s.get('seed_base')!r}, recomputed {want}")
            row["tests"], bad = recompute_labels(s)
            for b in bad:
                col.refuse(Refusal.CAMPAIGN_LABEL_MISMATCH, scope, name, b)
        refused = len(col.refusals) > n0
        if refused:
            row["state"], row["reason"] = "refused", "; ".join(r["code"] for r in col.refusals[n0:])
        elif row["tier_c"]["outcome"] in ("pass", "fail") and data is not None:
            row["state"] = "run"
        elif row["reason"] is None:
            row["reason"] = f"tier C test {row['tier_c']['outcome'] or 'absent from the tier C evidence'}"
        rows.append(row)
    return sorted(rows, key=lambda r: r["name"])


_allow_cache = {}


def check_skips_rows_cache(fz):
    key = id(fz)
    if key not in _allow_cache:
        with tempfile.TemporaryDirectory() as tmp:
            _allow_cache[key] = check_skips.load_allowlist(fz.tmpfile(tmp, "trust/expected_skips.yml")) if "trust/expected_skips.yml" in fz.raw else []
    return _allow_cache[key]


def check_runs(col, fz, found, results_sha, have):
    """B6: the `gh api` records of the workflow runs and the OzSTAR job records. ``have``: the stages that made evidence."""
    runs, reruns, ozstar = [], [], []
    for p in found.get("runs", []):
        r = json.loads(p.read_text())
        stage = r.get("stage")
        want = results_sha if stage == "tierc" else fz.sha
        row = {"stage": stage, "gh_run_id": r.get("id", r.get("gh_run_id")), "run_attempt": r.get("run_attempt"), "head_sha": r.get("head_sha"),
               "workflow_path": r.get("path", r.get("workflow_path")), "manifest_sha256": r.get("manifest_sha256")}
        runs.append(row)
        if row["head_sha"] != want:
            col.refuse(Refusal.RUN_HEAD_MISMATCH, "global", f"run {row['gh_run_id']}", f"head_sha {row['head_sha']!r}, expected {want}")
        if (row["run_attempt"] or 1) > 1:
            reruns.append({"what": f"workflow run {row['gh_run_id']} ({stage})", "run_attempt": row["run_attempt"]})
    for stage in sorted(have):
        if not any(r["stage"] == stage for r in runs):
            col.refuse(Refusal.RUN_UNFETCHABLE, "global", stage, "no `gh api` record of the run that made this evidence")
    for p in found.get("ozstar", []):
        j = json.loads(p.read_text())
        row = {"job_id": j.get("job_id"), "sacct_state": j.get("sacct_state"), "archive_commit": j.get("archive_commit")}
        ozstar.append(row)
        if row["archive_commit"] != fz.sha:
            col.refuse(Refusal.OZSTAR_ARCHIVE_MISMATCH, "global", f"job {row['job_id']}", f"archive commit {row['archive_commit']!r}, expected {fz.sha}")
        if row["sacct_state"] != "COMPLETED":
            col.refuse(Refusal.OZSTAR_STATE, "global", f"job {row['job_id']}", f"sacct state {row['sacct_state']!r}")
        if j.get("rerun_of"):
            reruns.append({"what": f"OzSTAR job {row['job_id']} (rerun of {j['rerun_of']})", "run_attempt": None})
    virgil_ci = {}
    for p in found.get("virgil_ci", []):
        j = json.loads(p.read_text())
        virgil_ci[j.get("ref")] = {"run": j.get("run"), "conclusion": j.get("conclusion")}
    key = lambda r: (str(r.get("stage") or r.get("job_id")), str(r.get("gh_run_id")))  # noqa: E731
    return sorted(runs, key=key), sorted(reruns, key=lambda r: r["what"]), sorted(ozstar, key=key), virgil_ci


def run_freeze_diff(repo, fz, col):
    """S7: ``freeze_diff.py BASE vr1-freeze --strict --list prefreeze``: exit code and hunk counts."""
    if not fz.base or PREFREEZE_YML not in fz.raw:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        lst = fz.tmpfile(tmp, PREFREEZE_YML)
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "freeze_diff.py"), fz.base, fz.sha, "--strict", "--list", str(lst), "--repo", str(repo)],
                           capture_output=True, text=True)
    m = re.search(r"(\d+) hunks on the protected surface: (\d+) free, (\d+) listed, (\d+) UNLISTED", r.stdout)
    out = {"exit_code": r.returncode, "hunks": int(m[1]) if m else None, "free": int(m[2]) if m else None,
           "listed": int(m[3]) if m else None, "unlisted": int(m[4]) if m else None}
    if r.returncode:
        col.refuse(Refusal.FREEZE_DIFF_NONZERO, "global", f"freeze_diff {fz.base[:8]}..{fz.sha[:8]}", f"exit {r.returncode}: {(r.stderr.strip().splitlines() or ['no message'])[0][:160]}")
    return out


def check_generated(col, fz, found):
    """S3: node_kinds.json and excluded.yml against the output of V20's and V10's scripts, when those were run."""
    path = "trust/node_kinds.json"
    if path in fz.raw:
        if "kinds_output" not in found:
            col.note_absent(f"{path}-check", "no V20 script output among the artefacts: the committed file was not checked against its generator")
        elif json.loads(fz.raw[path].decode()) != json.loads(pathlib.Path(found["kinds_output"]).read_text()):
            col.refuse(Refusal.KINDS_STALE, "global", path, "the committed file differs from the script's output")
    # V10 (scripts/graph_completeness.py --report --json at vr1-freeze): its counts against the committed excluded list and snapshot
    path = "trust/excluded.yml"
    if path in fz.raw:
        if "graph_report" not in found:
            col.note_absent(f"{path}-check", "no V10 graph_report.json among the artefacts: excluded.yml was not checked against its generator")
        else:
            rep = json.loads(pathlib.Path(found["graph_report"]).read_text())
            rows = (yaml.safe_load(fz.raw[path].decode()) or {}).get("excluded", [])
            snap = [x for x in (fz.raw.get("trust/public_callables_tag.txt") or b"").decode().splitlines() if x.strip() and not x.startswith("#")]
            bad = []
            if rep.get("excluded") != len(rows):
                bad.append(f"report excluded {rep.get('excluded')} vs {len(rows)} rows")
            if rep.get("public_callables") != len(snap):
                bad.append(f"report public_callables {rep.get('public_callables')} vs snapshot {len(snap)}")
            for k in ("unlisted", "stale_snapshots", "unresolved", "problems"):
                if rep.get(k):
                    bad.append(f"report {k}: {str(rep[k])[:80]}")
            if bad:
                col.refuse(Refusal.EXCLUDED_STALE, "global", path, "; ".join(bad))


def collect(repo, dirs, virgil_repo, freeze_ref="vr1-freeze", results_ref="vr1-results", rehearsal=False):
    """Gather and check the artefacts. Returns (collected, loaded): ``collected`` is JSON-able (the refusals first);
    ``loaded`` holds what the readout builds from."""
    repo, col = pathlib.Path(repo), Collector(rehearsal)
    fz = Frozen(repo, freeze_ref, col)
    found = discover(dirs, col)
    loaded = {"fz": fz, "tag": None, "pin": None, "tierc": None, "sweep": None, "coverage": None}
    out = {"schema": 1, "freeze_sha": fz.sha, "results_sha": None, "seed_source": None}
    if any(r["scope"] == "global" and r["code"] == Refusal.INPUT_UNREADABLE.value for r in col.refusals) or not fz.cfg:
        col.finish()
        out.update(refusals=col.refusals, absent=col.absent)
        return out, loaded
    results_sha = check_n2(repo, fz, results_ref, col)
    seed_source = "rehearsal" if rehearsal else fz.sha
    out.update(results_sha=results_sha, seed_source=seed_source, rehearsal=bool(rehearsal))
    allow_rows = check_skips_rows_cache(fz)
    stages, tests, digests, shard_hashes, headers = [], {}, {}, [], {}
    for ref, scope in (("tag", "tag"), ("pin", "pin")):
        got = check_suite_file(col, fz, scope, ref, found, virgil_repo, fz.sha, seed_source, allow_rows)
        if got:
            headers[ref], recs, tests[ref], digests[ref], hashes = got
            loaded[ref] = (headers[ref], recs)
            shard_hashes += hashes
            stages.append("batch")
    tierc = {}
    if "evidence_tierc" in found:
        got = read_evidence(found["evidence_tierc"], "tierc", col)
        if got:
            header, recs, _ = got
            check_header(col, fz, "tierc", "tierc/evidence.jsonl", header, fz.tag, results_sha, "tierc", tree_digest_at(virgil_repo, fz.tag), seed_source)
            check_records(col, fz, "tierc", "tierc/evidence.jsonl", recs, allow_rows, fz.tag, seed_source)
            loaded["tierc"], headers["tierc"] = (header, recs), header
            tierc = {r["test"]: r for r in recs}
            stages.append("tierc")
    else:
        col.note_absent("tierc-evidence", "no tier C evidence: every registered campaign is `not run`")
    archive_commits = {json.loads(p.read_text()).get("archive_commit") for p in found.get("ozstar", [])}
    out["campaigns"] = check_campaigns(col, fz, repo, results_sha, results_ref, tierc, seed_source, archive_commits)
    # the lock file (B2)
    lock = fz.cfg.get("lock") or {}
    if lock.get("file"):
        data = show(repo, fz.sha, lock["file"])
        if data is None or sha256(data) != lock.get("file_sha256"):
            col.refuse(Refusal.LOCK_FILE_MISMATCH, "global", lock["file"], "the lock file at vr1-freeze is not the one frozen in freeze.yml")
    else:
        col.note_absent("lock-file", "freeze.yml names no lock file (V12 not merged)")
    # the external-environment locks: every requirements-ext-*.txt at vr1-freeze against lock.ext, both ways (an unrecorded file is a mismatch too)
    if lock.get("ext") is not None:
        at_freeze = {}
        for path in git(repo, "ls-tree", "--name-only", fz.sha).decode().split("\n"):
            m = re.fullmatch(r"requirements-ext-(.+)\.txt", path)
            if m:
                at_freeze[m.group(1)] = sha256(show(repo, fz.sha, path))
        for env in sorted(set(at_freeze) | set(lock["ext"])):
            if at_freeze.get(env) != lock["ext"].get(env):
                col.refuse(Refusal.LOCK_FILE_MISMATCH, "global", f"requirements-ext-{env}.txt", "the external-environment lock at vr1-freeze is not the one frozen in freeze.yml")
    if rehearsal:
        col.note_absent("run-records", "rehearsal: the `gh api` run records of the stages were not required (run-unfetchable not checked)")
    out["runs"], out["reruns"], out["ozstar"], out["virgil_ci"] = check_runs(col, fz, found, results_sha, set(stages) if not rehearsal else set())
    for t in attribute_missing(fz, ((tests.get("tag") or {}).get("missing") or []))[1]:
        col.refuse(Refusal.MISSING_CHECK_UNATTRIBUTED, "tests", t, "no record, and the evidence at the freeze names no node for it: a node may be Verified without it")
    out["freeze_diff"] = run_freeze_diff(repo, fz, col)
    check_generated(col, fz, found)
    wc = found.get("wheel_check")
    if wc:
        text = pathlib.Path(wc).read_text()
        differing = []
        m = re.search(r"^differing: (\[.*\])$", text, re.M)
        if m:
            differing = sorted(yaml.safe_load(m[1]))
        out["wheel"] = {"version": (fz.cfg.get("wheel") or {}).get("version"), "identical_to_tag": text.strip().endswith("identical"), "differing_files": differing}
    else:
        out["wheel"] = None
        col.require("wheel", "V12: no wheel_check.txt among the artefacts")
    if "trust/node_kinds.json" not in fz.raw:
        col.require("node_kinds", "V20: no trust/node_kinds.json at vr1-freeze (every kind would be `unsorted`)")
    for key, what, why in (("sweep", "sweep", "V05: no sweep.json among the artefacts"), ("coverage", "coverage", "V06: no coverage_summary.json among the artefacts")):
        if key not in found:
            col.require(what, why)
        else:
            out.setdefault("artefacts", {})[what] = sha256(pathlib.Path(found[key]).read_bytes())
    if "trust/node_resolution.yml" not in fz.raw:
        col.note_absent("node_resolution", "no trust/node_resolution.yml at vr1-freeze (V10): no PIN rows")
    if "trust/excluded.yml" not in fz.raw:
        col.note_absent("excluded", "no trust/excluded.yml at vr1-freeze (V10)")
    col.note_absent("external_equivalents", "V22 table: not an input of this version")
    for key in ("sweep", "coverage"):
        if key in found:
            loaded[key] = read_v05_v06(col, key, found[key], seed_source)
    col.note_absent("power", "power evidence: not an input of this version")
    if fz.cfg.get("survivors") is None:
        col.note_absent("survivors", "freeze.yml carries no survivors table (V07)")
    col.finish()
    out.update(refusals=col.refusals, absent=col.absent, tests=tests, tree_digest=digests, shard_hashes=sorted(h for h in shard_hashes if h),
               inputs=dict(sorted(fz.blobs.items())), headers={k: {"lock_hash": h.get("lock_hash"), "vlti_sha": h.get("vlti_sha")} for k, h in headers.items()})
    return out, loaded


# ------------------------------------------------------------------------------------------------------ readout

EXTERNAL = trust.EXTERNAL
SEEN_ROOT_ALIAS = {"frap": "frank"}
EVIDENCE_KIND_OF = {"structure": "structure", "transform": "from the definition", "formula": "cited formula", "procedure": "procedure"}
REASONS = {
    "verified": lambda n, c: "",
    "relies": lambda n, c: "relies on " + ", ".join(sorted(b["id"] for b in n["because"] if b["status"] != "ok")),
    "relies-unverified": lambda n, c: "relies on " + ", ".join(sorted(b["id"] for b in n["because"] if b["status"] != "ok")),
    "bug": lambda n, c: "known bug: " + ", ".join(sorted(n["findings"])),
    "partly": lambda n, c: f"needs {n['need']} independent roots, has {len(n['strong'])}",
    "convention": lambda n, c: "unconfirmed: " + ", ".join(n["unconfirmed"]),
    "failing": lambda n, c: "failing checks: " + ", ".join(sorted(k["test"] for k in n["checks"] if k["outcome"] in trust.BAD)),
    "unchecked": lambda n, c: "no independent check",
}


def load_model(fz, recs_by_ref, virgil_repo, ref_label):
    """trust.build over the records of one run (a list of header+records pairs, later ones superseding earlier ones, S6)."""
    graph, ledger = fz.yaml("trust/graph.yml"), fz.yaml("trust/ledger.yml")
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        superseded = set()
        for i, (header, records) in enumerate(reversed(recs_by_ref)):
            keep = [r for r in records if r["test"] not in superseded]
            superseded |= {r["test"] for r in records}
            p = pathlib.Path(tmp) / f"ev{i}.jsonl"
            p.write_text("\n".join(json.dumps(x, sort_keys=True) for x in [header] + keep) + "\n")
            paths.append(str(p))
        golden = trust.load_golden(fz.tmpfile(tmp, "trust/golden.yml"))
        runs, records = trust.load_evidence(paths, strict=False, virgil=None)
        model = trust.build(graph, ledger, records, runs, virgil=virgil_repo if virgil_repo and pathlib.Path(virgil_repo).is_dir() else None, golden=golden)
    by_test = {r["test"]: r for r in records}
    return model, by_test, ledger


def root_counts(root, seen_raw, assume_seen=False):
    """S2: a root counts only if it ran. A root with no package (mathematics, literature, statistics, golden, ...) cannot be
    seen or unseen and counts as declared; a package root counts only if ``roots_seen`` shows it (null = unknown = not seen).
    ``assume_seen`` gives the label the declared roots would have earned."""
    if assume_seen or root not in fields.ROOT_MODULES:
        return True
    return seen_raw is not None and fields.root_is_seen(root, seen_raw)


def corroborated(strong, seen_raw, assume_seen=False):
    counted = [r for r in strong if root_counts(r, seen_raw, assume_seen)]
    return any(r in EXTERNAL for r in counted) or len(counted) >= 2


def evidence_kind(corroborated_, sorted_as):
    """PLAN section 2: corroborated (other people's code that ran, or two kinds of root); else by the script's sort."""
    return "corroborated" if corroborated_ else EVIDENCE_KIND_OF.get(sorted_as, "unsorted")


def node_row(n, by_test, kinds, ledger_by_id, missing_ids, evidence_commit, changed_ok):
    checks = n["checks"]
    recs = [by_test[c["test"]] for c in checks if c["test"] in by_test]
    skipped = [r for r in recs if r["outcome"] == "skipped"]
    xfailed = [r for r in recs if r["outcome"] == "xfailed" and r.get("kind", "check") == "check"]
    seen_lists = [r.get("roots_seen") for r in recs]
    seen_raw = None if not recs or any(s is None for s in seen_lists) else sorted({x for s in seen_lists for x in s})
    roots_seen = None if seen_raw is None else sorted({SEEN_ROOT_ALIAS.get(x, x) for x in seen_raw})
    roots_declared = sorted({x for r in recs for x in r.get("roots", [])})
    unlisted_skip = [r for r in skipped if not r.get("_allowed_skip")]
    not_run = bool(unlisted_skip) or bool(missing_ids)
    decisions = [ledger_by_id.get(f, {}).get("decision") for f in n["findings"] if f in ledger_by_id]
    undecided = n["verdict"] == "bug" and not (decisions and all(decisions))
    state = final_state(n["verdict"], undecided=undecided, not_run=not_run)
    unseen = sorted(s for s in n["strong"] if not root_counts(s, seen_raw))
    is_corr = corroborated(n["strong"], seen_raw)
    lost = state == STATE["verified"] and corroborated(n["strong"], seen_raw, assume_seen=True) and not is_corr
    sorted_as = (kinds.get(n["id"]) or {}).get("kind")
    row = {
        "id": n["id"], "layer": n["layer"], "state": state, "roots_declared": roots_declared, "roots_seen": roots_seen,
        "roots_unseen": unseen, "skipped_checks": len(skipped), "xfailed_checks": len(xfailed), "missing_checks": sorted(missing_ids),
        "reasons": REASONS.get(n["verdict"], lambda n, c: "")(n, checks) + (f"; {len(unlisted_skip)} check(s) skipped outside the allow-list" if unlisted_skip else "")
        + (f"; {len(missing_ids)} check(s) not collected" if missing_ids else ""),
        "kind": evidence_kind(is_corr, sorted_as) if state == STATE["verified"] else None,
        "corroboration_lost": lost,
        "sorted_as": sorted_as or "unsorted",
        "coverage": None, "sweep": None, "power": None,
        "evidence_commit": evidence_commit, "changed": n["changed"],
    }
    return row


def resolve_state_counts(rows):
    return dict(sorted(collections.Counter(r["state"] for r in rows if r["evidence_commit"] == "TAG").items()))


def attribute_missing(fz, missing):
    """Which node a missing check belonged to, from the committed evidence at the freeze. Returns ({node: [ids]}, [unattributed ids])."""
    objects_of = {}
    for line in (fz.raw.get("trust/evidence/latest.jsonl") or b"").decode().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("record") == "test":
                objects_of[rec["test"]] = rec.get("objects", [])
    by_node, unattributed = collections.defaultdict(list), []
    for t in missing:
        objs = objects_of.get(t)
        if not objs:
            unattributed.append(t)
        for o in objs or []:
            by_node[o].append(t)
    return by_node, unattributed


def build_record(collected, loaded, repo, virgil_repo):
    fz = loaded["fz"]
    tag_pair = loaded["tag"]
    if tag_pair is None:
        raise ValueError("no usable evidence at TAG")
    tierc_pair = loaded["tierc"]
    refused_scopes = {r["scope"] for r in collected["refusals"]}
    use_tierc = tierc_pair is not None and "tierc" not in refused_scopes
    campaign_rows = collected["campaigns"]
    tierc_records = list(tierc_pair[1]) if use_tierc else []
    drop = {c["tier_c"]["test"] for c in campaign_rows if c["state"] == "refused"}
    tierc_records = [r for r in tierc_records if r["test"] not in drop]
    allow_rows = check_skips_rows_cache(fz)
    for header, recs in [tag_pair] + ([(tierc_pair[0], tierc_records)] if use_tierc else []):
        for r in recs:
            r["_allowed_skip"] = r.get("outcome") != "skipped" or any(check_skips.covers(row, r) for row in allow_rows)
    sequence = [tag_pair] + ([(tierc_pair[0], tierc_records)] if use_tierc else [])
    model, by_test, ledger = load_model(fz, sequence, virgil_repo, "tag")
    ledger_by_id = {e["id"]: e for e in ledger}
    kinds_blob = json.loads(fz.raw["trust/node_kinds.json"]) if "trust/node_kinds.json" in fz.raw else {"nodes": {}}
    kinds = kinds_blob.get("nodes", {})
    missing = ((collected.get("tests") or {}).get("tag") or {}).get("missing", [])
    missing_by_node, unattributed = attribute_missing(fz, missing)  # unattributed ids were refused in collect (MISSING_CHECK_UNATTRIBUTED)
    rows = [node_row(model["nodes"][k], by_test, kinds, ledger_by_id, missing_by_node.get(k, []), "TAG", True) for k in sorted(model["nodes"])]
    sweep = sweep_block(loaded.get("sweep"))
    for r in rows:  # V05 and V06: printed as found, never turned into a state (N14)
        r["sweep"], r["coverage"] = node_sweep(sweep, r["id"]), node_coverage(loaded.get("coverage"), r["id"])
    # S10: a PIN row only for a node whose source is absent at TAG (node_resolution), computed from the PIN evidence
    resolution = fz.yaml("trust/node_resolution.yml") or {}
    pin_ids = sorted(k for k, v in resolution.items() if v == "pin" and k in model["nodes"])
    if pin_ids and loaded["pin"] is not None and "pin" not in refused_scopes:
        for r in loaded["pin"][1]:
            r["_allowed_skip"] = r.get("outcome") != "skipped" or any(check_skips.covers(row, r) for row in allow_rows)
        pmodel, pby, _ = load_model(fz, [loaded["pin"]], None, "pin")
        for pid in pin_ids:
            prow = node_row(pmodel["nodes"][pid], pby, kinds, ledger_by_id, [], "PIN", True)
            prow["state"] = f"{NOT_IN_TAG} ({prow['state']})"
            rows = [prow if r["id"] == pid else r for r in rows]
    gates = {g["name"]: g for g in (fz.cfg.get("ci") or {}).get("gates", [])}
    pipelines = []
    for p in sorted(model["pipelines"], key=lambda p: p["id"]):
        g = gates.get(p["id"])
        st = pipeline_state(p["status"], g, p["unverified"])
        pipelines.append({"id": p["id"], "state": st, "gate_commit": (g or {}).get("commit"),
                          "reason": (f"failing checks: {', '.join(p['failing_checks'])}" if p["status"] == "failing" else
                                     f"gate {g.get('name')} failed at {g.get('commit')}" if g and g.get("outcome") == "failed" else
                                     f"unverified steps: {', '.join(sorted(p['unverified']))}" if p["unverified"] else "")})
    nk = collections.Counter((kinds.get(r["id"]) or {}).get("kind") for r in rows if r["evidence_commit"] == "TAG")
    corroborated = sum(1 for r in rows if r["kind"] == "corroborated" and (kinds.get(r["id"]) or {}).get("kind") == "formula")
    kinds_out = {"structure": nk.get("structure", 0),
                 "formula": {"matched": corroborated, "cited": None, "neither": None},
                 "transform": {"driven": None, "listed": nk.get("transform", 0)}, "procedure": nk.get("procedure", 0)}
    pub_lines = (fz.raw.get("trust/public_callables_tag.txt") or b"").decode().splitlines()
    public = sum(1 for x in pub_lines if x.strip() and not x.startswith("#")) if "trust/public_callables_tag.txt" in fz.raw else None
    excluded = len((fz.yaml("trust/excluded.yml") or {}).get("excluded", [])) if "trust/excluded.yml" in fz.raw else None
    tag_rows = [r for r in rows if r["evidence_commit"] == "TAG"]
    all_tag_records = list(by_test.values())
    skipped_roots = check_skips.only_skipped_roots([r for r in all_tag_records if r.get("_source", "ours") == "ours"])
    counts = {"public_callables": public, "nodes": len(rows), "excluded": excluded, "by_state": resolve_state_counts(rows),
              "verified_with_skips": sum(1 for r in tag_rows if r["state"] == STATE["verified"] and r["skipped_checks"]),
              "only_skipped_roots": sorted(f"{n}: {', '.join(rts)}" for n, rts in skipped_roots.items()),
              "corroboration_lost": [{"id": r["id"], "roots_declared": r["roots_declared"], "roots_seen": r["roots_seen"], "roots_unseen": r["roots_unseen"]}
                                     for r in tag_rows if r["corroboration_lost"]],
              "not_applicable": {k: sum(1 for r in tag_rows if r[k] is None) for k in ("coverage", "sweep", "power")}}
    prefreeze = fz.yaml(PREFREEZE_YML) or []
    tag_header = tag_pair[0]
    meta = {
        "record": RECORD, "complete": not collected["refusals"], "freeze_sha": fz.sha, "results_sha": collected["results_sha"],
        "tag_sha": fz.tag, "pin_sha": fz.pin, "base_sha": fz.base, "vlti_sha": tag_header.get("vlti_sha"), "seed_source": collected["seed_source"],
        "virgil_tree_digest": {"tag": collected["tree_digest"].get("tag"), "pin": collected["tree_digest"].get("pin")},
        "lock": {"file_sha256": (fz.cfg.get("lock") or {}).get("file_sha256"), "ext": (fz.cfg.get("lock") or {}).get("ext"),
                 "env": {{"tag": "suite-tag", "pin": "suite-pin"}.get(k, k): v["lock_hash"] for k, v in sorted(collected["headers"].items())}},
        "shard_hashes": collected["shard_hashes"], "inputs": collected["inputs"],
        "tests": {ref: {"expected": t["expected"], "seen": t["seen"], "missing": t["missing"]} | ({"unattributed": unattributed} if ref == "tag" else {})
                  for ref, t in sorted(collected["tests"].items())},
        "runs": collected["runs"], "ozstar": collected["ozstar"],
        "gates_carried": [{"name": g["name"], "commit": g.get("commit"), "date": g.get("date")} for g in sorted(gates.values(), key=lambda g: g["name"])],
        "virgil_ci": collected["virgil_ci"] or None, "wheel": collected["wheel"], "freeze_diff": collected["freeze_diff"],
        "platform": PLATFORM, "absent": collected["absent"],
        "artefacts": collected.get("artefacts", {}),
        "readout": {"rehearsal": collected["rehearsal"], "commit": _readout_commit(), "script_sha256": sha256(pathlib.Path(__file__).read_bytes())},
    }
    record = {
        "meta": meta, "counts": counts,
        "honesty": {"prefreeze_changes": prefreeze, "reruns": collected["reruns"], "posthoc": [], "non_virgil_rulings": [],
                    "triage": "rulings and post-hoc rows are in triage.json, never here (B7)",
                    "refused_artefacts": collected["refusals"], "audit_debts": {"vv_328_ids": (fz.cfg.get("ci") or {}).get("issue_328_ids")}},
        "nodes": rows, "sweep": sweep, "coverage": coverage_block(loaded.get("coverage")), "pipelines": pipelines, "campaigns": campaign_rows, "kinds": kinds_out,
        "survivors": fz.cfg.get("survivors") or [],
    }
    return record


def _readout_commit():
    try:
        return git(ROOT, "rev-parse", "HEAD").decode().strip()
    except (GitError, OSError):
        return None


TRIAGE_COUNT = ("<!-- triage:count -->", "<!-- /triage:count -->")
TRIAGE_SECTION = ("<!-- triage:section -->", "<!-- /triage:section -->")


def git_blob_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 (a git object id, not a security hash)


def apply_triage(page, triage_bytes):
    """B7/N15: put the rulings of triage.json into the two marked places of vr1.md and nowhere else, naming the blob used."""
    triage = json.loads(triage_bytes)
    n = sum(1 for t in triage if t.get("red_to_not_red"))
    blob = git_blob_sha1(triage_bytes)
    rows = [f"- `{t.get('node')}`: ledger {t.get('ledger')}, second reader {t.get('second_reader')}" + (" (red to not red)" if t.get("red_to_not_red") else "")
            for t in sorted(triage, key=lambda t: str(t.get("node")))]
    section = "\n".join([f"From `triage.json` (git blob `{blob}`); `record.json` is unchanged by it.", ""] + (rows or ["No rulings."]))
    for (a, b), new in ((TRIAGE_COUNT, f"`{n}`"), (TRIAGE_SECTION, "\n" + section + "\n")):
        if page.count(a) != 1 or page.count(b) != 1:
            raise ValueError(f"the page has no unique {a} ... {b} region")
        head, rest = page.split(a)
        _, tail = rest.split(b)
        page = head + a + new + b + tail
    return page


def page_one(record):
    """Fixed sentences of PACKAGES.md V11, numbers filled in. Unknown numbers are stated as unknown, never invented."""
    m, c, h = record["meta"], record["counts"], record["honesty"]
    ci = (m.get("virgil_ci") or {}).get("tag") or {}
    lock = (m["lock"]["env"].get("suite-tag") or m["lock"]["env"].get("tag") or "unknown")[:12]
    n_changed = (m.get("freeze_diff") or {}).get("listed")
    rulings = f"{TRIAGE_COUNT[0]}not yet counted: triage has not run{TRIAGE_COUNT[1]}"
    debts = len((h["audit_debts"] or {}).get("vv_328_ids") or []) if (h["audit_debts"] or {}).get("vv_328_ids") is not None else "an unknown number of"
    return (f"This record describes virgil 0.4.2 (`{m['tag_sha']}`). virgil's own test suite was `{ci.get('conclusion', 'not recorded')}` at that commit. "
            f"Every check ran in float64 on Linux, on CPUs, under Python 3.12, with the dependency versions in lock `{lock}`; virgil's default precision is float32. "
            f"Of `{c['public_callables'] if c['public_callables'] is not None else 'an unknown number of'}` public callables, `{c['nodes']}` are in the graph and "
            f"`{c['excluded'] if c['excluded'] is not None else 'an unknown number of'}` are excluded by name. No real-data pipeline is validated in this record. "
            f"`{n_changed if n_changed is not None else 'an unknown number of'}` existing comparisons were changed between `{m['base_sha']}` and the freeze, listed below. "
            f"`{len(h['reruns'])}` jobs were rerun. {rulings} rulings turned a red result into something else, each listed with its second reader. "
            f"`{debts}` audit findings remain open.")


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def seed_sweep_section(record):
    sw = record.get("sweep")
    lines = ["", "## Seed sweep", ""]
    if sw is None:
        return lines + ["Not available in this record (no sweep.json)."]
    s = sw["summary"]
    lines += [f"`{s['tests']}` swept tests, `{s['locked']}` locked (read a recorded reference value, not swept), `{s['flagged']}` flagged; "
              f"`{s['stage2_tests']}` got the second stage; `{s['unreached']}` saw no seed replaced and are not counted; `{s['unclassified']}` unclassified. "
              f"Seed source `{s['source']}`, offsets `{len(s['offsets'])}`. A flag is a rule of `design/seed_sweep.yml`, not a judgement.", ""]
    lines += ["| Test | Class | Stage 1 failures | Stage 2 failures | Pass fraction (95% CI) | Flagged |", "|---|---|---|---|---|---|"]
    for t in sw["tests"]:
        cls = t["class"] + (f"({t['alpha']})" if t["alpha"] is not None else "")
        ci = "n/a" if t["ci"] is None else f"{_pct(t['pass_fraction'])} ({_pct(t['ci'][0])} to {_pct(t['ci'][1])})"
        st2 = f"{t['stage2']['failures']} of {t['stage2']['offsets']}" if t["stage2"]["offsets"] else "not run"
        flag = "FLAGGED: " + "; ".join(t["reasons"]) if t["flagged"] else "no"
        lines.append(f"| `{t['id']}` | {cls} | {t['stage1']['failures']} of {t['stage1']['offsets']} | {st2} | {ci} | {flag} |")
    return lines + [""]


def coverage_section(record):
    cv = record.get("coverage")
    lines = ["", "## Node coverage by own checks", ""]
    if cv is None:
        return lines + ["Not available in this record (no coverage_summary.json)."]
    c = cv["counts"]
    lines += [f"Caveat: {cv['caveat']}", "",
              f"`{c['resolved']}` of `{c['nodes']}` nodes resolve to a def or class; unresolved: {', '.join(f'`{u}`' for u in cv['unresolved']) or 'none'}. "
              "The fraction is of the node's own statements run by passing checks that validate it. No threshold, no verdict.", "",
              "| Node | Fraction | Lines executed | Checks | Unexecuted ranges |", "|---|---|---|---|---|"]
    for n in record["nodes"]:
        r = n["coverage"]
        if r is None:
            continue
        rng = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in r["unexecuted_ranges"]) or "none"
        lines.append(f"| `{n['id']}` | {_pct(r['fraction'])} | {r['executed_by_own_checks']} of {r['lines']} | {r['checks']} | {rng} |")
    return lines + [""]


def render_page(record):
    m, c = record["meta"], record["counts"]
    lines = ["# VR-1: validation release record for virgil 0.4.2", "", page_one(record), ""]
    if not m["complete"]:
        lines += ["**This record is incomplete: the readout refused the artefacts listed under Refusals.**", ""]
    lines += ["## States", "", "| State | Nodes |", "|---|---|"] + [f"| {k} | {v} |" for k, v in c["by_state"].items()]
    lines += ["", f"Verified nodes with a skipped check: {c['verified_with_skips']}. Nodes whose only check of a root is skipped: {len(c['only_skipped_roots'])}.", ""]
    lines += ["## Campaigns", "", "| Campaign | State | Tier C test | Outcome |", "|---|---|---|---|"]
    lines += [f"| {x['name']} | {x['state']} | {x['tier_c']['test']} | {x['tier_c']['outcome']} |" for x in record["campaigns"]]
    lines += ["", "## Pipelines", "", "| Pipeline | State |", "|---|---|"] + [f"| {p['id']} | {p['state']} |" for p in record["pipelines"]]
    lines += seed_sweep_section(record) + coverage_section(record)
    lines += ["", "## Changes to existing comparisons before the freeze", ""]
    lines += [f"- `{r.get('file')}` {r.get('hunk_header', '')}: {r.get('reason')} (second reader: {r.get('second_reader')})" for r in record["honesty"]["prefreeze_changes"]] or ["None."]
    lines += ["", "## Rulings", "", f"{TRIAGE_SECTION[0]}\nTriage has not run.\n{TRIAGE_SECTION[1]}"]
    lines += ["", "## Refusals", ""]
    lines += [f"- `{r['code']}` ({r['scope']}) {r['subject']}: {r['detail']}" for r in record["honesty"]["refused_artefacts"]] or ["None."]
    lines += ["", "## Not available in this record", ""] + [f"- {a['what']}: {a['why']}" for a in m["absent"]] + [""]
    return "\n".join(lines)


def render_tex(record):
    c, m = record["counts"], record["meta"]
    vals = {"vrNodes": c["nodes"], "vrPublicCallables": c["public_callables"], "vrExcluded": c["excluded"],
            "vrVerifiedWithSkips": c["verified_with_skips"], "vrTagSha": m["tag_sha"], "vrComplete": int(m["complete"])}
    vals |= {"vrState" + re.sub(r"[^A-Za-z]", "", k.title()): v for k, v in c["by_state"].items()}
    return "".join(f"\\newcommand{{\\{k}}}{{{'unknown' if v is None else v}}}\n" for k, v in sorted(vals.items()))


def cmd_collect(args):
    collected, _ = collect(args.repo, args.dirs, args.virgil_repo, args.freeze_ref, args.results_ref, args.rehearsal)
    text = dump_json(collected)
    if args.out:
        pathlib.Path(args.out).write_text(text)
    for r in collected["refusals"]:
        print(f"REFUSED {r['code']} [{r['scope']}] {r['subject']}: {r['detail']}", file=sys.stderr)
    print(f"collect: {len(collected['refusals'])} refusals, {len(collected['absent'])} absent inputs")
    return 1 if collected["refusals"] else 0


def cmd_readout(args):
    collected, loaded = collect(args.repo, args.dirs, args.virgil_repo, args.freeze_ref, args.results_ref, args.rehearsal)
    for r in collected["refusals"]:
        print(f"REFUSED {r['code']} [{r['scope']}] {r['subject']}: {r['detail']}", file=sys.stderr)
    if any(r["scope"] in FATAL_SCOPES for r in collected["refusals"]) or loaded["tag"] is None:
        print("readout: nothing written (a refusal at global or tag scope)", file=sys.stderr)
        return 1
    record = build_record(collected, loaded, args.repo, args.virgil_repo)
    out = pathlib.Path(args.out_dir)
    for path, text in ((out / "trust/releases/VR-1/record.json", dump_json(record)), (out / "docs/release/vr1.md", render_page(record)),
                       (out / "docs/release/trust_numbers.tex", render_tex(record))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print(f"readout: {record['counts']['nodes']} nodes, {len(collected['refusals'])} refusals, complete={record['meta']['complete']}")
    return 0 if record["meta"]["complete"] else 1


def cmd_triage_overlay(args):
    page = pathlib.Path(args.page)
    page.write_text(apply_triage(page.read_text(), pathlib.Path(args.triage).read_bytes()))
    print(f"triage-overlay: wrote the rulings into {page}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--repo", default=str(ROOT))
    m.add_argument("--virgil-repo", required=True)
    m.add_argument("--tag", required=True)
    m.add_argument("--pin", required=True)
    m.add_argument("--base", required=True)
    m.add_argument("--manifest-tag", required=True)
    m.add_argument("--manifest-pin", required=True)
    m.add_argument("--frozen-extras", help="YAML: campaigns, lock, argv, ci, results_allowed, survivors, vlti, sweep_count, wheel")
    m.add_argument("--out", default=str(ROOT / FREEZE_YML))
    for name in ("collect", "readout"):
        c = sub.add_parser(name)
        c.add_argument("dirs", nargs="+")
        c.add_argument("--repo", default=str(ROOT))
        c.add_argument("--virgil-repo", required=True)
        c.add_argument("--freeze-ref", default="vr1-freeze")
        c.add_argument("--results-ref", default="vr1-results")
        c.add_argument("--rehearsal", action="store_true", help="seed source is the string `rehearsal` (RH)")
        if name == "collect":
            c.add_argument("--out")
        else:
            c.add_argument("--out-dir", default=str(ROOT))
    t = sub.add_parser("triage-overlay", help="write triage.json's rulings into the two marked regions of vr1.md (never record.json)")
    t.add_argument("--page", default=str(ROOT / "docs/release/vr1.md"))
    t.add_argument("--triage", required=True)
    args = ap.parse_args(argv)
    try:
        return {"manifest": cmd_manifest, "collect": cmd_collect, "readout": cmd_readout, "triage-overlay": cmd_triage_overlay}[args.cmd](args)
    except GitError as e:
        print(f"validation_release: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
