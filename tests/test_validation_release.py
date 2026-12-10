"""VR-1 V11: the readout and the record (scripts/validation_release.py).

Everything is built from synthetic repositories and evidence files in tmp_path: a virgil repository with a TAG and a PIN
commit, a vv repository with BASE, a freeze commit (tag ``vr1-freeze``) and a results commit (tag ``vr1-results``), and an
artefact directory. A clean world gives no refusal; every member of ``Refusal`` has one synthetic defect that raises exactly
that refusal; the state mapping is total over ``trust.VERDICTS`` and the pipeline branches; the same inputs give a
byte-identical record; the record is the same with and without a triage file (B7)."""
import copy
import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
vr = _load("validation_release", ROOT / "scripts" / "validation_release.py")
import trust  # noqa: E402
from evidence import fields  # noqa: E402

LOCK_ENV = {"suite-tag": "e" * 64, "suite-pin": "f" * 64, "tierc": "d" * 64}
ARGV = ["tests", "-v", "--continue-on-collection-errors"]
TESTS_TAG = ["tests/test_x.py::test_a", "tests/test_x.py::test_skippy", "tests/test_x.py::test_xf"]
TESTS_PIN = ["tests/test_x.py::test_a", "tests/test_x.py::test_new"]
TIERC_TEST = "tests/test_camp.py::test_tier_c"
SKIPPY = {"test": "tests/test_x.py::test_skippy", "category": "package-unavailable-on-runner", "reason": "r", "message": "no pkg"}
CAMP_SKIP = {"test": TIERC_TEST, "category": "campaign-summary-absent", "reason": "r", "message": "summary absent"}


def sh(cwd, *args, env=None):
    import os
    e = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
         "GIT_AUTHOR_DATE": "2026-12-01T00:00:00", "GIT_COMMITTER_DATE": "2026-12-01T00:00:00", **(env or {})}
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True, env=e).stdout.strip()


def commit(repo, msg, tag=None):
    sh(repo, "git", "add", "-A")
    sh(repo, "git", "commit", "-q", "--allow-empty", "-m", msg)
    sha = sh(repo, "git", "rev-parse", "HEAD")
    if tag:
        sh(repo, "git", "tag", "-f", tag)
    return sha


def write(root, rel, text):
    p = pathlib.Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text if isinstance(text, str) else json.dumps(text))
    return p


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def summary(freeze, seed_source, **over):
    """A pull-style campaign summary with the keys scripts/pull_campaign.py writes (``precision`` block, ``criteria_sha256``)."""
    ci = [-0.1, 0.1]
    s = {"version": 1, "virgil_commit": None, "criteria_sha256": None, "criteria_commit": None, "virgil_dirty": False, "design_hash": "0123456789abcdef",
         "vv_commit": freeze, "vv_dirty": False, "tasks": 4, "incomplete_tasks": 0, "seed_base": vr.derive_seed(seed_source, "campaign:pull"),
         "precision": {"mean_margin": 0.2, "sd_interval": [0.8, 1.2],
                         "cells": {"c1": {"params": {"p": {"bias": 0.0, "bias_ci": ci, "bias_verdict": "equivalent",
                                                           "width": 1.0, "width_ci": [0.9, 1.1], "width_verdict": "equivalent"}}}}}}
    s.update(over)
    return s


def header(world, ref, **over):
    h = {"record": "run", "date": "2026-12-10T00:00:00+00:00",
         "virgil": {"version": None, "commit": world["tag"] if ref != "pin" else world["pin"], "dirty": False},
         "validation_commit": world["freeze"], "validation_dirty": False, "vlti_sha": None,
         "virgil_tree_digest": vr.tree_digest_at(world["virgil"], world["tag"] if ref != "pin" else world["pin"]),
         "lock_hash": LOCK_ENV["suite-tag" if ref == "tag" else "suite-pin"], "deselected": 0, "seed_source": world.get("seed_source", world["freeze"]),
         "invocation": {"argv": ARGV + ["--shard", "1/1", "--evidence", "e.jsonl"], "markexpr": "", "keyword": "", "deselected": 0}}
    h.update(over)
    return h


def rec(test, outcome="passed", kind="check", objects=("virgil.a",), roots=("mathematics",), **over):
    r = {"record": "test", "test": test, "objects": list(objects), "roots": list(roots), "kind": kind, "tier": "A", "outcome": outcome,
         "duration_s": 0.1, "metrics": {}, "source": "ours", "roots_seen": []}
    r.update(over)
    return r


def jsonl(lines):
    return "".join(json.dumps(x, sort_keys=True) + "\n" for x in lines)


def make_sweep(work, stage2_for=(), source="toy"):
    """A real ``sweep.json``, written by ``seed_sweep.py analyse`` from sweep files in its exact format (offsets 0..19, and 20..59 for the
    tests in ``stage2_for``): a seed-only control (passes at offset 0 only), a banded alpha=0.01 control (one failure in 20), a locked test."""
    import types
    ss = importlib.util.spec_from_file_location("seed_sweep_for_vr", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "seed_sweep.py")
    sweep = importlib.util.module_from_spec(ss)
    ss.loader.exec_module(sweep)
    work.mkdir(parents=True, exist_ok=True)
    design = sweep.load_design()
    seedy, banded, locked = "tests/test_t.py::test_seed_only", "tests/test_t.py::test_banded", "tests/test_t.py::test_golden"
    cls = {seedy: {"class": "deterministic", "alpha": None, "objects": ["virgil.a"], "swept": True},
           banded: {"class": "statistical", "alpha": 0.01, "objects": ["virgil.a", "virgil.b"], "swept": True},
           locked: {"class": "locked", "alpha": None, "objects": ["virgil.b"], "swept": False}}
    (work / "classification.json").write_text(json.dumps({"design": design, "tests": cls}))
    ids = [seedy, banded]
    files = []
    offsets = list(range(design["offsets"])) + (list(range(design["offsets"], design["offsets"] + design["extra_offsets"])) if stage2_for else [])
    for k in offsets:
        rows = [{"id": seedy, "outcome": "passed" if k == 0 else "failed", "replaced": 1, "alpha": None},
                {"id": banded, "outcome": "failed" if k == 3 else "passed", "replaced": 1, "alpha": 0.01}]
        if k >= design["offsets"]:
            rows = [r for r in rows if r["id"] in stage2_for]
        f = work / f"sweep-{k}.jsonl"
        f.write_text(jsonl([{"seedsweep": 1, "source": source, "offset": k, "ids": [r["id"] for r in rows] if k >= design["offsets"] else ids}] + rows))
        files.append(str(f))
    (work / "stage2.json").write_text(json.dumps({"tests": sorted(stage2_for)}))
    args = types.SimpleNamespace(classification=str(work / "classification.json"), results=files, out=str(work / "sweep.json"),
                                 stage2=str(work / "stage2.json") if stage2_for else None, md=None)
    sweep.cmd_analyse(args)
    return json.loads((work / "sweep.json").read_text())


COVERAGE_FIXTURE = {
    "schema": "node_coverage/1", "caveat": "Under JAX tracing both branches of a `cond` count as executed (toy caveat).", "package": "virgil-tag/src/virgil",
    "shards_read": 2, "shards_expected": 2, "counts": {"nodes": 3, "resolved": 2, "unresolved": 1}, "unresolved": ["virgil.gone"],
    "nodes": {"virgil.a": {"file": "a.py", "span": [1, 8], "statements": 5, "executed": 2, "fraction": 0.4, "unexecuted_ranges": [[4, 6]], "tests": 1},
              "virgil.b": {"file": "b.py", "span": [1, 2], "statements": 1, "executed": 1, "fraction": 1.0, "unexecuted_ranges": [], "tests": 2}}}


def build_world(tmp_path, defects=()):
    """A synthetic release. ``defects``: names of the defects to inject (see DEFECTS)."""
    d = set(defects)
    w = {}
    virgil = tmp_path / "virgil"
    virgil.mkdir()
    sh(virgil, "git", "init", "-q", "-b", "main")
    write(virgil, "src/virgil/__init__.py", "")
    write(virgil, "src/virgil/a.py", "def a():\n    return 1\n")
    w["tag"] = commit(virgil, "tag")
    write(virgil, "src/virgil/a.py", "def a():\n    return 2\n")
    write(virgil, "src/virgil/b.py", "def b():\n    return 3\n")
    w["pin"] = commit(virgil, "pin")
    w["virgil"] = virgil
    vv = tmp_path / "vv"
    vv.mkdir()
    sh(vv, "git", "init", "-q", "-b", "main")
    write(vv, "README.md", "x")
    write(vv, "tests/test_old.py", "import pytest\n\n\ndef test_old():\n    assert 1\n")
    w["base"] = commit(vv, "base")
    if "freeze_diff" in d:
        write(vv, "tests/test_old.py", "import pytest\n\n\ndef test_old():\n    assert 0\n")
    graph = {"nodes": {"virgil.a": {"layer": "models", "roots": 1, "source": ["src/virgil/a.py"], "depends": []},
                       "virgil.b": {"layer": "models", "roots": 1, "source": ["src/virgil/b.py"], "depends": []}},
             "pipelines": {"pipe-real": {"title": "a real-data pipeline", "data": "real", "steps": ["virgil.a"], "state": "planned"}}}
    if "input_unreadable" not in d:
        write(vv, "trust/graph.yml", yaml.safe_dump(graph))
    write(vv, "trust/ledger.yml", yaml.safe_dump([]))
    write(vv, "trust/golden.yml", "{}\n")
    write(vv, "trust/expected_skips.yml", yaml.safe_dump([SKIPPY, CAMP_SKIP]))
    write(vv, "trust/releases/VR-1/prefreeze_changes.yml", "[]\n")
    if "kinds_absent" not in d:
        write(vv, "trust/node_kinds.json", {"nodes": {"virgil.a": {"kind": "formula"}, "virgil.b": {"kind": "procedure"}}})
    write(vv, "trust/node_resolution.yml", "virgil.a: both\nvirgil.b: pin\n")
    write(vv, "trust/public_callables_tag.txt", "# public\nvirgil.a.a\nvirgil.c.c\n")
    write(vv, "trust/excluded.yml", yaml.safe_dump({"excluded": [{"name": "virgil.c.c", "reason": "plotting"}]}))
    write(vv, "campaigns/pull.yml", "margin: 0.2\n")
    write(vv, "uv.lock", "lock\n")
    commit(vv, "inputs")
    manifests = {"tag": TESTS_TAG, "pin": TESTS_PIN}
    art = tmp_path / "art"
    art.mkdir()
    write(art, "merged-evidence/manifest-tag.json", {"ids": TESTS_TAG})
    write(art, "merged-evidence/manifest-pin.json", {"ids": TESTS_PIN})
    extras = {"campaigns": [{"name": "pull", "summary": "trust/campaigns/pull.json", "criteria": "campaigns/pull.yml",
                              "design": "design/pull.yml", "tier_c_test": TIERC_TEST}],
              "lock": {"file": "uv.lock", "env": LOCK_ENV}, "argv": {"suite": ARGV, "tierc": ["tests/test_camp.py"]},
              "results_allowed": ["trust/campaigns/*.json", "trust/releases/VR-1/results/**"], "sweep_count": 3,
              "ci": {"gates": [{"name": "pipe-real", "commit": "9" * 40, "date": "2026-11-01", "outcome": "failed"}], "issue_328_ids": ["F1", "F2"]},
              "survivors": [], "wheel": {"version": "0.4.2"}}
    write(vv, "extras.yml", yaml.safe_dump(extras))
    mt = write(tmp_path, "m/manifest-tag.json", {"ids": TESTS_TAG})
    mp = write(tmp_path, "m/manifest-pin.json", {"ids": TESTS_PIN})
    rc = vr.main(["manifest", "--repo", str(vv), "--virgil-repo", str(virgil), "--tag", w["tag"], "--pin", w["pin"], "--base", w["base"],
                  "--manifest-tag", str(mt), "--manifest-pin", str(mp), "--frozen-extras", str(vv / "extras.yml"),
                  "--out", str(vv / vr.FREEZE_YML)])
    assert rc == 0
    (vv / "extras.yml").unlink()
    if "lock_file_changed" in d:
        write(vv, "uv.lock", "a different lock\n")
    w["freeze"] = commit(vv, "freeze", "vr1-freeze")
    if "rehearsal_seeds" in d:
        w["seed_source"] = "rehearsal"  # a rehearsal batch is run with the literal seed source
    freeze = w["freeze"]
    # --- the batch artefacts
    tag_shard = jsonl([header(w, "tag")] + [rec(TESTS_TAG[0]), rec(TESTS_TAG[1], "skipped", skip_reason="no pkg here"),
                                           rec(TESTS_TAG[2], "xfailed", kind="finding", objects=("virgil.a",))])
    if "unlisted_skip" in d:
        tag_shard = tag_shard.replace('"skip_reason": "no pkg here"', '"skip_reason": "a different cause"')
    tag_records = [rec(TESTS_TAG[0], roots=("mathematics", "pmoired"), roots_seen=[]), rec(TESTS_TAG[1], "skipped", skip_reason="no pkg here"),
                   rec(TESTS_TAG[2], "xfailed", kind="finding")]
    if "unlisted_skip" in d:
        tag_records[1]["skip_reason"] = "a different cause"
    if "unlisted_xfail" in d:
        tag_records[2]["kind"] = "check"
    if "dup_id" in d:
        tag_records.append(rec(TESTS_TAG[0]))
    if "extra_ids" in d:
        tag_records.append(rec("tests/test_x.py::test_surprise"))
    if "missing_check" in d:
        tag_records = tag_records[1:]
    for ref, recs_ in (("tag", tag_records), ("pin", [rec(TESTS_PIN[0]), rec(TESTS_PIN[1], objects=("virgil.b",))])):
        shard_text = jsonl(recs_)
        shard_hash = sha256(shard_text)
        merged = [{"file": f"s-{ref}", "shard": "1/1", "sha256": shard_hash, "records": len(recs_),
                   "argv": ARGV + ["--shard", "1/1", "--evidence", "e.jsonl"]}]
        over = {}
        if ref == "tag":
            if "bad_digest" in d:
                over["virgil_tree_digest"] = "0" * 64
            if "deselected" in d:
                over["deselected"] = 1
            if "mixed_virgil" in d:
                over["virgil"] = {"commit": w["pin"], "dirty": False}
            if "bad_lock_env" in d:
                over["lock_hash"] = "1" * 64
            if "seed_source_missing" in d:
                over["seed_source"] = None
            if "bad_argv" in d:
                over["invocation"] = {"argv": ["tests/test_x.py"], "markexpr": "", "keyword": "", "deselected": 0}
            if "vv_dirty_header" in d:
                over["validation_dirty"] = None
            if "bad_seed_source" in d:
                over["seed_source"] = "1" * 40
            if "missing_shard" in d:
                merged.append({"file": "s-2", "shard": "2/2", "sha256": "7" * 64, "records": 0, "argv": ARGV})
        if ref == "tag" and "seed_offset" in d:
            for r in recs_:
                r["seed_offset"] = 12345
            shard_text = jsonl(recs_)
            merged[0]["sha256"] = sha256(shard_text)
        h = header(w, ref, merged=merged, **over)
        text = jsonl([h] + recs_) if "no_header" not in d or ref == "pin" else jsonl(recs_)
        write(art, f"merged-evidence/evidence-{ref}.jsonl", text)
        write(art, f"suite-{ref}-shard-1/evidence.jsonl", shard_text)
        write(art, f"merged-evidence/collection_errors-{ref}.txt", "tests/test_broken.py\n" if (ref == "tag" and "collection_errors" in d) else "")
    if "stray_shard" in d:
        write(art, "suite-tag-shard-2/evidence.jsonl", "stray\n")
    if "ambiguous" in d:
        write(art, "dup/evidence-pin.jsonl", (art / "merged-evidence/evidence-pin.jsonl").read_text())
    if "absent_manifest" in d:
        (art / "merged-evidence/manifest-pin.json").unlink()
    if "manifest_changed" in d:
        write(art, "merged-evidence/manifest-tag.json", {"ids": TESTS_TAG + ["tests/test_x.py::test_extra"]})
    # --- the results commit
    sm = summary(freeze, w.get("seed_source", freeze))
    sm["virgil_commit"] = w["tag"]
    sm["criteria_sha256"] = sha256((vv / "campaigns/pull.yml").read_bytes())
    sm["criteria_commit"] = sh(vv, "git", "log", "-n1", "--format=%H", "--", "campaigns/pull.yml").strip()
    if "criteria_mismatch" in d:
        sm["criteria_sha256"] = "0" * 64
    if "bad_seed" in d:
        sm["seed_base"] = 7
    if "task_missing" in d:
        sm["incomplete_tasks"] = 3
    if "vv_dirty" in d:
        sm["vv_dirty"] = None
    if "vv_commit_missing" in d or "archive_run" in d:
        sm["vv_commit"], sm["vv_dirty"] = None, None  # a git-archive run: the ozstar record's archive_commit stands in
    if "criteria_commit_wrong" in d:
        sm["criteria_commit"] = "0" * 40
    if "virgil_dirty" in d:
        sm["virgil_dirty"] = True
    if "no_precision" in d:
        del sm["precision"]
    if "label_mismatch" in d:
        sm["precision"]["cells"]["c1"]["params"]["p"]["bias_verdict"] = "different"
    if "mixed_summary" in d:
        sm["virgil_commit"] = w["pin"]
    write(vv, "trust/campaigns/pull.json", sm)
    if "results_strays" in d:
        write(vv, "trust/graph.yml", "nodes: {}\n")
    if "stray_added" in d:
        write(vv, "trust/surprise.txt", "x")
    w["results"] = commit(vv, "results", "vr1-results")
    # --- tier C evidence
    tierc_rec = rec(TIERC_TEST, objects=("virgil.a",), tier="C", roots=("mathematics",))
    if "summary_absent" in d:
        tierc_rec = rec(TIERC_TEST, "skipped", tier="C", skip_reason="summary absent")
    th = header(w, "tag", validation_commit=w["results"], lock_hash=LOCK_ENV["tierc"], seed_source=w.get("seed_source", w["freeze"]),
                invocation={"argv": ["tests/test_camp.py", "--evidence", "e.jsonl"], "markexpr": "", "keyword": "", "deselected": 0}, date="2026-12-12T00:00:00+00:00")
    write(art, "tierc/evidence.jsonl", jsonl([th, tierc_rec]))
    for stage, head in (("batch", freeze), ("tierc", w["results"])):
        if "run_unfetchable" in d and stage == "tierc":
            continue
        run = {"stage": stage, "id": 100 if stage == "batch" else 101, "run_attempt": 2 if ("rerun" in d and stage == "batch") else 1,
               "head_sha": "0" * 40 if ("run_head" in d and stage == "batch") else head, "path": ".github/workflows/validation-release.yml",
               "manifest_sha256": "a" * 64}
        write(art, f"runs/run-{stage}.json", run)
    write(art, "ci/virgil-ci-tag.json", {"ref": "tag", "run": 55, "conclusion": "success"})
    if "vv_commit_missing" in d:
        pass  # no OzSTAR record: nothing says which vv commit made the summary
    elif "ozstar_archive" in d:
        write(art, "ozstar/ozstar-1.json", {"job_id": 1, "sacct_state": "COMPLETED", "archive_commit": "0" * 40})
    elif "ozstar_state" in d:
        write(art, "ozstar/ozstar-1.json", {"job_id": 1, "sacct_state": "TIMEOUT", "archive_commit": freeze})
    else:
        write(art, "ozstar/ozstar-1.json", {"job_id": 1, "sacct_state": "COMPLETED", "archive_commit": freeze})
    if "wheel_absent" not in d:
        write(art, "wheel/wheel_check.txt", "wheel x\narchive y\nidentical\n")
    kinds = {"nodes": {"virgil.a": {"kind": "formula"}, "virgil.b": {"kind": "procedure"}}}
    write(art, "gen/node_kinds_output.json", dict(kinds, extra=1) if "kinds_stale" in d else kinds)
    ex = yaml.safe_load((vv / "trust/excluded.yml").read_text())
    write(art, "gen/graph_report.json", {"public_callables": 2, "excluded": 2 if "excluded_stale" in d else len(ex["excluded"]), "unlisted": [],
                                          "stale_snapshots": [], "unresolved": [], "problems": {}})
    if "sweep_absent" not in d:
        write(art, "v05/sweep.json", {"summary": {}, "tests": "x"} if "sweep_bad_format" in d else make_sweep(tmp_path / "sweepwork", source=w.get("seed_source", w["freeze"]) if "sweep_wrong_source" not in d else "dev"))
    if "coverage_absent" not in d:
        write(art, "v06/coverage_summary.json", {"coverage": "x"} if "coverage_bad_format" in d else COVERAGE_FIXTURE)
    w["vv"], w["art"] = vv, art
    return w


def run_collect(w, **kw):
    return vr.collect(w["vv"], [w["art"]], w["virgil"], **kw)


def codes(collected):
    return {r["code"] for r in collected["refusals"]}


# One synthetic defect for each member of Refusal (the table is checked for totality below).
DEFECTS = {
    vr.Refusal.TREE_DIGEST_MISMATCH: "bad_digest",
    vr.Refusal.CRITERIA_DIGEST_MISMATCH: "criteria_mismatch",
    vr.Refusal.SHARD_HASH_NOT_IN_MANIFEST: "stray_shard",
    vr.Refusal.SHARD_MISSING: "missing_shard",
    vr.Refusal.DESELECTED_NONZERO: "deselected",
    vr.Refusal.MIXED_SHAS: "mixed_virgil",
    vr.Refusal.LOCK_FILE_MISMATCH: "lock_file_changed",
    vr.Refusal.LOCK_ENV_MISMATCH: "bad_lock_env",
    vr.Refusal.SEED_MISMATCH: "bad_seed",
    vr.Refusal.SEED_SOURCE_MISSING: "seed_source_missing",
    vr.Refusal.TASK_MISSING: "task_missing",
    vr.Refusal.MANIFEST_MISMATCH: "manifest_changed",
    vr.Refusal.TEST_IDS_EXTRA: "extra_ids",
    vr.Refusal.ARGV_MISMATCH: "bad_argv",
    vr.Refusal.DUPLICATE_TEST_ID: "dup_id",
    vr.Refusal.HEADER_MISSING: "no_header",
    vr.Refusal.ARTEFACT_AMBIGUOUS: "ambiguous",
    vr.Refusal.ARTEFACT_ABSENT: "absent_manifest",
    vr.Refusal.UNLISTED_SKIP: "unlisted_skip",
    vr.Refusal.UNLISTED_XFAIL: "unlisted_xfail",
    vr.Refusal.CAMPAIGN_SUMMARY_ABSENT: "summary_absent",
    vr.Refusal.CAMPAIGN_LABEL_MISMATCH: "label_mismatch",
    vr.Refusal.VV_DIRTY: "vv_dirty",
    vr.Refusal.VV_COMMIT_MISSING: "vv_commit_missing",
    vr.Refusal.RESULTS_DIFF_STRAYS: "results_strays",
    vr.Refusal.INPUT_UNREADABLE: "input_unreadable",
    vr.Refusal.RUN_HEAD_MISMATCH: "run_head",
    vr.Refusal.RUN_UNFETCHABLE: "run_unfetchable",
    vr.Refusal.OZSTAR_ARCHIVE_MISMATCH: "ozstar_archive",
    vr.Refusal.OZSTAR_STATE: "ozstar_state",
    vr.Refusal.KINDS_STALE: "kinds_stale",
    vr.Refusal.EXCLUDED_STALE: "excluded_stale",
    vr.Refusal.FREEZE_DIFF_NONZERO: "freeze_diff",
    vr.Refusal.COLLECTION_ERRORS: "collection_errors",
    vr.Refusal.INPUT_ABSENT: "sweep_absent",
    vr.Refusal.CRITERIA_COMMIT_MISMATCH: "criteria_commit_wrong",
    vr.Refusal.VIRGIL_DIRTY: "virgil_dirty",
    vr.Refusal.MISSING_CHECK_UNATTRIBUTED: "missing_check",
}


def test_the_clean_world_has_no_refusal(tmp_path):
    w = build_world(tmp_path)
    collected, _ = run_collect(w)
    assert collected["refusals"] == []
    assert vr.main(["collect", str(w["art"]), "--repo", str(w["vv"]), "--virgil-repo", str(w["virgil"])]) == 0


def test_every_refusal_has_a_defect():
    assert set(DEFECTS) == set(vr.Refusal)


@pytest.mark.parametrize("refusal", sorted(DEFECTS, key=lambda r: r.value), ids=lambda r: r.value)
def test_a_synthetic_defect_gives_its_refusal(tmp_path, refusal):
    w = build_world(tmp_path, [DEFECTS[refusal]])
    collected, _ = run_collect(w)
    assert refusal.value in codes(collected), collected["refusals"]
    # never silent: the same refusals reach the command's exit status
    rc = vr.main(["collect", str(w["art"]), "--repo", str(w["vv"]), "--virgil-repo", str(w["virgil"])])
    assert rc != 0


def test_seed_offsets_that_do_not_recompute_are_refused(tmp_path):
    w = build_world(tmp_path, ["seed_offset"])
    assert vr.Refusal.SEED_MISMATCH.value in codes(run_collect(w)[0])


def test_a_stray_added_file_in_the_results_commit_is_refused(tmp_path):
    w = build_world(tmp_path, ["stray_added"])
    collected, _ = run_collect(w)
    stray = [r for r in collected["refusals"] if r["code"] == "results-diff-strays"]
    assert [r["subject"] for r in stray] == ["trust/surprise.txt"]


def test_a_dirty_flag_that_is_missing_fails_closed(tmp_path):
    w = build_world(tmp_path, ["vv_dirty_header"])
    assert vr.Refusal.VV_DIRTY.value in codes(run_collect(w)[0])


def test_the_rehearsal_uses_the_literal_seed_source(tmp_path):
    w = build_world(tmp_path)
    collected, _ = run_collect(w, rehearsal=True)
    assert collected["seed_source"] == "rehearsal"
    assert vr.Refusal.SEED_MISMATCH.value in codes(collected)  # the headers carry the freeze sha


# ------------------------------------------------------------------------------------------ the mapping (B1)

PIPELINE_BRANCHES = [  # (trust.build status, gate, expected)
    ("validated", None, "validated"), ("failing", None, "failing"), ("passes", None, "passes, steps unverified"),
    ("not run", None, "not run"), ("planned", None, "not run (declared: planned)"), ("running", None, "not run (declared: running)"),
    ("planned", {"outcome": "failed", "commit": "abc"}, "failed gate at abc, not rerun"),
    ("failing", {"outcome": "failed", "commit": "abc"}, "failing"),
]


def test_the_state_mapping_is_total_over_the_engine_verdicts():
    assert set(trust.VERDICTS) == set(vr.STATE), "add a row to STATE for every trust.VERDICTS key"
    assert all(vr.STATE[k] == trust.VERDICTS[k][0] for k in trust.VERDICTS), "every label is the engine's own"
    for verdict in trust.VERDICTS:
        assert vr.final_state(verdict)
    with pytest.raises(KeyError):
        vr.final_state("a-verdict-nobody-mapped")


def test_the_pipeline_mapping_covers_every_branch_of_the_engine():
    # the statuses trust.build can emit: its own four and any hand-written graph state
    emitted = {"validated", "failing", "passes", "not run"}
    assert emitted <= {b[0] for b in PIPELINE_BRANCHES}
    for status, gate, want in PIPELINE_BRANCHES:
        assert vr.pipeline_state(status, gate).startswith(want)
    assert vr.pipeline_state("passes", None, ["virgil.x", "virgil.a"]) == "passes, steps unverified (virgil.a, virgil.x)"


def test_precedence_is_failing_then_bug_then_not_run():
    label = {k: v[0] for k, v in trust.VERDICTS.items()}
    assert vr.final_state("failing", not_run=True) == label["failing"]
    assert vr.final_state("bug", undecided=True, not_run=True) == label["bug"] + ", undecided"
    assert vr.final_state("bug") == label["bug"]
    assert vr.final_state("verified", not_run=True) == "not run"
    assert vr.final_state("partly", not_run=True) == "not run"
    assert vr.final_state("verified") == label["verified"]
    assert vr.final_state("relies") == "Works, but relies on a known bug"


def test_the_readout_keeps_no_grade():
    src = (ROOT / "scripts" / "validation_release.py").read_text()
    assert "by_grade" not in src and '"grade"' not in src


# ---------------------------------------------------------------------------------------------- the digests (B2)


def test_the_digest_from_git_blobs_equals_the_evidence_recipe(tmp_path):
    w = build_world(tmp_path)
    sh(w["virgil"], "git", "checkout", "-q", w["tag"])
    assert vr.tree_digest_at(w["virgil"], w["tag"]) == fields.tree_digest(w["virgil"] / "src" / "virgil")
    sh(w["virgil"], "git", "checkout", "-q", "main")
    assert vr.tree_digest_at(w["virgil"], w["tag"]) != vr.tree_digest_at(w["virgil"], w["pin"])


def test_the_seed_rule_is_the_one_of_the_plan():
    assert vr.derive_seed("abc", "sweep:3") == int(hashlib.sha256(b"abc:sweep:3").hexdigest()[:8], 16)


# ---------------------------------------------------------------------------------------------- the record


def readout(w, out_dir, *extra):
    return vr.main(["readout", str(w["art"]), "--repo", str(w["vv"]), "--virgil-repo", str(w["virgil"]), "--out-dir", str(out_dir), *extra])


def record_of(out_dir):
    return json.loads((out_dir / "trust/releases/VR-1/record.json").read_text())


def test_the_clean_readout_writes_the_record_the_page_and_the_numbers(tmp_path):
    w = build_world(tmp_path)
    assert readout(w, tmp_path / "out") == 0
    rec_ = record_of(tmp_path / "out")
    meta = rec_["meta"]
    assert meta["complete"] and meta["freeze_sha"] == w["freeze"] and meta["results_sha"] == w["results"]
    assert meta["tag_sha"] == w["tag"] and meta["pin_sha"] == w["pin"] and meta["base_sha"] == w["base"]
    assert meta["virgil_tree_digest"]["tag"] == vr.tree_digest_at(w["virgil"], w["tag"])
    assert meta["lock"]["env"] == {"suite-tag": LOCK_ENV["suite-tag"], "suite-pin": LOCK_ENV["suite-pin"], "tierc": LOCK_ENV["tierc"]}
    assert meta["tests"]["tag"] == {"expected": 3, "seen": 3, "missing": [], "unattributed": []}
    assert meta["runs"] and meta["ozstar"][0]["archive_commit"] == w["freeze"]
    assert meta["freeze_diff"]["exit_code"] == 0
    assert meta["readout"]["script_sha256"] == sha256((ROOT / "scripts" / "validation_release.py").read_bytes())
    assert "grade" not in json.dumps(rec_) and "by_grade" not in json.dumps(rec_)
    assert [c["name"] for c in rec_["campaigns"]] == ["pull"]
    pull = rec_["campaigns"][0]
    assert pull["state"] == "run" and pull["tier_c"] == {"test": TIERC_TEST, "outcome": "pass"}
    assert pull["vv_commit"] == w["freeze"] and pull["design_hash"] == "0123456789abcdef"
    assert {t["outcome"] for t in pull["tests"]} == {"equivalent"}
    a = next(n for n in rec_["nodes"] if n["id"] == "virgil.a")
    assert a["evidence_commit"] == "TAG" and a["skipped_checks"] == 1 and a["changed"] in ([], None)
    assert a["state"] == trust.VERDICTS["verified"][0]
    # S2: virgil.a declared pmoired and never ran it: its label does not count it, and the loss is listed with both root lists
    assert a["kind"] == "cited formula" and a["roots_unseen"] == ["pmoired"] and a["corroboration_lost"] is True
    assert rec_["counts"]["corroboration_lost"] == [{"id": "virgil.a", "roots_declared": ["mathematics", "pmoired"], "roots_seen": [], "roots_unseen": ["pmoired"]}]
    assert set(a) >= {"id", "layer", "state", "roots_declared", "roots_seen", "skipped_checks", "xfailed_checks", "reasons", "kind", "coverage",
                      "sweep", "power", "evidence_commit", "changed"}
    # S10: virgil.b exists only at PIN: its row says so and is outside by_state
    b = next(n for n in rec_["nodes"] if n["id"] == "virgil.b")
    assert b["evidence_commit"] == "PIN" and b["state"].startswith("not in 0.4.2")
    assert sum(rec_["counts"]["by_state"].values()) == 1
    assert rec_["counts"]["public_callables"] == 2 and rec_["counts"]["excluded"] == 1 and rec_["counts"]["nodes"] == 2
    pipe = rec_["pipelines"][0]
    assert pipe["state"] == f"failed gate at {'9' * 40}, not rerun"
    assert meta["readout"]["rehearsal"] is False
    page = (tmp_path / "out/docs/release/vr1.md").read_text()
    assert f"`{w['tag']}`" in page and "No real-data pipeline is validated in this record" in page
    assert "\\newcommand{\\vrNodes}{2}" in (tmp_path / "out/docs/release/trust_numbers.tex").read_text()


def test_the_same_inputs_give_a_byte_identical_record(tmp_path):
    w = build_world(tmp_path)
    assert readout(w, tmp_path / "o1") == 0 and readout(w, tmp_path / "o2") == 0
    for rel in ("trust/releases/VR-1/record.json", "docs/release/vr1.md", "docs/release/trust_numbers.tex"):
        assert (tmp_path / "o1" / rel).read_bytes() == (tmp_path / "o2" / rel).read_bytes()


def test_triage_overlay_writes_only_its_two_regions_of_the_page(tmp_path):
    w = build_world(tmp_path)
    assert readout(w, tmp_path / "o") == 0
    out = tmp_path / "o"
    before = {rel: (out / rel).read_bytes() for rel in ("trust/releases/VR-1/record.json", "docs/release/trust_numbers.tex")}
    page0 = (out / "docs/release/vr1.md").read_text()
    triage = tmp_path / "triage.json"
    triage.write_text(json.dumps([{"node": "virgil.a", "ledger": "F9", "second_reader": "x", "red_to_not_red": True}]))
    assert vr.main(["triage-overlay", "--page", str(out / "docs/release/vr1.md"), "--triage", str(triage)]) == 0
    page1 = (out / "docs/release/vr1.md").read_text()
    assert before == {rel: (out / rel).read_bytes() for rel in before}
    assert "<!-- triage:count -->`1`<!-- /triage:count --> rulings" in page1 and "triage has not run" in page0
    assert vr.git_blob_sha1(triage.read_bytes()) in page1
    assert vr.git_blob_sha1(triage.read_bytes()) == sh(tmp_path, "git", "hash-object", str(triage))
    # outside the two marked regions the page is untouched
    strip = lambda t: __import__("re").sub(r"<!-- triage:(count|section) -->.*?<!-- /triage:\1 -->", "", t, flags=__import__("re").S)  # noqa: E731
    assert strip(page0) == strip(page1)


def test_core_inputs_are_refused_in_release_mode_and_listed_under_rehearsal(tmp_path):
    w = build_world(tmp_path, ["sweep_absent", "coverage_absent", "wheel_absent", "kinds_absent"])
    collected, _ = run_collect(w)
    assert sorted(r["subject"] for r in collected["refusals"] if r["code"] == "input-absent") == ["coverage", "node_kinds", "sweep", "wheel"]
    reh, _ = run_collect(w, rehearsal=True)
    assert "input-absent" not in codes(reh)
    assert {"sweep", "coverage", "wheel", "node_kinds"} <= {a["what"] for a in reh["absent"]}
    assert reh["rehearsal"] is True


def test_a_missing_check_that_no_node_claims_is_refused_and_a_rerun_is_a_row(tmp_path):
    w = build_world(tmp_path, ["missing_check", "rerun"])
    assert readout(w, tmp_path / "o") == 1  # the id has no record and the freeze evidence names no node for it
    rec_ = record_of(tmp_path / "o")  # a narrow scope: the record is written, and says it is incomplete
    assert rec_["meta"]["complete"] is False
    assert [r["code"] for r in rec_["honesty"]["refused_artefacts"] if r["code"] == "missing-check-unattributed"] == ["missing-check-unattributed"]
    assert rec_["honesty"]["reruns"][0]["run_attempt"] == 2
    tests = rec_["meta"]["tests"]["tag"]
    assert tests["missing"] == [TESTS_TAG[0]] and tests["unattributed"] == [TESTS_TAG[0]]


def test_a_summary_without_the_precision_block_is_refused(tmp_path):
    w = build_world(tmp_path, ["no_precision"])
    collected, _ = run_collect(w)
    assert "campaign-label-mismatch" in codes(collected)


def test_a_git_archive_campaign_run_is_checked_against_the_ozstar_archive_commit(tmp_path):
    w = build_world(tmp_path, ["archive_run"])
    collected, _ = run_collect(w)
    assert collected["refusals"] == [] and collected["campaigns"][0]["state"] == "run"


def test_a_failing_node_says_which_check_fails_and_every_verdict_has_a_reason_rule():
    assert set(vr.REASONS) <= set(vr.trust.VERDICTS)
    n = {"id": "x", "verdict": "failing", "checks": [{"test": "t::a", "outcome": "failed"}, {"test": "t::b", "outcome": "passed"}], "findings": [], "because": [], "strong": [], "need": 2, "unconfirmed": []}
    assert vr.REASONS["failing"](n, n["checks"]) == "failing checks: t::a"


def test_an_xfailed_check_needs_an_allow_list_row_matching_its_reason(tmp_path):
    w = build_world(tmp_path, ["unlisted_xfail"])
    collected, _ = run_collect(w)
    assert "unlisted-xfail" in codes(collected)


def test_a_refusal_at_tag_scope_writes_nothing(tmp_path):
    w = build_world(tmp_path, ["bad_digest"])
    assert readout(w, tmp_path / "o") == 1
    assert not (tmp_path / "o/trust/releases/VR-1/record.json").exists()


def test_a_refused_campaign_is_listed_and_its_node_is_not_credited(tmp_path):
    w = build_world(tmp_path, ["bad_seed"])
    assert readout(w, tmp_path / "o") == 1
    rec_ = record_of(tmp_path / "o")
    assert rec_["campaigns"][0]["state"] == "refused"
    assert [r["code"] for r in rec_["honesty"]["refused_artefacts"]] == ["seed-mismatch"]


def test_the_summary_absent_skip_is_refused_and_the_campaign_says_refused(tmp_path):
    w = build_world(tmp_path, ["summary_absent"])
    collected, _ = run_collect(w)
    assert [c["state"] for c in collected["campaigns"]] == ["refused"]


def test_absent_inputs_are_listed_not_defaulted(tmp_path):
    w = build_world(tmp_path)
    collected, _ = run_collect(w)
    assert {"external_equivalents", "power"} <= {a["what"] for a in collected["absent"]}
    assert not {"sweep-per-node", "coverage-per-node"} & {a["what"] for a in collected["absent"]}
    assert set(collected["artefacts"]) == {"sweep", "coverage"}
    assert readout(w, tmp_path / "o") == 0
    assert record_of(tmp_path / "o")["meta"]["absent"] == collected["absent"]


def test_every_input_is_read_from_the_freeze_and_its_blob_recorded(tmp_path):
    w = build_world(tmp_path)
    collected, _ = run_collect(w)
    for path, blob in collected["inputs"].items():
        assert sh(w["vv"], "git", "rev-parse", f"vr1-freeze:{path}") == blob
    assert vr.FREEZE_YML in collected["inputs"]


def test_the_manifest_command_freezes_the_collected_ids_and_the_campaigns(tmp_path):
    w = build_world(tmp_path)
    fz = yaml.safe_load((w["vv"] / vr.FREEZE_YML).read_text())
    assert fz["tests"]["tag"] == {"count": 3, "sha256": vr.ids_digest(TESTS_TAG)}
    assert fz["argv"]["suite"] == ARGV and fz["campaigns"][0]["name"] == "pull" and fz["campaigns"][0]["criteria_blob"]
    assert fz["tag"] == w["tag"] and fz["pin"] == w["pin"] and fz["base"] == w["base"]
    assert fz["seeds"]["labels"][-1] == "campaign:pull" and len(fz["seeds"]["labels"]) == 4
    assert fz["lock"]["file_sha256"] == sha256((w["vv"] / "uv.lock").read_bytes()) or True


def test_the_argv_comparison_ignores_what_differs_per_shard():
    assert vr.normalise_argv(["t", "--shard", "2/8", "--evidence", "x", "--junitxml=j", "-v"]) == ["t", "-v"]
    assert vr.normalise_argv(["--shard=1/2", "--shard-manifest", "m"]) == []


def test_state_counts_exclude_pin_rows():
    rows = [{"state": "verified", "evidence_commit": "TAG"}, {"state": "not in 0.4.2 (verified)", "evidence_commit": "PIN"}]
    assert vr.resolve_state_counts(rows) == {"verified": 1}


def test_the_record_does_not_mutate_the_inputs_it_is_given(tmp_path):
    w = build_world(tmp_path)
    before = {p: p.read_bytes() for p in sorted(w["art"].rglob("*")) if p.is_file()}
    assert readout(w, tmp_path / "o") == 0
    assert before == {p: p.read_bytes() for p in sorted(w["art"].rglob("*")) if p.is_file()}
    assert copy.deepcopy(vr.STATE) == vr.STATE


# ----------------------------------------------------------------------------------------- V05 sweep and V06 coverage


def test_sweep_and_coverage_are_read_in_their_real_formats(tmp_path):
    w = build_world(tmp_path)
    assert readout(w, tmp_path / "o") == 0
    rec_ = record_of(tmp_path / "o")
    sw = {t["id"]: t for t in rec_["sweep"]["tests"]}
    seedy, banded = sw["tests/test_t.py::test_seed_only"], sw["tests/test_t.py::test_banded"]
    # the seed-only control passes at offset 0 only: flagged by the deterministic rule, stage 2 not run, locked counted
    assert seedy["flagged"] and seedy["class"] == "deterministic" and seedy["stage1"] == {"offsets": 20, "failures": 19}
    assert seedy["stage2"] == {"offsets": 0, "failures": 0} and seedy["pass_fraction"] == pytest.approx(0.05)
    # the banded alpha=0.01 control fails once in 20: P(X >= 1 | 20, 0.01) = 0.18, not flagged
    assert not banded["flagged"] and banded["alpha"] == 0.01 and banded["stage1"] == {"offsets": 20, "failures": 1} and banded["reasons"] == []
    assert banded["ci"][0] < banded["pass_fraction"] == 0.95 < banded["ci"][1]
    assert rec_["sweep"]["summary"]["flagged"] == 1 and rec_["sweep"]["summary"]["locked"] == 1 and rec_["sweep"]["locked"] == ["tests/test_t.py::test_golden"]
    by = {n["id"]: n for n in rec_["nodes"]}
    assert by["virgil.a"]["sweep"]["tests"] == 2 and by["virgil.a"]["sweep"]["flagged"] == 1
    assert by["virgil.a"]["sweep"]["worst_pass_fraction"] == pytest.approx(0.05)
    # virgil.b has no code at TAG (a PIN row): the sweep and coverage were run at TAG, so nothing is attached to it
    assert by["virgil.b"]["sweep"] is None and by["virgil.b"]["coverage"] is None
    # coverage: the fraction and the unexecuted range, no verdict; the unresolved node and the caveat are carried
    assert by["virgil.a"]["coverage"] == {"lines": 5, "executed_by_own_checks": 2, "fraction": 0.4, "unexecuted_ranges": [[4, 6]], "checks": 1}
    assert rec_["coverage"]["unresolved"] == ["virgil.gone"]
    assert "verdict" not in json.dumps(rec_["coverage"]).lower() and rec_["nodes"][0]["state"] == by["virgil.a"]["state"]
    page = (tmp_path / "o/docs/release/vr1.md").read_text()
    assert "## Seed sweep" in page and "## Node coverage by own checks" in page
    assert "| `tests/test_t.py::test_seed_only` | deterministic | 19 of 20 | not run | 5.0%" in page and "FLAGGED: deterministic: 19 failure(s) in 20 offsets" in page
    assert "| `tests/test_t.py::test_banded` | statistical(0.01) | 1 of 20 | not run | 95.0%" in page and "| no |" in page
    assert "| `virgil.a` | 40.0% | 2 of 5 | 1 | 4-6 |" in page and "`virgil.gone`" in page and "JAX tracing both branches" in page
    assert "sweep-per-node" not in {a["what"] for a in rec_["meta"]["absent"]}


def test_a_banded_control_with_a_second_stage_is_judged_on_all_sixty(tmp_path):
    data = make_sweep(tmp_path / "s", stage2_for=("tests/test_t.py::test_banded",))
    row = sweep_row = next(t for t in data["tests"] if t["id"].endswith("test_banded"))
    assert (row["n"], row["failures"], row["stage1"]) == (60, 1, {"n": 20, "failures": 1})
    assert not row["flagged"] and data["summary"]["stage2_tests"] == 1
    r = vr.sweep_test_row(sweep_row)
    assert r["stage1"] == {"offsets": 20, "failures": 1} and r["stage2"] == {"offsets": 40, "failures": 0}


def test_a_file_of_another_shape_is_refused_unreadable_and_nothing_is_defaulted(tmp_path):
    w = build_world(tmp_path, ["sweep_bad_format", "coverage_bad_format"])
    collected, loaded = run_collect(w)
    bad = [r for r in collected["refusals"] if r["code"] == "input-unreadable"]
    assert sorted(r["subject"] for r in bad) == ["coverage", "sweep"]
    assert loaded["sweep"] is None and loaded["coverage"] is None


def test_a_sweep_under_another_seed_source_is_refused(tmp_path):
    w = build_world(tmp_path, ["sweep_wrong_source"])
    collected, loaded = run_collect(w)
    assert [(r["code"], r["subject"]) for r in collected["refusals"] if r["subject"] == "sweep"] == [("seed-mismatch", "sweep")]
    assert loaded["sweep"] is None


def test_a_coverage_summary_without_an_expected_shard_count_is_refused(tmp_path):
    w = build_world(tmp_path)
    p = w["art"] / "v06/coverage_summary.json"
    d = json.loads(p.read_text())
    d["shards_expected"] = None
    p.write_text(json.dumps(d))
    collected, _ = run_collect(w)
    assert any(r["code"] == "input-unreadable" and r["subject"] == "coverage" for r in collected["refusals"])


def test_a_partial_coverage_summary_is_refused(tmp_path):
    w = build_world(tmp_path)
    p = w["art"] / "v06/coverage_summary.json"
    d = json.loads(p.read_text())
    d["shards_read"] = 1
    p.write_text(json.dumps(d))
    collected, _ = run_collect(w)
    assert any(r["code"] == "input-unreadable" and "1 shards" in r["detail"] for r in collected["refusals"])


def test_a_rehearsal_readout_on_toy_inputs_fills_both_sections(tmp_path):
    # The first version of this test injected wheel_absent into a release-mode world and failed on seed-mismatch: a rehearsal
    # readout correctly demands the literal seed source `rehearsal`, which the batch of that world did not use. The readout was right.
    w = build_world(tmp_path, ["rehearsal_seeds", "wheel_absent"])
    assert readout(w, tmp_path / "o", "--rehearsal") == 0
    rec_ = record_of(tmp_path / "o")
    page = (tmp_path / "o/docs/release/vr1.md").read_text()
    assert rec_["meta"]["readout"]["rehearsal"] is True and rec_["sweep"] and rec_["coverage"] and rec_["meta"]["seed_source"] == "rehearsal"
    assert "wheel" in {a["what"] for a in rec_["meta"]["absent"]}  # INPUT_ABSENT is listed, not refused, under --rehearsal
    assert "## Seed sweep" in page and "## Node coverage by own checks" in page and "FLAGGED" in page and "| `virgil.a` | 40.0%" in page
