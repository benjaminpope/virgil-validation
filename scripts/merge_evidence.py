#!/usr/bin/env python3
"""Merge the evidence files of a sharded run into one (VR-1 V03).

    merge_evidence.py OUT IN... --manifest MANIFEST

Each IN is the ``--evidence`` file of one shard (``pytest --shard K/N``). MANIFEST is the JSON written by
``pytest --collect-only --shard-manifest MANIFEST`` in the same workflow, without ``--shard``: every id a serial run
would write. The merge refuses (exit 1, nothing written) when

* a test id appears in more than one input (two shards ran the same test, or one shard file was passed twice);
* the inputs disagree on the virgil commit, the virgil tree digest, the vv commit, the virgil-vlti sha, the lock
  hash or the virgil / vv dirty flags (they ran on different code or environments);
* the merged id set differs from the manifest's: a shard is missing, ran too little or ran something else;
* an input has no header, or two inputs claim the same shard.

OUT is the first input's header, extended with ``merged`` (one entry per input: its shard, its SHA-256, its
record count and its argv (the header's own `invocation.argv` is the first shard's), so the readout can check each file against the workflow's manifest), followed by every record in the
manifest's order, which is the order a serial run writes. Apart from ``shard``, ``duration_s`` and the header, the
records are those a serial run writes. Nothing is printed except the summary line and the refusals.
"""

import argparse
import hashlib
import json
import pathlib
import sys

# header fields that must agree across the shards of one run (N1: provenance by content)
SAME = (
    ("virgil.commit", ("virgil", "commit")),
    ("virgil_tree_digest", ("virgil_tree_digest",)),
    ("validation_commit", ("validation_commit",)),
    ("vlti_sha", ("vlti_sha",)),
    ("lock_hash", ("lock_hash",)),
    ("ext_lock_hashes", ("ext_lock_hashes",)),
    ("ext_envs", ("ext_envs",)),
    # a dirty tree in any shard must stay visible: the merged header is the first input's
    ("virgil.dirty", ("virgil", "dirty")),
    ("validation_dirty", ("validation_dirty",)),
    ("candid", ("candid",)),
    ("external", ("external",)),
    ("jax_enable_x64", ("jax", "jax_enable_x64")),
    ("markexpr", ("invocation", "markexpr")),
    ("keyword", ("invocation", "keyword")),
)


def _get(d, path):
    for key in path:
        d = d.get(key) if isinstance(d, dict) else None
    return d


def read_evidence(path):
    """``(header, records, sha256 of the file's bytes)``; ValueError when the file has no run header first."""
    data = pathlib.Path(path).read_bytes()
    lines = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    if not lines or lines[0].get("record") != "run":
        raise ValueError(f"{path}: no run header on the first line")
    odd = [i for i, r in enumerate(lines[1:], 2) if r.get("record") != "test" or "test" not in r]
    if odd:  # e.g. two evidence files concatenated: a second header would be merged as if it were a test
        raise ValueError(f"{path}: line {odd[0]} is not a test record ({len(odd)} such lines)")
    return lines[0], lines[1:], hashlib.sha256(data).hexdigest()


def read_manifest(path):
    ids = json.loads(pathlib.Path(path).read_text())["ids"]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate ids in the manifest")
    return ids


def check(parts, manifest_ids):
    """The refusals, as a list of strings (empty when the shards merge). ``parts`` is a list of
    ``(name, header, records, sha)``."""
    problems = []
    # 1. differing provenance
    for label, path in SAME:
        values = {name: _get(header, path) for name, header, _, _ in parts}
        if len(set(map(json.dumps, values.values()))) > 1:
            problems.append(f"{label} differs between inputs: " + ", ".join(f"{n}={v!r}" for n, v in values.items()))
    # 2. one shard per input, none twice
    labels = {}
    for name, _, records, _ in parts:
        shards = {r.get("shard") for r in records}
        if len(shards) > 1:  # several shards in one file, or a labelled and an unlabelled record
            problems.append(f"{name} holds records of more than one shard: {sorted(map(str, shards))}")
        elif len(shards) == 1:
            (label,) = shards
            if label is not None and label in labels:
                problems.append(f"shard {label} appears in both {labels[label]} and {name}")
            labels.setdefault(label, name)
    # 2b. every shard of the run is present: labels K/N for one N cover 1..N, and an input with no label is a shard that
    # wrote no record (it crashed, or owned nothing), which a merge cannot tell from a lost one
    parsed = set()
    for label in labels:
        try:
            k, n = (int(x) for x in str(label).split("/"))
            parsed.add((k, n))
        except ValueError:
            pass
    ns = {n for _, n in parsed}
    if len(parts) > 1 or parsed:
        if len(ns) != 1:
            problems.append(f"shard labels do not name one run of N shards: {sorted(map(str, labels))}")
        else:
            (n,) = ns
            absent = sorted(set(range(1, n + 1)) - {k for k, _ in parsed})
            if absent or len(parts) != n:
                problems.append(f"{len(parts)} inputs for a run of {n} shards; shards without records: {absent}")
    # 3. a test id in two inputs
    owner = {}
    for name, _, records, _ in parts:
        for tid in {r["test"] for r in records if r.get("record") == "test"}:
            if tid in owner:
                problems.append(f"test id in {owner[tid]} and {name}: {tid}")
            else:
                owner[tid] = name
    # 4. the merged set against the manifest
    merged, expected = set(owner), set(manifest_ids)
    missing, extra = sorted(expected - merged), sorted(merged - expected)
    if missing:
        problems.append(f"{len(missing)} manifest ids absent from the merge, e.g. " + "; ".join(missing[:3]))
    if extra:
        problems.append(f"{len(extra)} merged ids not in the manifest, e.g. " + "; ".join(extra[:3]))
    return problems


def merge(parts, manifest_ids):
    """The merged header and records. Call after ``check`` returned no problems."""
    header = json.loads(json.dumps(parts[0][1]))
    header["merged"] = [
        {"file": name, "shard": next((r.get("shard") for r in records if r.get("shard")), None),
         "sha256": sha, "records": len(records),
         "argv": (h.get("invocation") or {}).get("argv")}
        for name, h, records, sha in parts
    ]
    rank = {tid: i for i, tid in enumerate(manifest_ids)}
    records = [r for _, _, recs, _ in parts for r in recs]
    records.sort(key=lambda r: rank.get(r.get("test"), len(rank)))  # stable: a test's own records keep their order
    # the counts that a serial run's header reports are sums
    inv = header.get("invocation")
    if isinstance(inv, dict) and all(isinstance(h.get("invocation", {}).get("deselected"), int) for _, h, _, _ in parts):
        inv["deselected"] = sum(h["invocation"]["deselected"] for _, h, _, _ in parts)
    if all(isinstance(h.get("deselected"), int) for _, h, _, _ in parts):
        header["deselected"] = sum(h["deselected"] for _, h, _, _ in parts)
    return header, records


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--manifest", required=True, help="JSON from `pytest --collect-only --shard-manifest`, made in this workflow")
    args = ap.parse_args(argv)
    try:
        manifest_ids = read_manifest(args.manifest)
        parts = []
        for path in args.inputs:
            header, records, sha = read_evidence(path)
            parts.append((str(path), header, records, sha))
    except (OSError, ValueError, KeyError) as e:
        print(f"merge_evidence: {e}", file=sys.stderr)
        return 1
    problems = check(parts, manifest_ids)
    if problems:
        print("merge_evidence: REFUSED", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    header, records = merge(parts, manifest_ids)
    with open(args.out, "w") as f:
        f.write(json.dumps(header) + "\n")
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"merge_evidence: {len(parts)} files, {len(records)} records, {len(manifest_ids)} manifest ids -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
