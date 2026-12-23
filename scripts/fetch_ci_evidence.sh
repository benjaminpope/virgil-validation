#!/usr/bin/env bash
# The evidence the published Trust page is built from: the artefacts of the
# newest finished validation run on main that has an evidence artefact (fast
# tests, on the pinned virgil) and of the newest such weekly or manual run
# (every test, on virgil's main, with virgil's own CI evidence). A run that
# was cancelled, timed out, lost its runner or crashed has no evidence.jsonl in its artefact, whatever its
# conclusion; it is skipped, with a line on stderr, for the next older of the last 10 runs (a push run; see below for the weekly one). Evidence
# measured on a laptop is not published.
#
#   scripts/fetch_ci_evidence.sh [--push-only] OUTDIR
#
# With --push-only the weekly or manual run is neither looked up nor fetched
# (so a failed one cannot abort the script) and only OUTDIR/push is written.
#
# A weekly or manual run is never stood in for by an older one: if the newest has no evidence
# (cancelled, failed), or is FULL_MAX_AGE_DAYS (default 8) old or more, no OUTDIR/full is written, with
# one line on stderr naming the run (and its age). Such an older run measured an older vv and virgil,
# and for tests moved to the weekly run it would be their only, stale, evidence; the weekly-only tests
# and virgil's own CI evidence (fetched only by weekly runs) then show as unchecked or missing.
#
# Artefacts named ref-evidence-* (a manual run that named a virgil_ref) are never used here, and such a run
# does not supersede a weekly one: the public Trust page is built from this mode.
#
#   scripts/fetch_ci_evidence.sh --commit SHA OUTDIR     (full 40-hex virgil commit)
#   scripts/fetch_ci_evidence.sh --run RUN_ID OUTDIR     (a manual validation run that named a virgil_ref)
#
# The evidence to pin for a release (docs/method/index.md): OUTDIR/latest.jsonl from this repository's
# ref-evidence-* artefact at that virgil commit, and OUTDIR/virgil.jsonl ingested from virgil's own float64
# evidence at the same commit, each with a .source.json. With --commit our run is the newest manual run of this
# checkout's HEAD, and no older one stands in for it; with --run the commit is the one the run's header names.
# Both or neither are written, and no other commit's evidence ever stands in. virgil's push runs leave out its
# integration tests, so a successful scheduled or full manual virgil run of the commit must hold the evidence
# (a manual run without the macOS jobs is not a full one), and no newer run of the commit may have failed.
#
# writes OUTDIR/push/evidence.jsonl, OUTDIR/full/evidence.jsonl and, when
# the full run fetched it, OUTDIR/full/virgil-evidence.jsonl. Beside them
# OUTDIR/push.source.json and OUTDIR/full.source.json (run_id, date, vv_commit, url of the run
# chosen; run_id null with a reason when no weekly run was used). Needs gh with
# actions: read on this repository.
set -euo pipefail
push_only=0 commit= named_run=
case "${1:-}" in
  --push-only) push_only=1; shift ;;
  --commit) commit=${2:?--commit needs a virgil commit}; shift 2
    [[ $commit =~ ^[0-9a-f]{40}$ ]] || { echo "--commit needs the full 40-hex sha, not $commit" >&2; exit 1; } ;;
  --run) named_run=${2:?--run needs a run id}; shift 2 ;;
esac
out=${1:?usage: fetch_ci_evidence.sh [--push-only | --commit SHA | --run RUN_ID] OUTDIR}
repo=${GITHUB_REPOSITORY:-benjaminpope/virgil-validation}
virgil_repo=benjaminpope/virgil
root=$(cd "$(dirname "$0")/.." && pwd)

runs=${EVIDENCE_RUNS:-10}  # how many finished runs per event to look through
full_max_age=${FULL_MAX_AGE_DAYS:-8}  # days; the weekly or manual run must be younger than this

# Everything below runs inside `if` or `||`, where set -e is off, so every gh call is checked by hand:
# a failed lookup or download stops the script (it never reads as "no run" or "no artefact").
candidates() {  # ids of the last finished runs of tests.yml on main for the given events, newest first
  local event out all=
  for event in "$@"; do
    out=$(gh run list -R "$repo" -w tests.yml -b main -e "$event" -s completed -L "$runs" \
      --json databaseId,createdAt,headSha --jq '.[] | "\(.createdAt) \(.databaseId) \(.headSha)"') || return 1
    all+=$out$'\n'
  done
  printf '%s' "$all" | sed '/^$/d' | sort -r | sed -n "1,${runs}p"  # "createdAt id headSha"
}

epoch() {  # seconds since 1970 of an ISO UTC timestamp (GNU or BSD date); fails on anything else
  date -u -d "$1" +%s 2>/dev/null || date -u -j -f %Y-%m-%dT%H:%M:%SZ "$1" +%s 2>/dev/null
}

fetch() {  # fetch RUN's evidence artefact into DIR; 1 if it has none (or no evidence.jsonl), 3 if gh failed,
  # 6 if it is a run at a named virgil_ref
  local run=$1 dir=$2 names name
  names=$(gh api "repos/$repo/actions/runs/$run/artifacts" \
    --jq '.artifacts[] | select((.expired | not) or (.name | startswith("ref-"))) | .name') || return 3
  name=$(sed -n '/^evidence-/{p;q;}' <<< "$names")
  if [ -z "$name" ]; then
    ! grep -q '^ref-evidence-' <<< "$names" || return 6
    return 1
  fi
  rm -rf "$dir"  # gh run download refuses to overwrite, and an older run's file must not survive
  gh run download "$run" -R "$repo" -n "$name" -D "$dir" || { echo "downloading $name of run $run failed" >&2; return 3; }
  # a cancelled run still uploads its artefact (mem.log, no evidence.jsonl): that is no evidence
  [ -f "$dir/evidence.jsonl" ] || { rm -rf "$dir"; return 1; }
  echo "$dir: $name (https://github.com/$repo/actions/runs/$run)"
}

fetch_newest() {  # fetch_newest DIR MAXDAYS STRICT EVENT...: the newest run with an evidence artefact.
  # MAXDAYS: no run MAXDAYS old or more is used (0: no limit); STRICT=1: the newest run must have the evidence,
  # an older one never stands in for it. Returns 2 if there is no run, 4 if the newest is too old, 5 if (STRICT)
  # it has no evidence, 3 if gh failed. On a return of 0, 4 or 5 it leaves DIR/../NAME.source.json saying what it chose or why none.
  local dir=$1 max=$2 strict=$3 run created sha ids rc now age src
  src="$dir.source.json"
  shift 3
  ids=$(candidates "$@") || { echo "listing the runs of ($*) failed" >&2; return 3; }
  rm -rf "$dir" "$src"  # nothing of an earlier fetch survives any outcome below
  [ -n "$ids" ] || { [ "$strict" != 1 ] || printf '{"run_id": null, "reason": "none"}\n' > "$src"; return 2; }
  now=$(date +%s)
  while read -r created run sha; do
    if [ "$max" != 0 ]; then
      age=$(epoch "$created") || { echo "cannot read the date $created of run $run" >&2; return 3; }
      age=$(( (now - age) / 86400 ))
      if [ "$age" -ge "$max" ]; then  # newest first: every later run is older still
        rm -rf "$dir"
        echo "ignoring run $run ($*): $age days old, limit $max days (FULL_MAX_AGE_DAYS); no evidence taken from it" >&2
        printf '{"run_id": null, "reason": "too_old", "ignored_run": %s, "date": "%s", "age_days": %s, "max_age_days": %s}\n' \
          "$run" "$created" "$age" "$max" > "$src"
        return 4
      fi
    fi
    rc=0; fetch "$run" "$dir" || rc=$?
    case $rc in
      0) printf '{"run_id": %s, "date": "%s", "vv_commit": "%s", "url": "https://github.com/%s/actions/runs/%s"}\n' \
           "$run" "$created" "$sha" "$repo" "$run" > "$src"
         return 0 ;;
      1) if [ "$strict" = 1 ]; then  # a newer run that produced nothing supersedes the older ones
           rm -rf "$dir"
           echo "run $run has no evidence artefact; not using an older run for it ($*)" >&2
           printf '{"run_id": null, "reason": "no_evidence", "ignored_run": %s, "date": "%s"}\n' "$run" "$created" > "$src"
           return 5
         fi
         echo "run $run has no evidence artefact; using an older run" >&2 ;;
      6) echo "run $run tested a named virgil_ref; ignoring it" >&2 ;;
      *) echo "looking up the artefacts of run $run failed" >&2; return 3 ;;
    esac
  done <<< "$ids"
  echo "none of the last $runs finished runs ($*) has an evidence artefact" >&2
  return 1
}

die() { echo "$*" >&2; exit 1; }

# Why the downloaded ref-evidence artefact in DIR cannot be pinned, or (exit 0) the virgil commit it ran on.
check_ref() {  # check_ref DIR [COMMIT]
  python3 -I - "$1" "${2:-}" <<'PY'
import json, pathlib, sys

d, want = pathlib.Path(sys.argv[1]), sys.argv[2]
def no(why):
    print(why)
    sys.exit(1)

if not (d / "evidence.jsonl").is_file():
    no("no evidence.jsonl (cancelled, or a shard is missing)")
with open(d / "evidence.jsonl") as f:
    header = json.loads(f.readline())
virgil, call = header.get("virgil") or {}, header.get("invocation") or {}
sha = virgil.get("commit")
if not sha or (want and sha != want):
    no(f"ran virgil {sha}, not {want}")
if virgil.get("dirty") is not False:
    no("virgil tree not recorded as clean")
if call.get("markexpr") != "" or call.get("keyword") != "" or call.get("deselected") != 0:
    no(f"not the whole suite: {call}")
errors = d / "collection_errors.txt"
if errors.is_file() and errors.read_text().strip():
    no("incomplete, test modules could not be collected: " + " ".join(errors.read_text().split()))
print(sha)
PY
}

# Choose among virgil's runs of one commit (lines "created run event conclusion", their JUnit files in TMP/virgil-RUN).
choose_virgil() {  # choose_virgil TMP < runs
  python3 -I -c '
import pathlib, sys, xml.etree.ElementTree as ET

runs, every = [], []
for line in sys.stdin.read().split("\n"):
    if not line:
        continue
    created, run, event, conclusion = line.split()
    every.append((created, run, event, conclusion))
    xml = pathlib.Path(sys.argv[1], "virgil-" + run, "junit-evidence.xml")
    if not xml.is_file():
        continue
    ids, crashed = set(), False
    for case in ET.parse(xml).getroot().iter("testcase"):
        if any(p.get("name") == "validates" for p in case.iter("property")):
            ids.add(case.get("classname", "") + "::" + case.get("name", ""))
        crashed |= any("crashed while running" in (e.get("message", "") + (e.text or ""))
                       for e in case if e.tag in ("failure", "error"))
    fast = event == "workflow_dispatch" and not pathlib.Path(sys.argv[1], "full-" + run).is_file()
    runs.append((created, run, event, conclusion, ids, crashed, fast))
if not runs:
    sys.exit("no virgil run of this commit has evidence")
union = set().union(*(r[4] for r in runs))
runs.sort(reverse=True)
for created, run, event, conclusion, ids, crashed, fast in runs:
    if event != "push" and conclusion == "success" and ids and ids == union and not crashed and not fast:
        for later, other, kind, ended in sorted(every, reverse=True):
            if later <= created or ended in ("success", "skipped", "neutral"):
                continue
            note = f"virgil run {other} ({kind}) of this commit is newer than run {run} and concluded {ended}"
            if ended != "cancelled":
                sys.exit(note + ": settle it before pinning")
            print(note, file=sys.stderr)
        print(run, created, event, conclusion, len(ids))
        sys.exit(0)
for created, run, event, conclusion, ids, crashed, fast in runs:
    why = ("a push run leaves out the integration tests" if event == "push"
           else "a manual run without the macOS jobs is not the full suite" if fast
           else f"concluded {conclusion}, not success" if conclusion != "success"
           else "a test worker crashed, so tests may be missing" if crashed
           else f"lacks {len(union - ids)} of the {len(union)} tests other runs of this commit hold")
    print(f"virgil run {run} ({event}, {len(ids)} tests): {why}", file=sys.stderr)
sys.exit("virgil evidence of this commit is incomplete: it needs a successful scheduled or full run "
         "(gh workflow run tests.yml -R benjaminpope/virgil --ref <branch or tag at the commit>)")
' "$1"
}

fetch_pinned() {  # OUTDIR/{latest,virgil}.jsonl for the virgil commit $commit, or that of the run $named_run
  local tmp list created id=$named_run status head= vv name got runs run event conclusion n
  tmp=$(mktemp -d)
  trap "rm -rf '${tmp:?}'" EXIT
  rm -f "${out:?}/latest.jsonl" "${out:?}/virgil.jsonl" "${out:?}/latest.source.json" "${out:?}/virgil.source.json"

  if [ -z "$named_run" ]; then  # the newest dispatch of HEAD, finished or not: it alone may be pinned
    head=$(git -C "$root" rev-parse HEAD) || die "cannot read the HEAD of $root"
    list=$(gh run list -R "$repo" -w tests.yml -e workflow_dispatch --commit "$head" -L 100 --json databaseId,createdAt,status \
      --jq '.[] | "\(.createdAt) \(.databaseId) \(.status)"') || die "listing the dispatched runs of $head failed"
    read -r created id status <<< "$(sort -r <<< "$list")"
    [ -n "$id" ] || die "no dispatched run at this checkout's HEAD $head; dispatch: \
gh workflow run tests.yml -R $repo --ref <branch> -f virgil_ref=$commit"
    [ "$status" = completed ] || die "run $id, the newest at HEAD, is $status"
  fi
  list=$(gh api "repos/$repo/actions/runs/$id/artifacts?per_page=100" --jq '.artifacts[]
    | select((.name | startswith("ref-evidence-")) and (.expired | not)) | "\(.workflow_run.head_sha) \(.name)"') \
    || die "looking up the artefacts of run $id failed"
  read -r vv name <<< "$list"
  [ -n "$name" ] || die "run $id has no ref-evidence artefact"
  gh run download "$id" -R "$repo" -n "$name" -D "$tmp/ref" || die "downloading $name of run $id failed"
  got=$(check_ref "$tmp/ref" "$commit") || die "run $id cannot be pinned: $got"
  commit=$got

  runs=$(gh run list -R "$virgil_repo" -w tests.yml --commit "$commit" -L 100 --json databaseId,createdAt,event,status,conclusion \
    --jq '.[] | select(.status == "completed" and .event != "pull_request") | "\(.createdAt) \(.databaseId) \(.event) \(.conclusion)"') \
    || die "listing virgil's runs of $commit failed"
  while read -r created run event conclusion; do
    [ -n "$run" ] || continue
    name=$(gh api "repos/$virgil_repo/actions/runs/$run/artifacts?per_page=100" \
      --jq '.artifacts[] | select((.name | startswith("virgil-evidence-")) and (.expired | not)) | .name') \
      || die "looking up the artefacts of virgil run $run failed"
    [ -n "$name" ] || continue
    if [ "$event" = workflow_dispatch ]; then  # only the full tier has macOS jobs
      got=$(gh api "repos/$virgil_repo/actions/runs/$run/jobs?per_page=100" --jq '.jobs[].name') \
        || die "listing the jobs of virgil run $run failed"
      ! grep -q '^macos' <<< "$got" || touch "$tmp/full-$run"
    fi
    gh run download "$run" -R "$virgil_repo" -n "${name%%$'\n'*}" -D "$tmp/virgil-$run" || die "downloading virgil run $run failed"
  done <<< "$runs"
  got=$(choose_virgil "$tmp" <<< "$runs") || die "no usable virgil evidence for $commit"
  read -r run created event conclusion n <<< "$got"
  python3 "$root/scripts/ingest_virgil_evidence.py" "$tmp/virgil-$run/junit-evidence.xml" "$tmp/virgil.jsonl" \
    --commit "$commit" --run-url "https://github.com/$virgil_repo/actions/runs/$run" || die "ingesting virgil run $run failed"

  mkdir -p "$out"
  cp "$tmp/ref/evidence.jsonl" "$out/latest.jsonl"
  cp "$tmp/virgil.jsonl" "$out/virgil.jsonl"
  printf '{"run_id": %s, "vv_commit": "%s", "virgil_commit": "%s", "url": "https://github.com/%s/actions/runs/%s"}\n' \
    "$id" "$vv" "$commit" "$repo" "$id" > "$out/latest.source.json"
  printf '{"run_id": %s, "date": "%s", "event": "%s", "conclusion": "%s", "virgil_commit": "%s", "url": "https://github.com/%s/actions/runs/%s"}\n' \
    "$run" "$created" "$event" "$conclusion" "$commit" "$virgil_repo" "$run" > "$out/virgil.source.json"
  echo "$out: virgil $commit, validation run $id, virgil run $run ($event, $n tests)"
}

if [ -n "$commit$named_run" ]; then fetch_pinned; exit 0; fi

rc=0; fetch_newest "$out/push" 0 0 push || rc=$?
[ "$rc" != 2 ] || { echo "no finished validation run on main" >&2; exit 1; }
[ "$rc" = 0 ] || exit 1
[ "$push_only" = 1 ] && exit 0
rc=0; fetch_newest "$out/full" "$full_max_age" 1 schedule workflow_dispatch || rc=$?
case $rc in
  0) ;;
  4|5) ;;  # too old, or the newest has none: said on stderr and in full.source.json, nothing else written
  2) echo "no weekly or manual run yet" >&2 ;;
  *) exit 1 ;;
esac
