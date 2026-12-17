#!/usr/bin/env bash
# The VR-1 environment from the lock (V12). One script, so the release workflow (setup-vv) and the cluster image
# (ozstar_scripts scripts/virgil_sif/virgil-vr1.def, V09) install the same thing and record the same hash.
#
#   scripts/vr1_lock.sh PYTHON VIRGIL_REF VLTI_REF
#
# Installs requirements-vr1.txt with --no-deps (it is the whole third-party closure), then virgil-astro at VIRGIL_REF,
# virgil-vlti at VLTI_REF and this checkout (editable), all --no-deps, and fails if `uv pip check` finds anything missing.
# Prints and writes `vr1_lock.sha256` (the sha256 of requirements-vr1.txt); with GITHUB_STEP_SUMMARY set, adds it there.
set -euo pipefail
py=$1 virgil_ref=$2 vlti_ref=$3
root=$(cd "$(dirname "$0")/.." && pwd)
lock="$root/requirements-vr1.txt"
sha=$( (sha256sum "$lock" 2>/dev/null || shasum -a 256 "$lock") | cut -d' ' -f1)
uv pip install --python "$py" --no-deps -r "$lock"
uv pip install --python "$py" --no-deps \
  "virgil-astro @ git+https://github.com/benjaminpope/virgil@$virgil_ref" \
  "virgil-vlti @ git+https://github.com/benjaminpope/virgil-vlti@$vlti_ref" \
  -e "$root"
uv pip check --python "$py"
# `uv pip check` sees only base requirements. The extras of virgil-astro and of vv must be satisfied by the lock too: a dry-run
# install of them must change nothing but vv itself (else the tag, or vv, needs something the lock lacks, and importorskip would hide it).
dry=$(uv pip install --python "$py" --dry-run \
  "virgil-astro[orbits,radio,pipeline] @ git+https://github.com/benjaminpope/virgil@$virgil_ref" \
  "virgil-vlti @ git+https://github.com/benjaminpope/virgil-vlti@$vlti_ref" \
  -e "$root[external,polar-disk]" 2>&1) || { echo "$dry"; exit 1; }
# an editable install always shows as a reinstall of vv itself; any other + / - / ~ line is a missing or changed package
if echo "$dry" | grep -E '^ [-+~] ' | grep -vq 'virgil-validation'; then
  echo "the extras are not satisfied by requirements-vr1.txt:"; echo "$dry"; exit 1
fi
echo "$sha" > "$root/vr1_lock.sha256"
echo "requirements-vr1.txt sha256 $sha"
# what the readout compares (`lock.env` against the evidence header's `lock_hash`) is the installed environment, not the file;
# print it too. Steps after this script (setup-vv's casatools override) can change it: setup-vv records it again at its end.
echo "environment lock_hash $(PYTHONPATH="$root/src" "$py" -c 'from evidence.fields import lock_hash; print(lock_hash())')"
[ -z "${GITHUB_STEP_SUMMARY:-}" ] || echo "lock requirements-vr1.txt sha256 \`$sha\` (virgil $virgil_ref, virgil-vlti $vlti_ref)" >> "$GITHUB_STEP_SUMMARY"
[ -z "${GITHUB_ENV:-}" ] || echo "VV_LOCK_SHA256=$sha" >> "$GITHUB_ENV"
