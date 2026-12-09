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
echo "$sha" > "$root/vr1_lock.sha256"
echo "requirements-vr1.txt sha256 $sha"
[ -z "${GITHUB_STEP_SUMMARY:-}" ] || echo "lock requirements-vr1.txt sha256 \`$sha\` (virgil $virgil_ref, virgil-vlti $vlti_ref)" >> "$GITHUB_STEP_SUMMARY"
[ -z "${GITHUB_ENV:-}" ] || echo "VV_LOCK_SHA256=$sha" >> "$GITHUB_ENV"
