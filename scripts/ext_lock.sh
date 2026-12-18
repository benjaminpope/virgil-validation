#!/usr/bin/env bash
# Regenerate the locks of the external-code environments (VR-1; debt 1 of trust/audit/external_fairness.md).
#
#   scripts/ext_lock.sh [ehtim mpol mpol-cu126 fouriever orbitize alma candid]
#
# requirements-ext-<env>.in (the top-level pins) -> requirements-ext-<env>.txt: every transitive dependency at an exact
# version with hashes, for Linux x86_64 (CI and OzSTAR), as scripts/setup_external.sh installs them (--no-deps --require-hashes).
# `mpol` is the CPU-torch lock and `mpol-cu126` the CUDA one (MPOL_TORCH_INDEX); both resolve the same requirements-ext-mpol.in.
# visread is installed without its CASA dependency in `mpol` (as setup_external.sh did), so it is appended to that lock separately.
# src/evidence/fields.py hashes every requirements-ext-*.txt into the evidence header (`ext_lock_hashes`).
# Regenerate only deliberately: a changed lock is a changed environment, and after the freeze an N3 change.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 0 ] && set -- ehtim mpol mpol-cu126 fouriever orbitize alma candid
for name in "$@"; do
  in="$root/requirements-ext-${name%-cu126}.in"; out="$root/requirements-ext-$name.txt"
  py=3.12; [ "$name" = alma ] && py=3.11
  backend=(); case "$name" in mpol) backend=(--torch-backend cpu) ;; mpol-cu126) backend=(--torch-backend cu126) ;; esac
  uv pip compile -q --python-version "$py" --python-platform x86_64-manylinux_2_28 --generate-hashes ${backend[@]+"${backend[@]}"} \
    --custom-compile-command "scripts/ext_lock.sh $name" -o "$out" "$in"
  if [ "${name%-cu126}" = mpol ]; then
    echo "visread==0.0.5" > "$root/.visread.in.tmp"
    uv pip compile -q --no-deps --python-version "$py" --python-platform x86_64-manylinux_2_28 --generate-hashes \
      --custom-compile-command "scripts/ext_lock.sh $name" -o "$root/.visread.txt.tmp" "$root/.visread.in.tmp"
    grep -v '^#' "$root/.visread.txt.tmp" >> "$out"; rm -f "$root/.visread.in.tmp" "$root/.visread.txt.tmp"
  fi
  echo "$out: $(grep -c '^[a-z0-9]' "$out") packages"
done
