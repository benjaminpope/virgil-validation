#!/usr/bin/env bash
# Install CANDID (Mérand, Gallenne et al.; github.com/amerand/CANDID) at a
# pinned commit into its own environment, .venv-candid. CANDID has no PyPI
# release and states no licence, so it is installed and called, never
# vendored. src/external_bridge/candid_bridge.py runs it in a subprocess
# (candid_worker.py). The clone is reset to the pinned commit and cleaned,
# so the installed code is exactly that commit.
set -euo pipefail
CANDID_SHA=c255e908f721a99c8ecdd5576f949a6fe0efee83
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC="$ROOT/.external/candid-src"
if [ ! -d "$SRC/.git" ]; then
  git clone -q https://github.com/amerand/CANDID "$SRC"
fi
git -C "$SRC" fetch -q origin
git -C "$SRC" checkout -q --force --detach "$CANDID_SHA"
git -C "$SRC" clean -q -f -d -x
uv venv -q --allow-existing --python 3.12 "$ROOT/.venv-candid"
lock="$ROOT/requirements-ext-candid.txt"  # its dependencies, all versions and hashes (scripts/ext_lock.sh); candid itself is the pinned commit
if [ "$(uname)" = Linux ] && [ "$(uname -m)" = x86_64 ]; then
  uv pip sync -q --python "$ROOT/.venv-candid/bin/python" --require-hashes "$lock"  # exactly the lock; candid follows
  uv pip install -q --no-deps --no-build-isolation --reinstall-package candid --python "$ROOT/.venv-candid/bin/python" "$SRC"  # setuptools comes from the lock
else
  uv pip install -q --reinstall-package candid --python "$ROOT/.venv-candid/bin/python" "$SRC"  # not reproducible: the lock is Linux x86_64
fi
git -C "$SRC" clean -q -f -d -x  # the build left files behind; the install is a copy
echo "CANDID $CANDID_SHA in $ROOT/.venv-candid"
