#!/usr/bin/env bash
# Fetch fouriever's source at the pinned commit into DIR, without its data: the repository holds about 1.7 GB of data
# files at this commit, so only the package directory and the root files are fetched (under 1 MB).
# Usage: env/fetch_fouriever.sh DIR
set -euo pipefail
DIR=${1:?usage: fetch_fouriever.sh DIR}
COMMIT=0aaffe09252be95a7664fae8feb9e87650ae5711
if [ "$(git -C "$DIR" rev-parse HEAD 2>/dev/null || true)" != "$COMMIT" ]; then
  git init -q "$DIR"
  git -C "$DIR" remote add origin https://github.com/kammerje/fouriever 2>/dev/null || true
  git -C "$DIR" sparse-checkout set fouriever
  git -C "$DIR" fetch -q --depth 1 --filter=blob:none origin "$COMMIT"
  git -C "$DIR" checkout -q --detach FETCH_HEAD
fi
[ "$(git -C "$DIR" rev-parse HEAD)" = "$COMMIT" ] && git -C "$DIR" diff --quiet HEAD
echo "$COMMIT"
