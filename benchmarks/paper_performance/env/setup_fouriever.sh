#!/usr/bin/env bash
# Build ~/.cache/virgil-bench/venv-fouriever for the fouriever side of binary task T4 (MCMC).
# Usage: benchmarks/paper_performance/env/setup_fouriever.sh
# Then run binary/run_fouriever.py with that environment's python.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH="${VIRGIL_BENCH_HOME:-$HOME/.cache/virgil-bench}"
VENV="$BENCH/venv-fouriever"
[ -d "$VENV" ] || uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" -r "$HERE/requirements-fouriever.txt"
COMMIT=$(bash "$HERE/fetch_fouriever.sh" "$BENCH/src-fouriever")
# editable: at this commit pyproject.toml packages "fouriever" only, so a plain install omits fouriever.opticstools
uv pip install --python "$VENV/bin/python" --no-deps --reinstall-package fouriever -e "$BENCH/src-fouriever"
uv pip check --python "$VENV/bin/python"
echo "$COMMIT" > "$VENV/fouriever_commit"     # recorded in each fouriever row
echo "done: $VENV/bin/python"
