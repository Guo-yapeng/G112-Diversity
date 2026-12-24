#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
PY=${PYTHON:-python}
"$PY" -I -B scripts/verify.py
if [[ "${1:-}" == "--verify-only" ]]; then exit 0; fi
"$PY" -I -B -u scripts/replay.py "$@"
