#!/usr/bin/env bash
# Check the interpreter, then hand the experiment checks to Python.
# Usage, from anywhere:
#   ./scripts/check_env.sh
#   ./scripts/check_env.sh --strict
#   ./scripts/check_env.sh --config configs/default.yaml

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if command -v python >/dev/null 2>&1; then
  PY=python
elif command -v python3 >/dev/null 2>&1; then
  PY=python3
else
  echo "python is not on PATH." >&2
  exit 1
fi

"$PY" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)' \
  || {
    echo "Python is older than 3.9." >&2
    exit 1
  }

exec "$PY" scripts/check_env.py "$@"
