#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo 'Create the local environment first: conda env create --prefix ./.venv -f environment.yml' >&2
    exit 1
fi
mkdir -p testbed_runs
exec "$PYTHON" -B testbed/live_monitor.py "$@"
