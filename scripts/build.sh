#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
"${PYTHON:-python3}" -m pip install '.[test]'
"${PYTHON:-python3}" -m pytest tests -q
