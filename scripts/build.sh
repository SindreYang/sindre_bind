#!/usr/bin/env bash
# Linux 本地构建、安装及回归测试，默认使用 Clang 18。
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
export CC="${CC:-clang-18}"
export CXX="${CXX:-clang++-18}"
command -v "$CC" >/dev/null || { echo "Missing compiler: $CC (set CC/CXX to override)" >&2; exit 1; }
command -v "$CXX" >/dev/null || { echo "Missing compiler: $CXX (set CC/CXX to override)" >&2; exit 1; }
"${PYTHON:-python3}" -m pip install '.[test]'
"${PYTHON:-python3}" -m pytest tests -q
