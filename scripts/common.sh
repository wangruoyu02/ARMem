#!/usr/bin/env bash
set -euo pipefail
ARMEM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONDONTWRITEBYTECODE=1
cd "${ARMEM_ROOT}"
