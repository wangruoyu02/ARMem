#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
"${PYTHON_BIN}" "${ARMEM_ROOT}/armem.py" train --stage stage1 --check-only --inspect-checkpoint "$@"
"${PYTHON_BIN}" "${ARMEM_ROOT}/armem.py" train --stage stage2 --check-only --inspect-checkpoint "$@"
"${PYTHON_BIN}" "${ARMEM_ROOT}/armem.py" infer --check-only --inspect-checkpoint "$@"
