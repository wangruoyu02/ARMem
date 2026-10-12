#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
export XDG_CACHE_HOME="${ARMEM_ROOT}/.cache"
export TORCHINDUCTOR_CACHE_DIR="${ARMEM_ROOT}/.cache/inductor"
export TRITON_CACHE_DIR="${ARMEM_ROOT}/.cache/triton"
export TMPDIR="${ARMEM_ROOT}/.cache/tmp"
export HF_HOME="${ARMEM_ROOT}/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "${TMPDIR}"
for stage in stage1 stage2; do
    export PYTHONPATH="${ARMEM_ROOT}/stages/${stage}:${ARMEM_ROOT}:${ARMEM_ROOT}/.local/testdeps"
    "${PYTHON_BIN}" -m pytest "${ARMEM_ROOT}/stages/${stage}/tests" -q -p no:cacheprovider --basetemp="${ARMEM_ROOT}/.cache/pytest-${stage}" "$@"
done
export PYTHONPATH="${ARMEM_ROOT}:${ARMEM_ROOT}/stages/stage2:${ARMEM_ROOT}/.local/testdeps"
"${PYTHON_BIN}" -m pytest "${ARMEM_ROOT}/tests" -q -p no:cacheprovider --basetemp="${ARMEM_ROOT}/.cache/pytest-launch" "$@"
