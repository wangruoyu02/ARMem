#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/upload_checkpoint.sh CHECKPOINT [REPO_ID] [PATH_IN_REPO]

Upload one checkpoint file. Defaults: wry43/ARMem and armem_stage2.pt.
Authenticate first with: hf auth login

Example:
  bash scripts/upload_checkpoint.sh checkpoints/armem_stage2.pt \
    wry43/ARMem armem_stage2.pt
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi
if [[ $# -lt 1 || $# -gt 3 ]]; then
    usage >&2
    exit 2
fi

checkpoint="$1"
repo_id="${2:-wry43/ARMem}"
repo_path="${3:-armem_stage2.pt}"
hf_bin="${HF_BIN:-hf}"

if [[ ! -f "$checkpoint" || ! -s "$checkpoint" ]]; then
    printf 'ERROR: checkpoint must be a nonempty regular file: %s\n' "$checkpoint" >&2
    exit 2
fi
if [[ "$repo_path" == /* || "$repo_path" == */ || "$repo_path" == *'..'* ]]; then
    printf 'ERROR: PATH_IN_REPO must be a relative file path without ..\n' >&2
    exit 2
fi
if ! command -v "$hf_bin" >/dev/null 2>&1; then
    printf 'ERROR: Hugging Face CLI not found: %s (see docs/huggingface.md)\n' "$hf_bin" >&2
    exit 2
fi

exec "$hf_bin" upload "$repo_id" "$checkpoint" "$repo_path" \
    --repo-type model --commit-message "Upload ARMem checkpoint"
