#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Backward-compatible ModelScope CUDA entrypoint (delegates to unified CUDA + Apple MPS run_pipeline.sh).
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WORK_DIR="${WORK_DIR:-/mnt/workspace/aifly_v2}"
exec bash "${REPO_DIR}/run_pipeline.sh" --device "${DEVICE:-auto}" "$@"
