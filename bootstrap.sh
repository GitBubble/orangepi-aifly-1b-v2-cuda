#!/usr/bin/env bash
# One-command Jupyter Notebook Cell / Terminal bootstrap for OrangePi-AIfly-1B v2.1 (ModelScope 24 GB CUDA).
# Safe to re-run: pulls latest scripts and auto-resumes CPT/SFT checkpoints in /mnt/workspace/aifly_v2/.
set -euo pipefail

export PYTHONUNBUFFERED=1
WORK_BASE="${WORK_BASE:-/mnt/workspace}"
REPO_DIR="${WORK_BASE}/orangepi-aifly-1b-v2-cuda"
LOG_FILE="${WORK_BASE}/aifly_v2_run.log"
MIRROR_URL="https://ghfast.top/https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda.git"
DIRECT_URL="https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda.git"

mkdir -p "${WORK_BASE}"
cd "${WORK_BASE}"

if [[ -d "${REPO_DIR}/.git" ]]; then
  echo "[bootstrap] Updating existing repo at ${REPO_DIR}..."
  cd "${REPO_DIR}"
  if ! git pull --ff-only; then
    echo "[bootstrap] Default remote pull failed; trying fallback URL..."
    CUR_URL="$(git remote get-url origin || true)"
    if [[ "${CUR_URL}" == *"ghfast.top"* ]]; then
      git pull --ff-only "${DIRECT_URL}" main || true
    else
      git pull --ff-only "${MIRROR_URL}" main || true
    fi
  fi
else
  echo "[bootstrap] Cloning GitBubble/orangepi-aifly-1b-v2-cuda..."
  if ! git clone --depth 1 "${MIRROR_URL}" "${REPO_DIR}"; then
    echo "[bootstrap] ghfast.top mirror unavailable; falling back to github.com..."
    rm -rf "${REPO_DIR}"
    git clone --depth 1 "${DIRECT_URL}" "${REPO_DIR}"
  fi
  cd "${REPO_DIR}"
fi

echo "[bootstrap] Starting v2.1 pipeline (logging to ${LOG_FILE})..."
bash run_modelscope.sh 2>&1 | tee -a "${LOG_FILE}"
