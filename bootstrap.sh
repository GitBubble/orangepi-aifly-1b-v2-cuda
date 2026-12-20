#!/usr/bin/env bash
# One-command Jupyter Notebook Cell / Terminal bootstrap for OrangePi-AIfly-1B v2.1 (ModelScope 24 GB CUDA).
# Safe to re-run: pulls latest scripts and auto-resumes CPT/SFT checkpoints in /mnt/workspace/aifly_v2/.
set -euo pipefail

export PYTHONUNBUFFERED=1
WORK_BASE="${WORK_BASE:-/mnt/workspace}"
REPO_DIR="${WORK_BASE}/orangepi-aifly-1b-v2-cuda"
LOG_FILE="${WORK_BASE}/aifly_v2_run.log"

URLS=(
  "https://ghfast.top/https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda.git"
  "https://gh-proxy.com/https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda.git"
  "https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda.git"
)

mkdir -p "${WORK_BASE}"
cd "${WORK_BASE}"

if [[ -d "${REPO_DIR}/.git" ]]; then
  echo "[bootstrap] Updating existing repo at ${REPO_DIR}..."
  cd "${REPO_DIR}"
  if ! git pull --ff-only; then
    for u in "${URLS[@]}"; do
      echo "[bootstrap] Trying pull from ${u}..."
      if git pull --ff-only "${u}" main; then
        break
      fi
    done
  fi
else
  CLONED=0
  for u in "${URLS[@]}"; do
    echo "[bootstrap] Trying git clone from ${u}..."
    rm -rf "${REPO_DIR}"
    if git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=15 clone --depth 1 "${u}" "${REPO_DIR}"; then
      CLONED=1
      break
    fi
  done
  if [[ "${CLONED}" -ne 1 ]]; then
    echo "[bootstrap] ERROR: Failed to clone repository from all endpoints." >&2
    exit 1
  fi
  cd "${REPO_DIR}"
fi

echo "[bootstrap] Starting v2.1 pipeline (logging to ${LOG_FILE})..."
bash run_modelscope.sh 2>&1 | tee -a "${LOG_FILE}"
