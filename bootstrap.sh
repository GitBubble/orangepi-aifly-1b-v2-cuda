#!/usr/bin/env bash
# Zero-curl Jupyter Notebook Cell / Terminal bootstrap for OrangePi-AIfly-1B v2.1 (ModelScope 24 GB CUDA).
# Safe to re-run: pulls latest scripts and auto-resumes CPT/SFT checkpoints in /mnt/workspace/aifly_v2/.
set -euo pipefail

export PYTHONUNBUFFERED=1
WORK_BASE="${WORK_BASE:-/mnt/workspace}"
REPO_DIR="${WORK_BASE}/orangepi-aifly-1b-v2-cuda"
LOG_FILE="${WORK_BASE}/aifly_v2_run.log"

URLS=(
  "https://gh-proxy.com/https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda.git"
  "https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda.git"
  "https://ghfast.top/https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda.git"
)

mkdir -p "${WORK_BASE}"
cd "${WORK_BASE}"

if command -v git >/dev/null 2>&1; then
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
      echo "[bootstrap] git clone failed; falling back to Python zipball download..."
      python3 - <<'PY'
import os, shutil, urllib.request, zipfile
base = os.environ.get("WORK_BASE", "/mnt/workspace")
repo = os.path.join(base, "orangepi-aifly-1b-v2-cuda")
zpath = os.path.join(base, "v2_repo.zip")
raw = "https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda/archive/refs/heads/main.zip"
for pfx in ("https://gh-proxy.com/", "", "https://ghfast.top/"):
    try:
        req = urllib.request.Request(pfx + raw, headers={"User-Agent": "python-urllib/3"})
        with urllib.request.urlopen(req, timeout=45) as r, open(zpath, "wb") as f:
            shutil.copyfileobj(r, f)
        shutil.rmtree(repo, ignore_errors=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(base)
        os.rename(os.path.join(base, "orangepi-aifly-1b-v2-cuda-main"), repo)
        os.remove(zpath)
        print("[bootstrap] Zipball download OK")
        break
    except Exception as e:
        print(f"[bootstrap] Zipball failed ({pfx}): {e}")
else:
    raise SystemExit("ERROR: Failed to fetch repository from all endpoints.")
PY
    fi
    cd "${REPO_DIR}"
  fi
else
  echo "[bootstrap] git not installed; downloading repo zipball via pure Python..."
  python3 - <<'PY'
import os, shutil, urllib.request, zipfile
base = os.environ.get("WORK_BASE", "/mnt/workspace")
repo = os.path.join(base, "orangepi-aifly-1b-v2-cuda")
zpath = os.path.join(base, "v2_repo.zip")
raw = "https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda/archive/refs/heads/main.zip"
for pfx in ("https://gh-proxy.com/", "", "https://ghfast.top/"):
    try:
        req = urllib.request.Request(pfx + raw, headers={"User-Agent": "python-urllib/3"})
        with urllib.request.urlopen(req, timeout=45) as r, open(zpath, "wb") as f:
            shutil.copyfileobj(r, f)
        shutil.rmtree(repo, ignore_errors=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(base)
        os.rename(os.path.join(base, "orangepi-aifly-1b-v2-cuda-main"), repo)
        os.remove(zpath)
        print("[bootstrap] Zipball download OK")
        break
    except Exception as e:
        print(f"[bootstrap] Zipball failed ({pfx}): {e}")
else:
    raise SystemExit("ERROR: Failed to fetch repository from all endpoints.")
PY
  cd "${REPO_DIR}"
fi

echo "[bootstrap] Starting v2.1 pipeline (logging to ${LOG_FILE})..."
bash run_modelscope.sh 2>&1 | tee -a "${LOG_FILE}"
