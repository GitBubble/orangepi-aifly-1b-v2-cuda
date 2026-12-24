#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Fast HTTP-zipball bootstrap for OrangePi-AIfly-1B v2.1 (ModelScope 24 GB CUDA).
# Avoids hanging git-clone-over-proxy; uses pure Python HTTP GET with strict 20s timeout
# across live-verified CN mirrors, extracts in ~1s, and auto-resumes checkpoints in /mnt/workspace/aifly_v2/.
set -euo pipefail

export PYTHONUNBUFFERED=1
WORK_BASE="${WORK_BASE:-/mnt/workspace}"
REPO_DIR="${WORK_BASE}/orangepi-aifly-1b-v2-cuda"
LOG_FILE="${WORK_BASE}/aifly_v2_run.log"

mkdir -p "${WORK_BASE}"
cd "${WORK_BASE}"

echo "[bootstrap] Downloading latest orangepi-aifly-1b-v2-cuda (HTTP zipball, zero git hang)..."
WORK_BASE="${WORK_BASE}" REPO_DIR="${REPO_DIR}" python3 - <<'PY'
import os, shutil, socket, time, urllib.request, zipfile

socket.setdefaulttimeout(20)
work_base = os.environ["WORK_BASE"]
repo_dir = os.environ["REPO_DIR"]
zpath = os.path.join(work_base, "v2_repo.zip")
raw = "https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda/archive/refs/heads/main.zip"
prefixes = [
    "https://gh.llkk.cc/",
    "https://gh-proxy.com/",
    "https://v6.gh-proxy.com/",
    "",
]

ok = False
for pfx in prefixes:
    url = pfx + raw
    t0 = time.time()
    print(f"[bootstrap] Trying {url} ...", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r, open(zpath + ".tmp", "wb") as f:
            total = 0
            while True:
                chunk = r.read(65536)
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
        os.replace(zpath + ".tmp", zpath)
        if total < 50_000 or not zipfile.is_zipfile(zpath):
            raise RuntimeError(f"invalid zip ({total} bytes)")
        print(f"[bootstrap] Downloaded {total/1024:.1f} KiB in {time.time()-t0:.2f}s", flush=True)
        ok = True
        break
    except Exception as e:
        print(f"[bootstrap] Failed ({e})", flush=True)

if not ok:
    raise SystemExit("[bootstrap] ERROR: Failed to download repo zip from all endpoints.")

extract_dir = os.path.join(work_base, "orangepi-aifly-1b-v2-cuda-main")
shutil.rmtree(extract_dir, ignore_errors=True)
with zipfile.ZipFile(zpath) as zf:
    zf.extractall(work_base)
os.remove(zpath)
shutil.rmtree(repo_dir, ignore_errors=True)
os.rename(extract_dir, repo_dir)
print(f"[bootstrap] Extracted cleanly -> {repo_dir}", flush=True)
PY

cd "${REPO_DIR}"
chmod +x run_modelscope.sh bootstrap.sh
echo "[bootstrap] Starting v2.1 pipeline (logging to ${LOG_FILE})..."
bash run_modelscope.sh 2>&1 | tee -a "${LOG_FILE}"
