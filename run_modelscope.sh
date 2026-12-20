#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# End-to-End 24 GB CUDA Training & Dual-Gate Verification Runner for ModelScope Notebook
# Target image: ubuntu22.04-cuda13.0.3-py312-torch2.13.0-1.40.1 (single 24 GB NVIDIA GPU)
# Pipeline: Download v2.1-data -> Stage-1 Full-Param CPT -> 30-Probe Cloze -> Stage-2 KL-SFT + Merge -> Gate A (97) -> Gate B (12) -> Gate C (10) -> SUMMARY.md
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-/mnt/workspace/aifly_v2}"
DATA_DIR="${WORK_DIR}/data_v2"
CKPT_DIR="${WORK_DIR}/checkpoints"
LOG_DIR="${WORK_DIR}/logs"
BASE_MODEL_DIR="${WORK_DIR}/base_model"
CPT_OUT="${CKPT_DIR}/orangepi_aifly_1b_v2_cpt_bf16"
SFT_OUT="${CKPT_DIR}/orangepi_aifly_1b_v2_sft_bf16"

GITHUB_REPO="${GITHUB_REPO:-GitBubble/orangepi-aifly-1b-v2-cuda}"
RELEASE_TAG="${RELEASE_TAG:-v2.1-data}"
TARBALL_NAME="aifly_v2_datasets.tar.gz"
MODEL_ID="${MODEL_ID:-OpenBMB/MiniCPM5-1B}"

mkdir -p "${WORK_DIR}" "${DATA_DIR}" "${CKPT_DIR}" "${LOG_DIR}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

log() { echo "[$(date '+%F %T')] $*" | tee -a "${LOG_DIR}/pipeline.log"; }

log "=== OrangePi-AIfly-1B v2 CUDA Pipeline (WORK_DIR=${WORK_DIR}) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "${LOG_DIR}/pipeline.log" || true
python3 --version | tee -a "${LOG_DIR}/pipeline.log"

# 1. Install only missing lightweight Python dependencies (NEVER install flash-attn!)
log "Step 1/7: Checking Python dependencies..."
python3 - <<'PY'
import importlib, subprocess, sys
pkgs = [
    ("transformers", "transformers>=4.46.0"),
    ("safetensors", "safetensors"),
    ("accelerate", "accelerate"),
    ("modelscope", "modelscope"),
    ("sentencepiece", "sentencepiece"),
]
missing = []
for mod, spec in pkgs:
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(spec)
if missing:
    print("Installing missing packages:", missing, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", *missing])
else:
    print("All required lightweight packages already installed.", flush=True)
PY

# 2. Fetch v2.0-data tarball from public GitHub Release with mirror fallback
if [ ! -f "${DATA_DIR}/cpt_v2_train.jsonl" ] || [ ! -f "${DATA_DIR}/sft_v2_train.jsonl" ]; then
    log "Step 2/7: Fetching ${TARBALL_NAME} from Release ${RELEASE_TAG}..."
    RAW_URL="https://github.com/${GITHUB_REPO}/releases/download/${RELEASE_TAG}/${TARBALL_NAME}"
    SHA_URL="https://github.com/${GITHUB_REPO}/releases/download/${RELEASE_TAG}/SHA256SUMS.txt"
    MIRRORS=(
        "${RAW_URL}"
        "https://ghfast.top/${RAW_URL}"
        "https://gh-proxy.com/${RAW_URL}"
    )
    TAR_PATH="${WORK_DIR}/${TARBALL_NAME}"
    DOWNLOADED=0
    for url in "${MIRRORS[@]}"; do
        log "  Trying: ${url}"
        if curl -fL --connect-timeout 15 --retry 2 -o "${TAR_PATH}" "${url}"; then
            DOWNLOADED=1
            break
        fi
    done
    if [ "${DOWNLOADED}" -ne 1 ]; then
        log "ERROR: Failed to download ${TARBALL_NAME} from all mirrors."
        exit 1
    fi
    # Verify SHA-256 if SHA256SUMS.txt reachable
    for m_prefix in "" "https://ghfast.top/" "https://gh-proxy.com/"; do
        if curl -fsL --connect-timeout 10 -o "${WORK_DIR}/SHA256SUMS.txt" "${m_prefix}${SHA_URL}"; then
            (cd "${WORK_DIR}" && sha256sum -c SHA256SUMS.txt)
            break
        fi
    done
    tar -xzf "${TAR_PATH}" -C "${DATA_DIR}"
    ls -lh "${DATA_DIR}"
else
    log "Step 2/7: SKIP — datasets already present in ${DATA_DIR}."
fi

# 3. Stage-1 Full-Parameter BF16 CPT
if [ ! -f "${CPT_OUT}/model.safetensors" ]; then
    log "Step 3/7: Running Stage-1 Full-Parameter BF16 CPT -> ${CPT_OUT}..."
    python3 -u "${REPO_DIR}/train/train_cpt_v2_cuda.py" \
        --model-id "${MODEL_ID}" \
        --base-dir "${BASE_MODEL_DIR}" \
        --train-jsonl "${DATA_DIR}/cpt_v2_train.jsonl" \
        --val-jsonl "${DATA_DIR}/cpt_v2_val.jsonl" \
        --out-dir "${CPT_OUT}" \
        --resume-dir "${CKPT_DIR}/cpt_latest" \
        --metrics-out "${LOG_DIR}/cpt_v2_metrics.json" \
        --seq-len 2048 --micro-batch 2 --grad-accum 32 --lm-head-chunk 512 \
        --peak-lr 2.5e-5 --min-lr 2.5e-6 --adam8bit auto --save-every 50 \
        2>&1 | tee "${LOG_DIR}/stage1_cpt_v2.log"
else
    log "Step 3/7: SKIP — ${CPT_OUT}/model.safetensors already exists."
fi

# 4. 30-Probe Zero-Shot Cloze Eval (Stock vs v2 CPT)
if [ ! -f "${LOG_DIR}/cpt_cloze_report.json" ]; then
    log "Step 4/7: Running 30-Probe Zero-Shot Cloze Eval..."
    python3 -u "${REPO_DIR}/eval/eval_cpt_cloze.py" \
        --stock-model "${BASE_MODEL_DIR}" \
        --cpt-model "${CPT_OUT}" \
        --out "${LOG_DIR}/cpt_cloze_report.json" \
        2>&1 | tee "${LOG_DIR}/cpt_cloze.log"
else
    log "Step 4/7: SKIP — ${LOG_DIR}/cpt_cloze_report.json already exists."
fi

# 5. Stage-2 KL-Anchored LoRA SFT + FP32-Verified Merge
if [ ! -f "${SFT_OUT}/model.safetensors" ]; then
    log "Step 5/7: Running Stage-2 KL-Anchored LoRA SFT + FP32 Merge -> ${SFT_OUT}..."
    python3 -u "${REPO_DIR}/train/train_sft_v2_cuda.py" \
        --base-dir "${CPT_OUT}" \
        --train-jsonl "${DATA_DIR}/sft_v2_train.jsonl" \
        --val-jsonl "${DATA_DIR}/sft_v2_val.jsonl" \
        --lora-out "${CKPT_DIR}/stage2_v2_lora.pt" \
        --resume-ckpt "${CKPT_DIR}/sft_resume_state.pt" \
        --merged-out "${SFT_OUT}" \
        --metrics-out "${LOG_DIR}/sft_v2_metrics.json" \
        --merge-report-out "${LOG_DIR}/sft_v2_merge_report.json" \
        --epochs 2 --lora-r 64 --lora-alpha 128 --eff-batch 32 \
        --peak-lr 5.0e-5 --min-lr 5.0e-6 --lambda-kl 0.08 --save-every 50 \
        2>&1 | tee "${LOG_DIR}/stage2_sft_v2.log"
else
    log "Step 5/7: SKIP — ${SFT_OUT}/model.safetensors already exists."
fi

# 6. Dual-Gate Verification (Gate A: 97-case + Gate B: 12-case Dual-Core + board_docs)
if [ ! -f "${LOG_DIR}/stage2_v2_report.json" ]; then
    log "Step 6a/7: Running Gate A (97-Case Held-Out Eval)..."
    python3 -u "${REPO_DIR}/eval/score_eval.py" \
        --model "${SFT_OUT}" \
        --device cuda \
        --preds-out "${LOG_DIR}/stage2_v2_preds.jsonl" \
        --report-out "${LOG_DIR}/stage2_v2_report.json" \
        2>&1 | tee "${LOG_DIR}/gate_a_eval.log"
fi

if [ ! -f "${LOG_DIR}/stage2_v2_dualcore_report.json" ]; then
    log "Step 6b/8: Running Gate B (12-Case Disjoint Dual-Core + board_docs Eval)..."
    python3 -u "${REPO_DIR}/eval/eval_dualcore_v2.py" \
        --model "${SFT_OUT}" \
        --manual-json "${REPO_DIR}/data/aifly_user_manual_sections.json" \
        --train-jsonl "${DATA_DIR}/sft_v2_train.jsonl" \
        --out "${LOG_DIR}/stage2_v2_dualcore_report.json" \
        2>&1 | tee "${LOG_DIR}/gate_b_eval.log"
fi

if [ ! -f "${LOG_DIR}/gate_c_apps_report.json" ]; then
    log "Step 7/8: Running Gate C (10-Case Compiler-Verified AIfly-Code-App-10 + AIFLY助手 Identity Eval)..."
    python3 -u "${REPO_DIR}/eval/eval_aifly_apps_10.py" \
        --model "${SFT_OUT}" \
        --train-jsonl "${DATA_DIR}/sft_v2_train.jsonl" \
        --out "${LOG_DIR}/gate_c_apps_report.json" \
        2>&1 | tee "${LOG_DIR}/gate_c_eval.log"
fi

# 8. Write SUMMARY.md and optionally upload checkpoint
log "Step 8/8: Generating ${WORK_DIR}/SUMMARY.md..."
python3 - <<PY
import json
from pathlib import Path

work = Path("${WORK_DIR}")
logs = work / "logs"

def load(name):
    p = logs / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

cpt = load("cpt_v2_metrics.json")
cloze = load("cpt_cloze_report.json")
sft = load("sft_v2_metrics.json")
ga = load("stage2_v2_report.json")
gb = load("stage2_v2_dualcore_report.json")
gc_rep = load("gate_c_apps_report.json")

lines = [
    "# OrangePi-AIfly-1B v2 (24 GB CUDA) Run Summary",
    "",
    "## Stage-1 Full-Param CPT",
    f"- Wall time: {cpt.get('train_min')} min | Avg tok/s: {cpt.get('avg_tok_per_sec')} | Peak VRAM: {cpt.get('peak_vram_gb')} GB | Final loss: {cpt.get('final_loss')}",
    f"- Val Before: `{cpt.get('val_before')}`",
    f"- Val After : `{cpt.get('val_after')}`",
    f"- 30-Probe Cloze: Stock `{cloze.get('stock', {}).get('passed')}/30` -> CPT v2 **`{cloze.get('cpt_v2', {}).get('passed')}/30`** (margin Δ `{cloze.get('delta_mean_margin')}`)",
    "",
    "## Stage-2 KL-Anchored LoRA SFT + FP32 Merge",
    f"- Wall time: {sft.get('train_min')} min | Avg tok/s: {sft.get('avg_tok_per_sec')} | Peak VRAM: {sft.get('peak_vram_gb')} GB",
    f"- Merge FP32 top1_match: `{sft.get('merge_report', {}).get('fp32_full_top1_match')}` | cos: `{sft.get('merge_report', {}).get('fp32_full_cos')}`",
    "",
    "## Gate A: 97-Case Held-Out Benchmark",
    f"- **Overall**: **`{ga.get('overall_pass_rate', 0)*100:.2f}%`** ({ga.get('total_cases')} cases)",
    f"- AIfly-Chat-30: `{ga.get('suites', {}).get('AIfly-Chat-30', {}).get('pass_rate', 0)*100:.2f}%` (neg_false_trigger: `{ga.get('suites', {}).get('AIfly-Chat-30', {}).get('neg_false_trigger_rate')}`)",
    f"- AIfly-Agent-30: `{ga.get('suites', {}).get('AIfly-Agent-30', {}).get('pass_rate', 0)*100:.2f}%`",
    f"- AIfly-Code-25: `{ga.get('suites', {}).get('AIfly-Code-25', {}).get('pass_rate', 0)*100:.2f}%` (syntax: `{ga.get('suites', {}).get('AIfly-Code-25', {}).get('syntax_pass_rate', 0)*100:.2f}%`)",
    f"- LongCtx-4K-16K: `{ga.get('suites', {}).get('LongCtx-4K-16K', {}).get('pass_rate', 0)*100:.2f}%`",
    "",
    "## Gate B: 12-Case Disjoint Dual-Core + `board_docs` Eval",
    f"- **Overall**: **`{gb.get('summary', {}).get('overall_passed')}/{gb.get('summary', {}).get('overall_total')}`**",
    f"- Raw (`--no-tools`): `{gb.get('summary', {}).get('raw_passed')}/{gb.get('summary', {}).get('raw_total')}` | Anti-halluc hits: `{gb.get('summary', {}).get('total_anti_halluc_hits')}`",
    f"- Agent (`15 tools + board_docs`): pos `{gb.get('summary', {}).get('agent_pos_passed')}/{gb.get('summary', {}).get('agent_pos_total')}` | neg `{gb.get('summary', {}).get('agent_neg_passed')}/{gb.get('summary', {}).get('agent_neg_total')}` (false triggers: `{gb.get('summary', {}).get('neg_false_triggers')}`)",
    "",
    "## Gate C: 10-Case Compiler-Verified `AIfly-Code-App-10` + `AIFLY助手` Identity",
    f"- **Overall**: **`{gc_rep.get('summary', {}).get('overall_passed')}/{gc_rep.get('summary', {}).get('overall_total')}`** | Compiler Syntax Pass: `{gc_rep.get('summary', {}).get('syntax_passed')}/{gc_rep.get('summary', {}).get('syntax_checked')}` | Identity (`AIFLY助手`): `{gc_rep.get('summary', {}).get('identity_passed')}`",
    "",
    f"Final merged BF16 checkpoint: `${SFT_OUT}`",
]
(work / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print((work / "SUMMARY.md").read_text(encoding="utf-8"))
PY

# Optional upload to ModelScope Hub
if [ -n "${MODELSCOPE_API_TOKEN:-}" ] && [ -n "${MODELSCOPE_REPO:-}" ]; then
    log "Uploading ${SFT_OUT} to ModelScope Hub (${MODELSCOPE_REPO})..."
    python3 - <<PY
import os
from modelscope.hub.api import HubApi
api = HubApi()
api.login(os.environ["MODELSCOPE_API_TOKEN"])
api.upload_folder(
    repo_id=os.environ["MODELSCOPE_REPO"],
    folder_path="${SFT_OUT}",
    commit_message="Upload OrangePi-AIfly-1B v2 BF16 checkpoint",
)
print("ModelScope upload complete!")
PY
fi

# Optional upload tarball to GitHub Release (if GH_TOKEN + UPLOAD_RELEASE_TAG provided)
if [ -n "${GH_TOKEN:-}" ] && [ -n "${UPLOAD_RELEASE_TAG:-}" ]; then
    log "Packaging ${SFT_OUT} for GitHub Release ${UPLOAD_RELEASE_TAG}..."
    OUT_TAR="${WORK_DIR}/orangepi_aifly_1b_v2_sft_bf16.tar.gz"
    tar -czf "${OUT_TAR}" -C "${CKPT_DIR}" orangepi_aifly_1b_v2_sft_bf16
    if command -v gh >/dev/null 2>&1; then
        gh release create "${UPLOAD_RELEASE_TAG}" "${OUT_TAR}" "${WORK_DIR}/SUMMARY.md" -R "${GITHUB_REPO}" --title "OrangePi-AIfly-1B v2 BF16" || \
        gh release upload "${UPLOAD_RELEASE_TAG}" "${OUT_TAR}" "${WORK_DIR}/SUMMARY.md" -R "${GITHUB_REPO}" --clobber
    fi
fi

log "=== ALL STEPS COMPLETE! See ${WORK_DIR}/SUMMARY.md ==="
