# OrangePi-AIfly-1B v2.1 (`AIFLY助手`) — 24 GB CUDA Training & Triple-Gate Verification Kit

Self-contained training and evaluation repository for **OrangePi-AIfly-1B v2.1 (`AIFLY助手`)** (based on `OpenBMB/MiniCPM5-1B`), targeting **Orange Pi Ai Fly (HiSilicon Hi3403V100 / SS928V100)** with full **Dual-Core NPU** knowledge (**DPICO `SVP_NNN` 5.6 TOPS + DLite `NNN` 4.8 TOPS = 10.4 TOPS@INT8**), **`aifly-desktop-vo` v1.3.1**, Hi3403 **IVE / VENC / VDEC / MPP / ISP**, compiler-verified Ai Fly application coding, and autonomous 15-tool **`board_docs`** lookup.

## Quick Start on ModelScope Notebook (24 GB NVIDIA GPU)

Target image: `ubuntu22.04-cuda13.0.3-py312-torch2.13.0-1.40.1`

```bash
cd /mnt/workspace && (git clone --depth 1 https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda.git || git clone --depth 1 https://ghfast.top/https://github.com/GitBubble/orangepi-aifly-1b-v2-cuda.git)
cd /mnt/workspace/orangepi-aifly-1b-v2-cuda && chmod +x run_modelscope.sh
nohup bash run_modelscope.sh > /mnt/workspace/aifly_v2_run.log 2>&1 & tail -f /mnt/workspace/aifly_v2_run.log
```

## Pipeline Architecture
1. **Stage-1 Full-Parameter BF16 CPT** (`train/train_cpt_v2_cuda.py`): Auto-downloads stock `OpenBMB/MiniCPM5-1B`, trains 1 epoch over `cpt_v2_train.jsonl` (33.56M chars, 12,084 docs covering Dual-Core DPICO+DLite v1.3.1, Hi3403 IVE, VENC/VDEC/H.264/H.265/JPEG, MPP VI/VPSS/VGS/GDC/TDE, and ISP/3A/WDR/3DNR/PQ/MIPI_RX/Sensor; chunked linear CE `chunk=512`, native BF16 SDPA, gradient checkpointing, auto-resume every 50 steps).
2. **30-Probe Zero-Shot Cloze Eval** (`eval/eval_cpt_cloze.py`): Quantifies dual-core fact acquisition (`IMOD` vs `PICO`, `/dev/xiaoyaozi0` vs `/dev/svp_npu`, `4.8T` vs `5.6T`, `ot_npu_66_compat.ko`, `ENABLE_SVP_ACCELERATE`, etc.) before SFT.
3. **Stage-2 KL-Anchored LoRA SFT + FP32-Verified Merge** (`train/train_sft_v2_cuda.py`): 2 epochs over `sft_v2_train.jsonl` (10,987 balanced convs incl. `AIFLY助手` identity, 424 compiler-verified Hi3403/AiFly app-coding convs, and 700 15-tool `board_docs` convs), exporting verified BF16 safetensors (`fp32_full_top1_match == True`).
4. **Triple Verification Gates**:
   - **Gate A** (`eval/score_eval.py`): 97 held-out cases (`AIfly-Chat-30`, `AIfly-Agent-30`, `AIfly-Code-25` with real `clang`/`gcc -fsyntax-only`, `LongCtx-4K-16K`).
   - **Gate B** (`eval/eval_dualcore_v2.py`): 12 strictly disjoint Dual-Core + 15-tool `board_docs` cases.
   - **Gate C** (`eval/eval_aifly_apps_10.py`): 10 strictly disjoint compiler-verified Hi3403/AiFly app-coding + `AIFLY助手` identity cases (`clang`/`gcc` + `ast.parse()`).

## Optional Model Upload
Set `MODELSCOPE_API_TOKEN` and `MODELSCOPE_REPO` before running `run_modelscope.sh` to upload the final merged BF16 checkpoint automatically to ModelScope Hub.

## License & Contents
Only clean open scripts, Apache-2.0 `svp_acl`/`acl`/`hi3403_mpp_check` headers, JSON/JSONL evaluation suites, and verified documentation metadata are stored here. **Zero** proprietary binaries (`.ko`, `.so`, `.om`, `.pdf`, `.safetensors`) or credentials are included. Datasets are distributed via the public GitHub Release asset `v2.1-data` (`aifly_v2_datasets.tar.gz`).
