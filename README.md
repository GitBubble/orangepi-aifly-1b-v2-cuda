# OrangePi-AIfly-1B v2 — 24 GB CUDA Training & Dual-Gate Verification Kit

Self-contained training and evaluation repository for **OrangePi-AIfly-1B v2** (based on `OpenBMB/MiniCPM5-1B`), targeting **Orange Pi Ai Fly (HiSilicon Hi3403V100 / SS928V100)** with full **Dual-Core NPU** knowledge (**DPICO `SVP_NNN` 5.6 TOPS + DLite `NNN` 4.8 TOPS = 10.4 TOPS@INT8**), **`aifly-desktop-vo` v1.3.1** (`ENABLE_SVP_ACCELERATE=ON`, 48 DPICO + 43 DLite = 91 verified models, `68.0 FPS` dual YOLOv8s, `0 KB` MMZ leak), and autonomous 15-tool **`board_docs`** manual/40-pin lookup.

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
3. **Stage-2 KL-Anchored LoRA SFT + FP32-Verified Merge** (`train/train_sft_v2_cuda.py`): 2 epochs over `sft_v2_train.jsonl` (10,491 balanced convs, zero-extra-VRAM teacher toggle, `lambda_kl=0.08` on anchor batches, `0.0` on `board_docs_agent`/`dualcore_dlite`), exporting verified BF16 safetensors (`fp32_full_top1_match == True`).
4. **Dual Verification Gates**:
   - **Gate A** (`eval/score_eval.py`): 97 held-out cases (`AIfly-Chat-30`, `AIfly-Agent-30`, `AIfly-Code-25` with real `clang`/`gcc -fsyntax-only` against Apache-2.0 `svp_acl` headers, `LongCtx-4K-16K`).
   - **Gate B** (`eval/eval_dualcore_v2.py`): 12 strictly disjoint cases (6 Raw `--no-tools` + 6 Agent-mode 15-tool `board_docs` live lookup + negative traps).

## Optional Model Upload
Set `MODELSCOPE_API_TOKEN` and `MODELSCOPE_REPO` before running `run_modelscope.sh` to upload the final merged BF16 checkpoint automatically to ModelScope Hub.

## License & Contents
Only clean open scripts, Apache-2.0 `svp_acl` headers, JSON/JSONL evaluation suites, and verified documentation metadata are stored here. **Zero** proprietary binaries (`.ko`, `.so`, `.om`, `.pdf`, `.safetensors`) or credentials are included. Datasets are distributed via the public GitHub Release asset `v2.0-data` (`aifly_v2_datasets.tar.gz`).
