<p align="center">
  <samp>CUDA 24 GB &amp; Apple Silicon MPS  ──→  CPT (PPL 1.95)  ──→  KL-LoRA (cos 0.9996)  ──→  QAT-S8 (98.44%)</samp>
</p>

<h1 align="center">OrangePi-AIfly-1B v2.1</h1>

<p align="center">
  <b>同时支持 NVIDIA CUDA（24 GB+）与 Apple Silicon MPS（M 系列 24–128 GB）的「懂 OrangePi AIFLY 开发板」1B 专家模型训练与三门禁评估套件。</b>
  <br>
  一条命令自动识别 CUDA / MPS 并匹配最优显存分桶与注意力核：全参 CPT 注入 Hi3403 双核手册，零显存教师 KL-LoRA 锁住老能力，经三道硬门禁验收后交付端侧上板。
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Backends-CUDA_%26_Apple_MPS-6366f1?style=flat-square" alt="backends">
  <img src="https://img.shields.io/badge/Domain_PPL-4.34_to_1.95-0ea5e9?style=flat-square" alt="ppl">
  <img src="https://img.shields.io/badge/Cloze_30-73.3%25_(+20pp)-10b981?style=flat-square" alt="cloze">
  <img src="https://img.shields.io/badge/QAT--S8_Top--1-98.44%25-f59e0b?style=flat-square" alt="qat">
  <img src="https://img.shields.io/badge/Code_Gen-27.20_tok%2Fs-14b8a6?style=flat-square" alt="tps">
  <img src="https://img.shields.io/badge/license-Apache--2.0_/_MIT-64748b?style=flat-square" alt="license">
</p>

<br>

---

<p align="center">
  <img src="assets/hero_kl_lora.png" alt="Stage-2 KL-Anchored LoRA Zero-VRAM Teacher Architecture" width="94%">
</p>

<br>

---

## 为什么这套训练链能在 CUDA 与 Apple MPS 上无缝切换

- ✓ **统一硬件自适配（`train/device_utils.py`）**：启动自动按 `CUDA > MPS > CPU` 检测后端并匹配显存/统一内存配置——24 GB CUDA 启用 `AdamW8bit`/TF32，64–128 GB Apple Silicon（如 M5 Max）自动切入高吞吐分桶（`gc_threshold=4608`）与定长 `512` LM-Head 补齐，避免 Metal shader 反复重编。
- ✓ **MPS BF16 SDPA 版本防呆**：PyTorch `>= 2.13` 自动启用经实测对齐的原生 MPS BF16 SDPA（`cos >= 0.999`），旧版 PyTorch 自动回退 `eager` 规避 GQA 精度问题，并内置 `scripts/verify_mps_sdpa_parity.py` 一键校验。
- ✓ **零额外显存教师 KL-LoRA**：Stage-2 用 `set_lora_enabled(False)` 原地切换 CPT 教师做 KL 锚定，单卡 24 GB 或 M 系列笔记本都无需加载第二份权重。

## CUDA 与 Apple Silicon MPS 双平台配置与实测结果（measured）

| 硬件平台与档位 | 自动配置档位 | 注意力与优化器 | 实测里程碑指标 |
| :--- | :--- | :--- | :--- |
| **Apple Silicon 64–128 GB (M5 Max MPS)** | `mps_high` (`gc_thr=4608`, 定长 512 块) | 原生 BF16 SDPA + `FP32StateBF16AdamW` | Stage-1 CPT **83 min** · PPL **`4.34→1.95`** · Cloze **`73.3%`** |
| **Apple Silicon 24–48 GB (M Pro MPS)** | `mps_24g` (`gc_thr=2048`, 定长 512 块) | 原生 BF16 SDPA + `FP32StateBF16AdamW` | 同超参低内存稳跑 CPT + KL-LoRA SFT + 三门禁 |
| **NVIDIA 24 GB CUDA (ModelScope / 4090)** | `cuda_24g` (`gc_thr=2048`, TF32) | 原生 BF16 SDPA + `AdamW8bit` / `FP32State` | `11–16.5 GB` 峰值显存稳跑全链路，FP32 合并 `top1` 100% 一致 |
| **实板交付结果 (OrangePi AIFLY 8G)** | QAT-S8 + 单 OM V3 | `379/385 (98.44%)` Top-1 对齐 | 离线写可编译 `svp_acl.h` 代码达 **`27.20 tok/s`**，MMZ `0 KB` 泄漏 |

## 看一眼就能用的 4 条跨平台训练铁律

1. **同一套脚本，零代码改写**：用 `bash run_pipeline.sh --device auto`（或显式 `--device mps` / `--device cuda`）跑通数据拉取、CPT、Cloze、KL-LoRA 合并与 Gate A/B/C。
2. **双桶混合损失**：1,987 条新能力样本（`kl_weight=0.0`）跳过教师前向自由吸收 `board_docs` 与 Hi3403 编程；8,379 条老能力样本叠加 `0.08 · D_KL` 锁住通用能力。
3. **三套严格隔离门禁**：`Gate A`（97 题综合/长窗）、`Gate B`（12 题双核 + `board_docs`）、`Gate C`（10 题真 `clang`/`gcc -fsyntax-only` 编译器校验）。
4. **洁净开源边界**：仓库仅含脚本、Apache-2.0 校验头文件、40-Pin 硬件引脚表与评测集，**零专有二进制（`.ko/.so/.om/.pdf`）、零原厂手册正文与凭证**（手册全文可通过 `scripts/extract_user_manual_sections.py` 从官方 PDF 本地提取）。

## 快速开始（Apple Silicon MPS / NVIDIA CUDA 二选一）

```bash
git clone --depth 1 https://gitcode.com/ArthurBetter/orangepi-aifly-1b-v2-cuda.git
cd orangepi-aifly-1b-v2-cuda && chmod +x run_pipeline.sh run_modelscope.sh

# 方式 1：macOS Apple Silicon (M3/M4/M5 MPS) 本地一键启动（自动输出到 ./work_aifly_v2）
bash run_pipeline.sh --device mps

# 方式 2：NVIDIA 24 GB CUDA / ModelScope Notebook 后台启动（向后兼容 run_modelscope.sh）
nohup bash run_pipeline.sh --device cuda --profile cuda_24g > aifly_v2_run.log 2>&1 &

# 可选（Apple MPS 首次运行前核验本机 PyTorch SDPA 数值对齐）
python3 scripts/verify_mps_sdpa_parity.py --model ./work_aifly_v2/base_model --lengths 64,512,2048
```

## 训练与门禁全景

```text
OpenBMB/MiniCPM5-1B ──→ train/device_utils.py (CUDA / Apple MPS 自动分桶 + SDPA 守卫)
                              │
                              ▼
                        train/train_cpt_v2.py (全参 BF16 CPT · 12,084 文档 · 每 50 步断点)
                              │
                              ▼
                        eval/eval_cpt_cloze.py (30 题零样本双核事实检验: 53.3% → 73.3%)
                              │
                              ▼
                        train/train_sft_v2.py (零显存教师 KL-LoRA · CPU FP32 + 设备 BF16 双校验合并)
                              │
                              ▼
                        Gate A (97 题) + Gate B (12 题双核) + Gate C (10 题真编译器校验)
```

## 核心入口与关联仓

- [统一双后端流水线 `run_pipeline.sh`](run_pipeline.sh) · [ModelScope 兼容入口 `run_modelscope.sh`](run_modelscope.sh)
- [设备与显存适配层 `train/device_utils.py`](train/device_utils.py) · [MPS SDPA 对齐校验 `scripts/verify_mps_sdpa_parity.py`](scripts/verify_mps_sdpa_parity.py)
- [Stage-1 CPT & Stage-2 KL-LoRA 源码](train/) · [三门禁自动化评估脚本](eval/)
- 配套权重诊断台：[minicpm-train-studio（168 层权重谱分析与量化诊断台）](https://gitcode.com/ArthurBetter/minicpm-train-studio)

<br>

---

<p align="center">
  <a href="https://gitcode.com/ArthurBetter/minicpm-train-studio">Weight Geometry Studio</a> ·
  <a href="https://gitcode.com/ArthurBetter/hi3403-developer-journey-2026">Hi3403 开发者实战 Skills</a> ·
  <a href="https://gitcode.com/ArthurBetter/aifly-desktop-vo">aifly-desktop-vo</a>
</p>

<p align="center">
  <sub><a href="LICENSE">Apache-2.0</a> / <a href="LICENSES/MIT.txt">MIT License</a> · <a href="LICENSE-NOTICE.md">分域授权与边界说明</a> · 洁净开源双平台（CUDA / Apple MPS）训练脚本、校验头文件与三门禁评测集</sub>
</p>
