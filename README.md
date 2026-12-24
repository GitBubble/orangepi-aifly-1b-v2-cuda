> **仓库已合并归档**：本仓库全部双平台（CUDA / Apple MPS）训练脚本、三门禁评测与 168 层权重诊断台已合并至统一仓库 **[`ArthurBetter/minicpm-train-studio`](https://gitcode.com/ArthurBetter/minicpm-train-studio)**（GitHub 镜像：[`GitBubble/minicpm-train-studio`](https://github.com/GitBubble/minicpm-train-studio)）。后续维护请直接使用新仓库，本仓仅保留历史记录与 Release 数据包。

<p align="center">
  <samp>CUDA &amp; Apple MPS  ──→  CPT (PPL 1.95)  ──→  KL-LoRA (cos 0.9996)  ──→  QAT-S8 (98.44%)</samp>
</p>

<h1 align="center">OrangePi-AIfly-1B v2.1</h1>

<p align="center">
  <b>OrangePi AIFLY（Hi3403）1B 领域专家模型训练与评测套件，支持 NVIDIA CUDA 与 Apple Silicon MPS。</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Backends-CUDA_%26_Apple_MPS-6366f1?style=flat-square" alt="backends">
  <img src="https://img.shields.io/badge/Domain_PPL-4.34_to_1.95-0ea5e9?style=flat-square" alt="ppl">
  <img src="https://img.shields.io/badge/Cloze_30-73.3%25_(+20pp)-10b981?style=flat-square" alt="cloze">
  <img src="https://img.shields.io/badge/QAT--S8_Top--1-98.44%25-f59e0b?style=flat-square" alt="qat">
  <img src="https://img.shields.io/badge/Code_Gen-27.20_tok%2Fs-14b8a6?style=flat-square" alt="tps">
  <img src="https://img.shields.io/badge/license-Apache--2.0_%2F_MIT-64748b?style=flat-square" alt="license">
</p>

<br>

---

<p align="center">
  <img src="assets/hero_demo.gif" alt="OrangePi-AIfly-1B 全流程训练动画与板端实机运行演示" width="96%">
</p>

<br>

---

## Release Notes

### v2.1
- 新增 `train/device_utils.py`，单套脚本自动适配 `CUDA > MPS > CPU` 并匹配显存分桶与优化器。
- 新增 MPS BF16 SDPA 版本守卫与 `scripts/verify_mps_sdpa_parity.py` 数值对齐校验。
- Stage-2 采用原地关闭 LoRA 切换教师的 KL-LoRA（零额外显存），1,987 新能力样本与 8,379 锚点样本分桶训练。
- 补齐 `Apache-2.0` / `MIT` 协议全文，原厂手册改为本地 PDF 提取脚本 `scripts/extract_user_manual_sections.py`。

### v2.0
- 打通 Stage-1 全参 CPT、30 题零样本硬件 Cloze、Stage-2 KL-LoRA 与 Gate A/B/C 三门禁评测（含真编译器语法校验）。

## 双平台实测结果（measured）

| 平台与档位 | 自动配置 | 注意力与优化器 | 实测里程碑 |
| :--- | :--- | :--- | :--- |
| **Apple Silicon 64–128 GB (M5 Max)** | `mps_high` (`gc_thr=4608`, 512 块) | BF16 SDPA + `FP32StateBF16AdamW` | CPT 83 min · PPL `4.34→1.95` · Cloze `73.3%` |
| **Apple Silicon 24–48 GB (M Pro)** | `mps_24g` (`gc_thr=2048`, 512 块) | BF16 SDPA + `FP32StateBF16AdamW` | 低内存全链路 CPT + KL-LoRA + 三门禁 |
| **NVIDIA 24 GB CUDA (4090 / MS)** | `cuda_24g` (`gc_thr=2048`, TF32) | BF16 SDPA + `AdamW8bit` | 峰值显存 `11–16.5 GB`，FP32 合并 Top-1 100% 一致 |
| **板端实测 (OrangePi AIFLY 8G)** | QAT-S8 + 单 OM V3 | `379/385 (98.44%)` Top-1 对齐 | `svp_acl.h` C 代码生成 `27.20 tok/s`，MMZ 0 KB 泄漏 |

## 快速开始

```bash
git clone --depth 1 https://gitcode.com/ArthurBetter/orangepi-aifly-1b-v2-cuda.git
cd orangepi-aifly-1b-v2-cuda && chmod +x run_pipeline.sh run_modelscope.sh

# macOS Apple Silicon (MPS)
bash run_pipeline.sh --device mps

# NVIDIA 24 GB CUDA / ModelScope
nohup bash run_pipeline.sh --device cuda --profile cuda_24g > aifly_v2_run.log 2>&1 &

# 可选：从本地官方手册 PDF 提取章节索引
python3 scripts/extract_user_manual_sections.py --pdf /path/to/OrangePi_AIFLY_User_Manual.pdf
```

## 项目结构

```text
OpenBMB/MiniCPM5-1B ──→ train/device_utils.py (CUDA / MPS 自适配)
                      ──→ train/train_cpt_v2.py ──→ eval/eval_cpt_cloze.py (30 题)
                      ──→ train/train_sft_v2.py (零显存教师 KL-LoRA)
                      ──→ Gate A (97 题) + Gate B (12 题) + Gate C (10 题真编译器校验)
```

- [流水线入口 `run_pipeline.sh`](run_pipeline.sh) · [设备适配层 `train/device_utils.py`](train/device_utils.py) · [训练源码 `train/`](train/) · [三门禁评测 `eval/`](eval/)
- 配套权重诊断台：[minicpm-train-studio](https://gitcode.com/ArthurBetter/minicpm-train-studio)

<br>

---

<p align="center">
  <a href="https://gitcode.com/ArthurBetter/minicpm-train-studio">Weight Geometry Studio</a> ·
  <a href="https://gitcode.com/ArthurBetter/hi3403-developer-journey-2026">Hi3403 Skills</a> ·
  <a href="https://gitcode.com/ArthurBetter/aifly-desktop-vo">aifly-desktop-vo</a>
</p>

<p align="center">
  <sub><a href="LICENSE">Apache-2.0</a> / <a href="LICENSES/MIT.txt">MIT License</a> · <a href="LICENSE-NOTICE.md">分域授权与边界说明</a></sub>
</p>
