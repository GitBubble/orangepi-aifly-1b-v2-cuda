<p align="center">
  <samp>Stock MiniCPM5-1B ──→ Full BF16 CPT (PPL 1.95) ──→ KL-LoRA SFT (cos 0.9996) ──→ QAT-S8 (98.44% Top-1)</samp>
</p>

<h1 align="center">OrangePi-AIfly-1B v2.1</h1>

<p align="center">
  <b>面向单张 24 GB CUDA 显卡的「懂 OrangePi AIFLY 开发板」1B 专家模型全链路训练与三门禁评估套件。</b>
  <br>
  以全参 CPT 注入 Hi3403 双核 NPU / 40-Pin / SVP_ACL 知识，用零显存教师 KL-LoRA 锁住通用能力，经三套独立门禁检验后交付端侧部署。
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Domain_PPL-4.34_to_1.95-0ea5e9?style=flat-square" alt="ppl">
  <img src="https://img.shields.io/badge/Cloze_30-73.3%25_(+20pp)-10b981?style=flat-square" alt="cloze">
  <img src="https://img.shields.io/badge/QAT--S8_Top--1-98.44%25-f59e0b?style=flat-square" alt="qat">
  <img src="https://img.shields.io/badge/GPU-Single_24GB_CUDA-6366f1?style=flat-square" alt="gpu">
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

## 为什么不直接做普通 LoRA 微调

- ✗ **直接 SFT 记不住硬件手册**：33.56M 字符的 Hi3403 手册（DPICO 5.6T + DLite 4.8T、IVE/VENC/VDEC/MPP/ISP 与 40-Pin 引脚表）靠浅层 LoRA 无法形成稳定事实记忆，必须先跑 Stage-1 全参 BF16 CPT。
- ✗ **常规微调会遗忘通用对话与代码**：无锚点训练极易重蹈 `Ep2.6` 覆辙（代码门禁暴跌）；本套件在 Stage-2 用 `set_lora_enabled(False)` 原地切换 CPT 教师做 KL 锚定，**零额外显存占用**同时守住老能力与学进新工具。
- ✓ **拒绝肉眼抽检，三道硬门禁把关**：代码用例直接喂给真实 `clang` / `gcc -fsyntax-only` 与 `ast.parse()`，通过全部三套独立评测集才允许合入与上板打包。

## 各阶段消融与实板门禁对比（measured）

| 训练阶段 | 领域 PPL | 30 题硬件 Cloze | 关键能力 / 硬件对齐实测 | 所需显存 |
| :--- | :---: | :---: | :--- | :---: |
| **Stock `MiniCPM5-1B`** | `4.34` | `53.3%` | 通用基座，缺少 Hi3403 引脚与 `svp_acl` 事实 | — |
| **Stage-1 · 全参 BF16 CPT** | **`1.95`** | **`73.3% (+20pp)`** | 12,084 篇文档（33.56M 字符）chunked CE + 自动续训 | 单卡 24 GB |
| **Stage-2 · KL-LoRA SFT** | 保持 | 保持 | 10,987 对话，`bf16_cos = 0.999565`，`fp32_top1` 全匹配 | 单卡 24 GB |
| **Stage-3 · 硬件精确 QAT-S8** | 保持 | 保持 | 实板 Top-1 **`379/385 (98.44%)`**，写 C 代码 **`27.20 tok/s`** | 单卡 / 实板 |

## 看一眼就能用的 4 条单卡训练铁律

1. **Chunked Linear CE (`chunk=512`) + BF16 SDPA**：在不降精度前提下单张 24 GB 卡稳跑 1B 全参 CPT，每 50 步自动写断点支持无缝续训。
2. **双桶混合损失**：1,987 条新能力样本（`kl_weight=0.0`）自由吸收 `AIFLY助手` 身份与 15-Tool `board_docs` 路由；8,379 条老能力锚点（`kl_weight=1.0`）叠加 `0.08 · D_KL`。
3. **三套严格隔离评测集**：`Gate A`（97 题综合/4K-16K）、`Gate B`（12 题双核 + `board_docs`）、`Gate C`（10 题真编译器校验 Hi3403 应用编程）。
4. **洁净开源边界**：仓库仅含脚本、Apache-2.0 校验头文件与评测集，**零专有二进制（`.ko/.so/.om/.pdf`）与凭证**。

## 快速开始（ModelScope 24 GB CUDA）

```bash
# 推荐镜像：ubuntu22.04-cuda13.0.3-py312-torch2.13.0-1.40.1
cd /mnt/workspace
git clone --depth 1 https://gitcode.com/ArthurBetter/orangepi-aifly-1b-v2-cuda.git
cd orangepi-aifly-1b-v2-cuda && chmod +x run_modelscope.sh

# 后台启动 Stage-1 CPT -> Cloze -> Stage-2 KL-LoRA -> 三门禁全自动流水线
nohup bash run_modelscope.sh > /mnt/workspace/aifly_v2_run.log 2>&1 &
tail -f /mnt/workspace/aifly_v2_run.log
```

> 可选自动上传：运行前设置环境变量 `MODELSCOPE_API_TOKEN` 与 `MODELSCOPE_REPO`，合并校验通过后的 BF16 权重会自动推送至 ModelScope Hub。

## 训练与门禁全景

```text
OpenBMB/MiniCPM5-1B ──→ train/train_cpt_v2_cuda.py (全参 BF16 CPT · 12,084 文档)
                              │
                              ▼
                        eval/eval_cpt_cloze.py (30 题零样本双核事实检验: 53.3% → 73.3%)
                              │
                              ▼
                        train/train_sft_v2_cuda.py (零显存教师 KL-LoRA · FP32 校验合并)
                              │
                              ▼
                        Gate A (97 题) + Gate B (12 题双核) + Gate C (10 题真编译器校验)
```

## 核心脚本与关联仓

- [一键端到端入口 `run_modelscope.sh`](run_modelscope.sh) · [交互式 Notebook](OrangePi_AIfly_1B_v2_ModelScope.ipynb)
- [Stage-1 CPT & Stage-2 KL-LoRA 训练源码](train/) · [三门禁自动化评估脚本](eval/)
- 配套权重观测台：[minicpm-train-studio（168 层权重 X 光与 1080p60 物理出片）](https://gitcode.com/ArthurBetter/minicpm-train-studio)

<br>

---

<p align="center">
  <a href="https://gitcode.com/ArthurBetter/minicpm-train-studio">Weight Geometry Studio</a> ·
  <a href="https://gitcode.com/ArthurBetter/hi3403-developer-journey-2026">Hi3403 开发者实战 Skills</a> ·
  <a href="https://gitcode.com/ArthurBetter/aifly-desktop-vo">aifly-desktop-vo</a>
</p>

<p align="center">
  <sub>Apache-2.0 / MIT License · 洁净开源训练脚本、校验头文件与三门禁评测集（不含任何专有二进制与凭证）</sub>
</p>
