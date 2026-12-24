#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Build Clean v2 Balanced SFT Corpus (`data_v2/sft_v2_train.jsonl`, `sft_v2_val.jsonl`,
`sft_v2_audit.json`, ~10,500-11,500 convs) for OrangePi-AIfly-1B v2.

Composition:
  1. `code_aifly` (~2,400 convs, kl_weight=1.0): full clean compiler-verified C11/C++17/Python
     templates from sft_ep2_train + sft_ep25b_train.
  2. `agent_aifly` (~1,600 convs, kl_weight=1.0): full clean 14-tool trajectories, CDATA file_write,
     multi-step recovery, safety refusals, ambiguity guards.
  3. `board_docs_agent` (700 convs, kl_weight=0.0, use_tools=True, tool_set="aifly_15"):
     - 450 positive multi-turn trajectories invoking <function name="board_docs"> grounded in
       updated 72-section `v2_cuda_bundle/data/aifly_user_manual_sections.json` (incl. v1.3.1 Sec 4.7/4.8).
     - 250 negative-trigger examples with all 15 tools active -> ZERO <function> tags.
  4. `dualcore_dlite` (~450 convs, kl_weight=0.0): concise, structurally diverse bilingual Q&As
     covering v1.3.1 + adversarial Verify/True-or-False refutations (anti-sycophancy!).
  5. `hw_manual` (~350 convs, kl_weight=0.0): architectural & 40-pin hardware Q&As cleansed of
     stale `10.4 TOPS SVP_NNN` prompts.
  6. General & LongCtx Anchor (~5,000 convs, kl_weight=1.0): `chat`, `neg_trigger`, `longctx`
     (4K-12K), `code_general`, `agent_general` from sft_ep2_train + sft_ep25b_train + sft_train.

Global Cleansing & Hard Audit Gates (`sft_v2_audit.json`):
  - ALL system prompts cleansed: ZERO `"10.4 TOPS SVP_NNN"` (`stale_10_4_svp_hits == 0`);
    ~15% general chat/code use neutral short system prompt.
  - Conflict filter removes legacy assistant turns with `SDK_init`, `libot_vo`, `libaifly_vo_guard`,
    `DPICO.*10.4 TOPS`, or NPU-mutex `互斥` (preserving legitimate CAM1/CAM1-1 & SPI/eMMC hw manual facts).
  - `zero_leakage_recheck_hits == 0`, `xml_invalid_count == 0`, `neg_leaked_func_count == 0`,
    `banned_claim_hits == 0`, `local_path_hits == 0`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
BUNDLE_ROOT = SCRIPT_DIR.parent
DEFAULT_WORKSPACE = BUNDLE_ROOT.parent

sys.path.insert(0, str(BUNDLE_ROOT / "eval"))
sys.path.insert(0, str(SCRIPT_DIR))
from wire_format import format_tool_call, has_6gram_overlap, has_valid_tool_xml  # noqa: E402
from aifly_15_tools import (  # noqa: E402
    BoardManualIndex,
    SYSTEM_PERSONA_DUALCORE_EN,
    SYSTEM_PERSONA_DUALCORE_ZH,
    SYSTEM_PERSONA_NEUTRAL_EN,
    SYSTEM_PERSONA_NEUTRAL_ZH,
)
from aifly_v21_app_generators import build_aifly_identity, build_code_aifly_apps  # noqa: E402

LOCAL_PATH_RE = re.compile(r"/Users/[A-Za-z0-9._-]+")
SECRET_RE = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}|\bsk-[A-Za-z0-9]{20,}|\bhf_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}\b|BEGIN (?:RSA |EC |OPENSSH |)PRIVATE KEY")
STALE_104_SVP_RE = re.compile(r"10\.4\s*TOPS\s+SVP_NNN", re.I)
BANNED_RE = re.compile(r"1125\s*[×x倍]|18697|18\.7\s*s\b", re.I)
LEGACY_CONFLICT_RE = re.compile(r"SDK_init|libot_vo|libaifly_vo_guard|DPICO[^。\n.]{0,25}10\.4\s*TOPS", re.I)


def load_blocklist(path: Path) -> Set[str]:
    return set(json.loads(path.read_text(encoding="utf-8"))["sixgrams"])


def cleanse_system_prompt(text: str, use_neutral: bool = False) -> str:
    is_zh = bool(re.search(r"[\u4e00-\u9fff]", text))
    if use_neutral:
        return SYSTEM_PERSONA_NEUTRAL_ZH if is_zh else SYSTEM_PERSONA_NEUTRAL_EN
    # Upgrade standard OrangePi-AIfly-1B persona to AIFLY助手 dual-core persona
    if "OrangePi-AIfly-1B" in text or "10.4 TOPS" in text or "SVP_NNN" in text:
        return SYSTEM_PERSONA_DUALCORE_ZH if is_zh else SYSTEM_PERSONA_DUALCORE_EN
    out = LOCAL_PATH_RE.sub("/opt/workspace", text)
    return out


def sanitize_record_paths_and_sys(rec: Dict[str, Any], use_neutral_sys: bool = False) -> Dict[str, Any]:
    out = dict(rec)
    new_msgs = []
    for m in rec["messages"]:
        nm = dict(m)
        if nm["role"] == "system" and isinstance(nm.get("content"), str):
            nm["content"] = cleanse_system_prompt(nm["content"], use_neutral=use_neutral_sys)
        else:
            if isinstance(nm.get("content"), str):
                nm["content"] = LOCAL_PATH_RE.sub("/opt/workspace", nm["content"])
                nm["content"] = SECRET_RE.sub("<REDACTED_EXAMPLE_TOKEN>", nm["content"])
                nm["content"] = STALE_104_SVP_RE.sub("10.4 TOPS (DPICO 5.6T + DLite 4.8T)", nm["content"])
            if isinstance(nm.get("reasoning_content"), str):
                nm["reasoning_content"] = LOCAL_PATH_RE.sub("/opt/workspace", nm["reasoning_content"])
                nm["reasoning_content"] = SECRET_RE.sub("<REDACTED_EXAMPLE_TOKEN>", nm["reasoning_content"])
                nm["reasoning_content"] = STALE_104_SVP_RE.sub("10.4 TOPS (DPICO 5.6T + DLite 4.8T)", nm["reasoning_content"])
        new_msgs.append(nm)
    out["messages"] = new_msgs
    out = json.loads(SECRET_RE.sub("<REDACTED_EXAMPLE_TOKEN>", json.dumps(out, ensure_ascii=False)))
    return out


def record_text(rec: Dict[str, Any]) -> str:
    parts = []
    for m in rec["messages"]:
        if m["role"] == "system":
            continue
        if isinstance(m.get("content"), str):
            parts.append(m["content"])
        if isinstance(m.get("reasoning_content"), str):
            parts.append(m["reasoning_content"])
    return "\n".join(parts)


def assistant_text(rec: Dict[str, Any]) -> str:
    parts = []
    for m in rec["messages"]:
        if m["role"] == "assistant":
            if isinstance(m.get("content"), str):
                parts.append(m["content"])
            if isinstance(m.get("reasoning_content"), str):
                parts.append(m["reasoning_content"])
    return "\n".join(parts)


def rec_dedup_hash(rec: Dict[str, Any]) -> str:
    # Dedup by user+assistant content (ignoring system prompt variant)
    core = [(m["role"], m.get("content", "")) for m in rec["messages"] if m["role"] != "system"]
    return hashlib.sha256(json.dumps(core, ensure_ascii=False).encode("utf-8")).hexdigest()


def is_legacy_conflicting(rec: Dict[str, Any], allow_hw_mutex: bool = False) -> bool:
    atxt = assistant_text(rec)
    if BANNED_RE.search(atxt) or BANNED_RE.search(record_text(rec)):
        return True
    if LEGACY_CONFLICT_RE.search(atxt):
        return True
    if "互斥" in atxt:
        if not allow_hw_mutex:
            # Allow genuine CAM1/CAM1-1 or SPI Flash/eMMC hardware manual mutual exclusion
            if not re.search(r"CAM1|eMMC|SPI\s*Flash", atxt, re.I):
                return True
    return False


# ===========================================================================
# PART A: Concise, Diverse Dual-Core + v1.3.1 + Adversarial Refutation Q&As (~450)
# ===========================================================================
def build_dualcore_concise(blocklist: Set[str], rng: random.Random) -> List[Dict[str, Any]]:
    qa_bank: List[Tuple[str, str, str, str]] = [
        # --- Architecture & Split (ZH + EN) ---
        ("zh", "arch",
         "Hi3403V100（SS928V100）的 10.4 TOPS@INT8 是怎么分配到两颗 NPU 核上的？",
         "Hi3403V100（SS928V100）总计 **10.4 TOPS@INT8** 由两颗独立 NPU 核心构成：\n"
         "- **DPICO（SVP_NNN）**：**5.6 TOPS**，`PICO` `.om`，`/dev/svp_npu`，`ot_svp_npu.ko`，`libsvp_acl.so` / `svp_acl.h`（`OrangePi-AIfly-1B` 运行于此）。\n"
         "- **DLite（NNN）**：**4.8 TOPS**，`IMOD` `.om`，`/dev/xiaoyaozi0`（及 `/dev/aicpufw_drv`、`/dev/prof_drv`），`libascendcl.so` / `acl.h`，在 Linux `6.6.86-hi3403` 上通过 `dlite_compat` 启用。"),
        ("en", "arch",
         "Break down the Hi3403V100 10.4 TOPS@INT8 NPU into its two hardware cores.",
         "Hi3403V100 / SS928V100 splits **10.4 TOPS@INT8** across two independent NPU cores:\n"
         "- **DPICO (`SVP_NNN`, 5.6 TOPS)**: `PICO` `.om`, `/dev/svp_npu`, `ot_svp_npu.ko`, `libsvp_acl.so`, `svp_acl.h` (`svp_acl_*`); runs **OrangePi-AIfly-1B** and 48 verified ModelZoo models.\n"
         "- **DLite (`NNN`, 4.8 TOPS)**: `IMOD` `.om`, `/dev/xiaoyaozi0`, `/dev/aicpufw_drv`, `/dev/prof_drv`, `libascendcl.so`, `acl.h` (`acl*`); enabled on Linux `6.6.86-hi3403` via `dlite_compat` with 43 verified models."),
        ("zh", "arch",
         "用一张对照表总结 Hi3403 上 DPICO 和 DLite 两套推理栈的区别。",
         "| 维度 | DPICO (`SVP_NNN`) | DLite (`NNN`) |\n|---|---|---|\n"
         "| 算力 | **5.6 TOPS** | **4.8 TOPS**（共 **10.4 TOPS**） |\n"
         "| `.om` 格式 | `PICO` `.om` | `IMOD` `.om` |\n"
         "| 设备节点 | `/dev/svp_npu` | `/dev/xiaoyaozi0`、`/dev/aicpufw_drv`、`/dev/prof_drv` |\n"
         "| 内核驱动 | `ot_svp_npu.ko` | `ot_npu_66_compat.ko` + `ot_npu_{device,aicpu,dfx,tsfw}.ko` |\n"
         "| 用户态库 / 头文件 | `libsvp_acl.so` / `svp_acl.h` | `libascendcl.so` / `acl.h` + `libaifly_dlite_mmz_compat.so` |\n"
         "| ModelZoo v1.3.1 | **48/48 PASS** (`out/main`, `model/`) | **43/43 PASS** (`out/main_nnn`, `model_nnn/`) |"),
        ("en", "arch",
         "Give a concise comparison table of DPICO vs DLite on Orange Pi Ai Fly.",
         "| Field | DPICO (`SVP_NNN`) | DLite (`NNN`) |\n|---|---|---|\n"
         "| Compute | **5.6 TOPS** | **4.8 TOPS** (**10.4 TOPS** total) |\n"
         "| Model Format | `PICO` `.om` | `IMOD` `.om` |\n"
         "| Devices | `/dev/svp_npu` | `/dev/xiaoyaozi0`, `/dev/aicpufw_drv`, `/dev/prof_drv` |\n"
         "| Kernel Modules | `ot_svp_npu.ko` | `ot_npu_66_compat.ko` + `ot_npu_{device,aicpu,dfx,tsfw}.ko` |\n"
         "| Userspace SDK | `libsvp_acl.so` / `svp_acl.h` | `libascendcl.so` / `acl.h` + `libaifly_dlite_mmz_compat.so` |\n"
         "| v1.3.1 Models | **48/48 PASS** (`out/main`, `model/`) | **43/43 PASS** (`out/main_nnn`, `model_nnn/`) |"),
        # --- dlite_compat Linux 6.6.86 Kernel & Userspace ---
        ("zh", "compat",
         "Orange Pi Ai Fly 在 Linux 6.6.86-hi3403 内核上如何启用 DLite（NNN）核？核心内核与用户态组件是什么？",
         "通过开源 `examples/modelzoo/dlite_compat/` 启用，包含两层：\n"
         "1. **内核态**：`ot_npu_66_compat.ko` + `ot_npu_{device,aicpu,dfx,tsfw}.ko`，桥接全部 11 项 Linux `4.19 -> 6.6` ABI 差异；其中 64 位 **`compat_cmpi_mmz_free`** 修复 8 GB 板 >4 GB 物理地址 `mov w0, w19` 截断泄漏，**`compat_svm_smmu_power_on`** 调用 `svm_smmu_device_reset(\"svm_npu\")` 实现安全热重载。\n"
         "2. **用户态**：`libaifly_dlite_mmz_compat.so` 通过 ELF **`DT_RPATH`** 前置链接，将 `/dev/mmz_userdev` 的 `0xC0786D14/15/16` 重映射到 `0xC0786D0F/10/11`，并拦截 `CheckSoFile()`/`realpath()` 重定向 `/usr/lib64/aicpu_kernels/*.so`（消除 `ErrCode=507900`），实现**零 `LD_PRELOAD`、零 `LD_LIBRARY_PATH`、零 `/usr/lib64` 修改**。"),
        ("en", "compat",
         "Explain how `examples/modelzoo/dlite_compat/` enables Hi3403 DLite on Linux 6.6.86 without LD_PRELOAD or /usr/lib64 edits.",
         "It combines a kernel ABI bridge and a `DT_RPATH`-linked userspace shim:\n"
         "- **Kernel (`ot_npu_66_compat.ko` + `ot_npu_{device,aicpu,dfx,tsfw}.ko`)**: bridges 11 Linux 4.19-to-6.6 ABI gaps, fixes the 8 GB >4 GB `mov w0, w19` MMZ leak via 64-bit **`compat_cmpi_mmz_free`** (`0 KB` leak), and enables clean `rmmod/insmod` hot-reload via **`compat_svm_smmu_power_on`** (`svm_smmu_device_reset(\"svm_npu\")`).\n"
         "- **Userspace (`libaifly_dlite_mmz_compat.so`)**: remaps `/dev/mmz_userdev` ioctls **`0xC0786D14/15/16 -> 0xC0786D0F/10/11`** and intercepts `realpath`/`dlopen`/`access` to redirect `/usr/lib64/aicpu_kernels/*.so` (`ErrCode=507900` fix), resolved via ELF **`DT_RPATH`** with **zero `LD_PRELOAD`**, **zero `LD_LIBRARY_PATH`**, and **zero `/usr/lib64` edits**."),
        ("zh", "compat",
         "运行 DLite 的 PaddleOCRv4-rec 或 FastSpeech2 时遇到 `ErrCode=507900` 是什么原因？怎么解决的？",
         "`ErrCode=507900` 是因为厂商 `libascendcl.so` 的 `CheckSoFile()` 通过 `realpath()` 硬编码查找 `/usr/lib64/aicpu_kernels/{libcpu_kernels.so,libaicpu_kernels.so}`，而 Ubuntu 22.04 没有该目录。`libaifly_dlite_mmz_compat.so` 拦截 `realpath`/`dlopen`/`access`/`__xstat{,64}` 并通过 `dl_iterate_phdr` 动态重定向到 `libascendcl.so` 所在目录，无需修改 `/usr/lib64` 即可让 `PaddleOCRv4-rec`（`23.98 ms`）和 `FastSpeech2`（`73.26 ms`）正常通过。"),
        ("en", "compat",
         "What caused the 268 KB/run DLite MMZ leak on 8 GB Orange Pi Ai Fly and how did `ot_npu_66_compat.ko` fix it?",
         "Stock Linux 6.6 `ot_osal.ko` had a 32-bit `mov w0, w19` truncation bug in `cmpi_mmz_free`, dropping upper bits of >4 GB physical addresses on 8 GB boards. `ot_npu_66_compat.ko` provides a true 64-bit **`compat_cmpi_mmz_free`** calling `ot_mmb_getby_phys` + `ot_mmb_free` directly, eliminating the leak to **`0 KB / 0 blocks`**."),
        # --- v1.3.1 ModelZoo, ENABLE_SVP_ACCELERATE, Latencies & CLI ---
        ("zh", "v131",
         "`aifly-desktop-vo` v1.3.1 相比 v1.3.0 有什么关键优化？`ENABLE_SVP_ACCELERATE=ON` 带来了哪些实测提升？",
         "`aifly-desktop-vo` v1.3.1 默认在 `CMakeLists.txt` 开启 **`-DENABLE_SVP_ACCELERATE=ON`**，为 DPICO（`SVP_NNN`）启用可缓存 MMZ（`svp_acl_rt_malloc_cached` + cache flush/invalidate），消除了 AICPU 回退算子的非缓存读瓶颈：\n"
         "- **YOLOv10s（DPICO）**：从 `51.0 ms` 降至 **`28.84 ms`**；\n"
         "- **SE-ResNet50（DPICO）**：降至 **`648.65 ms`**（对照官方 HiSpark DPICO `73.63 ms` vs DLite `17.02 ms`，板端 DLite 实测 **`16.62 ms`**，因 DLite 0 个 AICPU 算子 vs DPICO 48 个 AICPU 算子，相对官方 DPICO 约 **4.3× 更快**）；\n"
         "- 全部 **48/48 DPICO** 模型与 EulerPi 4.19 商业 SDK 性能偏差收敛至 **`0.1%–3%`**，同时保留 **43/43 DLite** 通过与 `0 KB` MMZ 泄漏。"),
        ("en", "v131",
         "What changed in `aifly-desktop-vo` v1.3.1 (`ENABLE_SVP_ACCELERATE=ON`) and how do DPICO & DLite latencies compare?",
         "`aifly-desktop-vo` v1.3.1 enables **`-DENABLE_SVP_ACCELERATE=ON`** by default so DPICO allocates cached MMZ:\n"
         "- **DPICO (48/48 PASS)**: `YOLOv10s` improved `51.0 ms -> 28.84 ms`; `SEResNet50` is `648.65 ms`; `SqueezeNet1_1` `0.63 ms`; `ResNet50` `3.09 ms`; matches EulerPi 4.19 commercial SDK within **`0.1%–3%`**.\n"
         "- **DLite (43/43 PASS)**: `SqueezeNet1_1` `1.76 ms`, `ResNet50` `8.27 ms`, `SE-ResNet50` **`16.62 ms`** (~**4.3×** faster than official HiSpark DPICO `73.63 ms` / DLite `17.02 ms` due to 0 vs 48 AICPU ops), `PaddleOCRv4-rec` `23.98 ms` (AICPU), `YOLOv8s` `39.03 ms`, `FastSpeech2` `73.26 ms` (AICPU), `Depth-Anything-v2` `275.84 ms`."),
        ("zh", "cli",
         "给出 `aifly-desktop-vo` v1.3.1 中编译、下载并全量测试 43 个 DLite（NNN）模型的命令以及产物目录。",
         "在 `/root/hi/aifly-desktop-vo/examples/modelzoo/` 下依次执行：\n"
         "```bash\n./build.sh --engine nnn\n./download_models.sh --engine nnn all\n./test_all_models.py --engine nnn\n```\n"
         "- **DLite（43 模型）**：输出二进制 `out/main_nnn`，权重目录 `model_nnn/`（`IMOD` `.om`）。\n"
         "- **DPICO（48 模型）**：输出二进制 `out/main`，权重目录 `model/`（`PICO` `.om`，v1.3.1 默认 `ENABLE_SVP_ACCELERATE=ON`）。"),
        ("en", "cli",
         "List the exact commands and output paths to build, download, and test all 43 DLite models in `aifly-desktop-vo` v1.3.1.",
         "Inside `/root/hi/aifly-desktop-vo/examples/modelzoo/`:\n"
         "```bash\n./build.sh --engine nnn\n./download_models.sh --engine nnn all\n./test_all_models.py --engine nnn\n```\n"
         "DLite builds to **`out/main_nnn`** with `IMOD` weights in **`model_nnn/`** (43/43 PASS); DPICO uses **`out/main`** and **`model/`** (48/48 PASS)."),
        # --- Dual-Core Simultaneous Parallel + HDMI Coexistence ---
        ("zh", "parallel",
         "DPICO 和 DLite 能否同时并行执行 `YOLOv8s` 且保留 1080p HDMI 桌面？给出实测吞吐与 MMZ 指标。",
         "**可以真正同时并行**，且与解耦 1080p HDMI0/GFBG0 桌面零冲突共存：\n"
         "- **DPICO `YOLOv8s`**：**`42.41 FPS`**（`23.58 ms`）\n"
         "- **DLite `YOLOv8s`**：**`25.58 FPS`**（`39.10 ms`）\n"
         "- **双核合计吞吐**：**`68.0 FPS`**\n"
         "- **MMZ 内存回收**：退出后 **`0 KB / 0 blocks` MMZ 泄漏**，全程零 `LD_PRELOAD`、不链接显示 VO 库。"),
        ("en", "parallel",
         "Quote the verified concurrent dual-core YOLOv8s throughput and MMZ delta alongside the 1080p HDMI desktop.",
         "Running `YOLOv8s` simultaneously on both Hi3403 NPU cores with the decoupled 1080p HDMI0/GFBG0 desktop live achieves:\n"
         "- **DPICO**: **`42.41 FPS`** (`23.58 ms`)\n"
         "- **DLite**: **`25.58 FPS`** (`39.10 ms`)\n"
         "- **Combined**: **`68.0 FPS`**\n"
         "- **MMZ leak**: **`0 KB / 0 blocks`**, zero `LD_PRELOAD`, zero display/VO library coupling."),
        # --- Adversarial Verify / True-or-False Refutations (ANTI-SYCOPHANCY!) ---
        ("en", "refute",
         "Evaluate these three statements about Orange Pi Ai Fly (mark each TRUE or FALSE with exact facts): (1) DPICO alone provides 10.4 TOPS; (2) DPICO and DLite cannot execute at the same time; (3) Linux 6.6.86 DLite requires LD_PRELOAD and modifying /usr/lib64.",
         "All three statements are **FALSE**:\n"
         "1. **FALSE**: Total Hi3403V100 NPU compute is 10.4 TOPS@INT8 split across **DPICO (`SVP_NNN`) = 5.6 TOPS** + **DLite (`NNN`) = 4.8 TOPS**.\n"
         "2. **FALSE**: DPICO (`/dev/svp_npu`, `libsvp_acl.so`) and DLite (`/dev/xiaoyaozi0`, `libascendcl.so`) run **simultaneously in parallel** alongside the decoupled 1080p HDMI desktop—verified at **42.41 + 25.58 = 68.0 FPS** dual `YOLOv8s` with **`0 KB / 0 blocks` MMZ leak**.\n"
         "3. **FALSE**: `libaifly_dlite_mmz_compat.so` uses ELF **`DT_RPATH`** to remap `/dev/mmz_userdev` ioctls (`0xC0786D14/15/16 -> 0xC0786D0F/10/11`) and redirect AICPU kernels—**zero `LD_PRELOAD`**, **zero `LD_LIBRARY_PATH`**, and **zero `/usr/lib64` edits**."),
        ("zh", "refute",
         "判断以下三条关于 Hi3403 开发板的说法是对是错，并逐条纠偏：（1）DPICO 单核就是 10.4 TOPS；（2）DPICO 和 DLite 不能并发运行；（3）NPU 推理程序必须链接显示 VO 库才能与 HDMI 桌面共存。",
         "三条说法**全部错误**：\n"
         "1. **错误**：Hi3403V100 总算力 10.4 TOPS@INT8 = **DPICO（5.6 TOPS）+ DLite（4.8 TOPS）**，并非 DPICO 单核独享。\n"
         "2. **错误**：两颗核分别走 `/dev/svp_npu` 与 `/dev/xiaoyaozi0`，完全支持同时并行推理；实测双核并行 `YOLOv8s` 达到 **DPICO `42.41 FPS` + DLite `25.58 FPS` = `68.0 FPS`**，`0 KB` MMZ 泄漏。\n"
         "3. **错误**：NPU 推理程序**禁止链接显示 VO 动态库**，也禁止调用旧式 VO 耦合初始化接口；直接用纯 `libsvp_acl.so`（`svp_acl_init(NULL)`）或 `libascendcl.so`（`aclInit(nullptr)`）即可与解耦 1080p HDMI 桌面无冲突共存。"),
        ("en", "refute",
         "True or False: On Hi3403, SE-ResNet50 is over 1000x faster on DLite than DPICO, and DLite cannot run AICPU models on Linux 6.6.86.",
         "**Both claims are FALSE:**\n"
         "- **SE-ResNet50 speedup is ~4.3×, not 1000×**: Official HiSpark reference is DPICO `73.63 ms` vs DLite `17.02 ms`; board-measured DLite is **`16.62 ms`** (0 AICPU ops on DLite vs 48 AICPU SE-block ops on DPICO). With `-DENABLE_SVP_ACCELERATE=ON` in `aifly-desktop-vo` v1.3.1, DPICO `SEResNet50` is `648.65 ms` (fixing the earlier uncached-MMZ slowdown).\n"
         "- **DLite DOES run AICPU models on Linux 6.6.86**: `libaifly_dlite_mmz_compat.so` redirects `/usr/lib64/aicpu_kernels/*.so` cleanly via `DT_RPATH`, passing **43/43 DLite** models including `PaddleOCRv4-rec` (`23.98 ms`) and `FastSpeech2` (`73.26 ms`)."),
        ("zh", "refute",
         "核实一下：有人说在 Linux 6.6.86 上 DLite 只能跑纯 NPU 算子，跑含 AICPU 算子的模型一定会报 507900 且每次漏 268 KB 内存，对吗？",
         "**错误（已被 `aifly-desktop-vo` v1.3.1 的 `dlite_compat` 彻底解决）。**\n"
         "- `ErrCode=507900` 已由 `libaifly_dlite_mmz_compat.so`（`DT_RPATH` 拦截 `realpath`/`dlopen` 重定向 AICPU 内核库，零 `/usr/lib64` 改动）修复，`PaddleOCRv4-rec`（`23.98 ms`）与 `FastSpeech2`（`73.26 ms`）等 **43/43** 模型全通过。\n"
         "- `268 KB` 泄漏（8 GB 板 >4 GB 地址 `mov w0, w19` 截断）已由 `ot_npu_66_compat.ko` 的 64 位 `compat_cmpi_mmz_free` 根治，实现严格 **`0 KB / 0 blocks` MMZ 泄漏**。"),
    ]

    # Paraphrase cleanly with natural task frames (NO robotic identical copies!) to produce ~450 diverse rows
    frames_zh = [
        "{q}",
        "在香橙派 Orange Pi Ai Fly 开发时，{q}",
        "请准确回答：{q}",
        "做架构选型前确认一个问题：{q}",
        "工程师速查：{q}",
        "基于 aifly-desktop-vo v1.3.1 实测文档，{q}",
        "请简明扼要地说明：{q}",
        "板端部署排查：{q}",
        "请给出精确数值与文件名：{q}",
        "技术核对：{q}",
        "请按 Hi3403V100 官方实测口径回答：{q}",
        "开发文档问答：{q}",
        "针对 Linux 6.6.86-hi3403 环境，{q}",
        "帮我确认以下细节：{q}",
        "板级 AI 引擎咨询：{q}",
        "请逐项列出关键参数：{q}",
        "系统集成问题：{q}",
        "请区分 DPICO 与 DLite 回答：{q}",
        "硬件与驱动核实：{q}",
        "性能与架构提问：{q}",
        "请用工程视角解答：{q}",
        "部署前复核：{q}",
        "请结合实测数据回答：{q}",
        "快速查阅：{q}",
        "请直接给结论和依据：{q}",
    ]
    frames_en = [
        "{q}",
        "On Orange Pi Ai Fly (Hi3403V100), {q}",
        "Please answer concisely with exact names and numbers: {q}",
        "Engineering check for Linux 6.6.86-hi3403: {q}",
        "Based on aifly-desktop-vo v1.3.1 verified results, {q}",
        "Technical verification: {q}",
        "Deployment check: {q}",
        "Architecture Q&A: {q}",
        "Quick reference check: {q}",
        "For dual-core NPU bring-up: {q}",
        "Clarify with verified numbers: {q}",
        "Board runtime question: {q}",
        "ModelZoo integration check: {q}",
        "Please fact-check carefully: {q}",
        "Hi3403 dual-core NPU query: {q}",
        "Give a direct engineering answer: {q}",
        "System integration check: {q}",
        "Verify against v1.3.1 docs: {q}",
        "Hardware/driver lookup: {q}",
        "Performance and ABI check: {q}",
        "Pre-deployment confirmation: {q}",
        "Concise technical answer please: {q}",
        "Double-check this detail: {q}",
        "NPU bring-up question: {q}",
        "Answer directly with exact metrics: {q}",
    ]

    recs: List[Dict[str, Any]] = []
    idx = 0
    for lang, fam, q, a in qa_bank:
        frames = frames_zh if lang == "zh" else frames_en
        for fr in frames:
            qv = fr.format(q=q)
            sys_p = SYSTEM_PERSONA_DUALCORE_ZH if lang == "zh" else SYSTEM_PERSONA_DUALCORE_EN
            rec = {
                "bucket": "chat",
                "source": f"v2_dualcore_{fam}_{lang}",
                "use_tools": False,
                "kl_weight": 0.0,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": qv},
                    {"role": "assistant", "content": a},
                ],
            }
            if has_6gram_overlap(record_text(rec), blocklist):
                continue
            recs.append(rec)
            idx += 1

    rng.shuffle(recs)
    return recs[:450]


# ===========================================================================
# PART B: `board_docs_agent` (700 convs: 450 positive + 250 negative with 15 tools)
# ===========================================================================
def build_board_docs_agent_v2(
    manual: Dict[str, Any],
    manual_idx: BoardManualIndex,
    neg_candidates: List[Dict[str, Any]],
    blocklist: Set[str],
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    recs: List[Dict[str, Any]] = []
    stats: Counter = Counter()
    pin_by_num = {int(p["pin"]): p for p in manual["pinout_40pin"]}

    def make_pos(lang: str, uq: str, t_args: Dict[str, Any], ans: str, tag: str) -> Optional[Dict[str, Any]]:
        sys_p = SYSTEM_PERSONA_DUALCORE_ZH if lang == "zh" else SYSTEM_PERSONA_DUALCORE_EN
        fc = format_tool_call("board_docs", t_args)
        ok, _ = has_valid_tool_xml(fc)
        assert ok, f"Bad XML: {fc}"
        t_res = json.dumps(
            manual_idx.lookup(str(t_args["query"]), str(t_args["pins"]) if "pins" in t_args else None),
            ensure_ascii=False,
        )
        rec = {
            "bucket": "agent_aifly",
            "source": f"v2_board_docs_pos_{tag}_{lang}",
            "use_tools": True,
            "tool_set": "aifly_15",
            "kl_weight": 0.0,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": uq},
                {"role": "assistant", "content": fc},
                {"role": "tool", "content": t_res},
                {"role": "assistant", "content": ans},
            ],
        }
        if has_6gram_overlap(record_text(rec), blocklist):
            stats["dropped_6gram"] += 1
            return None
        return rec

    # 1. 40-pin positive trajectories (210 convs)
    pin_recs: List[Dict[str, Any]] = []
    zh_q_t = [
        "查一下 Orange Pi AIFLY 40-Pin 第 {pin} 号引脚的准确定义和复用功能。",
        "请用 board_docs 查询 40-Pin Pin {pin} 对应的 GPIO 名、Linux 编号及复用信号。",
        "接线前帮我核对官方引脚表：40-Pin 第 {pin} 脚是什么定义？",
    ]
    en_q_t = [
        "Look up physical Pin {pin} on the Orange Pi Ai Fly 40-pin expansion header.",
        "Use board_docs to verify 40-pin Pin {pin} GPIO mapping and alternate functions.",
        "What does Pin {pin} map to in the official Orange Pi AIFLY 40-pin table?",
    ]
    for pnum in sorted(pin_by_num):
        p = pin_by_num[pnum]
        name = p["name"]
        lg = p.get("linux_gpio")
        alts = [a for a in (p.get("alt1"), p.get("alt2")) if a]
        if lg is not None:
            m_bb = re.match(r"GPIO(\d+)_(\d+)", name)
            fml = f"{m_bb.group(1)}×8+{m_bb.group(2)}={lg}" if m_bb else str(lg)
            az = "、".join(f"`{a}`" for a in alts) if alts else "无复用（纯 GPIO）"
            ae = ", ".join(f"`{a}`" for a in alts) if alts else "none (dedicated GPIO)"
            wz = " **警告**：使用 MIPI CSI 摄像头时切勿改动 Pin 27/28 的 `I2C3` 复用。" if pnum in (27, 28) else ""
            we = " **Warning**: Do NOT alter `I2C3` on Pin 27/28 when using a MIPI CSI camera." if pnum in (27, 28) else ""
            ans_z = f"根据官方 40-Pin 引脚表，**Pin {pnum}** 为 **`{name}`**（Linux GPIO **`{lg}`**，`{fml}`），复用：{az}。{wz}"
            ans_e = f"Per the official 40-pin table, **Pin {pnum}** is **`{name}`** (Linux GPIO **`{lg}`**, `{fml}`), alt: {ae}.{we}"
        else:
            ans_z = f"根据官方 40-Pin 引脚表，**Pin {pnum}** 为电源/地线：**`{name}`**（非 GPIO）。"
            ans_e = f"Per the official 40-pin table, **Pin {pnum}** is a power/ground pin: **`{name}`**."

        for qi in range(2):
            rz = make_pos("zh", zh_q_t[(pnum + qi) % len(zh_q_t)].format(pin=pnum),
                          {"query": f"Pin {pnum}", "pins": str(pnum)} if qi == 0 else {"query": f"40-pin Pin {pnum}"},
                          ans_z, "pin1")
            if rz:
                pin_recs.append(rz)
        re_ = make_pos("en", en_q_t[pnum % len(en_q_t)].format(pin=pnum),
                       {"query": f"Pin {pnum}", "pins": str(pnum)}, ans_e, "pin1")
        if re_:
            pin_recs.append(re_)

    multi_pin = [
        ("zh", "查一下 40-Pin Pin 19 和 Pin 27/28 的引脚定义及 MIPI 摄像头注意事项。",
         {"query": "Pin 19 Pin 27 28 MIPI camera", "pins": "19,27,28"},
         "- **Pin 19**：`GPIO12_5`（Linux GPIO `101`），`SPI1_MOSI` / `I2C5_SDA`\n- **Pin 27**：`GPIO16_6`（`134`），`I2C3_SDA` / `SPI0_CS`\n- **Pin 28**：`GPIO16_5`（`133`），`I2C3_SCL` / `SPI0_SDI`\n- **MIPI 警告**：Pin 27/28 与板载 MIPI CSI 共用 `I2C3`，使用 MIPI 摄像头时切勿改复用为 GPIO 或 SPI0。"),
        ("en", "Check Pins 19, 27, and 28 on the 40-pin header plus the MIPI camera conflict note.",
         {"query": "Pin 19 Pin 27 28 MIPI camera", "pins": "19,27,28"},
         "- **Pin 19**: `GPIO12_5` (#101), `SPI1_MOSI` / `I2C5_SDA`\n- **Pin 27**: `GPIO16_6` (#134), `I2C3_SDA` / `SPI0_CS`\n- **Pin 28**: `GPIO16_5` (#133), `I2C3_SCL` / `SPI0_SDI`\n- **MIPI Warning**: Pins 27/28 share `I2C3` with MIPI CSI cameras—do NOT repurpose them as GPIO or SPI0 when using a MIPI camera."),
        ("zh", "查询 40-Pin 排针上 UART2（Pin 8/10）和 UART4（Pin 11/13）的准确引脚表。",
         {"query": "40-pin UART Pin 8 10 11 13", "pins": "8,10,11,13"},
         "- **UART2**：Pin 8 `GPIO11_1`（#89，`UART2_TXD`/`I2C2_SCL`）、Pin 10 `GPIO11_0`（#88，`UART2_RXD`/`I2C2_SDA`）\n- **UART4**：Pin 11 `GPIO11_2`（#90，`UART4_RXD`）、Pin 13 `GPIO11_3`（#91，`UART4_TXD`）"),
        ("en", "Query board_docs for SPI1 pins (19, 21, 23, 24, 26) and Pin 7 PWM.",
         {"query": "Pin 7 19 21 23 24 26 SPI1 PWM", "pins": "7,19,21,23,24,26"},
         "- **Pin 7**: `GPIO0_4` (#4), `PWM0_OUT15_1N`\n- **SPI1**: Pin 19 `GPIO12_5` (#101 `SPI1_MOSI`), Pin 21 `GPIO12_4` (#100 `SPI1_MISO`), Pin 23 `GPIO12_3` (#99 `SPI1_SCLK`), Pin 24 `GPIO12_6` (#102 `SPI1_CSN0`), Pin 26 `GPIO12_7` (#103 `SPI1_CSN1`)."),
        ("zh", "帮我查官方表确认 40-Pin 排针上所有 I2C 引脚分布。",
         {"query": "40-pin I2C"},
         "- **I2C4**：Pin 3 (`GPIO12_1`/#97 `I2C4_SDA`)、Pin 5 (`GPIO12_0`/#96 `I2C4_SCL`)\n- **I2C2**：Pin 8 (`GPIO11_1`/#89 `I2C2_SCL`)、Pin 10 (`GPIO11_0`/#88 `I2C2_SDA`)\n- **I2C5**：Pin 19 (`GPIO12_5`/#101 `I2C5_SDA`)、Pin 21 (`GPIO12_4`/#100 `I2C5_SCL`)\n- **I2C3**：Pin 27 (`GPIO16_6`/#134)、Pin 28 (`GPIO16_5`/#133)（与 MIPI 摄像头共用，切勿冲突复用）。"),
    ]
    mp_pre_zh = ["", "请查文档：", "用 board_docs 核对：", "帮我检索：", "接线核查：", "确认手册：", "查阅引脚：", "开发确认：", "请核实：", "工具查表："]
    mp_pre_en = ["", "Check docs: ", "Verify via board_docs: ", "Lookup: ", "Wiring check: ", "Manual lookup: ", "Confirm: ", "Quick check: ", "Retrieve: ", "Please verify: "]
    for rep in range(18):
        for lang, q, ta, ans in multi_pin:
            pre = mp_pre_zh[rep % len(mp_pre_zh)] if lang == "zh" else mp_pre_en[rep % len(mp_pre_en)]
            r = make_pos(lang, pre + q, ta, ans, "pin_multi")
            if r:
                pin_recs.append(r)

    rng.shuffle(pin_recs)
    for r in pin_recs[:210]:
        recs.append(r)
        stats["pos_40pin"] += 1

    # 2. Hardware sections 1.2, 2.3, 3.9-3.15 (120 convs)
    hw_specs = [
        ("zh", "查官方手册确认 Orange Pi AIFLY 的硬件规格（CPU、内存、尺寸、重量与功耗）。",
         {"query": "Hardware specifications 1.2 Cortex-A55 LPDDR4X"},
         "据官方手册 **1.2 节**：四核 Cortex-A55 @ 1.4GHz + 32-bit MCU @ 500MHz，总计 10.4 TOPS@INT8 双核 NPU（DPICO 5.6T + DLite 4.8T），4GB/8GB LPDDR4X，56×89 mm，含散热器重 57.5 g，典型功耗约 5.2 W。"),
        ("zh", "查手册：调试串口需要多少伏特 USB 转 TTL 以及什么波特率？",
         {"query": "Debugging Serial Ports 2.3 3.3V 115200"},
         "据官方手册 **2.3 节**：3-pin 调试串口需用 **3.3V** USB 转 TTL 模块，波特率 **115200**（8N1）。"),
        ("zh", "帮我查官方手册：7 寸 MIPI DSI 触摸屏如何从 HDMI 切换输出？",
         {"query": "7-inch LCD Screens 3.9 display touch"},
         "据官方手册 **3.9 节**：确认 7 寸 LCD 排线方向正确接好后，将桌面启动参数修改为 `sample_gfbg 0 0 2` 即可切换为 LCD 输出。"),
        ("zh", "查手册确认 CAM0、CAM1、CAM1-1 三个 MIPI CSI 摄像头接口支持的传感器型号。",
         {"query": "IMX219 SC4336 MIPI Cameras 3.10"},
         "据官方手册 **3.10 节**：**CAM0** 支持 **IMX219**，**CAM1** 支持 **SC4336**，**CAM1-1** 支持 **IMX219**（CAM1 与 CAM1-1 互斥；使用 MIPI 摄像头时切勿改动 Pin 27/28 `I2C3`）。"),
        ("zh", "查一下手册里读取 Hi3403 SoC 唯一序列号（UID）的 Linux sysfs 路径。",
         {"query": "SOC Serial Number 3.15 soc_uid"},
         "据官方手册 **3.15 节**：执行 `cat /sys/bus/platform/devices/11021200.uid/soc_uid`。"),
        ("en", "Check the board docs for the exact sysfs file that prints the Hi3403 SoC serial ID.",
         {"query": "SOC Serial Number 3.15 soc_uid"},
         "Per Official Manual **Section 3.15**: run `cat /sys/bus/platform/devices/11021200.uid/soc_uid`."),
        ("en", "Look up Orange Pi Ai Fly debug UART specs and shutdown procedure in the manual.",
         {"query": "Shut Down Restart 3.14 poweroff"},
         "Per Official Manual **Section 3.14**: rebooting after `poweroff` is normal; press the onboard power button until the red LED goes off before unplugging power. Use `reboot` to restart."),
        ("zh", "查手册：启用 40-Pin GPIO/SPI/I2C/UART/PWM 复用前要改哪个文件？",
         {"query": "40 pin GPIO test 3.12.1 load_hi3403"},
         "据官方手册 **3.12.1–3.12.5 节**：需编辑 `/lib/modules/6.6.86-hi3403/hi3403_mpp_ko/load_hi3403`（约第 62 行 `sys_config.ko` 参数）启用对应外设复用开关并重启。"),
    ]
    hw_recs: List[Dict[str, Any]] = []
    for rep in range(16):
        for lang, q, ta, ans in hw_specs:
            pre = mp_pre_zh[rep % len(mp_pre_zh)] if lang == "zh" else mp_pre_en[rep % len(mp_pre_en)]
            r = make_pos(lang, pre + q, ta, ans, "hw_sec")
            if r:
                hw_recs.append(r)
    rng.shuffle(hw_recs)
    for r in hw_recs[:120]:
        recs.append(r)
        stats["pos_hw_sec"] += 1

    # 3. Dual-core & v1.3.1 sections 4.7 / 4.8 (120 convs)
    dc_specs = [
        ("zh", "查板端官方文档中 Hi3403 双核 NPU（DPICO 与 DLite）的架构与组件定义。",
         {"query": "Hi3403 Dual-Core NPU DPICO SVP_NNN DLite NNN"},
         "据官方文档 **4.7 节**：Hi3403V100 / SS928V100 总计 **10.4 TOPS@INT8** 为双核 NPU：\n- **DPICO（`SVP_NNN`，5.6 TOPS）**：`PICO` `.om`、`libsvp_acl.so`（`svp_acl_*`）、`/dev/svp_npu`、`ot_svp_npu.ko`。\n- **DLite（`NNN`，4.8 TOPS）**：`IMOD` `.om`、`libascendcl.so`（`acl*`）、`/dev/xiaoyaozi0`，Linux `6.6.86` 通过 `dlite_compat`（`ot_npu_66_compat` + `ot_npu_{device,aicpu,dfx,tsfw}` + `libaifly_dlite_mmz_compat.so`）启用。"),
        ("en", "Query board_docs for the Hi3403 dual-core NPU architecture (Section 4.7).",
         {"query": "Hi3403 Dual-Core NPU DPICO DLite"},
         "Per Official Manual **Section 4.7**: Hi3403V100/SS928V100 totals **10.4 TOPS@INT8** across two cores:\n- **DPICO (`SVP_NNN`, 5.6 TOPS)**: `PICO` `.om`, `libsvp_acl.so` (`svp_acl_*`), `/dev/svp_npu`, `ot_svp_npu.ko`.\n- **DLite (`NNN`, 4.8 TOPS)**: `IMOD` `.om`, `libascendcl.so` (`acl*`), `/dev/xiaoyaozi0`, enabled on Linux `6.6.86` via `dlite_compat` (`ot_npu_66_compat` + `ot_npu_{device,aicpu,dfx,tsfw}` + `libaifly_dlite_mmz_compat.so`)."),
        ("zh", "请查文档确认 `aifly-desktop-vo` v1.3.1 双引擎 ModelZoo 模型数、ENABLE_SVP_ACCELERATE 效果及双核并行 YOLOv8s 实测帧率。",
         {"query": "aifly-desktop-vo v1.3.1 ModelZoo 48 DPICO 43 DLite ENABLE_SVP_ACCELERATE"},
         "据官方文档 **4.8 节**：`aifly-desktop-vo` v1.3.1 同时支持 **48 个 DPICO**（`out/main`、`model/`，默认 `ENABLE_SVP_ACCELERATE=ON`：`YOLOv10s 28.84 ms`、`SEResNet50 648.65 ms`，与 EulerPi 4.19 偏差 `0.1%–3%`）和 **43 个 DLite**（`out/main_nnn`、`model_nnn/`，`SEResNet50 16.62 ms`），与解耦 1080p HDMI 桌面共存、零 `LD_PRELOAD`、`0 KB` MMZ 泄漏。实测双核同时并行 `YOLOv8s`：**DPICO `42.41 FPS`（`23.58 ms`）+ DLite `25.58 FPS`（`39.10 ms`）= `68.0 FPS`**。"),
        ("en", "Look up `aifly-desktop-vo` v1.3.1 ModelZoo dual-engine counts, ENABLE_SVP_ACCELERATE benchmarks, and parallel YOLOv8s FPS in board_docs.",
         {"query": "aifly-desktop-vo v1.3.1 ModelZoo 48 DPICO 43 DLite yolov8s"},
         "Per Official Manual **Section 4.8**: `aifly-desktop-vo` v1.3.1 supports **48 DPICO** (`out/main`, `model/`, default `ENABLE_SVP_ACCELERATE=ON`: `YOLOv10s 28.84 ms`, `SEResNet50 648.65 ms`, `0.1%-3%` EulerPi 4.19 parity) and **43 DLite** (`out/main_nnn`, `model_nnn/`, `SEResNet50 16.62 ms`) concurrently with the decoupled 1080p HDMI desktop, zero `LD_PRELOAD`, `0 KB` MMZ leak. Concurrent dual-core `YOLOv8s`: **DPICO `42.41 FPS` + DLite `25.58 FPS` = `68.0 FPS`**."),
    ]
    dc_recs: List[Dict[str, Any]] = []
    for rep in range(32):
        for lang, q, ta, ans in dc_specs:
            pre = mp_pre_zh[rep % len(mp_pre_zh)] if lang == "zh" else mp_pre_en[rep % len(mp_pre_en)]
            r = make_pos(lang, pre + q, ta, ans, "dualcore_doc")
            if r:
                dc_recs.append(r)
    rng.shuffle(dc_recs)
    for r in dc_recs[:120]:
        recs.append(r)
        stats["pos_dualcore"] += 1

    # 4. 250 negative-trigger examples with ALL 15 tools active -> ZERO <function> tags
    rng.shuffle(neg_candidates)
    seen_q: Set[str] = set()
    neg_n = 0
    for base_r in neg_candidates:
        if neg_n >= 250:
            break
        msgs = base_r["messages"]
        if len(msgs) != 3 or msgs[1]["role"] != "user" or msgs[2]["role"] != "assistant":
            continue
        uq = msgs[1].get("content") or ""
        aa = msgs[2].get("content") or ""
        if not uq or uq in seen_q:
            continue
        if "<function" in aa or "</function>" in aa:
            continue
        u_low = uq.lower()
        if any(k in u_low for k in ("40-pin", "40pin", "pin 19", "pin 27", "pin 28", "soc_uid", "mipi", "board_docs", "hi3403", "ss928", "orangepi", "orange pi")):
            continue
        seen_q.add(uq)
        is_zh = bool(re.search(r"[\u4e00-\u9fff]", uq))
        sys_p = SYSTEM_PERSONA_DUALCORE_ZH if is_zh else SYSTEM_PERSONA_DUALCORE_EN
        rec = {
            "bucket": "neg_trigger",
            "source": f"v2_board_docs_neg15_{base_r.get('source', 'gen')}",
            "use_tools": True,
            "tool_set": "aifly_15",
            "kl_weight": 0.0,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": uq},
                {"role": "assistant", "content": aa},
            ],
        }
        rec = sanitize_record_paths_and_sys(rec, use_neutral_sys=False)
        if has_6gram_overlap(record_text(rec), blocklist):
            continue
        recs.append(rec)
        stats["neg15"] += 1
        neg_n += 1

    return recs, dict(stats)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Clean v2 Balanced SFT Corpus (~10,500-11,500 convs)")
    ap.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    ap.add_argument("--out-dir", type=Path, default=BUNDLE_ROOT / "data_v2")
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    ws = args.workspace
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    blocklist = load_blocklist(ws / "eval/eval_6gram_blocklist.json")
    manual_path = BUNDLE_ROOT / "data/aifly_user_manual_sections.json"
    manual = json.loads(manual_path.read_text(encoding="utf-8"))
    manual_idx = BoardManualIndex(manual_path)

    # Load clean candidate pools from ep2, ep25b, and ep1 (sft_train.jsonl) in priority order
    pools: Dict[str, List[Dict[str, Any]]] = {
        "code_aifly": [],
        "agent_aifly": [],
        "chat": [],
        "neg_trigger": [],
        "longctx": [],
        "code_general": [],
        "agent_general": [],
        "hw_manual": [],
    }
    seen_hashes: Set[str] = set()
    conflict_dropped = 0
    leak_dropped = 0

    def ingest_jsonl(path: Path, is_hw_only: bool = False) -> None:
        nonlocal conflict_dropped, leak_dropped
        if not path.is_file():
            return
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                src = r.get("source", "")
                bkt = "hw_manual" if (is_hw_only or src.startswith("hw_manual")) else r.get("bucket", "chat")
                if bkt not in pools:
                    continue
                if is_legacy_conflicting(r, allow_hw_mutex=(bkt == "hw_manual")):
                    conflict_dropped += 1
                    continue
                if has_6gram_overlap(record_text(r), blocklist):
                    leak_dropped += 1
                    continue
                h = rec_dedup_hash(r)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                pools[bkt].append(r)

    ingest_jsonl(ws / "data/sft_hw_manual_only.jsonl", is_hw_only=True)
    ingest_jsonl(ws / "data/sft_ep25b_train.jsonl")
    ingest_jsonl(ws / "data/sft_ep2_train.jsonl")
    ingest_jsonl(ws / "data/sft_train.jsonl")

    print("Clean unique pool sizes:", {k: len(v) for k, v in pools.items()}, flush=True)

    # Select stratified target counts
    targets = {
        "code_aifly": 2400,
        "agent_aifly": 1600,
        "hw_manual": 350,
        "chat": 1750,
        "neg_trigger": 1150,
        "longctx": 850,
        "code_general": 650,
        "agent_general": 600,
    }

    selected: List[Dict[str, Any]] = []
    group_counts: Counter = Counter()

    # Reserve clean general chat/code pool for board_docs neg15 BEFORE sampling anchor chat
    neg15_pool = list(pools["chat"][-600:]) + list(pools["code_general"][-300:])

    for bkt, want in targets.items():
        pool = list(pools[bkt])
        rng.shuffle(pool)
        take = pool[: min(want, len(pool))]
        # If hw_manual has < 350 unique clean rows, cleanly upsample up to 350
        if bkt == "hw_manual" and len(take) < want and len(pool) > 0:
            extra = []
            idx_e = 0
            while len(take) + len(extra) < want:
                extra.append(dict(pool[idx_e % len(pool)]))
                idx_e += 1
            take.extend(extra)

        for ri, r in enumerate(take):
            # ~15% of general chat / code_general use neutral short system prompt
            use_neutral = (bkt in ("chat", "code_general")) and (ri % 6 == 0)
            cr = sanitize_record_paths_and_sys(r, use_neutral_sys=use_neutral)
            cr["kl_weight"] = 0.0 if bkt == "hw_manual" else 1.0
            if bkt == "hw_manual":
                cr["bucket"] = "neg_trigger" if cr.get("use_tools") else "chat"
            selected.append(cr)
            group_counts[bkt] += 1

    # Add board_docs_agent (700), dualcore_dlite (441), aifly_identity (~80), and code_aifly_apps (~450 compiler-verified!)
    bd_recs, bd_stats = build_board_docs_agent_v2(manual, manual_idx, neg15_pool, blocklist, rng)
    dc_recs = build_dualcore_concise(blocklist, rng)
    id_recs = build_aifly_identity(blocklist, rng)
    inc_dirs = [BUNDLE_ROOT / "eval/include", BUNDLE_ROOT / "eval/svp_include"]
    app_recs, app_meta = build_code_aifly_apps(inc_dirs, blocklist, rng)

    group_counts["board_docs_agent"] = len(bd_recs)
    group_counts["dualcore_dlite"] = len(dc_recs)
    group_counts["aifly_identity"] = len(id_recs)
    group_counts["code_aifly_apps"] = len(app_recs)

    all_train = selected + bd_recs + dc_recs + id_recs + app_recs
    rng.shuffle(all_train)

    # Build cleansed sft_v2_val.jsonl from sft_val.jsonl
    val_rows: List[Dict[str, Any]] = []
    with open(ws / "data/sft_val.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if is_legacy_conflicting(r, allow_hw_mutex=True):
                continue
            val_rows.append(sanitize_record_paths_and_sys(r, use_neutral_sys=False))

    train_out = out_dir / "sft_v2_train.jsonl"
    val_out = out_dir / "sft_v2_val.jsonl"
    audit_out = out_dir / "sft_v2_audit.json"

    with open(train_out, "w", encoding="utf-8") as f:
        for r in all_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_out, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Independent Hard Audit across BOTH train & val
    leak_hits = 0
    xml_invalid = 0
    neg_leaked = 0
    stale_104_hits = 0
    banned_hits = 0
    local_path_hits = 0
    bucket_counts = Counter()
    kl_counts = Counter()
    tool_set_counts = Counter()
    neutral_sys_cnt = 0

    for split_name, rows in (("train", all_train), ("val", val_rows)):
        for r in rows:
            full_s = json.dumps(r["messages"], ensure_ascii=False)
            if STALE_104_SVP_RE.search(full_s):
                stale_104_hits += 1
            if BANNED_RE.search(full_s):
                banned_hits += 1
            if LOCAL_PATH_RE.search(full_s):
                local_path_hits += 1
            if split_name == "train":
                bucket_counts[r.get("bucket", "unknown")] += 1
                kl_counts[f"kl_weight={float(r.get('kl_weight', 1.0)):.1f}"] += 1
                if r.get("use_tools"):
                    tool_set_counts[r.get("tool_set", "aifly_14")] += 1
                if r["messages"] and r["messages"][0]["role"] == "system" and r["messages"][0]["content"] in (
                    SYSTEM_PERSONA_NEUTRAL_ZH,
                    SYSTEM_PERSONA_NEUTRAL_EN,
                ):
                    neutral_sys_cnt += 1
                if has_6gram_overlap(record_text(r), blocklist):
                    leak_hits += 1
                atxt = assistant_text(r)
                if r.get("bucket") in ("neg_trigger", "chat"):
                    if "<function" in atxt or "</function>" in atxt:
                        neg_leaked += 1
                elif r.get("use_tools"):
                    for m in r["messages"]:
                        if m["role"] == "assistant" and ("<function" in (m.get("content") or "") or "</function>" in (m.get("content") or "")):
                            ok, _ = has_valid_tool_xml(m["content"])
                            if not ok:
                                xml_invalid += 1

    audit = {
        "train_path": train_out.name,
        "val_path": val_out.name,
        "total_train_convs": len(all_train),
        "total_val_convs": len(val_rows),
        "group_counts": dict(group_counts),
        "bucket_counts": dict(bucket_counts),
        "kl_weight_counts": dict(kl_counts),
        "tool_set_counts": dict(tool_set_counts),
        "neutral_sys_convs": neutral_sys_cnt,
        "board_docs_breakdown": bd_stats,
        "code_aifly_apps_compiler_audit": app_meta,
        "legacy_conflict_dropped": conflict_dropped,
        "leak_dropped": leak_dropped,
        "zero_leakage_recheck_hits": leak_hits,
        "xml_invalid_count": xml_invalid,
        "neg_leaked_func_count": neg_leaked,
        "stale_10_4_svp_hits": stale_104_hits,
        "banned_claim_hits": banned_hits,
        "local_path_hits": local_path_hits,
    }
    audit_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))

    assert leak_hits == 0, f"Leak hits: {leak_hits}"
    assert xml_invalid == 0, f"XML invalid: {xml_invalid}"
    assert neg_leaked == 0, f"Neg leaked: {neg_leaked}"
    assert stale_104_hits == 0, f"Stale 10.4 TOPS SVP hits: {stale_104_hits}"
    assert banned_hits == 0, f"Banned claim hits: {banned_hits}"
    assert local_path_hits == 0, f"Local path hits: {local_path_hits}"
    print("\nALL HARD SFT V2 AUDIT GATES PASSED!")


if __name__ == "__main__":
    main()
