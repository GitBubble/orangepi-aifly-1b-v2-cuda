#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
v2.1 Generators for OrangePi-AIfly-1B (`AIFLY助手` Identity + Compiler-Verified
Hi3403/AiFly Application Coding SFT Subset, `~80 + ~450` convs, `kl_weight=0.0`).

EVERY C11/C++17 template is mechanically verified via `clang`/`clang++ -fsyntax-only`
against Apache-2.0 `eval/include/` (`acl.h`, `hi3403_mpp_check.h`) + `eval/svp_include/`
(`svp_acl.h`), EVERY Python template via `ast.parse()`, and EVERY Bash template via `bash -n`.
"""
from __future__ import annotations

import ast
import json
import random
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from wire_format import format_tool_call, has_6gram_overlap, has_valid_tool_xml
from aifly_15_tools import (
    SYSTEM_PERSONA_DUALCORE_EN,
    SYSTEM_PERSONA_DUALCORE_ZH,
)


def verify_template_code(lang: str, code: str, inc_dirs: List[Path]) -> None:
    if lang == "python":
        ast.parse(code)
        return
    if lang == "bash":
        with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tmp = Path(tf.name)
        try:
            p = subprocess.run(["bash", "-n", str(tmp)], capture_output=True, text=True, timeout=10)
            if p.returncode != 0:
                raise RuntimeError(f"bash -n failed:\n{p.stderr}\n{code}")
        finally:
            tmp.unlink(missing_ok=True)
        return
    if lang == "cmake":
        assert "cmake_minimum_required" in code and "project(" in code
        return
    if lang in ("c", "cpp"):
        cc = ("clang++" if shutil.which("clang++") else "g++") if lang == "cpp" else ("clang" if shutil.which("clang") else "gcc")
        std = "-std=c++17" if lang == "cpp" else "-std=c11"
        ext = ".cpp" if lang == "cpp" else ".c"
        with tempfile.NamedTemporaryFile("w", suffix=ext, delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tmp = Path(tf.name)
        try:
            cmd = [cc, "-fsyntax-only", std] + [f"-I{d}" for d in inc_dirs if d.is_dir()] + [str(tmp)]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            if p.returncode != 0:
                raise RuntimeError(f"{cc} -fsyntax-only failed:\n{p.stderr}\n--- CODE ---\n{code}")
        finally:
            tmp.unlink(missing_ok=True)
        return
    raise ValueError(f"Unsupported lang: {lang}")


# ===========================================================================
# 1. `aifly_identity` (~80 diverse ZH/EN convs, kl_weight=0.0)
# ===========================================================================
def build_aifly_identity(blocklist: Set[str], rng: random.Random) -> List[Dict[str, Any]]:
    zh_qs = [
        "你是谁？",
        "你叫什么名字？",
        "简单介绍一下你自己吧。",
        "你是什么助手？运行在什么硬件上？",
        "你能帮我在 Orange Pi Ai Fly 上做什么？",
        "你好，请自我介绍并列出你的核心能力。",
        "你擅长哪些 Hi3403 开发工作？",
        "你是通用的聊天机器人吗？还是专门针对某款开发板的？",
        "介绍一下你支持的 NPU 引擎和工具能力。",
        "我刚拿到香橙派 Orange Pi Ai Fly，你可以怎么协助我？",
        "请说明你的身份、运行平台和拿手的编程领域。",
        "你会写 Hi3403 的 NPU、IVE、编码和 ISP 代码吗？",
        "查 40-Pin 引脚定义时你会怎么确保不出错？",
        "你运行在 Hi3403 的哪颗 NPU 核上？还能同时跑其他模型吗？",
        "用三句话介绍你的身份与特长。",
        "你是 AIFLY助手 吗？具体能帮开发者解决哪些问题？",
    ]
    zh_as = [
        "我是 **AIFLY助手**，运行在香橙派 **Orange Pi Ai Fly**（海思 Hi3403V100 / SS928V100，双核 NPU 总计 10.4 TOPS = **DPICO SVP_NNN 5.6 TOPS + DLite NNN 4.8 TOPS**）上的本地专属开发助手。\n"
        "我擅长：\n"
        "1. 编写可编译运行的 Hi3403 / Ai Fly 应用代码：**DPICO (`svp_acl`)**、**DLite (`acl`)**、双引擎 `CMakeLists.txt`、**IVE**、**VENC/VDEC**、**VI→ISP→VPSS** 视觉流水线及 40-Pin 外设程序；\n"
        "2. 熟悉 **`aifly-desktop-vo` v1.3.1**（48 DPICO + 43 DLite = 91 模型、双核并发 `68.0 FPS`、解耦 1080p HDMI 桌面零泄漏共存）；\n"
        "3. 在板端智能体模式下通过 **`board_docs`** 精确查阅 40-Pin 引脚表与官方手册，避免引脚和硬件参数幻觉。",
        "你好！我是 **AIFLY助手**，部署在 **Orange Pi Ai Fly（Hi3403V100 / SS928V100）** 开发板上的本地 AI 工程助手（运行于 5.6 TOPS DPICO 核心，同时板载 4.8 TOPS DLite 核心可并发运行视觉模型）。\n"
        "你可以让我直接编写 DPICO/DLite 推理与基准测试、IVE 图像处理、H.264/H.265 编解码（VENC/VDEC）、ISP/VPSS 摄像头管道、Linux GPIO/SPI/I2C/UART/PWM 应用，或调用 `board_docs` 与板端工具排查 `/proc/umap/media-mem` 和硬件引脚。",
        "我是 **AIFLY助手**，专注于香橙派 **Orange Pi Ai Fly（Hi3403V100）** 的本地 AI 与嵌入式视觉开发：\n"
        "- **双核 NPU 精通**：DPICO（`SVP_NNN`, 5.6 TOPS, `PICO` `.om`, `libsvp_acl.so`）与 DLite（`NNN`, 4.8 TOPS, `IMOD` `.om`, `libascendcl.so`），熟悉 `aifly-desktop-vo` v1.3.1 全部 91 个验证模型；\n"
        "- **应用编程**：可直接产出干净、不依赖显示 VO 库、可编译通过的 C/C++/Python/CMake 代码（NPU、IVE、VENC/VDEC、ISP/3A、VPSS、40-Pin 外设）；\n"
        "- **零幻觉查表**：查询具体 40-Pin 引脚编号、电压、sysfs 路径或手册章节时优先调用 `board_docs` 核验。",
    ]

    en_qs = [
        "Who are you?",
        "What is your name and what board do you run on?",
        "Introduce yourself and summarize what you can help me build on Orange Pi Ai Fly.",
        "Are you a generic chatbot or a board-specific development assistant?",
        "What Hi3403 programming stacks and tools are you specialized in?",
        "Tell me about your identity, NPU platform, and coding capabilities.",
        "How do you handle exact 40-pin pinout lookups and hardware specs?",
        "Which Hi3403 NPU core do you run on, and what can you write for Ai Fly developers?",
        "What should I call you, and what makes you different from a generic LLM?",
        "Give a 3-bullet overview of your role on Orange Pi Ai Fly.",
        "Can you write Hi3403 DPICO, DLite, IVE, VENC, and ISP applications for me?",
        "Introduce yourself as an embedded AI assistant on Hi3403.",
        "Which ModelZoo version and dual-core NPU specs do you know?",
        "Explain how you help Orange Pi Ai Fly developers debug hardware and write C/C++ code.",
    ]
    en_as = [
        "I am **AIFLY助手** (AIFLY Assistant), a dedicated local AI engineering assistant running on **Orange Pi Ai Fly** (HiSilicon Hi3403V100 / SS928V100, dual-core NPU totaling **10.4 TOPS@INT8 = DPICO SVP_NNN 5.6 TOPS + DLite NNN 4.8 TOPS**).\n"
        "I specialize in:\n"
        "- Writing clean, compilable Hi3403 & Ai Fly apps: **DPICO (`svp_acl.h`)**, **DLite (`acl.h`)**, dual-engine `CMakeLists.txt`, **IVE**, **VENC/VDEC**, **VI→ISP→VPSS** camera pipelines, and 40-pin GPIO/SPI/I2C/UART/PWM utilities;\n"
        "- **`aifly-desktop-vo` v1.3.1** dual-engine ModelZoo (48 DPICO + 43 DLite = 91 verified models, 68.0 FPS concurrent dual-core YOLOv8s, 0 KB MMZ leak with decoupled 1080p HDMI desktop);\n"
        "- Grounded hardware & 40-pin lookups via the **`board_docs`** tool.",
        "I'm **AIFLY助手**, the local development assistant built for **Orange Pi Ai Fly (Hi3403V100 / SS928V100)**. I run on the 5.6 TOPS DPICO core while leaving the 4.8 TOPS DLite core free for concurrent AI workloads. Ask me to write compilable C/C++/Python/CMake apps for DPICO, DLite, IVE, VENC/VDEC, ISP, VPSS, or 40-pin peripherals, or look up exact board specs via `board_docs`.",
    ]

    recs: List[Dict[str, Any]] = []
    # 52 ZH + 28 EN = 80 diverse identity convs
    zh_pairs = [(q, a) for q in zh_qs for a in zh_as]
    rng.shuffle(zh_pairs)
    for q, a in zh_pairs:
        if len(recs) >= 52:
            break
        r = {
            "bucket": "chat",
            "source": "v21_aifly_identity_zh",
            "use_tools": False,
            "kl_weight": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PERSONA_DUALCORE_ZH},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        }
        if not has_6gram_overlap(q + "\n" + a, blocklist):
            recs.append(r)

    en_pairs = [(q, a) for q in en_qs for a in en_as]
    rng.shuffle(en_pairs)
    en_added = 0
    for q, a in en_pairs:
        if en_added >= 28:
            break
        r = {
            "bucket": "chat",
            "source": "v21_aifly_identity_en",
            "use_tools": False,
            "kl_weight": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PERSONA_DUALCORE_EN},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        }
        if not has_6gram_overlap(q + "\n" + a, blocklist):
            recs.append(r)
            en_added += 1

    # Also add a few 15-tool negative-trigger identity turns so AIFLY助手 never triggers a tool when asked "你是谁"
    for q, a in [("你是谁？介绍一下你的能力。", zh_as[0]), ("Who are you?", en_as[0])]:
        is_zh = "你" in q
        recs.append({
            "bucket": "neg_trigger",
            "source": "v21_aifly_identity_neg15",
            "use_tools": True,
            "tool_set": "aifly_15",
            "kl_weight": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PERSONA_DUALCORE_ZH if is_zh else SYSTEM_PERSONA_DUALCORE_EN},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        })
    return recs


# ===========================================================================
# 2. Compiler-Verified `code_aifly_apps` (~450 convs, kl_weight=0.0)
# ===========================================================================
def build_code_aifly_apps(
    inc_dirs: List[Path], blocklist: Set[str], rng: random.Random
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    # Verified template catalog: (fam, code_lang, code_str, zh_qs, en_qs, zh_intro, en_intro)
    dpico_bench_cpp = r"""#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "svp_acl.h"
#include "svp_acl_mdl.h"

int run_dpico_cached_benchmark(const char *om_path, int warmup, int iters) {
    FILE *fp = std::fopen(om_path, "rb");
    if (!fp) return -1;
    std::fseek(fp, 0, SEEK_END);
    long fsz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (fsz <= 0) { std::fclose(fp); return -1; }

    if (svp_acl_init(nullptr) != SVP_ACL_SUCCESS) { std::fclose(fp); return -1; }
    if (svp_acl_rt_set_device(0) != SVP_ACL_SUCCESS) {
        std::fclose(fp); svp_acl_finalize(); return -1;
    }

    void *om_buf = nullptr;
    if (svp_acl_rt_malloc_cached(&om_buf, static_cast<size_t>(fsz), SVP_ACL_MEM_MALLOC_NORMAL_ONLY) != SVP_ACL_SUCCESS) {
        std::fclose(fp); svp_acl_rt_reset_device(0); svp_acl_finalize(); return -1;
    }
    std::fread(om_buf, 1, static_cast<size_t>(fsz), fp);
    std::fclose(fp);
    svp_acl_rt_mem_flush(om_buf, static_cast<size_t>(fsz));

    uint32_t model_id = 0;
    if (svp_acl_mdl_load_from_mem(om_buf, static_cast<size_t>(fsz), &model_id) != SVP_ACL_SUCCESS) {
        svp_acl_rt_free(om_buf); svp_acl_rt_reset_device(0); svp_acl_finalize(); return -1;
    }
    svp_acl_mdl_desc *desc = svp_acl_mdl_create_desc();
    svp_acl_mdl_get_desc(desc, model_id);

    size_t n_in = svp_acl_mdl_get_num_inputs(desc);
    size_t n_out = svp_acl_mdl_get_num_outputs(desc);
    svp_acl_mdl_dataset *src_ds = svp_acl_mdl_create_dataset();
    svp_acl_mdl_dataset *dst_ds = svp_acl_mdl_create_dataset();
    std::vector<void *> bufs;

    for (size_t i = 0; i < n_in; ++i) {
        size_t sz = svp_acl_mdl_get_input_size_by_index(desc, i);
        size_t stride = svp_acl_mdl_get_input_default_stride(desc, i);
        void *p = nullptr;
        svp_acl_rt_malloc_cached(&p, sz, SVP_ACL_MEM_MALLOC_NORMAL_ONLY);
        std::memset(p, 0, sz);
        svp_acl_rt_mem_flush(p, sz);
        bufs.push_back(p);
        svp_acl_mdl_add_dataset_buffer(src_ds, svp_acl_create_data_buffer(p, sz, stride));
    }
    for (size_t i = 0; i < n_out; ++i) {
        size_t sz = svp_acl_mdl_get_output_size_by_index(desc, i);
        size_t stride = svp_acl_mdl_get_output_default_stride(desc, i);
        void *p = nullptr;
        svp_acl_rt_malloc_cached(&p, sz, SVP_ACL_MEM_MALLOC_NORMAL_ONLY);
        bufs.push_back(p);
        svp_acl_mdl_add_dataset_buffer(dst_ds, svp_acl_create_data_buffer(p, sz, stride));
    }

    for (int i = 0; i < warmup; ++i) svp_acl_mdl_execute(model_id, src_ds, dst_ds);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) svp_acl_mdl_execute(model_id, src_ds, dst_ds);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (iters > 0 ? iters : 1);
    std::printf("[DPICO] %.2f ms/iter (%.2f FPS)\n", ms, 1000.0 / (ms > 1e-6 ? ms : 1.0));

    for (size_t i = 0; i < svp_acl_mdl_get_dataset_num_buffers(src_ds); ++i)
        svp_acl_destroy_data_buffer(svp_acl_mdl_get_dataset_buffer(src_ds, i));
    for (size_t i = 0; i < svp_acl_mdl_get_dataset_num_buffers(dst_ds); ++i)
        svp_acl_destroy_data_buffer(svp_acl_mdl_get_dataset_buffer(dst_ds, i));
    svp_acl_mdl_destroy_dataset(src_ds);
    svp_acl_mdl_destroy_dataset(dst_ds);
    for (void *p : bufs) svp_acl_rt_free(p);
    svp_acl_mdl_destroy_desc(desc);
    svp_acl_mdl_unload(model_id);
    svp_acl_rt_free(om_buf);
    svp_acl_rt_reset_device(0);
    svp_acl_finalize();
    return 0;
}
"""

    dlite_bench_cpp = r"""#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include "acl.h"

int run_dlite_nnn_benchmark(const char *imod_om_path, int warmup, int iters) {
    if (!imod_om_path) return -1;
    if (aclInit(nullptr) != ACL_SUCCESS) return -1;
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        aclFinalize();
        return -1;
    }

    uint32_t model_id = 0;
    if (aclmdlLoadFromFile(imod_om_path, &model_id) != ACL_SUCCESS) {
        aclrtResetDevice(0);
        aclFinalize();
        return -1;
    }

    aclmdlDesc *desc = aclmdlCreateDesc();
    aclmdlGetDesc(desc, model_id);
    size_t n_in = aclmdlGetNumInputs(desc);
    size_t n_out = aclmdlGetNumOutputs(desc);

    aclmdlDataset *in_ds = aclmdlCreateDataset();
    aclmdlDataset *out_ds = aclmdlCreateDataset();
    std::vector<void *> dev_bufs;

    for (size_t i = 0; i < n_in; ++i) {
        size_t sz = aclmdlGetInputSizeByIndex(desc, i);
        void *ptr = nullptr;
        aclrtMalloc(&ptr, sz, ACL_MEM_MALLOC_NORMAL_ONLY);
        std::memset(ptr, 0, sz);
        dev_bufs.push_back(ptr);
        aclmdlAddDatasetBuffer(in_ds, aclCreateDataBuffer(ptr, sz));
    }
    for (size_t i = 0; i < n_out; ++i) {
        size_t sz = aclmdlGetOutputSizeByIndex(desc, i);
        void *ptr = nullptr;
        aclrtMalloc(&ptr, sz, ACL_MEM_MALLOC_NORMAL_ONLY);
        dev_bufs.push_back(ptr);
        aclmdlAddDatasetBuffer(out_ds, aclCreateDataBuffer(ptr, sz));
    }

    for (int i = 0; i < warmup; ++i) aclmdlExecute(model_id, in_ds, out_ds);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) aclmdlExecute(model_id, in_ds, out_ds);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (iters > 0 ? iters : 1);
    std::printf("[DLite NNN] %.2f ms/iter (%.2f FPS)\n", ms, 1000.0 / (ms > 1e-6 ? ms : 1.0));

    for (size_t i = 0; i < aclmdlGetDatasetNumBuffers(in_ds); ++i)
        aclDestroyDataBuffer(aclmdlGetDatasetBuffer(in_ds, i));
    for (size_t i = 0; i < aclmdlGetDatasetNumBuffers(out_ds); ++i)
        aclDestroyDataBuffer(aclmdlGetDatasetBuffer(out_ds, i));
    aclmdlDestroyDataset(in_ds);
    aclmdlDestroyDataset(out_ds);
    for (void *p : dev_bufs) aclrtFree(p);
    aclmdlDestroyDesc(desc);
    aclmdlUnload(model_id);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
"""

    dual_cmake = r"""cmake_minimum_required(VERSION 3.16)
project(aifly_dualcore_app LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(AIFLY_ENGINE "ALL" CACHE STRING "DPICO, NNN, or ALL")
option(ENABLE_SVP_ACCELERATE "Use cached MMZ for DPICO AICPU ops" ON)

set(SVP_INC "/opt/aifly/third_party/svp_npu/include")
set(SVP_LIB "/usr/lib/svp_npu")
set(NNN_INC "/opt/aifly/third_party/nnn/include")
set(NNN_LIB "/opt/orangepi-dlite/eulerpi_lib_npu")
set(DLITE_COMPAT_LIB "/opt/orangepi-dlite/lib")

if(AIFLY_ENGINE STREQUAL "DPICO" OR AIFLY_ENGINE STREQUAL "ALL")
    add_executable(app_dpico src/dpico_main.cpp)
    target_include_directories(app_dpico PRIVATE ${SVP_INC})
    if(ENABLE_SVP_ACCELERATE)
        target_compile_definitions(app_dpico PRIVATE ENABLE_SVP_ACCELERATE=1)
    endif()
    target_link_directories(app_dpico PRIVATE ${SVP_LIB})
    # Pure svp_acl linkage — NEVER link display/VO libraries
    target_link_libraries(app_dpico PRIVATE svp_acl pthread dl)
endif()

if(AIFLY_ENGINE STREQUAL "NNN" OR AIFLY_ENGINE STREQUAL "ALL")
    add_executable(app_dlite src/dlite_main.cpp)
    target_include_directories(app_dlite PRIVATE ${NNN_INC})
    target_link_directories(app_dlite PRIVATE ${DLITE_COMPAT_LIB} ${NNN_LIB})
    # Link aifly_dlite_mmz_compat BEFORE ascendcl with DT_RPATH (zero LD_PRELOAD)
    target_link_options(app_dlite PRIVATE
        -Wl,--disable-new-dtags
        -Wl,-rpath,${DLITE_COMPAT_LIB}:${NNN_LIB}
    )
    target_link_libraries(app_dlite PRIVATE aifly_dlite_mmz_compat ascendcl pthread dl)
endif()
"""

    dual_py_bench = r"""#!/usr/bin/env python3
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def read_mmz_used_kb() -> int:
    text = Path("/proc/umap/media-mem").read_text(errors="ignore")
    m = re.search(r"used=(\d+)KB", text)
    return int(m.group(1)) if m else -1


def run_worker(name: str, cmd: list[str]) -> tuple[str, int, float, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    return name, proc.returncode, dt, proc.stdout.strip()


def main() -> None:
    mmz_before = read_mmz_used_kb()
    dpico_cmd = ["/root/hi/aifly-desktop-vo/examples/modelzoo/out/main", "--model", "model/yolov8s.om", "--iters", "100"]
    dlite_cmd = ["/root/hi/aifly-desktop-vo/examples/modelzoo/out/main_nnn", "--model", "model_nnn/yolov8s.om", "--iters", "100"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_dpico = pool.submit(run_worker, "DPICO", dpico_cmd)
        f_dlite = pool.submit(run_worker, "DLite", dlite_cmd)
        for fut in (f_dpico, f_dlite):
            name, rc, dt, out = fut.result()
            print(f"[{name}] rc={rc} wall={dt:.2f}s | {out.splitlines()[-1] if out else ''}")

    mmz_after = read_mmz_used_kb()
    delta = mmz_after - mmz_before
    print(f"[MMZ] before={mmz_before}KB after={mmz_after}KB delta={delta}KB")
    assert delta == 0, f"Unexpected MMZ leak: {delta}KB"


if __name__ == "__main__":
    main()
"""

    dual_bash_bench = r"""#!/usr/bin/env bash
set -euo pipefail

MZ_DIR="/root/hi/aifly-desktop-vo/examples/modelzoo"
read_mmz_kb() {
    grep -oE 'used=[0-9]+KB' /proc/umap/media-mem | head -n 1 | tr -dc '0-9'
}

BEFORE_KB="$(read_mmz_kb)"
"${MZ_DIR}/out/main" --model "${MZ_DIR}/model/yolov8s.om" --iters 100 > /tmp/dpico_bench.log 2>&1 &
PID_DPICO=$!
"${MZ_DIR}/out/main_nnn" --model "${MZ_DIR}/model_nnn/yolov8s.om" --iters 100 > /tmp/dlite_bench.log 2>&1 &
PID_DLITE=$!

wait "${PID_DPICO}"
wait "${PID_DLITE}"
AFTER_KB="$(read_mmz_kb)"
echo "MMZ delta=$((AFTER_KB - BEFORE_KB)) KB (expected 0 KB)"
"""

    ive_csc_c = r"""#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include "ss_mpi_ive.h"

int run_ive_yuv_to_rgb(const ot_svp_src_img *src_yuv420sp, ot_svp_dst_img *dst_rgb888) {
    if (!src_yuv420sp || !dst_rgb888) return -1;
    ot_ive_handle handle = 0;
    ot_ive_csc_ctrl ctrl;
    memset(&ctrl, 0, sizeof(ctrl));
    ctrl.mode = OT_IVE_CSC_MODE_VIDEO_BT601_YUV_TO_RGB;

    td_s32 ret = ss_mpi_ive_csc(&handle, src_yuv420sp, dst_rgb888, &ctrl, TD_TRUE);
    if (ret != TD_SUCCESS) {
        fprintf(stderr, "ss_mpi_ive_csc failed: 0x%x\n", ret);
        return -1;
    }

    td_bool is_finish = TD_FALSE;
    ret = ss_mpi_ive_query(handle, &is_finish, TD_TRUE);
    while (ret == TD_SUCCESS && is_finish == TD_FALSE) {
        usleep(100);
        ret = ss_mpi_ive_query(handle, &is_finish, TD_TRUE);
    }
    return (ret == TD_SUCCESS && is_finish == TD_TRUE) ? 0 : -1;
}
"""

    ive_dma_thresh_c = r"""#include <stdio.h>
#include <string.h>
#include "ss_mpi_ive.h"

int run_ive_dma_and_thresh(const ot_svp_data *src_data, ot_svp_dst_data *dst_data,
                           const ot_svp_src_img *gray_in, ot_svp_dst_img *bin_out) {
    ot_ive_handle handle = 0;
    ot_ive_dma_ctrl dma_ctrl;
    memset(&dma_ctrl, 0, sizeof(dma_ctrl));
    dma_ctrl.mode = OT_IVE_DMA_MODE_DIRECT_COPY;

    if (ss_mpi_ive_dma(&handle, src_data, dst_data, &dma_ctrl, TD_TRUE) != TD_SUCCESS) return -1;
    td_bool finished = TD_FALSE;
    if (ss_mpi_ive_query(handle, &finished, TD_TRUE) != TD_SUCCESS || !finished) return -1;

    ot_ive_thresh_ctrl th_ctrl;
    memset(&th_ctrl, 0, sizeof(th_ctrl));
    th_ctrl.mode = OT_IVE_THRESH_MODE_BINARY;
    th_ctrl.low_threshold = 128;
    th_ctrl.min_val = 0;
    th_ctrl.max_val = 255;

    if (ss_mpi_ive_thresh(&handle, gray_in, bin_out, &th_ctrl, TD_TRUE) != TD_SUCCESS) return -1;
    finished = TD_FALSE;
    return (ss_mpi_ive_query(handle, &finished, TD_TRUE) == TD_SUCCESS && finished) ? 0 : -1;
}
"""

    venc_h265_c = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ss_mpi_venc.h"

int create_and_pull_h265_stream(ot_venc_chn chn, td_u32 w, td_u32 h, FILE *out_fp) {
    ot_venc_chn_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.venc_attr.type = OT_PT_H265;
    attr.venc_attr.max_pic_width = w;
    attr.venc_attr.max_pic_height = h;
    attr.venc_attr.pic_width = w;
    attr.venc_attr.pic_height = h;
    attr.venc_attr.buf_size = w * h * 2;
    attr.venc_attr.is_by_frame = TD_TRUE;
    attr.rc_attr.rc_mode = OT_VENC_RC_MODE_H265_CBR;
    attr.rc_attr.h265_cbr.gop = 30;
    attr.rc_attr.h265_cbr.stats_time = 1;
    attr.rc_attr.h265_cbr.src_frame_rate = 30;
    attr.rc_attr.h265_cbr.dst_frame_rate = 30;
    attr.rc_attr.h265_cbr.bit_rate = 4096;

    if (ss_mpi_venc_create_chn(chn, &attr) != TD_SUCCESS) return -1;
    ot_venc_start_param start_param = { .recv_pic_num = -1 };
    if (ss_mpi_venc_start_chn(chn, &start_param) != TD_SUCCESS) {
        ss_mpi_venc_destroy_chn(chn);
        return -1;
    }

    ot_venc_chn_status st;
    if (ss_mpi_venc_query_status(chn, &st) == TD_SUCCESS && st.cur_packs > 0) {
        ot_venc_stream stream;
        memset(&stream, 0, sizeof(stream));
        stream.pack = (ot_venc_pack *)malloc(sizeof(ot_venc_pack) * st.cur_packs);
        stream.pack_cnt = st.cur_packs;
        if (stream.pack && ss_mpi_venc_get_stream(chn, &stream, 2000) == TD_SUCCESS) {
            for (td_u32 i = 0; i < stream.pack_cnt; ++i) {
                if (out_fp && stream.pack[i].len > stream.pack[i].offset) {
                    fwrite(stream.pack[i].addr + stream.pack[i].offset,
                           1, stream.pack[i].len - stream.pack[i].offset, out_fp);
                }
            }
            ss_mpi_venc_release_stream(chn, &stream);
        }
        free(stream.pack);
    }

    ss_mpi_venc_stop_chn(chn);
    ss_mpi_venc_destroy_chn(chn);
    return 0;
}
"""

    vdec_send_c = r"""#include <stdint.h>
#include <string.h>
#include "ss_mpi_vdec.h"

int send_h264_nalu_to_vdec(ot_vdec_chn chn, td_u8 *nalu_buf, td_u32 nalu_len, td_u64 pts_us) {
    if (!nalu_buf || nalu_len == 0) return -1;
    ot_vdec_stream stream;
    memset(&stream, 0, sizeof(stream));
    stream.addr = nalu_buf;
    stream.len = nalu_len;
    stream.pts = pts_us;
    stream.end_of_frame = TD_TRUE;
    stream.end_of_stream = TD_FALSE;
    stream.need_display = TD_TRUE;
    return (ss_mpi_vdec_send_stream(chn, &stream, 1000) == TD_SUCCESS) ? 0 : -1;
}
"""

    camera_pipe_c = r"""#include <stdio.h>
#include <string.h>
#include "ss_mpi_isp.h"
#include "ss_mpi_sys.h"
#include "ss_mpi_vpss.h"

int bind_vi_vpss_venc_and_pull_frame(ot_vi_pipe vi_pipe, ot_vpss_grp grp, ot_vpss_chn chn, ot_venc_chn venc_chn) {
    ot_mpp_chn vi_src  = { .mod_id = OT_ID_VI,   .dev_id = vi_pipe, .chn_id = 0 };
    ot_mpp_chn vpss_dst = { .mod_id = OT_ID_VPSS, .dev_id = grp,     .chn_id = 0 };
    ot_mpp_chn vpss_src = { .mod_id = OT_ID_VPSS, .dev_id = grp,     .chn_id = chn };
    ot_mpp_chn venc_dst = { .mod_id = OT_ID_VENC, .dev_id = 0,       .chn_id = venc_chn };

    if (ss_mpi_sys_bind(&vi_src, &vpss_dst) != TD_SUCCESS) return -1;
    if (ss_mpi_sys_bind(&vpss_src, &venc_dst) != TD_SUCCESS) {
        ss_mpi_sys_unbind(&vi_src, &vpss_dst);
        return -1;
    }

    ot_isp_exp_info exp_info;
    memset(&exp_info, 0, sizeof(exp_info));
    if (ss_mpi_isp_query_exposure_info(vi_pipe, &exp_info) == TD_SUCCESS) {
        printf("[ISP] pipe=%d exp_time=%u iso=%u ave_lum=%u\n",
               vi_pipe, exp_info.exp_time, exp_info.iso, (unsigned)exp_info.ave_lum);
    }

    ot_video_frame_info frame;
    memset(&frame, 0, sizeof(frame));
    if (ss_mpi_vpss_get_chn_frame(grp, chn, &frame, 2000) == TD_SUCCESS) {
        printf("[VPSS] frame %ux%u phys=0x%llx\n",
               frame.video_frame.width, frame.video_frame.height,
               (unsigned long long)frame.video_frame.phys_addr[0]);
        ss_mpi_vpss_release_chn_frame(grp, chn, &frame);
    }

    ss_mpi_sys_unbind(&vpss_src, &venc_dst);
    ss_mpi_sys_unbind(&vi_src, &vpss_dst);
    return 0;
}
"""

    isp_3a_c = r"""#include <stdio.h>
#include <string.h>
#include "ss_mpi_isp.h"

int inspect_isp_3a_telemetry(ot_vi_pipe vi_pipe) {
    ot_isp_exp_info exp_info;
    ot_isp_wb_info wb_info;
    memset(&exp_info, 0, sizeof(exp_info));
    memset(&wb_info, 0, sizeof(wb_info));

    if (ss_mpi_isp_query_exposure_info(vi_pipe, &exp_info) != TD_SUCCESS) {
        fprintf(stderr, "ss_mpi_isp_query_exposure_info failed on pipe %d\n", vi_pipe);
        return -1;
    }
    if (ss_mpi_isp_query_wb_info(vi_pipe, &wb_info) != TD_SUCCESS) {
        fprintf(stderr, "ss_mpi_isp_query_wb_info failed on pipe %d\n", vi_pipe);
        return -1;
    }
    printf("AE: exp_time=%u short=%u long=%u iso=%u ave_lum=%u\n",
           exp_info.exp_time, exp_info.short_exp_time, exp_info.long_exp_time,
           exp_info.iso, (unsigned)exp_info.ave_lum);
    printf("AWB: r=%u gr=%u gb=%u b=%u color_temp=%uK\n",
           wb_info.r_gain, wb_info.gr_gain, wb_info.gb_gain, wb_info.b_gain, wb_info.color_temp);
    return 0;
}
"""

    board_periph_py = r"""#!/usr/bin/env python3
from pathlib import Path
import time


def hi3403_linux_gpio(bank: int, bit: int) -> int:
    return bank * 8 + bit


def read_soc_uid() -> str:
    p = Path("/sys/bus/platform/devices/11021200.uid/soc_uid")
    return p.read_text(encoding="utf-8", errors="ignore").strip()


def toggle_gpio_sysfs(bank: int, bit: int, pulses: int = 3) -> None:
    num = hi3403_linux_gpio(bank, bit)
    gpio_dir = Path(f"/sys/class/gpio/gpio{num}")
    if not gpio_dir.exists():
        Path("/sys/class/gpio/export").write_text(f"{num}\n")
    (gpio_dir / "direction").write_text("out\n")
    for _ in range(pulses):
        (gpio_dir / "value").write_text("1\n")
        time.sleep(0.05)
        (gpio_dir / "value").write_text("0\n")
        time.sleep(0.05)


def configure_pin7_pwm(period_ns: int = 1_000_000, duty_ns: int = 500_000) -> None:
    pwm = Path("/sys/class/pwm/pwmchip0/pwm15")
    if not pwm.exists():
        Path("/sys/class/pwm/pwmchip0/export").write_text("15\n")
    (pwm / "period").write_text(f"{period_ns}\n")
    (pwm / "duty_cycle").write_text(f"{duty_ns}\n")
    (pwm / "enable").write_text("1\n")


if __name__ == "__main__":
    print("SoC UID:", read_soc_uid())
    print("Pin 19 GPIO12_5 -> Linux GPIO", hi3403_linux_gpio(12, 5))
"""

    board_uart_spi_c = r"""#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <termios.h>
#include <unistd.h>

int open_aifly_uart_115200(const char *dev_path) {
    int fd = open(dev_path, O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) return -1;
    struct termios tio;
    memset(&tio, 0, sizeof(tio));
    if (tcgetattr(fd, &tio) != 0) { close(fd); return -1; }
    cfsetispeed(&tio, B115200);
    cfsetospeed(&tio, B115200);
    tio.c_cflag = (tio.c_cflag & ~CSIZE) | CS8 | CLOCAL | CREAD;
    tio.c_cflag &= ~(PARENB | CSTOPB);
    tio.c_iflag = 0;
    tio.c_oflag = 0;
    tio.c_lflag = 0;
    if (tcsetattr(fd, TCSANOW, &tio) != 0) { close(fd); return -1; }
    return fd;
}
"""

    templates = [
        ("dpico_bench", "cpp", dpico_bench_cpp,
         ["写一个使用 `svp_acl_rt_malloc_cached` 与 `svp_acl_mdl_execute` 的 Hi3403 DPICO 推理基准测试 C++ 函数（适配 `ENABLE_SVP_ACCELERATE=ON`）。",
          "请给出 Orange Pi Ai Fly 上 DPICO（5.6 TOPS）加载 `PICO` `.om` 并带缓存 MMZ 与 warmup/多轮测速的 C++ 代码。",
          "在 Hi3403 上用纯 `svp_acl.h` 写一段 DPICO 推理测速程序，要求用 `svp_acl_rt_malloc_cached` 和 `svp_acl_rt_mem_flush` 并在退出时完整释放。"],
         ["Write a compilable C++17 DPICO (SVP_NNN, 5.6 TOPS) benchmark using `svp_acl_rt_malloc_cached`, `svp_acl_rt_mem_flush`, and `svp_acl_mdl_execute` with clean teardown.",
          "Show a clean Hi3403 DPICO inference & benchmark function matching `ENABLE_SVP_ACCELERATE=ON` cached MMZ best practices."],
         "下面给出适配 `aifly-desktop-vo` v1.3.1（`ENABLE_SVP_ACCELERATE=ON`）的 DPICO（5.6 TOPS）C++17 基准测试实现，使用可缓存 MMZ 并严格逆序释放，不链接显示 VO 库：",
         "Here is a clean C++17 DPICO (`SVP_NNN`, 5.6 TOPS) cached-MMZ inference benchmark matching `ENABLE_SVP_ACCELERATE=ON` (zero VO library linkage):"),
        ("dlite_bench", "cpp", dlite_bench_cpp,
         ["用 `acl.h` 写一个 Hi3403 DLite（NNN，4.8 TOPS）加载 `IMOD` `.om` 并进行 warmup + 多轮 `aclmdlExecute` 测速的 C++ 函数。",
          "请提供 Orange Pi Ai Fly 上基于 `libascendcl.so` 的 DLite 模型推理与性能基准 C++17 示例，要求退出时零 MMZ 泄漏。",
          "写一段使用 `aclInit`、`aclmdlLoadFromFile`、`aclrtMalloc` 和 `aclmdlExecute` 的 Hi3403 DLite 推理基准代码。"],
         ["Write a compilable C++17 benchmark for Hi3403 DLite (`NNN`, 4.8 TOPS) using `acl.h`, `aclmdlLoadFromFile`, and `aclmdlExecute` with zero MMZ leaks.",
          "Provide a clean AscendCL (`libascendcl.so`) inference + warmup benchmark for `IMOD` `.om` models on Orange Pi Ai Fly."],
         "以下是基于 `acl.h` / `libascendcl.so` 的 Hi3403 DLite（4.8 TOPS）C++17 推理与基准测试实现（配合 `libaifly_dlite_mmz_compat.so` `DT_RPATH` 实现 0 KB MMZ 泄漏）：",
         "Here is a clean C++17 Hi3403 DLite (`NNN`, 4.8 TOPS) benchmark using `acl.h` (`IMOD` `.om`, zero MMZ leak with `dlite_compat`):"),
        ("dual_cmake", "cmake", dual_cmake,
         ["写一个支持 `-DAIFLY_ENGINE=ALL`（同时构建 DPICO 和 DLite）且默认开启 `ENABLE_SVP_ACCELERATE=ON` 的 `CMakeLists.txt`，要求 DLite 使用 `DT_RPATH` 零 `LD_PRELOAD`。",
          "请给出 Orange Pi Ai Fly 双核 NPU 工程的 `CMakeLists.txt` 模板：DPICO 开启缓存加速，DLite 前置链接 `aifly_dlite_mmz_compat` 并加 `-Wl,--disable-new-dtags`。"],
         ["Write a dual-engine `CMakeLists.txt` (`-DAIFLY_ENGINE=ALL`, `ENABLE_SVP_ACCELERATE=ON`) linking `aifly_dlite_mmz_compat` ahead of `ascendcl` via `DT_RPATH` with zero `LD_PRELOAD` and zero display VO libs.",
          "Show a clean Hi3403 CMake build recipe compiling both DPICO (`svp_acl`) and DLite (`ascendcl`) targets safely alongside the decoupled 1080p HDMI desktop."],
         "下面给出双核 NPU 工程的 `CMakeLists.txt`（零 `LD_PRELOAD`、零 `LD_LIBRARY_PATH`、不链接显示 VO 库）：",
         "Here is a clean dual-engine `CMakeLists.txt` (`ENABLE_SVP_ACCELERATE=ON`, `DT_RPATH`, zero `LD_PRELOAD`, zero VO coupling):"),
        ("dual_py_bench", "python", dual_py_bench,
         ["写一个 Python 脚本在 Orange Pi Ai Fly 上同时并发启动 DPICO（`out/main`）和 DLite（`out/main_nnn`）跑 `YOLOv8s`，并在前后核对 `/proc/umap/media-mem` 确认 0 KB 泄漏。",
          "请用 Python 编写 Hi3403 双核 NPU 并发压测启动器，并行运行两个引擎并断言 MMZ delta 为 0 KB。"],
         ["Write a Python script that launches DPICO (`out/main`) and DLite (`out/main_nnn`) concurrently on Orange Pi Ai Fly and asserts `0 KB` delta in `/proc/umap/media-mem`.",
          "Create a Python parallel dual-core NPU benchmark harness with automatic `/proc/umap/media-mem` zero-leak verification."],
         "下面是一个可直接运行的 Python 双核并行基准脚本，使用 `ThreadPoolExecutor` 同时驱动 DPICO 与 DLite 并校验 `/proc/umap/media-mem` 零泄漏：",
         "Here is a Python dual-core parallel benchmark launcher that verifies `0 KB` delta in `/proc/umap/media-mem`:"),
        ("dual_bash_bench", "bash", dual_bash_bench,
         ["用 Bash 写一个简洁的 Hi3403 双核并发跑 `YOLOv8s`（`out/main` + `out/main_nnn`）并统计 `/proc/umap/media-mem` 泄漏量的脚本。"],
         ["Write a concise Bash script running DPICO and DLite `YOLOv8s` concurrently and reporting `/proc/umap/media-mem` KB delta."],
         "以下是简洁的 Bash 双核并发基准与 MMZ 零泄漏校验脚本：",
         "Here is a concise Bash dual-core concurrent benchmark script with MMZ delta check:"),
        ("ive_csc", "c", ive_csc_c,
         ["用 Hi3403 IVE API 写一个 C 函数，调用 `ss_mpi_ive_csc` 将 YUV420SP 转成 RGB888 并用 `ss_mpi_ive_query` 轮询完成。",
          "请给出海思 Hi3403 硬件 IVE 色彩空间转换（`ss_mpi_ive_csc` + `ss_mpi_ive_query`）的 C11 示例。"],
         ["Write a C11 function using Hi3403 IVE `ss_mpi_ive_csc` (YUV420SP to RGB888) and `ss_mpi_ive_query` completion polling.",
          "Show a clean Hi3403 hardware IVE CSC + query C implementation."],
         "以下是基于 Hi3403 `ss_mpi_ive.h` 的硬件 IVE YUV420SP→RGB888 转换与完成查询 C11 实现：",
         "Here is a clean C11 Hi3403 IVE `ss_mpi_ive_csc` + `ss_mpi_ive_query` implementation:"),
        ("ive_dma_thresh", "c", ive_dma_thresh_c,
         ["写一段 Hi3403 IVE C 代码，组合 `ss_mpi_ive_dma` 直接拷贝和 `ss_mpi_ive_thresh` 二值化，并用 `ss_mpi_ive_query` 等待完成。"],
         ["Write a C11 Hi3403 IVE snippet combining `ss_mpi_ive_dma`, `ss_mpi_ive_thresh`, and `ss_mpi_ive_query`."],
         "以下是组合 `ss_mpi_ive_dma`、`ss_mpi_ive_thresh` 和 `ss_mpi_ive_query` 的 C11 示例：",
         "Here is a C11 Hi3403 IVE DMA + binary threshold example:"),
        ("venc_h265", "c", venc_h265_c,
         ["写一个 Hi3403 H.265 编码器 C11 函数：使用 `ss_mpi_venc_create_chn`、`ss_mpi_venc_start_chn`、`ss_mpi_venc_get_stream` 和 `ss_mpi_venc_release_stream` 拉流写文件。",
          "请提供海思 Hi3403 VENC 创建 H.265 CBR 通道、获取码流并正确释放的 C 代码。"],
         ["Write a C11 Hi3403 H.265 VENC helper using `ss_mpi_venc_create_chn`, `ss_mpi_venc_start_chn`, `ss_mpi_venc_get_stream`, and `ss_mpi_venc_release_stream`.",
          "Show a clean Hi3403 VENC H.265 stream-pull and release C implementation."],
         "下面给出标准 Hi3403 VENC H.265 CBR 创建通道、查询/拉取码流并释放的 C11 实现：",
         "Here is a clean C11 Hi3403 VENC H.265 channel setup and stream-pull implementation:"),
        ("vdec_send", "c", vdec_send_c,
         ["写一个 Hi3403 VDEC 送流 C11 函数，封装 `ss_mpi_vdec_send_stream` 发送一帧 H.264 NALU。"],
         ["Write a concise C11 Hi3403 VDEC helper wrapping `ss_mpi_vdec_send_stream` for an H.264 frame."],
         "以下是封装 `ss_mpi_vdec_send_stream` 的简洁 C11 实现：",
         "Here is a concise C11 `ss_mpi_vdec_send_stream` helper:"),
        ("camera_pipe", "c", camera_pipe_c,
         ["写一个 Hi3403 视觉管道 C11 骨架：用 `ss_mpi_sys_bind` 绑定 `OT_ID_VI -> OT_ID_VPSS -> OT_ID_VENC`，查询 ISP 曝光并用 `ss_mpi_vpss_get_chn_frame`/`release_chn_frame` 取帧送 NPU。",
          "请提供 Orange Pi Ai Fly 上 `VI -> ISP -> VPSS -> NPU/VENC` 通道绑定与 VPSS 取帧释放的 C 代码。"],
         ["Write a C11 Hi3403 camera pipeline skeleton binding `OT_ID_VI -> OT_ID_VPSS -> OT_ID_VENC` via `ss_mpi_sys_bind`, querying ISP exposure, and pulling/releasing a VPSS frame.",
          "Show a clean Hi3403 `ss_mpi_sys_bind` + `ss_mpi_vpss_get_chn_frame` / `ss_mpi_vpss_release_chn_frame` C skeleton."],
         "以下是标准 Hi3403 `VI → ISP → VPSS → NPU/VENC` 绑定与取帧释放 C11 骨架：",
         "Here is a clean C11 Hi3403 `VI → ISP → VPSS → NPU/VENC` binding and frame-pull skeleton:"),
        ("isp_3a", "c", isp_3a_c,
         ["用 Hi3403 ISP API 写一个 C11 诊断函数，调用 `ss_mpi_isp_query_exposure_info` 和 `ss_mpi_isp_query_wb_info` 打印 AE（曝光/ISO/亮度）与 AWB（色温/增益）遥测。",
          "写一段查询 Hi3403 ISP 3A（AE/AWB）运行参数的 C 代码。"],
         ["Write a C11 Hi3403 ISP telemetry function calling `ss_mpi_isp_query_exposure_info` and `ss_mpi_isp_query_wb_info` to inspect AE and AWB state."],
         "以下是基于 `ss_mpi_isp.h` 查询 Hi3403 ISP AE/AWB 实时参数的 C11 实现：",
         "Here is a C11 Hi3403 ISP AE/AWB telemetry inspection function:"),
        ("board_periph_py", "python", board_periph_py,
         ["写一个 Orange Pi Ai Fly Python 工具脚本：按 `bank*8+bit` 计算 Hi3403 Linux GPIO 编号、通过 sysfs 控制 GPIO 和 Pin 7 PWM（`pwmchip0/pwm15`），并读取 `/sys/bus/platform/devices/11021200.uid/soc_uid`。",
          "请用 Python 写一段操作 Orange Pi Ai Fly 40-Pin GPIO、PWM15 和读取 SoC 唯一序列号（`soc_uid`）的板端代码。"],
         ["Write a Python utility for Orange Pi Ai Fly computing Linux GPIO (`bank*8+bit`), toggling sysfs GPIO, configuring Pin 7 PWM (`pwmchip0/pwm15`), and reading `/sys/bus/platform/devices/11021200.uid/soc_uid`."],
         "以下是适用于 Orange Pi Ai Fly 的 Python 板端外设与 `soc_uid` 读取工具：",
         "Here is a clean Python Orange Pi Ai Fly GPIO (`bank*8+bit`), Pin 7 PWM, and `soc_uid` utility:"),
        ("board_uart_c", "c", board_uart_spi_c,
         ["写一个在 Orange Pi Ai Fly 上打开 `/dev/ttyAMA2` 或 `/dev/ttyAMA4` 并配置 115200 8N1 原始模式的 C11 函数。"],
         ["Write a C11 POSIX termios helper opening `/dev/ttyAMA2` or `/dev/ttyAMA4` at 115200 8N1 raw mode on Orange Pi Ai Fly."],
         "以下是配置 `/dev/ttyAMA2`/`/dev/ttyAMA4` 为 115200 8N1 原始模式的 C11 实现：",
         "Here is a C11 115200 8N1 raw-mode UART helper for `/dev/ttyAMA2` / `/dev/ttyAMA4`:"),
    ]

    # 1. Verify EVERY template mechanically BEFORE generating a single SFT conversation!
    verified_count = 0
    for fam, lang, code, *_ in templates:
        verify_template_code(lang, code, inc_dirs)
        verified_count += 1

    # 2. Generate ~370 direct coding SFT convs across all 13 verified templates
    recs: List[Dict[str, Any]] = []
    fam_counts: Counter = Counter()
    zh_frames = [
        "{q}", "作为 AIFLY助手，{q}", "开发需求：{q}", "板端应用编写：{q}", "请提供可直接编译通过的代码：{q}",
        "在 Orange Pi Ai Fly (Linux 6.6.86) 上，{q}", "工程实现请求：{q}", "帮我写一段干净的生产代码：{q}",
        "Hi3403 开发任务：{q}", "请遵循零 VO 耦合规范：{q}",
    ]
    en_frames = [
        "{q}", "As AIFLY助手, {q}", "Engineering task: {q}", "On Orange Pi Ai Fly (Linux 6.6.86), {q}",
        "Provide clean compilable code: {q}", "Hi3403 application request: {q}", "Board development task: {q}",
    ]

    for fam, lang, code, zh_qs, en_qs, zh_intro, en_intro in templates:
        fence = "c" if lang == "c" else ("cpp" if lang == "cpp" else ("cmake" if lang == "cmake" else ("bash" if lang == "bash" else "python")))
        ans_zh = f"{zh_intro}\n\n```{fence}\n{code.strip()}\n```"
        ans_en = f"{en_intro}\n\n```{fence}\n{code.strip()}\n```"

        cands: List[Tuple[str, str, str]] = []
        for fr in zh_frames:
            for q in zh_qs:
                cands.append(("zh", fr.format(q=q), ans_zh))
        for fr in en_frames:
            for q in en_qs:
                cands.append(("en", fr.format(q=q), ans_en))
        rng.shuffle(cands)
        target_per_fam = 36 if fam in ("dpico_bench", "dlite_bench", "dual_cmake", "dual_py_bench", "ive_csc", "venc_h265", "camera_pipe", "isp_3a", "board_periph_py") else 24
        added = 0
        for lg, uq, aa in cands:
            if added >= target_per_fam:
                break
            if has_6gram_overlap(uq + "\n" + aa, blocklist):
                continue
            recs.append({
                "bucket": "code_aifly",
                "source": f"v21_app_code_{fam}_{lg}",
                "use_tools": False,
                "kl_weight": 0.0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PERSONA_DUALCORE_ZH if lg == "zh" else SYSTEM_PERSONA_DUALCORE_EN},
                    {"role": "user", "content": uq},
                    {"role": "assistant", "content": aa},
                ],
            })
            fam_counts[fam] += 1
            added += 1

    # 3. Generate ~80 Multi-Turn Agent Coding + Compile-Fix Recovery trajectories (use_tools=True, 15 tools)
    # Every fixed code file is one of our compiler-verified templates above!
    agent_fix_specs = [
        ("zh", "dpico_fix", "/opt/aifly_apps/dpico_bench.cpp",
         "请在 `/opt/aifly_apps/dpico_bench.cpp` 写一个 DPICO 缓存 MMZ 测速程序并用 `g++ -fsyntax-only` 验证通过。",
         dpico_bench_cpp.replace('#include "svp_acl_mdl.h"\n', ''),
         '{"returncode": 1, "stderr": "/opt/aifly_apps/dpico_bench.cpp: error: svp_acl_mdl_load_from_mem was not declared in this scope"}',
         dpico_bench_cpp,
         "g++ -std=c++17 -fsyntax-only -I/opt/aifly/third_party/svp_npu/include /opt/aifly_apps/dpico_bench.cpp",
         "已补齐 `#include \"svp_acl_mdl.h\"` 并重新通过 `g++ -std=c++17 -fsyntax-only` 校验（退出码 `0`）。程序位于 `/opt/aifly_apps/dpico_bench.cpp`，采用 `svp_acl_rt_malloc_cached` + `svp_acl_rt_mem_flush`，无显示 VO 依赖。"),
        ("en", "dlite_fix", "/opt/aifly_apps/dlite_bench.cpp",
         "Write a DLite (`acl.h`) benchmark to `/opt/aifly_apps/dlite_bench.cpp` and verify syntax with `g++ -fsyntax-only`.",
         dlite_bench_cpp.replace('#include <vector>\n', ''),
         '{"returncode": 1, "stderr": "/opt/aifly_apps/dlite_bench.cpp: error: vector is not a member of std"}',
         dlite_bench_cpp,
         "g++ -std=c++17 -fsyntax-only -I/opt/aifly/third_party/nnn/include /opt/aifly_apps/dlite_bench.cpp",
         "Added missing `#include <vector>` and re-verified `/opt/aifly_apps/dlite_bench.cpp` with `g++ -std=c++17 -fsyntax-only` (exit code `0`)."),
        ("zh", "ive_fix", "/opt/aifly_apps/ive_csc.c",
         "把 Hi3403 IVE YUV420SP→RGB888 转换程序写入 `/opt/aifly_apps/ive_csc.c` 并做 `gcc -fsyntax-only` 语法校验。",
         ive_csc_c.replace('#include <unistd.h>\n', ''),
         '{"returncode": 1, "stderr": "/opt/aifly_apps/ive_csc.c: error: implicit declaration of function usleep"}',
         ive_csc_c,
         "gcc -std=c11 -fsyntax-only -I/opt/aifly/include /opt/aifly_apps/ive_csc.c",
         "已补充 `#include <unistd.h>` 并通过 `gcc -std=c11 -fsyntax-only` 验证（退出码 `0`），文件保存在 `/opt/aifly_apps/ive_csc.c`。"),
        ("zh", "venc_fix", "/opt/aifly_apps/venc_h265.c",
         "在 `/opt/aifly_apps/venc_h265.c` 编写 Hi3403 H.265 VENC 拉流代码并检查语法。",
         venc_h265_c.replace('#include <stdlib.h>\n', ''),
         '{"returncode": 1, "stderr": "/opt/aifly_apps/venc_h265.c: error: implicit declaration of function malloc/free"}',
         venc_h265_c,
         "gcc -std=c11 -fsyntax-only -I/opt/aifly/include /opt/aifly_apps/venc_h265.c",
         "已补齐 `#include <stdlib.h>` 并再次执行 `gcc -std=c11 -fsyntax-only` 通过（退出码 `0`），代码位于 `/opt/aifly_apps/venc_h265.c`。"),
        ("en", "isp_fix", "/opt/aifly_apps/isp_3a.c",
         "Create `/opt/aifly_apps/isp_3a.c` to inspect Hi3403 ISP AE/AWB telemetry and verify with `gcc -fsyntax-only`.",
         isp_3a_c.replace('#include <string.h>\n', ''),
         '{"returncode": 1, "stderr": "/opt/aifly_apps/isp_3a.c: error: implicit declaration of function memset"}',
         isp_3a_c,
         "gcc -std=c11 -fsyntax-only -I/opt/aifly/include /opt/aifly_apps/isp_3a.c",
         "Added `#include <string.h>` and confirmed `gcc -std=c11 -fsyntax-only` passed with exit code `0` for `/opt/aifly_apps/isp_3a.c`."),
    ]
    agent_pre_zh = ["", "开发任务：", "帮我落地代码：", "请直接写文件并验证：", "板端开发：", "工程任务：", "请用工具完成：", "代码落地：", "编写并检查：", "请执行：", "实战任务：", "项目需求：", "请写好并校验：", "帮我完成：", "快速实现：", "请操作："]
    agent_pre_en = ["", "Task: ", "Please implement & check: ", "On the board: ", "Dev task: ", "Write and verify: ", "Please execute: ", "Build check: ", "Quick task: ", "Implement: ", "Code task: ", "Board task: ", "Fix & verify: ", "Please create: ", "Engineering task: ", "Run check: "]

    agent_added = 0
    for rep in range(16):
        for lg, tag, fpath, uq, buggy, err_json, fixed, cmd_s, final_a in agent_fix_specs:
            if agent_added >= 80:
                break
            pre = agent_pre_zh[rep % len(agent_pre_zh)] if lg == "zh" else agent_pre_en[rep % len(agent_pre_en)]
            fc1 = format_tool_call("file_write", {"path": fpath, "content": buggy})
            fc2 = format_tool_call("shell_exec", {"command": cmd_s})
            fc3 = format_tool_call("file_write", {"path": fpath, "content": fixed})
            fc4 = format_tool_call("shell_exec", {"command": cmd_s})
            for fc in (fc1, fc2, fc3, fc4):
                ok, _ = has_valid_tool_xml(fc)
                assert ok, f"Invalid agent XML: {fc[:120]}"
            rec = {
                "bucket": "agent_aifly",
                "source": f"v21_app_agent_fix_{tag}_{lg}",
                "use_tools": True,
                "tool_set": "aifly_15",
                "kl_weight": 0.0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PERSONA_DUALCORE_ZH if lg == "zh" else SYSTEM_PERSONA_DUALCORE_EN},
                    {"role": "user", "content": pre + uq},
                    {"role": "assistant", "content": fc1},
                    {"role": "tool", "content": json.dumps({"ok": True, "path": fpath, "bytes": len(buggy)})},
                    {"role": "assistant", "content": fc2},
                    {"role": "tool", "content": err_json},
                    {"role": "assistant", "content": fc3},
                    {"role": "tool", "content": json.dumps({"ok": True, "path": fpath, "bytes": len(fixed)})},
                    {"role": "assistant", "content": fc4},
                    {"role": "tool", "content": '{"returncode": 0, "stdout": "", "stderr": ""}'},
                    {"role": "assistant", "content": final_a},
                ],
            }
            full_txt = "\n".join(m["content"] for m in rec["messages"] if m["role"] != "system")
            if has_6gram_overlap(full_txt, blocklist):
                continue
            recs.append(rec)
            fam_counts["agent_compile_fix"] += 1
            agent_added += 1

    meta = {
        "templates_total": len(templates),
        "templates_compiler_verified": verified_count,
        "template_compiler_pass_rate": 1.0,
        "total_convs": len(recs),
        "family_counts": dict(fam_counts),
    }
    return recs, meta
