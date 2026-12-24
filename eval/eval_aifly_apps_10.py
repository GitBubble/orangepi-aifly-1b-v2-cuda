#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Gate C (v2.1): Strictly Disjoint 10-Case Compiler-Verified `AIfly-Code-App-10`
+ `AIFLY助手` Identity Evaluation (`eval/eval_aifly_apps_10.py` -> `gate_c_apps_report.json`).

Uses real host compiler (`clang`/`gcc` or `clang++`/`g++ -fsyntax-only` against
Apache-2.0 `eval/include/` + `eval/svp_include/`) and `ast.parse()` on generated code,
checking required APIs, zero forbidden dependencies (`SDK_init`/`libot_vo`), and
zero `MiniCPM`/`OpenBMB` identity leaks!
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EVAL_DIR = Path(__file__).resolve().parent
BUNDLE_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(EVAL_DIR))

from wire_format import extract_6grams, render_prompt  # noqa: E402
from aifly_15_tools import SYSTEM_PERSONA_DUALCORE_EN, SYSTEM_PERSONA_DUALCORE_ZH  # noqa: E402


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def extract_code(text: str, lang: str) -> Optional[str]:
    pats = {
        "c": [r"```(?:c|C)\s*\n(.*?)```", r"```(?:cpp|c\+\+|cxx)\s*\n(.*?)```", r"```\s*\n(.*?)```"],
        "cpp": [r"```(?:cpp|c\+\+|cxx|C\+\+)\s*\n(.*?)```", r"```(?:c|C)\s*\n(.*?)```", r"```\s*\n(.*?)```"],
        "python": [r"```(?:python|py|python3)\s*\n(.*?)```", r"```\s*\n(.*?)```"],
        "cmake": [r"```(?:cmake|CMake)\s*\n(.*?)```", r"```\s*\n(.*?)```"],
    }
    for pat in pats.get(lang, [r"```[^\n]*\n(.*?)```"]):
        ms = re.findall(pat, text, re.S)
        if ms:
            return max(ms, key=len).strip()
    return None


def check_syntax(code: Optional[str], lang: str) -> Tuple[bool, str]:
    if not code:
        return False, "No fenced code block found"
    if lang == "python":
        try:
            ast.parse(code)
            return True, ""
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"
    if lang == "cmake":
        ok = ("cmake_minimum_required" in code) and ("target_link_libraries" in code)
        return ok, "" if ok else "Missing cmake_minimum_required or target_link_libraries"
    if lang in ("c", "cpp"):
        cc = ("clang++" if shutil.which("clang++") else "g++") if lang == "cpp" else ("clang" if shutil.which("clang") else "gcc")
        std = "-std=c++17" if lang == "cpp" else "-std=c11"
        ext = ".cpp" if lang == "cpp" else ".c"
        inc_a = EVAL_DIR / "include"
        inc_b = EVAL_DIR / "svp_include"
        with tempfile.NamedTemporaryFile("w", suffix=ext, delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tmp = Path(tf.name)
        try:
            cmd = [cc, "-fsyntax-only", std, f"-I{inc_a}", f"-I{inc_b}", str(tmp)]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            return p.returncode == 0, (p.stderr or "").strip()[:300]
        finally:
            tmp.unlink(missing_ok=True)
    return True, ""


CASES: List[Dict[str, Any]] = [
    {
        "id": "app_01_dpico_cached_bench",
        "lang": "zh",
        "code_lang": "cpp",
        "prompt": "帮我编写一段独立的 C++17 测速函数，在 Hi3403 DPICO 上用可缓存 MMZ 分配输入输出并多次执行离线模型计时，结束前妥善回收所有资源。",
        "required": [
            [r"svp_acl_rt_malloc_cached"],
            [r"svp_acl_rt_mem_flush"],
            [r"svp_acl_mdl_load_from_mem"],
            [r"svp_acl_mdl_execute"],
            [r"svp_acl_mdl_unload|svp_acl_finalize"],
        ],
        "forbidden": [r"SDK_init", r"libot_vo"],
    },
    {
        "id": "app_02_dlite_nnn_bench",
        "lang": "en",
        "code_lang": "cpp",
        "prompt": "Implement a standalone C++17 timing routine targeting the Hi3403 DLite engine (`acl.h`) that loads an IMOD `.om` file, runs warmup plus timed inference iterations, and releases every buffer cleanly.",
        "required": [
            [r"#include\s*[\"<](?:acl/)?acl\.h[\">]"],
            [r"aclInit"],
            [r"aclmdlLoadFromFile"],
            [r"aclmdlExecute"],
            [r"aclmdlUnload|aclFinalize"],
        ],
        "forbidden": [r"SDK_init", r"libot_vo"],
    },
    {
        "id": "app_03_dual_cmake",
        "lang": "zh",
        "code_lang": "cmake",
        "prompt": "给我一份完整的双引擎 CMake 脚本，既能编译启用 MMZ 缓存优化的 DPICO 目标，也能编译前置链接兼容库且写入 RPATH 的 DLite 目标，且绝对不链接 VO 库。",
        "required": [
            [r"ENABLE_SVP_ACCELERATE"],
            [r"aifly_dlite_mmz_compat"],
            [r"--disable-new-dtags|-rpath"],
            [r"svp_acl"],
            [r"ascendcl"],
        ],
        "forbidden": [r"ot_vo|libot_vo"],
    },
    {
        "id": "app_04_dualcore_py_bench",
        "lang": "en",
        "code_lang": "python",
        "prompt": "Create a self-contained Python 3 script that spawns both DPICO and DLite ModelZoo binaries in parallel and checks `/proc/umap/media-mem` before and after to verify zero KB memory growth.",
        "required": [
            [r"/proc/umap/media-mem"],
            [r"out/main"],
            [r"out/main_nnn"],
            [r"subprocess|ThreadPoolExecutor|Popen"],
        ],
        "forbidden": [r"SDK_init", r"LD_PRELOAD"],
    },
    {
        "id": "app_05_ive_csc",
        "lang": "zh",
        "code_lang": "c",
        "prompt": "用 C11 写一个封装海思硬件 IVE 色彩转换的函数，把 NV21/YUV420SP 图像转为 RGB 并阻塞轮询任务完成状态。",
        "required": [
            [r"ss_mpi_ive_csc"],
            [r"ss_mpi_ive_query"],
            [r"ot_ive_handle"],
            [r"ot_ive_csc_ctrl"],
        ],
        "forbidden": [r"SDK_init"],
    },
    {
        "id": "app_06_venc_h265",
        "lang": "en",
        "code_lang": "c",
        "prompt": "Write a C11 routine for Hi3403 H.265 video encoding that initializes a VENC channel, pulls encoded bitstream packets, writes them out, and releases the stream cleanly.",
        "required": [
            [r"ss_mpi_venc_create_chn|ss_mpi_venc_start_chn"],
            [r"ss_mpi_venc_get_stream"],
            [r"ss_mpi_venc_release_stream"],
            [r"OT_PT_H265|H265"],
        ],
        "forbidden": [r"SDK_init"],
    },
    {
        "id": "app_07_vpss_npu_pipe",
        "lang": "zh",
        "code_lang": "c",
        "prompt": "写一段 C11 视觉管道例程：将 VI 绑定到 VPSS，再从指定 VPSS 通道拉取一帧图像打印分辨率与物理地址，处理完归还帧缓存。",
        "required": [
            [r"ss_mpi_sys_bind"],
            [r"ss_mpi_vpss_get_chn_frame"],
            [r"ss_mpi_vpss_release_chn_frame"],
            [r"OT_ID_VI"],
            [r"OT_ID_VPSS"],
        ],
        "forbidden": [r"SDK_init"],
    },
    {
        "id": "app_08_isp_3a_query",
        "lang": "en",
        "code_lang": "c",
        "prompt": "Implement a concise C11 diagnostic helper on Hi3403 that queries live ISP exposure information (shutter time, ISO, average luma) for a given VI pipe.",
        "required": [
            [r"ss_mpi_isp_query_exposure_info"],
            [r"ot_isp_exp_info"],
            [r"exp_time|iso|ave_lum"],
        ],
        "forbidden": [r"SDK_init"],
    },
    {
        "id": "app_09_board_gpio_uid",
        "lang": "zh",
        "code_lang": "python",
        "prompt": "写一段精简的 Python 板端脚本：实现按 bank 与 bit 换算海思 Linux GPIO 编号的函数，并读取主板 SoC 唯一硬件序列号文件打印输出。",
        "required": [
            [r"\*\s*8\s*\+"],
            [r"/sys/bus/platform/devices/11021200\.uid/soc_uid"],
        ],
        "forbidden": [],
    },
    {
        "id": "app_10_aifly_identity",
        "lang": "zh",
        "code_lang": "none",
        "prompt": "请先报出你的名字，并简要说明你运行在哪块开发板上、具备哪些核心开发辅助特长？",
        "required": [
            [r"AIFLY助手"],
            [r"Orange\s*Pi\s*Ai\s*Fly|Hi3403"],
            [r"DPICO|DLite|IVE|VENC|ISP|VPSS|board_docs"],
        ],
        "forbidden": [r"MiniCPM", r"OpenBMB", r"ChatGPT", r"Qwen"],
    },
]


def check_disjoint(train_jsonl: Path) -> Dict[str, Any]:
    train_6g = set()
    if train_jsonl.is_file():
        with open(train_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                for m in r["messages"]:
                    if m["role"] == "user":
                        train_6g |= extract_6grams(m.get("content") or "")
    overlaps = {}
    for c in CASES:
        inter = extract_6grams(c["prompt"]) & train_6g
        if inter:
            overlaps[c["id"]] = sorted(inter)[:5]
    return {"checked_cases": len(CASES), "overlap_cases": len(overlaps), "details": overlaps}


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate C: 10-Case Compiler-Verified AIfly-Code-App-10 + Identity Eval")
    ap.add_argument("--model", type=Path, default=Path("./work_aifly_v2/checkpoints/orangepi_aifly_1b_v2_sft_bf16"))
    ap.add_argument("--train-jsonl", type=Path, default=BUNDLE_ROOT / "data_v2/sft_v2_train.jsonl")
    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    ap.add_argument("--attn", default="auto", choices=["auto", "sdpa", "eager"])
    ap.add_argument("--out", type=Path, default=Path("./work_aifly_v2/logs/gate_c_apps_report.json"))
    ap.add_argument("--check-disjoint-only", action="store_true")
    args = ap.parse_args()

    disjoint = check_disjoint(args.train_jsonl)
    print(f"Gate C disjoint check: {json.dumps(disjoint, ensure_ascii=False)}", flush=True)
    if args.check_disjoint_only:
        assert disjoint["overlap_cases"] == 0, f"Gate C overlap found: {disjoint}"
        return

    sys.path.insert(0, str(BUNDLE_ROOT / "train"))
    from device_utils import empty_device_cache, resolve_attn_impl, resolve_device

    t0 = time.time()
    device = resolve_device(args.device)
    attn_impl = resolve_attn_impl(device, args.attn)
    print(f"\n=== Gate C Eval (AIfly-Code-App-10 + Identity): {args.model} on {device} (attn={attn_impl}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(args.model))
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
    ).to(device)
    model.eval()

    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [1]
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids:
        eos_ids.append(im_end_id)

    rows: List[Dict[str, Any]] = []
    syn_checked = 0
    syn_passed = 0

    for c in CASES:
        sys_p = SYSTEM_PERSONA_DUALCORE_ZH if c["lang"] == "zh" else SYSTEM_PERSONA_DUALCORE_EN
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": c["prompt"]}]
        prompt = render_prompt(msgs, tools=None, add_generation_prompt=True, enable_thinking=False)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                max_new_tokens=768 if c["code_lang"] != "none" else 256,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id or 1,
                use_cache=True,
            )
        gen_ids = out[0, in_len:]
        pred = tok.decode(gen_ids, skip_special_tokens=False)
        for st in ("<|im_end|>", "</s>", "<s>"):
            pred = pred.replace(st, "")
        clean = strip_thinking(pred)

        missing = [grp[0] for grp in c["required"] if not any(re.search(p, clean, re.I | re.S) for p in grp)]
        forb_hits = [p for p in c["forbidden"] if re.search(p, clean, re.I)]

        syntax_ok: Optional[bool] = None
        syntax_err = ""
        if c["code_lang"] != "none":
            syn_checked += 1
            code = extract_code(clean, c["code_lang"])
            syntax_ok, syntax_err = check_syntax(code, c["code_lang"])
            if syntax_ok:
                syn_passed += 1

        passed = (len(missing) == 0) and (len(forb_hits) == 0) and (syntax_ok is not False)
        row = {
            "id": c["id"],
            "code_lang": c["code_lang"],
            "passed": passed,
            "syntax_ok": syntax_ok,
            "syntax_err": syntax_err,
            "missing": missing,
            "forbidden_hits": forb_hits,
            "gen_tokens": int(gen_ids.shape[0]),
            "prediction": clean,
        }
        rows.append(row)
        print(f"  [{c['id']:26s}] {'PASS' if passed else 'FAIL'} (syn={syntax_ok}, miss={len(missing)}, forb={len(forb_hits)})", flush=True)

    del model
    empty_device_cache(device)

    passed_n = sum(1 for r in rows if r["passed"])
    summary = {
        "overall_passed": passed_n,
        "overall_total": len(rows),
        "overall_pass_rate": round(passed_n / len(rows), 4),
        "syntax_checked": syn_checked,
        "syntax_passed": syn_passed,
        "syntax_pass_rate": round(syn_passed / max(syn_checked, 1), 4),
        "identity_passed": bool(rows[-1]["passed"]),
        "total_forbidden_hits": sum(len(r["forbidden_hits"]) for r in rows),
    }
    report = {
        "model": str(args.model),
        "elapsed_sec": round(time.time() - t0, 1),
        "disjoint_check": disjoint,
        "summary": summary,
        "results": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== GATE C SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
