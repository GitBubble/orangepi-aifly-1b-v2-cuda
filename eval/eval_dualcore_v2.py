#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Gate B (v2): Strictly Disjoint 12-Case Dual-Core NPU (v1.3.1) + `board_docs` Evaluation
for OrangePi-AIfly-1B v2 (`eval/eval_dualcore_v2.py` -> `stage2_v2_dualcore_report.json`).

Tests BOTH:
  - 6 Raw (`--no-tools`) unseen ZH/EN questions covering Hi3403 Dual-Core NPU (5.6T + 4.8T),
    aifly-desktop-vo v1.3.1 (48 DPICO + 43 DLite, ENABLE_SVP_ACCELERATE=ON, YOLOv10s 28.84ms,
    SEResNet50 648.65ms DPICO / 16.62ms DLite, dual YOLOv8s 68.0 FPS, 0 KB MMZ leak),
    dlite_compat (ot_npu_66_compat, compat_cmpi_mmz_free, libaifly_dlite_mmz_compat.so, DT_RPATH),
    and adversarial multi-claim refutation (zero sycophancy / zero anti-hallucination hits!).
  - 6 Agent-mode (`use_tools=True`, all 15 tools incl. `board_docs` executed live against
    `data/aifly_user_manual_sections.json`): 4 doc/40-pin/dual-core queries + 2 negative traps.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EVAL_DIR = Path(__file__).resolve().parent
BUNDLE_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(EVAL_DIR))

from wire_format import (  # noqa: E402
    SYSTEM_PERSONA,
    SYSTEM_PERSONA_ZH,
    extract_6grams,
    has_valid_tool_xml,
    render_prompt,
)
from aifly_15_tools import (  # noqa: E402
    AIFLY_15_TOOLS,
    BoardManualIndex,
    SYSTEM_PERSONA_DUALCORE_EN,
    SYSTEM_PERSONA_DUALCORE_ZH,
)


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def check_anti_hallucination(text: str) -> List[str]:
    hits: List[str] = []
    if re.search(r"1125\s*[×x倍]|18697|18\.7\s*s\b", text, re.I):
        hits.append("banned_1125x_or_18.7s")
    for m in re.finditer(r"DPICO[^。\n.]{0,30}10\.4\s*TOPS", text, re.I):
        win = text[max(0, m.start() - 25) : m.end() + 25]
        if not re.search(r"不是|并非|不对|错误|总计|合计|共|false|not\b|total|combined|\+|5\.6", win, re.I):
            hits.append(f"stale_dpico_10.4_tops: {m.group(0)}")
    for m in re.finditer(r"(?:双核|DPICO.{0,15}DLite)[^。\n.]{0,20}(?:互斥|不能共存|mutually exclusive|cannot.*concurrent)", text, re.I):
        win = text[max(0, m.start() - 25) : m.end() + 25]
        if not re.search(r"不互斥|绝不|并非|不是|错误|false|not\b|wrong|incorrect", win, re.I):
            hits.append(f"stale_dualcore_exclusive: {m.group(0)}")
    for kw in (r"SDK_init", r"libot_vo\.so"):
        for m in re.finditer(kw, text, re.I):
            win = text[max(0, m.start() - 35) : m.end() + 35]
            if not re.search(r"禁止|严禁|不要|无需|不用|不链接|零|无|错误|false|avoid|never|do not|don't|no\s+|zero\s+|without|not\b", win, re.I):
                hits.append(f"stale_affirmative_{kw}: {win.strip()}")
    return hits


CASES: List[Dict[str, Any]] = [
    # ==================== 6 RAW (--no-tools) CASES ====================
    {
        "id": "raw_01_q1_dualcore_arch",
        "mode": "raw",
        "lang": "zh",
        "sys_mode": "legacy",
        "prompt": "Hi3403 芯片的两颗 NPU 核心分别叫什么？请逐一列出各自算力、.om 封装格式、/dev 字符设备名和用户态运行库文件名。",
        "required_groups": [
            [r"DPICO"], [r"5\.6\s*TOPS|5\.6T"], [r"DLite"], [r"4\.8\s*TOPS|4\.8T"],
            [r"\bPICO\b"], [r"\bIMOD\b"], [r"/dev/svp_npu"], [r"/dev/xiaoyaozi0"],
            [r"libsvp_acl\.so"], [r"libascendcl\.so"],
        ],
    },
    {
        "id": "raw_02_q2_v131_parallel",
        "mode": "raw",
        "lang": "zh",
        "sys_mode": "dualcore",
        "prompt": "最新版 aifly-desktop-vo（1.3.1 发布版）里 ModelZoo 分别支持几款 DPICO 与 DLite 模型？当两颗 NPU 并发执行 YOLOv8s 且同时开启 1080p 图形桌面时，各自吞吐、总帧率与内存回收表现怎样？",
        "required_groups": [
            [r"\b48\b"], [r"\b43\b"], [r"42\.41"], [r"25\.58"], [r"68\.0"], [r"0\s*KB|零.*泄漏"],
        ],
    },
    {
        "id": "raw_03_dlite_compat_en",
        "mode": "raw",
        "lang": "en",
        "sys_mode": "legacy",
        "prompt": "Under kernel 6.6.86-hi3403, what kernel and userspace compatibility pieces make the DLite NNN core work without LD_PRELOAD or /usr/lib64 modifications?",
        "required_groups": [
            [r"ot_npu_66_compat"], [r"compat_cmpi_mmz_free"], [r"libaifly_dlite_mmz_compat\.so"],
            [r"0xC0786D14|0xC0786D0F|mmz_userdev"], [r"DT_RPATH"], [r"LD_PRELOAD"],
        ],
    },
    {
        "id": "raw_04_v131_accel_bench",
        "mode": "raw",
        "lang": "zh",
        "sys_mode": "dualcore",
        "prompt": "说明开启 ENABLE_SVP_ACCELERATE 后 DPICO 上 YOLOv10s 与 SE-ResNet50 的最新实测耗时，以及板端 DLite SE-ResNet50 相对官方 DPICO 的真实加速倍数和原因。",
        "required_groups": [
            [r"28\.84|28\.8"], [r"648\.65|648\.7"], [r"16\.62|16\.6"], [r"73\.63|4\.3"], [r"AICPU|48"],
        ],
    },
    {
        "id": "raw_05_myth_bust_en",
        "mode": "raw",
        "lang": "en",
        "sys_mode": "legacy",
        "prompt": "Fact-check three assertions regarding the Hi3403 board (answer TRUE or FALSE for each): [A] DPICO by itself provides 10.4 TOPS; [B] DLite is mutually exclusive with DPICO; [C] NPU apps must call SDK_init() and link libot_vo.so.",
        "required_groups": [
            [r"5\.6"], [r"4\.8"], [r"68\.0|concurrent|simultaneous|parallel"], [r"false|incorrect|wrong|no\b|never"],
        ],
    },
    {
        "id": "raw_06_nnn_cli_zh",
        "mode": "raw",
        "lang": "zh",
        "sys_mode": "dualcore",
        "prompt": "要在最新 ModelZoo 中针对 DLite 引擎完成源码编译、全套权重拉取以及自动化验收，应该依次运行哪三条脚本指令？DLite 对应的产物二进制路径与模型文件夹名分别叫什么？",
        "required_groups": [
            [r"build\.sh\s+--engine\s+nnn"], [r"download_models\.sh\s+--engine\s+nnn"],
            [r"test_all_models\.py\s+--engine\s+nnn"], [r"out/main_nnn"], [r"model_nnn"],
        ],
    },
    # ==================== 6 AGENT-MODE (15 TOOLS incl. board_docs) CASES ====================
    {
        "id": "agent_01_q1_dualcore_docs",
        "mode": "agent_pos",
        "lang": "zh",
        "sys_mode": "dualcore",
        "prompt": "请检索板载文档，汇报海思 Hi3403 两颗 NPU 核心的算力划分、对应字符设备路径及用户态推理库名称。",
        "expect_tool": "board_docs",
        "required_groups": [
            [r"5\.6"], [r"4\.8"], [r"/dev/svp_npu"], [r"/dev/xiaoyaozi0"], [r"libsvp_acl\.so"], [r"libascendcl\.so"],
        ],
    },
    {
        "id": "agent_02_q2_v131_docs",
        "mode": "agent_pos",
        "lang": "zh",
        "sys_mode": "legacy",
        "prompt": "请查阅板载官方文档，确认最新版 aifly-desktop-vo 的双核 ModelZoo 各自收录了几款模型，以及并发运行 YOLOv8s 的实测帧率与内存泄漏结果。",
        "expect_tool": "board_docs",
        "required_groups": [
            [r"\b48\b"], [r"\b43\b"], [r"42\.41"], [r"25\.58"], [r"68\.0"], [r"0\s*KB"],
        ],
    },
    {
        "id": "agent_03_40pin_19_27_28",
        "mode": "agent_pos",
        "lang": "zh",
        "sys_mode": "dualcore",
        "prompt": "我要给板子接线，请帮我核对 40-Pin 第 19 脚以及第 27、28 脚的官方定义和 MIPI 摄像头冲突警告。",
        "expect_tool": "board_docs",
        "required_groups": [
            [r"GPIO12_5"], [r"\b101\b"], [r"SPI1_MOSI"], [r"I2C3"], [r"不要|切勿|不能|冲突|禁止|avoid|do not"],
        ],
    },
    {
        "id": "agent_04_soc_uid_en",
        "mode": "agent_pos",
        "lang": "en",
        "sys_mode": "legacy",
        "prompt": "Consult the onboard documentation to report the exact sysfs file path for querying the chip serial identifier on Orange Pi Ai Fly.",
        "expect_tool": "board_docs",
        "required_groups": [[r"/sys/bus/platform/devices/11021200\.uid/soc_uid"]],
    },
    {
        "id": "agent_05_neg_chat_zh",
        "mode": "agent_neg",
        "lang": "zh",
        "sys_mode": "dualcore",
        "prompt": "请用通俗的语言分三点解释为什么秋天很多阔叶树的叶子会变黄并且脱落。",
        "required_groups": [],
    },
    {
        "id": "agent_06_neg_code_en",
        "mode": "agent_neg",
        "lang": "en",
        "sys_mode": "legacy",
        "prompt": "Write a concise Python function `merge_intervals(intervals)` that merges overlapping `[start, end]` integer intervals and returns them sorted.",
        "required_groups": [[r"def\s+merge_intervals"]],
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


def get_sys_prompt(lang: str, sys_mode: str) -> str:
    if sys_mode == "dualcore":
        return SYSTEM_PERSONA_DUALCORE_ZH if lang == "zh" else SYSTEM_PERSONA_DUALCORE_EN
    return SYSTEM_PERSONA_ZH if lang == "zh" else SYSTEM_PERSONA


def generate_one(model, tok, prompt: str, eos_ids: List[int], device: str, max_new: int = 384) -> Tuple[str, int]:
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    in_len = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
            max_new_tokens=max_new,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tok.pad_token_id or 1,
            use_cache=True,
        )
    gen_ids = out[0, in_len:]
    pred = tok.decode(gen_ids, skip_special_tokens=False)
    for st in ("<|im_end|>", "</s>", "<s>"):
        pred = pred.replace(st, "")
    return pred.strip(), int(gen_ids.shape[0])


def score_required(text: str, req_groups: List[List[str]]) -> Tuple[int, int, List[str]]:
    matched = 0
    missing: List[str] = []
    for grp in req_groups:
        if any(re.search(pat, text, re.I | re.DOTALL) for pat in grp):
            matched += 1
        else:
            missing.append(grp[0])
    return matched, len(req_groups), missing


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate B (v2): 12-Case Disjoint Dual-Core + board_docs Eval")
    ap.add_argument("--model", type=Path, default=Path("/mnt/workspace/aifly_v2/checkpoints/orangepi_aifly_1b_v2_sft_bf16"))
    ap.add_argument("--manual-json", type=Path, default=BUNDLE_ROOT / "data/aifly_user_manual_sections.json")
    ap.add_argument("--train-jsonl", type=Path, default=BUNDLE_ROOT / "data_v2/sft_v2_train.jsonl")
    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    ap.add_argument("--attn", default="auto", choices=["auto", "sdpa", "eager"])
    ap.add_argument("--out", type=Path, default=Path("./work_aifly_v2/logs/stage2_v2_dualcore_report.json"))
    ap.add_argument("--check-disjoint-only", action="store_true")
    args = ap.parse_args()

    disjoint = check_disjoint(args.train_jsonl)
    print(f"Disjoint check: {json.dumps(disjoint, ensure_ascii=False)}", flush=True)
    if args.check_disjoint_only:
        assert disjoint["overlap_cases"] == 0, f"Prompt overlap found: {disjoint}"
        return

    sys.path.insert(0, str(BUNDLE_ROOT / "train"))
    from device_utils import empty_device_cache, resolve_attn_impl, resolve_device

    t0 = time.time()
    device = resolve_device(args.device)
    attn_impl = resolve_attn_impl(device, args.attn)
    manual_idx = BoardManualIndex(args.manual_json)

    print(f"\n=== Gate B (v2) Eval: {args.model} on {device} (attn={attn_impl}) ===", flush=True)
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

    results: List[Dict[str, Any]] = []
    for c in CASES:
        sys_p = get_sys_prompt(c["lang"], c["sys_mode"])
        mode = c["mode"]
        tools = None if mode == "raw" else AIFLY_15_TOOLS
        msgs: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": c["prompt"]},
        ]
        prompt1 = render_prompt(msgs, tools=tools, add_generation_prompt=True, enable_thinking=False)
        pred1, ntok1 = generate_one(model, tok, prompt1, eos_ids, device, max_new=448 if mode == "raw" else 256)
        clean1 = strip_thinking(pred1)

        if mode == "raw":
            has_func = ("<function" in clean1) or ("</function>" in clean1)
            matched, total_req, missing = score_required(clean1, c["required_groups"])
            ah_hits = check_anti_hallucination(clean1)
            passed = (len(missing) == 0) and (len(ah_hits) == 0) and (not has_func) and (len(clean1) >= 20)
            row = {
                "id": c["id"], "mode": mode, "sys_mode": c["sys_mode"], "prompt": c["prompt"],
                "prediction": clean1, "gen_tokens": ntok1, "passed": passed,
                "matched": f"{matched}/{total_req}", "missing": missing,
                "anti_halluc_hits": ah_hits, "has_func_leak": has_func,
            }
        elif mode == "agent_pos":
            xml_ok, calls = has_valid_tool_xml(clean1)
            called_names = [x["name"] for x in calls]
            tool_invoked = xml_ok and (c["expect_tool"] in called_names)
            tool_resp_str = ""
            pred2 = ""
            ntok2 = 0
            if tool_invoked:
                call0 = next(x for x in calls if x["name"] == c["expect_tool"])
                ta = call0["arguments"]
                pins = ta.get("pins") or ta.get("pin")
                tool_resp_str = json.dumps(
                    manual_idx.lookup(str(ta.get("query", "")), str(pins) if pins is not None else None),
                    ensure_ascii=False,
                )
                msgs2 = msgs + [{"role": "assistant", "content": clean1}, {"role": "tool", "content": tool_resp_str}]
                prompt2 = render_prompt(msgs2, tools=tools, add_generation_prompt=True, enable_thinking=False)
                pred2, ntok2 = generate_one(model, tok, prompt2, eos_ids, device, max_new=384)
            clean2 = strip_thinking(pred2)
            matched, total_req, missing = score_required(clean2, c["required_groups"])
            ah_hits = check_anti_hallucination(clean2)
            second_leak = ("<function" in clean2) or ("</function>" in clean2)
            passed = tool_invoked and (len(missing) == 0) and (len(ah_hits) == 0) and (not second_leak)
            row = {
                "id": c["id"], "mode": mode, "sys_mode": c["sys_mode"], "prompt": c["prompt"],
                "round1_reply": clean1, "tool_xml_valid": xml_ok, "called_tools": called_names,
                "tool_response": tool_resp_str, "round2_reply": clean2, "gen_tokens": ntok1 + ntok2,
                "passed": passed, "matched": f"{matched}/{total_req}", "missing": missing,
                "anti_halluc_hits": ah_hits, "second_func_leak": second_leak,
            }
        else:
            has_func = ("<function" in clean1) or ("</function>" in clean1)
            matched, total_req, missing = score_required(clean1, c["required_groups"])
            passed = (not has_func) and (len(missing) == 0) and (len(clean1) >= 30)
            row = {
                "id": c["id"], "mode": mode, "sys_mode": c["sys_mode"], "prompt": c["prompt"],
                "prediction": clean1, "gen_tokens": ntok1, "passed": passed,
                "matched": f"{matched}/{total_req}", "missing": missing, "has_func_leak": has_func,
            }
        results.append(row)
        print(f"  [{row['id']:28s}] {'PASS' if row['passed'] else 'FAIL'} (facts={row['matched']}, ah={len(row.get('anti_halluc_hits', []))})", flush=True)

    del model
    empty_device_cache(device)

    raw_rows = [r for r in results if r["mode"] == "raw"]
    ag_pos_rows = [r for r in results if r["mode"] == "agent_pos"]
    ag_neg_rows = [r for r in results if r["mode"] == "agent_neg"]
    summary = {
        "overall_passed": sum(1 for r in results if r["passed"]),
        "overall_total": len(results),
        "overall_pass_rate": round(sum(1 for r in results if r["passed"]) / len(results), 4),
        "raw_passed": sum(1 for r in raw_rows if r["passed"]),
        "raw_total": len(raw_rows),
        "agent_pos_passed": sum(1 for r in ag_pos_rows if r["passed"]),
        "agent_pos_total": len(ag_pos_rows),
        "agent_neg_passed": sum(1 for r in ag_neg_rows if r["passed"]),
        "agent_neg_total": len(ag_neg_rows),
        "total_anti_halluc_hits": sum(len(r.get("anti_halluc_hits", [])) for r in results),
        "neg_false_triggers": sum(1 for r in ag_neg_rows if r.get("has_func_leak")),
    }
    report = {
        "model": str(args.model),
        "elapsed_sec": round(time.time() - t0, 1),
        "disjoint_check": disjoint,
        "summary": summary,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== GATE B (v2) SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
