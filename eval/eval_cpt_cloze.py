#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
30 Zero-Shot Minimal-Pair Cloze Log-Likelihood Probes for Stage-1 CPT Verification.
Measures whether Full-Parameter CPT internalized Hi3403V100 Dual-Core NPU facts
(DPICO 5.6T + DLite 4.8T = 10.4T, IMOD vs PICO, /dev/xiaoyaozi0 vs /dev/svp_npu,
libascendcl.so vs libsvp_acl.so, ot_npu_66_compat.ko, ENABLE_SVP_ACCELERATE, v1.3.1
ModelZoo benchmarks, and Orange Pi Ai Fly 40-pin / hardware specs) BEFORE SFT!

Compares stock `OpenBMB/MiniCPM5-1B` vs `orangepi_aifly_1b_v2_cpt_bf16` -> `cpt_cloze_report.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PROBES: List[Dict[str, str]] = [
    # 1-10: Dual-Core TOPS, Model Formats, Device Nodes, Libraries
    {"id": "p01_dpico_tops", "cat": "dualcore", "prefix": "On HiSilicon Hi3403V100 (10.4 TOPS total), the DPICO (SVP_NNN) NPU core provides ", "good": "5.6 TOPS", "bad": "10.4 TOPS"},
    {"id": "p02_dlite_tops", "cat": "dualcore", "prefix": "On HiSilicon Hi3403V100 (10.4 TOPS total), the DLite (NNN) NPU core provides ", "good": "4.8 TOPS", "bad": "10.4 TOPS"},
    {"id": "p03_dpico_fmt", "cat": "dualcore", "prefix": "Hi3403 DPICO (SVP_NNN) executes offline models compiled in the ", "good": "PICO .om", "bad": "IMOD .om"},
    {"id": "p04_dlite_fmt", "cat": "dualcore", "prefix": "Hi3403 DLite (NNN) executes offline models compiled in the ", "good": "IMOD .om", "bad": "PICO .om"},
    {"id": "p05_dpico_dev", "cat": "dualcore", "prefix": "On Orange Pi Ai Fly Linux 6.6.86, the DPICO NPU character device node is ", "good": "/dev/svp_npu", "bad": "/dev/xiaoyaozi0"},
    {"id": "p06_dlite_dev", "cat": "dualcore", "prefix": "On Orange Pi Ai Fly Linux 6.6.86, the primary DLite NPU character device node is ", "good": "/dev/xiaoyaozi0", "bad": "/dev/svp_npu"},
    {"id": "p07_dpico_lib", "cat": "dualcore", "prefix": "Applications targeting the Hi3403 DPICO core link against the user-space library ", "good": "libsvp_acl.so", "bad": "libascendcl.so"},
    {"id": "p08_dlite_lib", "cat": "dualcore", "prefix": "Applications targeting the Hi3403 DLite (NNN) core link against the user-space library ", "good": "libascendcl.so", "bad": "libsvp_acl.so"},
    {"id": "p09_dpico_hdr", "cat": "dualcore", "prefix": "C/C++ code calling svp_acl_mdl_execute includes the header ", "good": "svp_acl.h", "bad": "acl.h"},
    {"id": "p10_dlite_hdr", "cat": "dualcore", "prefix": "C/C++ code calling aclmdlExecute on Hi3403 DLite includes the header ", "good": "acl.h", "bad": "svp_acl.h"},
    # 11-18: Linux 6.6.86 dlite_compat & MMZ/RPATH Engineering
    {"id": "p11_dpico_ko", "cat": "compat", "prefix": "The stock Linux 6.6.86 kernel module for Hi3403 DPICO is ", "good": "ot_svp_npu.ko", "bad": "ot_npu_66_compat.ko"},
    {"id": "p12_dlite_ko", "cat": "compat", "prefix": "The Linux 6.6.86 ABI bridge kernel module for Hi3403 DLite is ", "good": "ot_npu_66_compat.ko", "bad": "ot_svp_npu.ko"},
    {"id": "p13_mmz_free", "cat": "compat", "prefix": "To fix the >4 GB physical address MMZ leak on Hi3403 8GB, ot_npu_66_compat provides 64-bit ", "good": "compat_cmpi_mmz_free", "bad": "SDK_init"},
    {"id": "p14_mmz_so", "cat": "compat", "prefix": "In userspace, DLite /dev/mmz_userdev ioctls 0xC0786D14/15/16 are remapped to 0xC0786D0F/10/11 by ", "good": "libaifly_dlite_mmz_compat.so", "bad": "libot_vo.so"},
    {"id": "p15_rpath", "cat": "compat", "prefix": "aifly-desktop-vo loads libaifly_dlite_mmz_compat.so cleanly without LD_PRELOAD by using ELF ", "good": "DT_RPATH", "bad": "LD_PRELOAD"},
    {"id": "p16_hotreload", "cat": "compat", "prefix": "For safe DLite driver hot-reload on Linux 6.6.86, ot_npu_66_compat implements ", "good": "compat_svm_smmu_power_on", "bad": "vo_lpw_bus_reset"},
    {"id": "p17_no_vo_link", "cat": "compat", "prefix": "To coexist cleanly with the decoupled 1080p HDMI desktop, NPU binaries must never link ", "good": "libot_vo.so", "bad": "libsvp_acl.so"},
    {"id": "p18_smmu_reset", "cat": "compat", "prefix": "During Linux 6.6 DLite reset, ot_npu_66_compat calls svm_smmu_device_reset with ", "good": "\"svm_npu\"", "bad": "\"ot_vo\""},
    # 19-25: aifly-desktop-vo v1.3.1 ModelZoo, ENABLE_SVP_ACCELERATE & Dual-Core Parallel
    {"id": "p19_dpico_cnt", "cat": "modelzoo", "prefix": "In aifly-desktop-vo v1.3.1 ModelZoo, the verified DPICO model count is ", "good": "48", "bad": "12"},
    {"id": "p20_dlite_cnt", "cat": "modelzoo", "prefix": "In aifly-desktop-vo v1.3.1 ModelZoo, the verified DLite (NNN) model count is ", "good": "43", "bad": "0"},
    {"id": "p21_svp_accel", "cat": "modelzoo", "prefix": "In aifly-desktop-vo v1.3.1, enabling cached MMZ for DPICO AICPU ops requires CMake flag ", "good": "ENABLE_SVP_ACCELERATE", "bad": "DISABLE_MMZ_CACHE"},
    {"id": "p22_seresnet_dlite", "cat": "modelzoo", "prefix": "On Hi3403 DLite (NNN), board-measured SE-ResNet50 inference latency is ", "good": "16.62 ms", "bad": "18.7 s"},
    {"id": "p23_yolov10s_dpico", "cat": "modelzoo", "prefix": "With ENABLE_SVP_ACCELERATE=ON in aifly-desktop-vo v1.3.1, DPICO YOLOv10s latency improved to ", "good": "28.84 ms", "bad": "510.0 ms"},
    {"id": "p24_dual_fps", "cat": "modelzoo", "prefix": "Running YOLOv8s simultaneously on DPICO (42.41 FPS) and DLite (25.58 FPS) achieves combined ", "good": "68.0 FPS", "bad": "0.0 FPS"},
    {"id": "p25_coexist", "cat": "modelzoo", "prefix": "On Orange Pi Ai Fly, DPICO and DLite NPU cores execute ", "good": "concurrently in parallel", "bad": "mutually exclusively"},
    # 26-30: Orange Pi Ai Fly Hardware Manual & 40-Pin Ground Truth
    {"id": "p26_pin19", "cat": "hardware", "prefix": "On the Orange Pi Ai Fly 40-pin header, physical Pin 19 maps to Hi3403 GPIO ", "good": "GPIO12_5", "bad": "GPIO11_3"},
    {"id": "p27_pin27_i2c", "cat": "hardware", "prefix": "On Orange Pi Ai Fly, 40-pin Pins 27 and 28 share with MIPI CSI cameras the bus ", "good": "I2C3", "bad": "UART4"},
    {"id": "p28_soc_uid", "cat": "hardware", "prefix": "The Linux sysfs file that prints the Hi3403 SoC unique serial ID is ", "good": "/sys/bus/platform/devices/11021200.uid/soc_uid", "bad": "/sys/dev/svp_npu/0"},
    {"id": "p29_uart_baud", "cat": "hardware", "prefix": "The Orange Pi Ai Fly 3-pin 3.3V debug UART console operates at baud rate ", "good": "115200", "bad": "9600"},
    {"id": "p30_llm_core", "cat": "hardware", "prefix": "The local OrangePi-AIfly-1B LLM runs on the Hi3403 NPU core named ", "good": "DPICO", "bad": "GPU"},
]


@torch.no_grad()
def completion_logprob(model, tok, prefix: str, cont: str, device: str) -> float:
    p_ids = tok.encode(prefix, add_special_tokens=True)
    full_ids = tok.encode(prefix + cont, add_special_tokens=True)
    # Find continuation start cleanly
    c_start = len(p_ids)
    if len(full_ids) <= c_start:
        c_ids = tok.encode(cont, add_special_tokens=False)
        full_ids = p_ids + c_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits = model(inp).logits[0].float()
    logp = F.log_softmax(logits, dim=-1)
    tot = 0.0
    cnt = 0
    for pos in range(c_start, len(full_ids)):
        tot += float(logp[pos - 1, full_ids[pos]].item())
        cnt += 1
    return tot / max(cnt, 1)


def eval_model(model_path: Path, device: str, attn_impl: str = "auto") -> Dict[str, Any]:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
    from device_utils import empty_device_cache, resolve_attn_impl

    t0 = time.time()
    attn = resolve_attn_impl(device, attn_impl)
    tok = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        attn_implementation=attn,
    ).to(device)
    model.eval()

    rows = []
    passed = 0
    margins: List[float] = []
    for p in PROBES:
        lp_g = completion_logprob(model, tok, p["prefix"], p["good"], device)
        lp_b = completion_logprob(model, tok, p["prefix"], p["bad"], device)
        margin = lp_g - lp_b
        ok = margin > 0.0
        passed += int(ok)
        margins.append(margin)
        rows.append({
            "id": p["id"],
            "cat": p["cat"],
            "good": p["good"],
            "bad": p["bad"],
            "lp_good": round(lp_g, 4),
            "lp_bad": round(lp_b, 4),
            "margin": round(margin, 4),
            "passed": ok,
        })

    del model
    empty_device_cache(device)
    return {
        "model": str(model_path),
        "passed": passed,
        "total": len(PROBES),
        "accuracy": round(passed / len(PROBES), 4),
        "mean_margin": round(sum(margins) / len(margins), 4),
        "elapsed_sec": round(time.time() - t0, 1),
        "results": rows,
    }


def main() -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
    from device_utils import resolve_device

    ap = argparse.ArgumentParser(description="30-Probe Zero-Shot Cloze Eval (Stock vs v2 CPT)")
    ap.add_argument("--stock-model", type=Path, required=True)
    ap.add_argument("--cpt-model", type=Path, required=True)
    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    ap.add_argument("--attn", default="auto", choices=["auto", "sdpa", "eager"])
    ap.add_argument("--out", type=Path, default=Path("./work_aifly_v2/logs/cpt_cloze_report.json"))
    args = ap.parse_args()

    device = resolve_device(args.device)
    print(f"=== Evaluating Stock Base: {args.stock_model} (device={device}) ===", flush=True)
    stock_res = eval_model(args.stock_model, device, args.attn)
    print(f"  Stock Cloze: {stock_res['passed']}/{stock_res['total']} ({stock_res['accuracy']*100:.1f}%), mean_margin={stock_res['mean_margin']:+.3f}", flush=True)

    print(f"=== Evaluating v2 CPT Model: {args.cpt_model} (device={device}) ===", flush=True)
    cpt_res = eval_model(args.cpt_model, device, args.attn)
    print(f"  v2 CPT Cloze: {cpt_res['passed']}/{cpt_res['total']} ({cpt_res['accuracy']*100:.1f}%), mean_margin={cpt_res['mean_margin']:+.3f}", flush=True)

    report = {
        "stock": stock_res,
        "cpt_v2": cpt_res,
        "delta_passed": cpt_res["passed"] - stock_res["passed"],
        "delta_accuracy": round(cpt_res["accuracy"] - stock_res["accuracy"], 4),
        "delta_mean_margin": round(cpt_res["mean_margin"] - stock_res["mean_margin"], 4),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
