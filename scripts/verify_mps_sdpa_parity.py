#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Verify numerical parity, gradient parity, throughput, and MPS driver RAM for
MiniCPM5-1B (LlamaForCausalLM: 16Q / 2KV GQA, head_dim=128, bfloat16) comparing:
  - CPU FP32 reference
  - MPS BF16 eager attention
  - MPS BF16 SDPA attention (both enable_gqa=True and explicit KV repeat)

across sequence lengths L in [64, 512, 2048, 4096, 6144].

DO NOT run concurrently with active MPS training jobs!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

DEFAULT_MODEL = "./work_aifly_v2/base_model"
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 128
GQA_REPEAT = NUM_Q_HEADS // NUM_KV_HEADS


def mps_sync() -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def mps_mem_gb() -> Tuple[float, float]:
    if not torch.backends.mps.is_available():
        return 0.0, 0.0
    alloc = torch.mps.current_allocated_memory() / (1024**3)
    drv = torch.mps.driver_allocated_memory() / (1024**3)
    return round(alloc, 3), round(drv, 3)


def clear_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


def tensor_diff_stats(a: torch.Tensor, b: torch.Tensor) -> Dict[str, Any]:
    af = a.detach().float().cpu().reshape(-1)
    bf = b.detach().float().cpu().reshape(-1)
    nan_inf = int((~torch.isfinite(af)).sum().item() + (~torch.isfinite(bf)).sum().item())
    diff = (af - bf).abs()
    cos = float(F.cosine_similarity(af, bf, dim=0).item()) if nan_inf == 0 else float("nan")
    return {
        "max_abs": round(float(diff.max().item()), 6) if nan_inf == 0 else None,
        "mean_abs": round(float(diff.mean().item()), 6) if nan_inf == 0 else None,
        "cos": round(cos, 6) if nan_inf == 0 else None,
        "nan_inf": nan_inf,
    }


def eager_causal_gqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    upcast_softmax: bool = True,
) -> torch.Tensor:
    """Explicit eager causal attention matching HuggingFace Llama eager implementation."""
    B, Hq, L, D = q.shape
    k_rep = k.repeat_interleave(Hq // k.shape[1], dim=1)
    v_rep = v.repeat_interleave(Hq // v.shape[1], dim=1)
    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
    mask = torch.triu(torch.ones((L, L), device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    if upcast_softmax:
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    else:
        probs = F.softmax(scores, dim=-1)
    return torch.matmul(probs, v_rep)


def run_single_block_sdpa_parity(lengths: List[int], batch_size: int) -> List[Dict[str, Any]]:
    print("\n=== PART 1: Single-Block GQA Attention Parity (16Q/2KV, head_dim=128, BF16 vs CPU FP32) ===")
    results: List[Dict[str, Any]] = []
    device = "mps"

    for L in lengths:
        clear_mps()
        torch.manual_seed(1000 + L)
        q_cpu = torch.randn(batch_size, NUM_Q_HEADS, L, HEAD_DIM, dtype=torch.float32) * 0.25
        k_cpu = torch.randn(batch_size, NUM_KV_HEADS, L, HEAD_DIM, dtype=torch.float32) * 0.25
        v_cpu = torch.randn(batch_size, NUM_KV_HEADS, L, HEAD_DIM, dtype=torch.float32) * 0.25
        grad_out_cpu = torch.randn_like(q_cpu) * 0.1

        # 1) CPU FP32 reference (forward + backward)
        q_r = q_cpu.clone().requires_grad_(True)
        k_r = k_cpu.clone().requires_grad_(True)
        v_r = v_cpu.clone().requires_grad_(True)
        out_cpu = F.scaled_dot_product_attention(
            q_r,
            k_r.repeat_interleave(GQA_REPEAT, dim=1),
            v_r.repeat_interleave(GQA_REPEAT, dim=1),
            is_causal=True,
        )
        out_cpu.backward(grad_out_cpu)
        dq_cpu, dk_cpu, dv_cpu = q_r.grad.detach(), k_r.grad.detach(), v_r.grad.detach()

        # 2) MPS BF16 eager (forward + backward)
        q_e = q_cpu.to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
        k_e = k_cpu.to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
        v_e = v_cpu.to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
        go_mps = grad_out_cpu.to(device=device, dtype=torch.bfloat16)

        mps_sync()
        t0 = time.perf_counter()
        out_eager = eager_causal_gqa_attention(q_e, k_e, v_e, upcast_softmax=True)
        out_eager.backward(go_mps)
        mps_sync()
        eager_ms = (time.perf_counter() - t0) * 1000.0
        eager_alloc, eager_drv = mps_mem_gb()
        out_eager_cpu = out_eager.detach().cpu()
        dq_e, dk_e, dv_e = q_e.grad.detach().cpu(), k_e.grad.detach().cpu(), v_e.grad.detach().cpu()
        del q_e, k_e, v_e, out_eager
        clear_mps()

        # 3) MPS BF16 SDPA with enable_gqa=True (forward + backward)
        q_s = q_cpu.to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
        k_s = k_cpu.to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
        v_s = v_cpu.to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)

        mps_sync()
        t0 = time.perf_counter()
        out_sdpa = F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=True, enable_gqa=True)
        out_sdpa.backward(go_mps)
        mps_sync()
        sdpa_ms = (time.perf_counter() - t0) * 1000.0
        sdpa_alloc, sdpa_drv = mps_mem_gb()
        out_sdpa_cpu = out_sdpa.detach().cpu()
        dq_s, dk_s, dv_s = q_s.grad.detach().cpu(), k_s.grad.detach().cpu(), v_s.grad.detach().cpu()
        del q_s, k_s, v_s, out_sdpa
        clear_mps()

        # 4) MPS BF16 SDPA with explicit KV repeat (enable_gqa=False)
        q_sr = q_cpu.to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
        k_sr = k_cpu.to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
        v_sr = v_cpu.to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
        out_sdpa_rep = F.scaled_dot_product_attention(
            q_sr,
            k_sr.repeat_interleave(GQA_REPEAT, dim=1),
            v_sr.repeat_interleave(GQA_REPEAT, dim=1),
            is_causal=True,
        )
        mps_sync()
        out_sdpa_rep_cpu = out_sdpa_rep.detach().cpu()
        del q_sr, k_sr, v_sr, out_sdpa_rep, go_mps
        clear_mps()

        row = {
            "L": L,
            "fwd_eager_vs_cpu32": tensor_diff_stats(out_eager_cpu, out_cpu),
            "fwd_sdpa_gqa_vs_cpu32": tensor_diff_stats(out_sdpa_cpu, out_cpu),
            "fwd_sdpa_gqa_vs_eager": tensor_diff_stats(out_sdpa_cpu, out_eager_cpu),
            "fwd_sdpa_rep_vs_cpu32": tensor_diff_stats(out_sdpa_rep_cpu, out_cpu),
            "bwd_dq_sdpa_vs_cpu32": tensor_diff_stats(dq_s, dq_cpu),
            "bwd_dk_sdpa_vs_cpu32": tensor_diff_stats(dk_s, dk_cpu),
            "bwd_dv_sdpa_vs_cpu32": tensor_diff_stats(dv_s, dv_cpu),
            "bwd_dq_sdpa_vs_eager": tensor_diff_stats(dq_s, dq_e),
            "bwd_dk_sdpa_vs_eager": tensor_diff_stats(dk_s, dk_e),
            "bwd_dv_sdpa_vs_eager": tensor_diff_stats(dv_s, dv_e),
            "eager_fwd_bwd_ms": round(eager_ms, 2),
            "sdpa_fwd_bwd_ms": round(sdpa_ms, 2),
            "speedup_x": round(eager_ms / max(sdpa_ms, 1e-6), 2),
            "eager_drv_gb": eager_drv,
            "sdpa_drv_gb": sdpa_drv,
        }
        results.append(row)
        print(
            f"  L={L:4d} | sdpa_gqa vs cpu32: cos={row['fwd_sdpa_gqa_vs_cpu32']['cos']} max={row['fwd_sdpa_gqa_vs_cpu32']['max_abs']} | "
            f"sdpa_gqa vs eager: cos={row['fwd_sdpa_gqa_vs_eager']['cos']} | "
            f"bwd(dQ/dK/dV) cos=({row['bwd_dq_sdpa_vs_cpu32']['cos']}/{row['bwd_dk_sdpa_vs_cpu32']['cos']}/{row['bwd_dv_sdpa_vs_cpu32']['cos']}) | "
            f"eager={eager_ms:6.1f}ms ({eager_drv:.2f}G) vs sdpa={sdpa_ms:6.1f}ms ({sdpa_drv:.2f}G) [{row['speedup_x']:.2f}x]"
        )
    return results


def logits_parity(logits_a: torch.Tensor, logits_b: torch.Tensor) -> Dict[str, Any]:
    af = logits_a.detach().float().cpu()
    bf = logits_b.detach().float().cpu()
    nan_inf = int((~torch.isfinite(af)).sum().item() + (~torch.isfinite(bf)).sum().item())
    if nan_inf > 0:
        return {"nan_inf": nan_inf, "cos": None, "mean_abs": None, "max_abs": None, "top1_match": None, "kl_mean": None}
    diff = (af - bf).abs()
    cos = float(F.cosine_similarity(af.reshape(-1), bf.reshape(-1), dim=0).item())
    top1 = float((af.argmax(dim=-1) == bf.argmax(dim=-1)).float().mean().item())
    p_b = F.softmax(bf, dim=-1)
    log_p_a = F.log_softmax(af, dim=-1)
    kl = float(F.kl_div(log_p_a, p_b, reduction="batchmean").item()) / max(af.shape[1], 1)
    return {
        "nan_inf": 0,
        "cos": round(cos, 6),
        "mean_abs": round(float(diff.mean().item()), 5),
        "max_abs": round(float(diff.max().item()), 5),
        "top1_match": round(top1, 5),
        "kl_per_tok": round(kl, 6),
    }


def bench_model_mode(
    model_path: str,
    attn_impl: str,
    lengths: List[int],
    batch_size: int,
    bench_iters: int,
    use_grad_ckpt: bool,
) -> Dict[int, Dict[str, Any]]:
    clear_mps()
    device = "mps"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
    ).to(device)
    model.config.use_cache = False

    out_map: Dict[int, Dict[str, Any]] = {}
    for L in lengths:
        clear_mps()
        torch.manual_seed(2026 + L)
        input_ids = torch.randint(10, 50000, (batch_size, L), dtype=torch.long, device=device)
        labels = input_ids.clone()

        # Forward parity capture (eval mode, no grad)
        model.eval()
        with torch.no_grad():
            mps_sync()
            t0 = time.perf_counter()
            out = model(input_ids=input_ids, use_cache=False)
            mps_sync()
            fwd_ms = (time.perf_counter() - t0) * 1000.0
            logits_cpu = out.logits.detach().cpu()
            del out

        # Forward + backward benchmark (mirrors training with embedding/param grads)
        model.train()
        if use_grad_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()

        # Freeze base weights except last layer & lm_head? Or enable only attention proj grads for clean fast benchmark:
        for p in model.parameters():
            p.requires_grad_(False)
        for name, p in model.named_parameters():
            if any(k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj")):
                p.requires_grad_(True)
        model.enable_input_require_grads()

        # Warmup
        model.zero_grad(set_to_none=True)
        loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss
        loss.backward()
        mps_sync()

        # Capture layer-0 q_proj grad for parity check
        grad_sample = model.model.layers[0].self_attn.q_proj.weight.grad.detach().cpu().clone()

        # Timed iterations
        times_ms: List[float] = []
        peak_alloc = 0.0
        peak_drv = 0.0
        for _ in range(bench_iters):
            model.zero_grad(set_to_none=True)
            mps_sync()
            t0 = time.perf_counter()
            loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss
            loss.backward()
            mps_sync()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            a_gb, d_gb = mps_mem_gb()
            peak_alloc = max(peak_alloc, a_gb)
            peak_drv = max(peak_drv, d_gb)

        avg_ms = sum(times_ms) / len(times_ms)
        tok_s = (batch_size * L) / (avg_ms / 1000.0)
        out_map[L] = {
            "logits": logits_cpu,
            "grad_l0_q": grad_sample,
            "loss": round(float(loss.detach().float().cpu().item()), 5),
            "fwd_ms": round(fwd_ms, 1),
            "fwd_bwd_ms": round(avg_ms, 1),
            "tok_per_sec": round(tok_s, 1),
            "peak_alloc_gb": round(peak_alloc, 3),
            "peak_drv_gb": round(peak_drv, 3),
        }
        model.zero_grad(set_to_none=True)
        del input_ids, labels, loss
        clear_mps()

    del model
    clear_mps()
    return out_map


def run_cpu_fp32_full_ref(
    model_path: str, lengths: List[int], batch_size: int, max_cpu_len: int
) -> Dict[int, torch.Tensor]:
    cpu_lengths = [L for L in lengths if L <= max_cpu_len]
    if not cpu_lengths:
        return {}
    print(f"\n=== Loading CPU FP32 Reference Model for L in {cpu_lengths} ===")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float32,
        attn_implementation="eager",
    ).to("cpu")
    model.eval()
    refs: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for L in cpu_lengths:
            torch.manual_seed(2026 + L)
            input_ids = torch.randint(10, 50000, (batch_size, L), dtype=torch.long, device="cpu")
            refs[L] = model(input_ids=input_ids, use_cache=False).logits.detach().cpu()
    del model
    gc.collect()
    return refs


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify MiniCPM5-1B MPS BF16 SDPA vs eager vs CPU FP32 parity & speed.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF checkpoint path")
    parser.add_argument("--lengths", default="64,512,2048,4096,6144", help="Comma-separated sequence lengths")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--bench-iters", type=int, default=3)
    parser.add_argument("--max-cpu-full-len", type=int, default=512, help="Max L for full-model CPU FP32 forward")
    parser.add_argument("--grad-ckpt", action="store_true", default=True, help="Enable gradient checkpointing in fwd+bwd bench")
    parser.add_argument("--json-out", default="", help="Optional path to save full JSON benchmark report")
    args = parser.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    print(f"PyTorch {torch.__version__} | MPS available={torch.backends.mps.is_available()} | Model={args.model}")
    print(f"Lengths={lengths} | B={args.batch_size} | bench_iters={args.bench_iters} | grad_ckpt={args.grad_ckpt}")

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS device is not available.")

    block_results = run_single_block_sdpa_parity(lengths, args.batch_size)
    cpu_refs = run_cpu_fp32_full_ref(args.model, lengths, args.batch_size, args.max_cpu_full_len)

    print("\n=== PART 2: Full MiniCPM5-1B Model Parity & Fwd+Bwd Benchmark (MPS BF16 eager vs sdpa) ===")
    eager_map = bench_model_mode(args.model, "eager", lengths, args.batch_size, args.bench_iters, args.grad_ckpt)
    sdpa_map = bench_model_mode(args.model, "sdpa", lengths, args.batch_size, args.bench_iters, args.grad_ckpt)

    full_results: List[Dict[str, Any]] = []
    all_pass = True
    for L in lengths:
        e = eager_map[L]
        s = sdpa_map[L]
        p_se = logits_parity(s["logits"], e["logits"])
        g_se = tensor_diff_stats(s["grad_l0_q"], e["grad_l0_q"])
        p_s_cpu = logits_parity(s["logits"], cpu_refs[L]) if L in cpu_refs else None
        p_e_cpu = logits_parity(e["logits"], cpu_refs[L]) if L in cpu_refs else None

        ok = (
            p_se["nan_inf"] == 0
            and (p_se["cos"] or 0.0) >= 0.999
            and (p_se["top1_match"] or 0.0) >= 0.95
            and g_se["nan_inf"] == 0
            and (g_se["cos"] or 0.0) >= 0.98
        )
        all_pass = all_pass and ok

        row = {
            "L": L,
            "pass": ok,
            "sdpa_vs_eager_logits": p_se,
            "sdpa_vs_eager_grad_l0_q": g_se,
            "sdpa_vs_cpu32_logits": p_s_cpu,
            "eager_vs_cpu32_logits": p_e_cpu,
            "eager_loss": e["loss"],
            "sdpa_loss": s["loss"],
            "eager_fwd_bwd_ms": e["fwd_bwd_ms"],
            "sdpa_fwd_bwd_ms": s["fwd_bwd_ms"],
            "eager_tok_s": e["tok_per_sec"],
            "sdpa_tok_s": s["tok_per_sec"],
            "speedup_x": round(e["fwd_bwd_ms"] / max(s["fwd_bwd_ms"], 1e-6), 2),
            "eager_peak_drv_gb": e["peak_drv_gb"],
            "sdpa_peak_drv_gb": s["peak_drv_gb"],
        }
        full_results.append(row)
        cpu_str = (
            f" | sdpa vs cpu32: cos={p_s_cpu['cos']} top1={p_s_cpu['top1_match']}"
            if p_s_cpu is not None
            else ""
        )
        print(
            f"  L={L:4d} [{'PASS' if ok else 'FAIL'}] | sdpa vs eager: cos={p_se['cos']} top1={p_se['top1_match']} "
            f"grad_cos={g_se['cos']}{cpu_str} | "
            f"eager={e['tok_per_sec']:6.1f} tok/s ({e['peak_drv_gb']:.2f}G) vs "
            f"sdpa={s['tok_per_sec']:6.1f} tok/s ({s['peak_drv_gb']:.2f}G) [{row['speedup_x']:.2f}x]"
        )

    summary = {
        "torch_version": torch.__version__,
        "model": args.model,
        "lengths": lengths,
        "all_pass": all_pass,
        "single_block_gqa": block_results,
        "full_model": full_results,
    }
    print(f"\n=== OVERALL MPS BF16 SDPA PARITY VERDICT: {'PASS' if all_pass else 'FAIL'} ===")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.json_out}")


if __name__ == "__main__":
    main()
