#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Stage-2 KL-Anchored LoRA SFT + FP32-Verified Merge for OrangePi-AIfly-1B v2
on a single 24 GB NVIDIA CUDA GPU (PyTorch >= 2.4, native SDPA).

  - Base & Teacher: `v2_cpt_bf16` (zero-extra-VRAM teacher via `set_lora_enabled(False)` toggle!)
  - LoRA: r=64, alpha=128.0, dropout=0.05 on all 7 linear layers (q/k/v/o/gate/up/down_proj)
  - Supports BOTH 14-tool (`wire_format.AIFLY_TOOLS`) and 15-tool (`aifly_15_tools.AIFLY_15_TOOLS`,
    including `board_docs`) conversations seamlessly.
  - Chunked CE + KL (`lambda_kl=0.08` ONLY on `kl_weight=1.0` anchor micro-batches; teacher forward
    completely skipped on `kl_weight=0.0` `board_docs_agent`/`dualcore_dlite` batches!).
  - 2 epochs over `sft_v2_train.jsonl`, `eff_batch=32`, `lr=5e-5 -> 5e-6` cosine, atomic resume
    checkpoints every `--save-every` steps.
  - Automatic full-model CPU FP32 + GPU BF16 merge verification (`fp32_full_top1_match == True`)
    exporting clean HF safetensors to `--merged-out`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

BUNDLE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BUNDLE_ROOT / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wire_format import AIFLY_TOOLS as AIFLY_14_TOOLS, build_tool_definitions_block  # noqa: E402
from aifly_15_tools import AIFLY_15_TOOLS  # noqa: E402
from device_utils import (  # noqa: E402
    configure_backend,
    empty_device_cache,
    get_hardware_summary,
    get_mem_gb,
    resolve_attn_impl,
    resolve_device,
    resolve_training_profile,
    sync_device,
)
from lora_utils import (  # noqa: E402
    LoRALinear,
    inject_lora,
    load_lora_state_dict,
    lora_state_dict,
    save_clean_hf_checkpoint,
    set_lora_enabled,
)

PAD_BUCKETS = (512, 1024, 2048, 3072, 4608, 6144)
MAX_SEQ_LEN = 6144


def fixed_chunk_ce_and_kl(
    lm_head,
    cur_h: torch.Tensor,
    tgt: torch.Tensor,
    ref_h: torch.Tensor | None = None,
    chunk_size: int = 512,
    constant_shape_pad: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor | None]:
    N = int(tgt.shape[0])
    H = cur_h.shape[-1]
    dev = cur_h.device
    ce_sum = torch.zeros((), dtype=torch.float32, device=dev)
    kl_sum = torch.zeros((), dtype=torch.float32, device=dev) if ref_h is not None else None

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        cnt = end - start
        h_in = cur_h[start:end]
        t_in = tgt[start:end]
        padded = constant_shape_pad and cnt < chunk_size
        if padded:
            pad_n = chunk_size - cnt
            h_in = torch.cat([h_in, torch.zeros((pad_n, H), dtype=h_in.dtype, device=dev)], dim=0)
            t_in = torch.cat([t_in, torch.full((pad_n,), -100, dtype=t_in.dtype, device=dev)], dim=0)
        cur_logits = lm_head(h_in).float()
        ce_sum = ce_sum + F.cross_entropy(cur_logits, t_in, ignore_index=-100, reduction="sum")
        if ref_h is not None and kl_sum is not None:
            r_in = ref_h[start:end]
            if padded:
                r_in = torch.cat([r_in, torch.zeros((chunk_size - cnt, H), dtype=r_in.dtype, device=dev)], dim=0)
            with torch.no_grad():
                ref_logits = lm_head(r_in).float()
                ref_p = F.softmax(ref_logits, dim=-1)
            cur_logp = F.log_softmax(cur_logits, dim=-1)
            kl_per_tok = F.kl_div(cur_logp, ref_p, reduction="none").sum(dim=-1)
            if padded:
                kl_per_tok = kl_per_tok * (t_in != -100).float()
            kl_sum = kl_sum + kl_per_tok.sum()

    ce_mean = ce_sum / float(max(N, 1))
    kl_mean = (kl_sum / float(max(N, 1))) if kl_sum is not None else None
    return ce_mean, kl_mean


def resolve_tools(rec: Dict[str, Any]):
    if "tools" in rec:
        return rec["tools"]
    if not rec.get("use_tools"):
        return None
    if rec.get("tool_set") == "aifly_15":
        return AIFLY_15_TOOLS
    return AIFLY_14_TOOLS


def encode_sft_conversation(
    rec: Dict[str, Any], tokenizer, max_len: int = MAX_SEQ_LEN
) -> Tuple[List[int], List[int]] | None:
    messages = rec["messages"]
    tools = resolve_tools(rec)

    ids: List[int] = []
    labels: List[int] = []

    def add_seg(text: str, supervise: bool) -> None:
        toks = tokenizer.encode(text, add_special_tokens=False)
        ids.extend(toks)
        labels.extend(toks if supervise else ([-100] * len(toks)))

    start_idx = 0
    header_parts = ["<s>"]
    if tools:
        tdef = build_tool_definitions_block(tools)
        header_parts.append("<|im_start|>system\n")
        if messages and messages[0]["role"] == "system":
            sys_c = messages[0]["content"]
            header_parts.append(sys_c.replace("<tool_def_sep>", tdef) if "<tool_def_sep>" in sys_c else (sys_c + "\n\n" + tdef))
            start_idx = 1
        else:
            header_parts.append(tdef.lstrip())
        header_parts.append("<|im_end|>\n")
    else:
        if messages and messages[0]["role"] == "system":
            header_parts.append("<|im_start|>system\n" + messages[0]["content"] + "<|im_end|>\n")
            start_idx = 1
    add_seg("".join(header_parts), supervise=False)

    i = start_idx
    n = len(messages)
    while i < n:
        msg = messages[i]
        role = msg["role"]
        content = msg.get("content") or ""
        if role in ("user", "system"):
            add_seg(f"<|im_start|>{role}\n{content}<|im_end|>\n", supervise=False)
            i += 1
        elif role == "tool":
            parts = ["<|im_start|>user"]
            while i < n and messages[i]["role"] == "tool":
                tc = messages[i].get("content", "")
                if not isinstance(tc, str):
                    tc = json.dumps(tc, ensure_ascii=False)
                parts.append(f"\n<tool_response>\n{tc}\n</tool_response>")
                i += 1
            parts.append("<|im_end|>\n")
            add_seg("".join(parts), supervise=False)
        elif role == "assistant":
            think = msg.get("reasoning_content")
            if think is not None and think != "":
                add_seg("<|im_start|>assistant\n<think>\n", supervise=False)
                add_seg(f"{think.strip(chr(10))}\n</think>\n\n{content.lstrip(chr(10))}<|im_end|>\n", supervise=True)
            else:
                add_seg("<|im_start|>assistant\n<think>\n\n</think>\n\n", supervise=False)
                add_seg(f"{content}<|im_end|>\n", supervise=True)
            i += 1
        else:
            return None

    if len(ids) > max_len:
        ids = ids[:max_len]
        labels = labels[:max_len]
    if sum(1 for x in labels[1:] if x != -100) < 2:
        return None
    return ids, labels


def load_encoded_dataset(
    jsonl_path: Path, tokenizer, max_len: int = MAX_SEQ_LEN, kl_max_len: int = 4608
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    skipped = 0
    kl_n = 0
    new_n = 0
    t15_n = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            enc = encode_sft_conversation(rec, tokenizer, max_len=max_len)
            if enc is None:
                skipped += 1
                continue
            ids, labels = enc
            kw = float(rec.get("kl_weight", 1.0))
            is_new = kw <= 0.0
            kl_ok = (kw > 0.0) and (len(ids) <= kl_max_len)
            new_n += int(is_new)
            kl_n += int(kl_ok)
            t15_n += int(rec.get("tool_set") == "aifly_15")
            items.append({
                "ids": ids,
                "labels": labels,
                "len": len(ids),
                "bucket": rec.get("bucket", "chat"),
                "is_new": is_new,
                "kl_ok": kl_ok,
            })
    print(
        f"[Data] Encoded {jsonl_path.name}: {len(items)} kept "
        f"(kl=0: {new_n}, kl_anchored: {kl_n}, tool15: {t15_n}), {skipped} skipped.",
        flush=True,
    )
    return items


def build_interleaved_batches(
    items: List[Dict[str, Any]], bs_map: Dict[int, int], rng: random.Random
) -> List[Tuple[List[Dict[str, Any]], bool, bool]]:
    groups: Dict[Tuple[int, int, bool, bool], List[Dict[str, Any]]] = {}
    for it in items:
        L = it["len"]
        b_pad = PAD_BUCKETS[-1]
        for b_sz in PAD_BUCKETS:
            if L <= b_sz:
                b_pad = b_sz
                break
        bs = bs_map[b_pad]
        groups.setdefault((b_pad, bs, it["kl_ok"], it["is_new"]), []).append(it)

    new_mbs: List[Tuple[List[Dict[str, Any]], bool, bool]] = []
    an_mbs: List[Tuple[List[Dict[str, Any]], bool, bool]] = []
    for (_, bs, is_kl, is_new), grp in groups.items():
        g = list(grp)
        rng.shuffle(g)
        for i in range(0, len(g), bs):
            mb = (g[i : i + bs], is_kl, is_new)
            (new_mbs if is_new else an_mbs).append(mb)

    rng.shuffle(new_mbs)
    rng.shuffle(an_mbs)
    tagged = []
    for i, mb in enumerate(new_mbs):
        tagged.append(((i + 0.5) / max(len(new_mbs), 1), 0, mb))
    for i, mb in enumerate(an_mbs):
        tagged.append(((i + 0.5) / max(len(an_mbs), 1), 1, mb))
    tagged.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in tagged]


def collate_batch(
    batch: List[Dict[str, Any]], pad_id: int, device: str
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ml = max(x["len"] for x in batch)
    # Round up to multiple of 64 for tensor-core efficiency without wasting VRAM
    ml = ((ml + 63) // 64) * 64
    B = len(batch)
    inp = torch.full((B, ml), pad_id, dtype=torch.long)
    mask = torch.zeros((B, ml), dtype=torch.long)
    labels = torch.full((B, ml), -100, dtype=torch.long)
    for bi, x in enumerate(batch):
        L = x["len"]
        inp[bi, :L] = torch.tensor(x["ids"], dtype=torch.long)
        mask[bi, :L] = 1
        labels[bi, :L] = torch.tensor(x["labels"], dtype=torch.long)
    return inp.to(device), mask.to(device), labels.to(device)


@torch.no_grad()
def eval_val_loss(model, val_items: List[Dict[str, Any]], pad_id: int, device: str, chunk: int) -> Dict[str, float]:
    model.eval()
    set_lora_enabled(model, True)
    tot_nll, tot_tok = 0.0, 0
    b_nll: Dict[str, float] = {}
    b_tok: Dict[str, int] = {}
    by_b: Dict[str, List[Dict[str, Any]]] = {}
    for x in val_items:
        by_b.setdefault(x["bucket"], []).append(x)
    for bkt, grp in sorted(by_b.items()):
        gs = sorted(grp, key=lambda x: x["len"])
        i = 0
        while i < len(gs):
            bs = 4 if gs[i]["len"] <= 1024 else (2 if gs[i]["len"] <= 3072 else 1)
            batch = gs[i : i + bs]
            i += len(batch)
            inp, mask, labels = collate_batch(batch, pad_id, device)
            sy = labels[:, 1:]
            valid = sy != -100
            nv = int(valid.sum().item())
            if nv > 0:
                h = model.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
                ce, _ = fixed_chunk_ce_and_kl(model.lm_head, h[:, :-1, :][valid], sy[valid], None, chunk)
                ls = float(ce.item()) * nv
                tot_nll += ls
                tot_tok += nv
                b_nll[bkt] = b_nll.get(bkt, 0.0) + ls
                b_tok[bkt] = b_tok.get(bkt, 0) + nv
                del h, ce
            del inp, mask, labels, sy, valid
    empty_device_cache(device)
    res = {"overall": round(tot_nll / max(tot_tok, 1), 4)}
    for bkt in sorted(b_nll):
        res[bkt] = round(b_nll[bkt] / max(b_tok[bkt], 1), 4)
    return res


@torch.no_grad()
def merge_and_verify_export(
    base_dir: Path,
    lora_path: Path,
    out_dir: Path,
    report_path: Path,
    r: int,
    alpha: float,
    device: str,
    attn_impl: str = "sdpa",
) -> Dict[str, Any]:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(base_dir))
    sd = torch.load(lora_path, map_location="cpu", weights_only=True)

    # 1. Exact CPU FP32 full-model merge equivalence check
    m32 = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.float32, attn_implementation="eager")
    inject_lora(m32, r=r, alpha=alpha, dropout=0.05)
    load_lora_state_dict(m32, sd)
    m32.eval()
    set_lora_enabled(m32, True)
    probe = torch.tensor([[0, 130072, 100, 200, 300, 400, 500, 130073]], dtype=torch.long)
    lb32 = m32(probe).logits.float()
    for _, module in list(m32.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merge_into_base())
    la32 = m32(probe).logits.float()
    fp32_max = float((lb32 - la32).abs().max().item())
    fp32_cos = float(F.cosine_similarity(lb32.reshape(-1), la32.reshape(-1), dim=0).item())
    fp32_top1 = bool(torch.equal(lb32.argmax(-1), la32.argmax(-1)))
    print(f"[Merge FP32] max_diff={fp32_max:.7f} | cos={fp32_cos:.8f} | top1_match={fp32_top1}", flush=True)
    assert fp32_max < 1e-3 and fp32_top1, f"FP32 merge check FAILED: diff={fp32_max}, top1={fp32_top1}"
    del m32, lb32, la32
    gc.collect()

    # 2. BF16 accelerator merge & clean HF safetensors export
    m16 = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.bfloat16, attn_implementation=attn_impl).to(device)
    inject_lora(m16, r=r, alpha=alpha, dropout=0.05)
    load_lora_state_dict(m16, sd)
    m16.eval()
    set_lora_enabled(m16, True)
    probe_dev = probe.to(device)
    lb16 = m16(probe_dev).logits.float().cpu()
    merged_n = 0
    for _, module in list(m16.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merge_into_base())
                merged_n += 1
    la16 = m16(probe_dev).logits.float().cpu()
    bf16_cos = float(F.cosine_similarity(lb16.reshape(-1), la16.reshape(-1), dim=0).item())
    bf16_last = bool(lb16.argmax(-1)[0, -1].item() == la16.argmax(-1)[0, -1].item())
    print(f"[Merge BF16] layers={merged_n} | cos={bf16_cos:.6f} | top1_last_match={bf16_last}", flush=True)
    assert bf16_cos >= 0.995 and bf16_last, "BF16 merge check FAILED!"

    m16.config.use_cache = True
    save_clean_hf_checkpoint(m16, tok, base_dir, out_dir)
    del m16
    empty_device_cache(device)

    rep = {
        "base_model": str(base_dir),
        "lora_ckpt": str(lora_path),
        "out_dir": str(out_dir),
        "merged_layers": merged_n,
        "fp32_full_max_diff": round(fp32_max, 8),
        "fp32_full_cos": round(fp32_cos, 8),
        "fp32_full_top1_match": fp32_top1,
        "bf16_cos": round(bf16_cos, 6),
        "bf16_top1_last_match": bf16_last,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 v2 KL-Anchored LoRA SFT + FP32-Verified Merge (CUDA / Apple Silicon MPS / CPU)")
    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    ap.add_argument("--attn", default="auto", choices=["auto", "sdpa", "eager"], help="Attention backend")
    ap.add_argument("--profile", default="auto", choices=["auto", "cuda_24g", "cuda_high", "mps_high", "mps_24g", "cpu"])
    ap.add_argument("--gc-threshold", type=int, default=0, help="Enable grad checkpointing for seq_len > threshold (0 = profile default)")
    ap.add_argument("--base-dir", type=Path, default=Path("./work_aifly_v2/checkpoints/orangepi_aifly_1b_v2_cpt_bf16"))
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--lora-out", type=Path, default=Path("./work_aifly_v2/checkpoints/stage2_v2_lora.pt"))
    ap.add_argument("--resume-ckpt", type=Path, default=Path("./work_aifly_v2/checkpoints/sft_resume_state.pt"))
    ap.add_argument("--merged-out", type=Path, default=Path("./work_aifly_v2/checkpoints/orangepi_aifly_1b_v2_sft_bf16"))
    ap.add_argument("--metrics-out", type=Path, default=Path("./work_aifly_v2/logs/sft_v2_metrics.json"))
    ap.add_argument("--merge-report-out", type=Path, default=Path("./work_aifly_v2/logs/sft_v2_merge_report.json"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--eff-batch", type=int, default=32)
    ap.add_argument("--peak-lr", type=float, default=5.0e-5)
    ap.add_argument("--min-lr", type=float, default=5.0e-6)
    ap.add_argument("--lambda-kl", type=float, default=0.08)
    ap.add_argument("--lm-head-chunk", type=int, default=512)
    ap.add_argument("--kl-max-len", type=int, default=4608)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    device = resolve_device(args.device)
    configure_backend(device)
    attn_impl = resolve_attn_impl(device, args.attn)
    prof = resolve_training_profile(device, args.profile)
    hw = get_hardware_summary(device)
    bs_map = dict(prof["sft_bs_map"])
    gc_threshold = args.gc_threshold if args.gc_threshold > 0 else int(prof["sft_gc_threshold"])
    const_pad = bool(prof["constant_chunk_pad"])

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    print(
        f"=== Stage-2 v2 SFT (device={device} [{hw['name']}, {hw['mem_total_gb']} GB], "
        f"profile={prof['name']}, attn={attn_impl}, gc_thr={gc_threshold}, PyTorch {torch.__version__}, "
        f"epochs={args.epochs}, LoRA r={args.lora_r}/a={args.lora_alpha}, eff_batch={args.eff_batch}, "
        f"lr={args.peak_lr}->{args.min_lr}, lambda_kl={args.lambda_kl}) ===",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(str(args.base_dir))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1

    train_items = load_encoded_dataset(args.train_jsonl, tok, max_len=MAX_SEQ_LEN, kl_max_len=args.kl_max_len)
    val_items = load_encoded_dataset(args.val_jsonl, tok, max_len=MAX_SEQ_LEN, kl_max_len=args.kl_max_len)

    model = AutoModelForCausalLM.from_pretrained(
        str(args.base_dir),
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
    ).to(device)
    model.config.use_cache = False
    inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.05)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Pre-build deterministic epoch schedules so auto-resume aligns 100%
    epoch_schedules = [build_interleaved_batches(train_items, bs_map, rng) for _ in range(args.epochs)]
    flat_batches: List[Tuple[int, List[Dict[str, Any]], bool, bool]] = []
    for ep_i, sch in enumerate(epoch_schedules, start=1):
        for mb in sch:
            flat_batches.append((ep_i, mb[0], mb[1], mb[2]))

    total_steps = 0
    acc_c = 0
    for idx, (_, mb_items, _, _) in enumerate(flat_batches):
        acc_c += len(mb_items)
        if acc_c >= args.eff_batch or (idx + 1) == len(flat_batches):
            total_steps += 1
            acc_c = 0
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(5, int(0.05 * total_steps))
    min_lr_ratio = args.min_lr / args.peak_lr

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.peak_lr, betas=(0.9, 0.95), weight_decay=0.02)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    opt_step = 0
    start_bi = 0
    if args.resume_ckpt.is_file():
        st = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        load_lora_state_dict(model, st["lora"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        opt_step = int(st["opt_step"])
        start_bi = int(st["next_bi"])
        print(f"[Resume] Restored SFT step={opt_step}/{total_steps}, batch_idx={start_bi}/{len(flat_batches)}", flush=True)

    print(f"[Plan] {len(train_items)} convs x {args.epochs} ep -> {total_steps} steps (warmup={warmup_steps})", flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_convs = 0
    acc_new_ce, acc_new_n = 0.0, 0
    acc_an_ce, acc_an_n = 0.0, 0
    acc_kl, acc_kl_n = 0.0, 0
    step_toks = 0
    total_toks = 0
    peak_vram_gb = 0.0
    t0 = time.time()
    t_step = time.time()

    for bi in range(start_bi, len(flat_batches)):
        if opt_step >= total_steps:
            break
        ep_i, mb_items, is_kl, is_new = flat_batches[bi]
        B = len(mb_items)
        inp, mask, labels = collate_batch(mb_items, pad_id, device)
        sy = labels[:, 1:]
        valid = sy != -100
        if int(valid.sum().item()) == 0:
            del inp, mask, labels, sy, valid
            continue

        weight_frac = B / float(args.eff_batch)
        model.model.gradient_checkpointing = (int(inp.shape[1]) > gc_threshold)
        set_lora_enabled(model, True)
        h = model.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
        cur_h = h[:, :-1, :][valid]
        tgt = sy[valid]

        ref_h = None
        if is_kl and args.lambda_kl > 0.0:
            with torch.no_grad():
                set_lora_enabled(model, False)
                ref_full = model.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
                ref_h = ref_full[:, :-1, :][valid]
                set_lora_enabled(model, True)
                del ref_full

        ce_loss, kl_loss = fixed_chunk_ce_and_kl(
            model.lm_head, cur_h, tgt, ref_h, chunk_size=args.lm_head_chunk, constant_shape_pad=const_pad
        )
        loss_mb = ce_loss + (args.lambda_kl * kl_loss if kl_loss is not None else 0.0)
        (loss_mb * weight_frac).backward()

        ce_v = float(ce_loss.item())
        if is_new:
            acc_new_ce += ce_v
            acc_new_n += 1
        else:
            acc_an_ce += ce_v
            acc_an_n += 1
        if kl_loss is not None:
            acc_kl += float(kl_loss.item())
            acc_kl_n += 1

        accum_convs += B
        mb_toks = int(mask.sum().item())
        step_toks += mb_toks
        total_toks += mb_toks
        del h, cur_h, tgt, ref_h, loss_mb, ce_loss, kl_loss, inp, mask, labels, sy, valid

        is_last = (bi + 1) == len(flat_batches)
        if accum_convs >= args.eff_batch or is_last:
            if accum_convs > 0 and accum_convs != args.eff_batch:
                sc = float(args.eff_batch) / float(accum_convs)
                for p in trainable_params:
                    if p.grad is not None:
                        p.grad.mul_(sc)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            sync_device(device)
            peak_vram_gb = max(peak_vram_gb, get_mem_gb(device))

            dt_s = time.time() - t_step
            tps = step_toks / max(dt_s, 1e-3)
            if opt_step in (1, 2, 5, 10) or opt_step % 20 == 0 or is_last or opt_step == total_steps:
                ns = f"{acc_new_ce/acc_new_n:.4f}" if acc_new_n else "  -   "
                as_ = f"{acc_an_ce/acc_an_n:.4f}" if acc_an_n else "  -   "
                ks = f"{acc_kl/acc_kl_n:.4f}" if acc_kl_n else "  -   "
                print(
                    f"  sft E{ep_i} step {opt_step:4d}/{total_steps} | new_ce={ns} an_ce={as_} kl={ks} | "
                    f"lr={scheduler.get_last_lr()[0]:.2e} | {tps:,.0f} tok/s ({dt_s:.1f}s) | "
                    f"vram_peak={peak_vram_gb:.2f}G | elapsed={(time.time()-t0)/60:.1f}m",
                    flush=True,
                )

            if args.save_every > 0 and opt_step % args.save_every == 0 and opt_step < total_steps:
                args.resume_ckpt.parent.mkdir(parents=True, exist_ok=True)
                tmp = args.resume_ckpt.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "opt_step": opt_step,
                        "next_bi": bi + 1,
                        "lora": lora_state_dict(model),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                    },
                    tmp,
                )
                os.replace(tmp, args.resume_ckpt)
                print(f"  [RESUME SAVED] step={opt_step} -> {args.resume_ckpt}", flush=True)

            accum_convs = 0
            acc_new_ce = acc_an_ce = acc_kl = 0.0
            acc_new_n = acc_an_n = acc_kl_n = 0
            step_toks = 0
            t_step = time.time()

    train_sec = time.time() - t0
    args.lora_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_l = args.lora_out.with_suffix(".pt.tmp")
    torch.save(lora_state_dict(model), tmp_l)
    os.replace(tmp_l, args.lora_out)
    print(f"[Saved] LoRA -> {args.lora_out}", flush=True)

    val_loss = eval_val_loss(model, val_items, pad_id, device, args.lm_head_chunk)
    print(f"[Val Loss] {val_loss}", flush=True)

    del model, optimizer
    empty_device_cache(device)

    merge_rep = merge_and_verify_export(
        args.base_dir, args.lora_out, args.merged_out, args.merge_report_out, args.lora_r, args.lora_alpha, device, attn_impl=attn_impl
    )
    if args.resume_ckpt.is_file():
        args.resume_ckpt.unlink(missing_ok=True)

    metrics = {
        "stage": "Stage-2 v2 KL-Anchored LoRA SFT",
        "device": device,
        "hardware": hw,
        "profile": prof["name"],
        "attn_implementation": attn_impl,
        "base_model": str(args.base_dir),
        "train_convs": len(train_items),
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "tokens_processed": total_toks,
        "train_sec": round(train_sec, 1),
        "train_min": round(train_sec / 60.0, 2),
        "avg_tok_per_sec": round(total_toks / max(train_sec, 1e-3), 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "val_loss": val_loss,
        "merge_report": merge_rep,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
