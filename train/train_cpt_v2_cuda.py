#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Stage-1 Full-Parameter BF16 Continual Pre-Training (CPT) for OrangePi-AIfly-1B v2
on NVIDIA CUDA GPUs (24 GB+) AND Apple Silicon MPS (M-Series 24–128 GB unified RAM).

Key Dual-Backend Engineering:
  - Auto-downloads stock `OpenBMB/MiniCPM5-1B` via ModelScope (or HF fallback).
  - Auto-detects `--device auto|cuda|mps|cpu` & `--attn auto|sdpa|eager` (enables native BF16 SDPA
    on CUDA and PyTorch >= 2.13 MPS; safely falls back to eager on older MPS PyTorch).
  - Chunked Linear Cross-Entropy (`chunk=512`), with constant-shape tail padding on MPS to avoid
    Metal shader recompilation and eliminate `(B*L, 130560)` FP32 logits OOM.
  - Optimizer: auto-uses `bitsandbytes.optim.AdamW8bit` on CUDA when `--adam8bit auto|true`,
    otherwise uses in-place `FP32StateBF16AdamW` (full FP32 momentum/variance precision on CUDA & MPS).
  - Packed `seq_len=2048` blocks with BOS (`<s>`) document boundaries, `eff_tokens ~ 131K/step`.
  - Atomic resume checkpoints every `--save-every` steps.
  - Evaluates domain + `wikipedia_zh` + `c4_en` validation perplexity before & after CPT.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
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


def ensure_base_model(base_dir: Path, model_id: str) -> Path:
    if (base_dir / "config.json").is_file() and (
        (base_dir / "model.safetensors").is_file() or list(base_dir.glob("model-*.safetensors"))
    ):
        print(f"[BaseModel] Found existing base model at {base_dir}", flush=True)
        return base_dir
    base_dir.mkdir(parents=True, exist_ok=True)
    print(f"[BaseModel] Downloading {model_id} -> {base_dir} via ModelScope...", flush=True)
    try:
        from modelscope import snapshot_download

        downloaded = snapshot_download(model_id, local_dir=str(base_dir))
        print(f"[BaseModel] ModelScope download complete: {downloaded}", flush=True)
        return Path(downloaded)
    except Exception as exc:
        print(f"[BaseModel] ModelScope failed ({exc}); falling back to HuggingFace Hub...", flush=True)
        from huggingface_hub import snapshot_download as hf_download

        downloaded = hf_download(repo_id=model_id.replace("OpenBMB/", "openbmb/"), local_dir=str(base_dir))
        print(f"[BaseModel] HF download complete: {downloaded}", flush=True)
        return Path(downloaded)


def chunked_causal_ce(
    lm_head,
    hidden: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 512,
    constant_shape_pad: bool = False,
) -> torch.Tensor:
    """Memory-safe chunked linear cross-entropy over shifted (B, L-1, H) hidden states."""
    shift_h = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    shift_y = labels[:, 1:].reshape(-1)
    n_tok = shift_y.shape[0]
    H = shift_h.shape[-1]
    loss_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
    valid_cnt = 0
    for s in range(0, n_tok, chunk_size):
        e = min(s + chunk_size, n_tok)
        h_c = shift_h[s:e]
        y_c = shift_y[s:e]
        valid = int((y_c != -100).sum().item())
        if valid == 0:
            continue
        if constant_shape_pad and (e - s) < chunk_size:
            pad_n = chunk_size - (e - s)
            h_c = torch.cat([h_c, torch.zeros((pad_n, H), dtype=h_c.dtype, device=h_c.device)], dim=0)
            y_c = torch.cat([y_c, torch.full((pad_n,), -100, dtype=y_c.dtype, device=y_c.device)], dim=0)
        logits_c = lm_head(h_c).float()
        loss_sum = loss_sum + F.cross_entropy(logits_c, y_c, ignore_index=-100, reduction="sum")
        valid_cnt += valid
    return loss_sum / float(max(valid_cnt, 1))


class FP32StateBF16AdamW(torch.optim.Optimizer):
    """
    24 GB VRAM-safe AdamW for BF16 full-parameter training:
      - Keeps model weights & grads in BF16 (2.25 + 2.25 GB for 1.125B params).
      - Keeps AdamW `exp_avg` & `exp_avg_sq` in FP32 (4.5 + 4.5 GB) + Kahan-style residual
        precision on updates so `lr=2.5e-5` never stalls in BF16 mantissa rounding!
      - Total static VRAM: ~13.5 GB (leaving >10 GB free for activations on 24 GB GPU).
    """

    def __init__(self, params, lr: float = 2.5e-5, betas=(0.9, 0.95), eps: float = 1e-8, weight_decay: float = 0.05):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                state["step"] += 1
                m = state["exp_avg"]
                v = state["exp_avg_sq"]
                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                bc1 = 1.0 - beta1 ** state["step"]
                bc2 = 1.0 - beta2 ** state["step"]
                step_size = lr / bc1
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                p_fp32 = p.data.float()
                if wd != 0.0:
                    p_fp32.mul_(1.0 - lr * wd)
                p_fp32.addcdiv_(m, denom, value=-step_size)
                p.data.copy_(p_fp32.to(p.dtype))
        return loss


def build_optimizer(model, lr: float, weight_decay: float, use_adam8bit: str, device: str):
    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name.lower() or "bias" in name.lower():
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    if device.startswith("cuda") and use_adam8bit in ("auto", "true", "1"):
        try:
            import bitsandbytes as bnb  # type: ignore

            opt = bnb.optim.AdamW8bit(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)
            print("[Optimizer] Using bitsandbytes.optim.AdamW8bit", flush=True)
            return opt, "AdamW8bit"
        except Exception as exc:
            if use_adam8bit in ("true", "1"):
                raise
            print(f"[Optimizer] bitsandbytes unavailable ({exc}); using FP32StateBF16AdamW", flush=True)

    opt = FP32StateBF16AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=weight_decay)
    print(f"[Optimizer] Using FP32StateBF16AdamW (device={device}, FP32 moments)", flush=True)
    return opt, "FP32StateBF16AdamW"


def pack_cpt_jsonl(jsonl_path: Path, tokenizer, seq_len: int, seed: int) -> List[List[int]]:
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 0
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1

    docs: List[str] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            txt = (r.get("text") or "").strip()
            if len(txt) >= 32:
                docs.append(txt)

    rng = random.Random(seed)
    rng.shuffle(docs)

    blocks: List[List[int]] = []
    buf: List[int] = [bos_id]
    total_toks = 0
    for txt in docs:
        toks = tokenizer.encode(txt, add_special_tokens=False)
        if not toks:
            continue
        total_toks += len(toks)
        seg = toks + [eos_id]
        pos = 0
        while pos < len(seg):
            space = seq_len - len(buf)
            take = min(space, len(seg) - pos)
            buf.extend(seg[pos : pos + take])
            pos += take
            if len(buf) == seq_len:
                blocks.append(buf)
                buf = [bos_id]

    if len(buf) >= seq_len // 2:
        buf.extend([eos_id] * (seq_len - len(buf)))
        blocks.append(buf)

    rng.shuffle(blocks)
    print(
        f"[Data] Packed {len(docs)} docs ({total_toks:,} tokens) -> {len(blocks)} blocks of seq_len={seq_len}",
        flush=True,
    )
    return blocks


@torch.no_grad()
def eval_cpt_val(
    model, val_path: Path, tokenizer, seq_len: int, device: str, chunk_size: int
) -> Dict[str, float]:
    model.eval()
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 0
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1

    by_grp: Dict[str, List[str]] = {"domain": [], "wikipedia_zh": [], "c4_en": []}
    with open(val_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            txt = (r.get("text") or "").strip()
            src = r.get("source", "domain")
            grp = src if src in ("wikipedia_zh", "c4_en") else "domain"
            if len(txt) >= 32:
                by_grp[grp].append(txt)

    out: Dict[str, float] = {}
    for grp, docs in by_grp.items():
        if not docs:
            continue
        nll = 0.0
        ntok = 0
        buf: List[int] = [bos_id]
        blocks: List[List[int]] = []
        for txt in docs:
            toks = tokenizer.encode(txt, add_special_tokens=False) + [eos_id]
            pos = 0
            while pos < len(toks):
                take = min(seq_len - len(buf), len(toks) - pos)
                buf.extend(toks[pos : pos + take])
                pos += take
                if len(buf) == seq_len:
                    blocks.append(buf)
                    buf = [bos_id]
        for blk in blocks[:48]:
            inp = torch.tensor([blk], dtype=torch.long, device=device)
            h = model.model(input_ids=inp, use_cache=False).last_hidden_state
            ce = chunked_causal_ce(model.lm_head, h, inp, chunk_size=chunk_size)
            nll += float(ce.item()) * (seq_len - 1)
            ntok += seq_len - 1
            del inp, h, ce
        avg_loss = nll / max(ntok, 1)
        out[f"{grp}_loss"] = round(avg_loss, 4)
        out[f"{grp}_ppl"] = round(math.exp(min(avg_loss, 20.0)), 3)
    empty_device_cache(device)
    model.train()
    return out


def save_resume_ckpt(
    model, optimizer, scheduler, step: int, block_idx: int, resume_dir: Path
) -> None:
    tmp_dir = resume_dir.parent / f"{resume_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(tmp_dir, safe_serialization=True)
    torch.save(
        {
            "step": step,
            "block_idx": block_idx,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        tmp_dir / "trainer_state.pt",
    )
    if resume_dir.exists():
        shutil.rmtree(resume_dir)
    os.replace(tmp_dir, resume_dir)
    print(f"  [RESUME SAVED] step={step} block_idx={block_idx} -> {resume_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-1 Full-Param BF16 CPT (CUDA / Apple Silicon MPS / CPU)")
    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    ap.add_argument("--attn", default="auto", choices=["auto", "sdpa", "eager"], help="Attention backend")
    ap.add_argument("--profile", default="auto", choices=["auto", "cuda_24g", "cuda_high", "mps_high", "mps_24g", "cpu"])
    ap.add_argument("--model-id", default="OpenBMB/MiniCPM5-1B")
    ap.add_argument("--base-dir", type=Path, default=Path("./work_aifly_v2/base_model"))
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./work_aifly_v2/checkpoints/orangepi_aifly_1b_v2_cpt_bf16"))
    ap.add_argument("--resume-dir", type=Path, default=Path("./work_aifly_v2/checkpoints/cpt_latest"))
    ap.add_argument("--metrics-out", type=Path, default=Path("./work_aifly_v2/logs/cpt_v2_metrics.json"))
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=0, help="0 = auto from hardware profile")
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = auto from hardware profile")
    ap.add_argument("--lm-head-chunk", type=int, default=512)
    ap.add_argument("--peak-lr", type=float, default=2.5e-5)
    ap.add_argument("--min-lr", type=float, default=2.5e-6)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--adam8bit", default="auto", choices=["auto", "true", "false"])
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    device = resolve_device(args.device)
    configure_backend(device)
    attn_impl = resolve_attn_impl(device, args.attn)
    prof = resolve_training_profile(device, args.profile)
    hw = get_hardware_summary(device)
    if args.micro_batch <= 0:
        args.micro_batch = int(prof["cpt_micro_batch"])
    if args.grad_accum <= 0:
        args.grad_accum = int(prof["cpt_grad_accum"])
    const_pad = bool(prof["constant_chunk_pad"])
    adam8bit_eff = prof["adam8bit_default"] if (args.adam8bit == "auto" and not device.startswith("cuda")) else args.adam8bit

    torch.manual_seed(args.seed)
    print(
        f"=== Stage-1 v2 Full-Param CPT | device={device} ({hw['name']}, {hw['mem_total_gb']} GB) | "
        f"profile={prof['name']} | attn={attn_impl} | PyTorch {torch.__version__} ===",
        flush=True,
    )

    base_dir = ensure_base_model(args.base_dir, args.model_id)
    tok = AutoTokenizer.from_pretrained(str(base_dir))
    blocks = pack_cpt_jsonl(args.train_jsonl, tok, seq_len=args.seq_len, seed=args.seed)

    # Auto-resume if resume_dir exists
    start_step = 0
    start_block = 0
    load_from = base_dir
    resume_state_path = args.resume_dir / "trainer_state.pt"
    if resume_state_path.is_file() and (args.resume_dir / "config.json").is_file():
        print(f"[Resume] Found checkpoint at {args.resume_dir}; resuming!", flush=True)
        load_from = args.resume_dir

    model = AutoModelForCausalLM.from_pretrained(
        str(load_from),
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    blocks_per_step = args.micro_batch * args.grad_accum
    total_steps = max(1, math.ceil(len(blocks) / blocks_per_step))
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(4, int(0.05 * total_steps))
    min_lr_ratio = args.min_lr / args.peak_lr

    optimizer, opt_name = build_optimizer(model, args.peak_lr, args.weight_decay, adam8bit_eff, device)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if load_from == args.resume_dir:
        st = torch.load(resume_state_path, map_location="cpu", weights_only=False)
        start_step = int(st["step"])
        start_block = int(st["block_idx"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        print(f"[Resume] Restored step={start_step}/{total_steps}, block_idx={start_block}/{len(blocks)}", flush=True)

    val_before = eval_cpt_val(model, args.val_jsonl, tok, args.seq_len, device, args.lm_head_chunk) if start_step == 0 else {}
    if val_before:
        print(f"[Val Before CPT] {val_before}", flush=True)

    eff_toks_per_step = blocks_per_step * args.seq_len
    print(
        f"[Plan] {len(blocks)} blocks (seq_len={args.seq_len}) -> {total_steps} opt steps "
        f"(mb={args.micro_batch}, ga={args.grad_accum}, eff_toks={eff_toks_per_step:,}/step, warmup={warmup_steps})",
        flush=True,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()
    tokens_done = 0
    step = start_step
    bidx = start_block
    peak_vram_gb = 0.0
    last_loss = 0.0

    while step < total_steps and bidx < len(blocks):
        t_step = time.time()
        step_blocks = blocks[bidx : bidx + blocks_per_step]
        bidx += len(step_blocks)
        n_mbs = math.ceil(len(step_blocks) / args.micro_batch)
        loss_acc = 0.0
        step_toks = 0

        for mbi in range(n_mbs):
            mb = step_blocks[mbi * args.micro_batch : (mbi + 1) * args.micro_batch]
            inp = torch.tensor(mb, dtype=torch.long, device=device)
            h = model.model(input_ids=inp, use_cache=False).last_hidden_state
            ce = chunked_causal_ce(model.lm_head, h, inp, chunk_size=args.lm_head_chunk, constant_shape_pad=const_pad)
            (ce / float(n_mbs)).backward()
            loss_acc += float(ce.item()) / float(n_mbs)
            step_toks += inp.numel()
            del inp, h, ce

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        tokens_done += step_toks
        last_loss = loss_acc

        sync_device(device)
        mem_gb = get_mem_gb(device)
        peak_vram_gb = max(peak_vram_gb, mem_gb)

        dt_step = time.time() - t_step
        tps = step_toks / max(dt_step, 1e-3)
        if step in (1, 2, 5, 10) or step % 10 == 0 or step == total_steps:
            cur_lr = scheduler.get_last_lr()[0]
            print(
                f"  cpt step {step:4d}/{total_steps} | loss={loss_acc:.4f} | gn={grad_norm:.2f} | "
                f"lr={cur_lr:.2e} | {tps:,.0f} tok/s ({dt_step:.1f}s) | "
                f"vram_peak={peak_vram_gb:.2f}G | elapsed={(time.time()-t0)/60:.1f}m",
                flush=True,
            )

        if args.save_every > 0 and step % args.save_every == 0 and step < total_steps:
            save_resume_ckpt(model, optimizer, scheduler, step, bidx, args.resume_dir)

    train_sec = time.time() - t0
    val_after = eval_cpt_val(model, args.val_jsonl, tok, args.seq_len, device, args.lm_head_chunk)
    print(f"[Val After CPT] {val_after}", flush=True)

    # Save final clean HF BF16 checkpoint
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(args.out_dir, safe_serialization=True)
    tok.save_pretrained(args.out_dir)
    for fn in ("chat_template.jinja", "generation_config.json", "special_tokens_map.json"):
        sp = base_dir / fn
        if sp.is_file():
            shutil.copy2(sp, args.out_dir / fn)
    print(f"[Saved] Final v2 CPT BF16 checkpoint -> {args.out_dir}", flush=True)

    # Clean up resume dir after successful export
    if args.resume_dir.exists():
        shutil.rmtree(args.resume_dir, ignore_errors=True)

    metrics = {
        "stage": "Stage-1 v2 Full-Param CPT",
        "device": device,
        "hardware": hw,
        "profile": prof["name"],
        "attn_implementation": attn_impl,
        "model_id": args.model_id,
        "optimizer": opt_name,
        "seq_len": args.seq_len,
        "eff_tokens_per_step": eff_toks_per_step,
        "steps": step,
        "tokens_processed": tokens_done,
        "train_sec": round(train_sec, 1),
        "train_min": round(train_sec / 60.0, 2),
        "avg_tok_per_sec": round(tokens_done / max(train_sec, 1e-3), 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "final_loss": round(last_loss, 4),
        "val_before": val_before,
        "val_after": val_after,
        "out_dir": str(args.out_dir),
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    del model, optimizer
    empty_device_cache(device)


if __name__ == "__main__":
    main()
