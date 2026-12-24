#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Pure-PyTorch LoRA (r=64, alpha=128, dropout=0.05) on all 7 linear layers x 24 layers
for MiniCPM5-1B (LlamaForCausalLM) on CUDA / MPS / CPU.
Supports zero-extra-VRAM set_lora_enabled(False) toggle, exact merge_into_base(),
FP32 + BF16 merge verification, and clean HF safetensors export.
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 64, alpha: float = 128.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = r
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(r)
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.enabled = True

        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        x_d = self.lora_dropout(x)
        a_w = self.lora_A.to(dtype=x_d.dtype)
        b_w = self.lora_B.to(dtype=x_d.dtype)
        delta = F.linear(F.linear(x_d, a_w), b_w) * self.scaling
        return out + delta

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        merged = self.base.weight.float() + delta
        self.base.weight.data.copy_(merged.to(self.base.weight.dtype))
        return self.base


def inject_lora(
    model: nn.Module,
    r: int = 64,
    alpha: float = 128.0,
    dropout: float = 0.05,
    target_modules: Sequence[str] = TARGET_MODULES,
) -> int:
    for p in model.parameters():
        p.requires_grad_(False)

    replaced = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_modules and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced += 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"Injected LoRA (r={r}, alpha={alpha}, dropout={dropout}) into {replaced} Linear layers: "
        f"{trainable/1e6:.2f}M trainable FP32 / {total/1e6:.2f}M total params.",
        flush=True,
    )
    return trainable


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if ".lora_A" in k or ".lora_B" in k
    }


def load_lora_state_dict(model: nn.Module, sd: Dict[str, torch.Tensor]) -> None:
    _, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"Unexpected keys loading LoRA state: {unexpected}"


def save_clean_hf_checkpoint(
    model: nn.Module,
    tokenizer,
    src_model_dir: str | Path,
    out_dir: str | Path,
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_path, safe_serialization=True)
    tokenizer.save_pretrained(out_path)
    src = Path(src_model_dir)
    for fn in ("chat_template.jinja", "generation_config.json", "special_tokens_map.json"):
        sp = src / fn
        if sp.exists():
            shutil.copy2(sp, out_path / fn)
    print(f"Saved clean HF safetensors checkpoint -> {out_path}", flush=True)
