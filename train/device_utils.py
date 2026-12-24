#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unified CUDA / Apple Silicon MPS / CPU device, memory, attention & profile utilities.

Shared by Stage-1 CPT, Stage-2 KL-Anchored LoRA SFT, and all 4 evaluation gates so the
entire OrangePi-AIfly-1B v2.1 pipeline runs seamlessly on:
  - NVIDIA CUDA GPUs (24 GB+ ModelScope / local workstation)
  - Apple Silicon MPS (M-Series 24 GB–128 GB unified memory, e.g. M5 Max)
  - CPU fallback (for debugging / unit tests)
"""
from __future__ import annotations

import gc
import os
import platform
import re
import subprocess
from typing import Any, Dict, Tuple

import torch


def parse_torch_version() -> Tuple[int, int]:
    m = re.match(r"(\d+)\.(\d+)", str(torch.__version__))
    if not m:
        return (2, 0)
    return int(m.group(1)), int(m.group(2))


def resolve_device(requested: str = "auto") -> str:
    req = (requested or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but torch.cuda.is_available() is False.")
        return req
    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Requested --device mps, but torch.backends.mps.is_available() is False.")
        return "mps"
    if req == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device '{requested}'. Expected auto|cuda|mps|cpu.")


def resolve_attn_impl(device: str, requested: str = "auto") -> str:
    """Pick optimal attention backend with PyTorch MPS BF16 SDPA version guard.

    - CUDA: always `sdpa`.
    - Apple MPS: `sdpa` on PyTorch >= 2.13 (verified cos >= 0.999 vs CPU FP32 across L=64..6144),
      automatic safe fallback to `eager` on PyTorch < 2.13 (avoids 2.12.x MPS BF16 GQA bug).
    - CPU: `eager`.
    """
    req = (requested or "auto").strip().lower()
    if req in ("sdpa", "eager", "flash_attention_2"):
        return req
    if device.startswith("cuda"):
        return "sdpa"
    if device == "mps":
        return "sdpa" if parse_torch_version() >= (2, 13) else "eager"
    return "eager"


def get_system_ram_gb() -> float:
    try:
        if platform.system() == "Darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            return int(out) / (1024**3)
        if os.path.isfile("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.startswith("MemTotal:"):
                        return int(ln.split()[1]) / (1024**2)
    except Exception:
        pass
    return 16.0


def get_hardware_summary(device: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "device": device,
        "torch_version": torch.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = int(device.split(":")[1]) if ":" in device else 0
        props = torch.cuda.get_device_properties(idx)
        info["name"] = props.name
        info["mem_total_gb"] = round(props.total_memory / 1e9, 1)
        info["cuda_version"] = torch.version.cuda
    elif device == "mps":
        chip = "Apple Silicon"
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3).strip()
        except Exception:
            pass
        info["name"] = f"{chip} (Metal MPS)"
        info["mem_total_gb"] = round(get_system_ram_gb(), 1)
    else:
        info["name"] = platform.processor() or "CPU"
        info["mem_total_gb"] = round(get_system_ram_gb(), 1)
    return info


def configure_backend(device: str) -> None:
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif device == "mps":
        # Allow PyTorch MPS to use unified memory cleanly without premature 60% OOM cap when user didn't override
        os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")


def sync_device(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def empty_device_cache(device: str) -> None:
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
        torch.mps.empty_cache()


def get_mem_gb(device: str) -> float:
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e9
    if device == "mps" and hasattr(torch, "mps"):
        try:
            return torch.mps.driver_allocated_memory() / (1024**3)
        except Exception:
            return torch.mps.current_allocated_memory() / (1024**3)
    return 0.0


def resolve_training_profile(device: str, requested: str = "auto") -> Dict[str, Any]:
    """Select memory & throughput profile for CUDA 24G / CUDA 40G+ / MPS 64G+ / MPS 24-48G / CPU."""
    profiles: Dict[str, Dict[str, Any]] = {
        "cuda_24g": {
            "name": "cuda_24g",
            "cpt_micro_batch": 2,
            "cpt_grad_accum": 32,
            "sft_bs_map": {512: 8, 1024: 4, 2048: 2, 3072: 2, 4608: 1, 6144: 1},
            "sft_gc_threshold": 2048,
            "constant_chunk_pad": False,
            "adam8bit_default": "auto",
        },
        "cuda_high": {
            "name": "cuda_high",
            "cpt_micro_batch": 4,
            "cpt_grad_accum": 16,
            "sft_bs_map": {512: 16, 1024: 8, 2048: 4, 3072: 4, 4608: 2, 6144: 1},
            "sft_gc_threshold": 4608,
            "constant_chunk_pad": False,
            "adam8bit_default": "false",
        },
        "mps_high": {
            "name": "mps_high",
            "cpt_micro_batch": 4,
            "cpt_grad_accum": 16,
            "sft_bs_map": {512: 16, 1024: 8, 2048: 4, 3072: 4, 4608: 2, 6144: 1},
            "sft_gc_threshold": 4608,
            "constant_chunk_pad": True,  # Avoids Metal shader recompilation on tail chunks
            "adam8bit_default": "false",
        },
        "mps_24g": {
            "name": "mps_24g",
            "cpt_micro_batch": 2,
            "cpt_grad_accum": 32,
            "sft_bs_map": {512: 8, 1024: 4, 2048: 2, 3072: 1, 4608: 1, 6144: 1},
            "sft_gc_threshold": 2048,
            "constant_chunk_pad": True,
            "adam8bit_default": "false",
        },
        "cpu": {
            "name": "cpu",
            "cpt_micro_batch": 1,
            "cpt_grad_accum": 64,
            "sft_bs_map": {512: 2, 1024: 1, 2048: 1, 3072: 1, 4608: 1, 6144: 1},
            "sft_gc_threshold": 1024,
            "constant_chunk_pad": False,
            "adam8bit_default": "false",
        },
    }

    req = (requested or "auto").strip().lower()
    if req != "auto":
        if req not in profiles:
            raise ValueError(f"Unknown --profile '{requested}'. Valid: auto|{'|'.join(profiles)}")
        return dict(profiles[req])

    hw = get_hardware_summary(device)
    mem_gb = float(hw.get("mem_total_gb", 24.0))
    if device.startswith("cuda"):
        return dict(profiles["cuda_high" if mem_gb >= 44.0 else "cuda_24g"])
    if device == "mps":
        return dict(profiles["mps_high" if mem_gb >= 64.0 else "mps_24g"])
    return dict(profiles["cpu"])
