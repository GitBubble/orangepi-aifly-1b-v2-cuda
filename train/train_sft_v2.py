#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Platform-neutral entrypoint for Stage-2 KL-Anchored LoRA SFT (CUDA / Apple MPS / CPU)."""
from train_sft_v2_cuda import main

if __name__ == "__main__":
    main()
