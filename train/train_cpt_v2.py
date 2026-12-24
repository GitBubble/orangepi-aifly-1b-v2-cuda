#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Platform-neutral entrypoint for Stage-1 Full-Param BF16 CPT (CUDA / Apple MPS / CPU)."""
from train_cpt_v2_cuda import main

if __name__ == "__main__":
    main()
