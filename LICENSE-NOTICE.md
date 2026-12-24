# Dual Licensing & Content Boundary Notice

| Path | License (SPDX) | Full Text | Scope |
| :--- | :--- | :--- | :--- |
| `eval/svp_include/*.h` | `Apache-2.0` | [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) | Official HiSilicon SVP_ACL C API headers (`Copyright (c) 2025 HiSilicon (Shanghai) Technologies Co., Ltd.`). |
| `eval/include/*.h` | `Apache-2.0` | [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) | Clean-room Hi3403V100 MPP/ACL syntax-check stub headers. |
| `train/`, `scripts/`, `eval/*.py`, `*.sh`, `README.md` | `MIT` | [`LICENSES/MIT.txt`](LICENSES/MIT.txt) | Dual-platform (CUDA / Apple MPS) training, evaluation, and data-prep scripts. |

## Third-Party Assets Not Redistributed Here
- **Base Model (`OpenBMB/MiniCPM5-1B`)**: Downloaded locally at runtime; governed by its upstream OpenBMB license.
- **Orange Pi AIFLY Official User Manual PDF**: Full manual prose is **not redistributed** in this repository to respect Shenzhen Xunlong Software Co., Ltd. copyright. Only factual 40-pin hardware electrical/GPIO interface mappings are stored in [`data/aifly_pinout_40pin.json`](data/aifly_pinout_40pin.json). To generate the full local section index (`data/aifly_user_manual_sections.json`, gitignored), download the official Orange Pi AIFLY User Manual PDF yourself and run:
  ```bash
  python3 scripts/extract_user_manual_sections.py --pdf /path/to/OrangePi_AIFLY_hi3403_User_Manual_v1.0.pdf
  ```
