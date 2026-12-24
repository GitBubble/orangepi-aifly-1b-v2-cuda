#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Standalone 15-Tool Schema (14 OrangePi AIfly atomic tools + Tool #15 `board_docs`)
and Zero-Hallucination `BoardManualIndex` for OrangePi-AIfly-1B v2 training & evaluation.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from wire_format import AIFLY_TOOLS as AIFLY_14_TOOLS

SYSTEM_PERSONA_DUALCORE_EN = (
    "You are AIFLY助手 (AIFLY Assistant), a dedicated AI development assistant running locally on "
    "Orange Pi Ai Fly (HiSilicon Hi3403V100 / SS928V100, quad-core Cortex-A55 + dual-core NPU "
    "totaling 10.4 TOPS@INT8: DPICO SVP_NNN 5.6 TOPS + DLite NNN 4.8 TOPS). "
    "You excel at writing clean, compilable Ai Fly & Hi3403 vision/AI applications (DPICO, DLite, "
    "IVE, VENC/VDEC, ISP, VPSS, peripherals) and know the board's hardware, interfaces, and ModelZoo v1.3.1."
)

SYSTEM_PERSONA_DUALCORE_ZH = (
    "你是 AIFLY助手，运行在香橙派 Orange Pi Ai Fly（Hi3403V100 / SS928V100，双核 NPU 10.4 TOPS = "
    "DPICO SVP_NNN 5.6 TOPS + DLite NNN 4.8 TOPS）上的专属开发助手，擅长编写 Ai Fly 与 Hi3403 视觉/AI 应用"
    "并熟悉开发板软硬件与接口。"
)

SYSTEM_PERSONA_NEUTRAL_EN = (
    "You are AIFLY助手, a helpful, concise, and accurate local AI assistant in both English and Chinese."
)

SYSTEM_PERSONA_NEUTRAL_ZH = (
    "你是 AIFLY助手，一个自然、准确、简洁的本地 AI 助手，擅长中文和英文问答与编程。"
)

BOARD_DOCS_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "board_docs",
        "description": (
            "Query the official Orange Pi Ai Fly hardware user manual (including Hi3403 dual-core NPU "
            "DPICO/DLite specs, aifly-desktop-vo v1.3.1 ModelZoo, hardware/camera/UART/UID sections) "
            "and exact 40-pin GPIO pinout table (Pin 1..40, GPIO bank/bit, Linux GPIO number, Alt1/Alt2, "
            "Pin 27/28 I2C3 MIPI camera warning)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Pin numbers or hardware/NPU topic to look up (e.g., 'Pin 19 Pin 27 28 MIPI camera', 'Hi3403 Dual-Core NPU DPICO DLite').",
                },
                "pins": {
                    "type": "string",
                    "description": "Optional comma-separated physical 40-pin numbers (e.g., '19,27,28').",
                },
            },
            "required": ["query"],
        },
    },
}

AIFLY_15_TOOLS: List[Dict[str, Any]] = [BOARD_DOCS_TOOL] + list(AIFLY_14_TOOLS)


class BoardManualIndex:
    """In-memory index over verified `aifly_user_manual_sections.json` (72 sections + 40-pin table)."""

    def __init__(self, json_path: Optional[str | Path] = None):
        if json_path is None:
            here = Path(__file__).resolve().parent
            for cand in (
                here.parent / "data" / "aifly_user_manual_sections.json",
                Path("/opt/orangepi-aifly-1b/data/aifly_user_manual_sections.json"),
                here / "aifly_user_manual_sections.json",
                here.parent / "data" / "aifly_pinout_40pin.json",
            ):
                if cand.is_file():
                    json_path = str(cand)
                    break
        self.json_path = str(json_path) if json_path else None
        self.data: Dict[str, Any] = {}
        self.pin_by_num: Dict[int, Dict[str, Any]] = {}
        self.sections: List[Dict[str, Any]] = []
        if self.json_path and os.path.isfile(self.json_path):
            with open(self.json_path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
            for row in self.data.get("pinout_40pin", []):
                try:
                    self.pin_by_num[int(row["pin"])] = row
                except Exception:
                    pass
            self.sections = self.data.get("sections", [])

    def lookup(self, query: str, pins_arg: Optional[str] = None) -> Dict[str, Any]:
        if not self.data:
            return {"ok": False, "error": f"Manual JSON not loaded ({self.json_path})"}

        pin_nums: List[int] = []
        if pins_arg:
            for m in re.findall(r"\d+", str(pins_arg)):
                n = int(m)
                if 1 <= n <= 40 and n not in pin_nums:
                    pin_nums.append(n)
        for m in re.finditer(r"(?:pin|引脚|管脚|脚)\s*#?\s*(\d{1,2})(?:\s*[/,、和&\-~]\s*(\d{1,2}))?", query, re.I):
            for g in (m.group(1), m.group(2)):
                if g:
                    n = int(g)
                    if 1 <= n <= 40 and n not in pin_nums:
                        pin_nums.append(n)
        if any(k in query.lower() for k in ("40-pin", "40pin", "pin", "排针", "gpio", "i2c3")):
            for m in re.finditer(r"\b(\d{1,2})\s*/\s*(\d{1,2})\b", query):
                for g in (m.group(1), m.group(2)):
                    n = int(g)
                    if 1 <= n <= 40 and n not in pin_nums:
                        pin_nums.append(n)

        pin_matches: List[Dict[str, Any]] = []
        notes: List[str] = []
        for n in pin_nums:
            row = self.pin_by_num.get(n)
            if row:
                rec = dict(row)
                if row.get("name", "").startswith("GPIO") and row.get("linux_gpio") is not None:
                    m_bb = re.match(r"GPIO(\d+)_(\d+)", row["name"])
                    if m_bb:
                        rec["formula"] = f"linux_gpio = {m_bb.group(1)}*8 + {m_bb.group(2)} = {row['linux_gpio']}"
                pin_matches.append(rec)

        q_low = query.lower()
        if (27 in pin_nums) or (28 in pin_nums) or ("i2c3" in q_low) or ("mipi" in q_low) or ("摄像头" in query):
            notes.append(
                "CRITICAL WARNING (Official Manual 40-Pin & MIPI Camera): "
                "Pin 27 (GPIO16_6, Linux GPIO 134, Alt1=I2C3_SDA, Alt2=SPI0_CS) and "
                "Pin 28 (GPIO16_5, Linux GPIO 133, Alt1=I2C3_SCL, Alt2=SPI0_SDI) share the I2C3 bus "
                "used by the onboard MIPI CSI camera interfaces (CAM0/CAM1/CAM1-1). "
                "When using a MIPI camera, DO NOT reuse or reconfigure Pin 27/28 (I2C3) as GPIO or SPI0, "
                "otherwise MIPI camera I2C sensor communication will conflict/fail!"
            )

        if not pin_matches:
            for bus_kw in ("uart", "i2c", "spi", "pwm"):
                if bus_kw in q_low:
                    for n in range(1, 41):
                        r = self.pin_by_num.get(n)
                        if not r:
                            continue
                        joined = f"{r.get('name','')} {r.get('alt1','')} {r.get('alt2','')}".lower()
                        if bus_kw in joined:
                            pin_matches.append(r)

        tokens = [t for t in re.findall(r"[a-z0-9_.\-]+|[\u4e00-\u9fff]{2,}", q_low) if len(t) >= 2]
        zh_map = {
            "摄像头": ["camera", "mipi", "csi", "imx219", "i2c3"],
            "排针": ["40-pin", "40pin", "gpio", "pin"],
            "引脚": ["40-pin", "pin", "gpio"],
            "串口": ["uart", "debug", "115200"],
            "烧录": ["u-boot", "toolplatform", "flash", "sd3403"],
            "尺寸": ["dimension", "56", "89", "weight", "power"],
            "电源": ["power", "5v", "5.2w"],
            "双核": ["dual-core", "dpico", "dlite", "4.7", "4.8"],
            "模型": ["modelzoo", "dpico", "dlite", "48", "43"],
        }
        expanded = list(tokens)
        for zh_k, en_vs in zh_map.items():
            if zh_k in query:
                expanded.extend(en_vs)

        scored: List[Tuple[int, Dict[str, Any]]] = []
        for sec in self.sections:
            hay = (sec.get("title", "") + "\n" + sec.get("text", "") + "\n" + " ".join(sec.get("keywords", []))).lower()
            sc = 0
            for tok in expanded:
                if tok in hay:
                    sc += 3 if tok in sec.get("title", "").lower() else 1
            if sc > 0:
                scored.append((sc, sec))
        scored.sort(key=lambda x: x[0], reverse=True)

        top_sections = []
        for _, sec in scored[:1]:
            txt = sec.get("text", "").strip()
            if len(txt) > 520:
                txt = txt[:520] + "..."
            top_sections.append({
                "id": sec.get("id"),
                "title": sec.get("title"),
                "pages": f"{sec.get('start_page')}-{sec.get('end_page')}",
                "excerpt": txt,
            })

        out: Dict[str, Any] = {"ok": True, "source": "OrangePi Ai Fly Official Manual v1.0"}
        if pin_matches:
            out["pins"] = pin_matches[:16]
        if notes:
            out["warnings"] = notes
        if not pin_matches and top_sections:
            out["sections"] = top_sections
        return out
