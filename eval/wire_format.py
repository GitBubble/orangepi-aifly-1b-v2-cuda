#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Exact MiniCPM5-1B wire format, 14 atomic OrangePi-AIfly-1B tools,
XML+CDATA tool-call parser, and normalized 6-gram zero-leakage utilities.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SYSTEM_PERSONA = (
    "You are OrangePi-AIfly-1B, an AI engineering and everyday assistant running locally on "
    "Orange Pi Ai Fly (HiSilicon Hi3403 / SS928V100, quad-core Cortex-A55 + 10.4 TOPS SVP_NNN NPU). "
    "Be helpful, concise, accurate, and natural in both Chinese and English."
)

SYSTEM_PERSONA_ZH = (
    "你是 OrangePi-AIfly-1B，运行在香橙派 Orange Pi Ai Fly（海思 Hi3403 / SS928V100，四核 Cortex-A55 + 10.4 TOPS SVP_NNN NPU）"
    "开发板上的本地 AI 助手。请用自然、准确、简洁的中文或英文回答用户问题，并在确实需要操作板端工具时按规范调用工具。"
)

AIFLY_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "board_status",
            "description": "Query Orange Pi Ai Fly board telemetry including CPU/NPU temperature, load, DDR/MMZ memory usage, kernel version, and uptime.",
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "enum": ["all", "thermal", "memory", "mmz", "cpu", "uptime"],
                        "description": "Telemetry section to inspect (default: all).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "npu_run_model",
            "description": "Run inference, benchmark latency, or inspect metadata of a compiled Hi3403 SVP_NNN .om model via svp_acl.",
            "parameters": {
                "type": "object",
                "properties": {
                    "om_path": {"type": "string", "description": "Path to the .om model file on the board."},
                    "input_path": {"type": "string", "description": "Optional path to input image/tensor file."},
                    "mode": {
                        "type": "string",
                        "enum": ["infer", "benchmark", "inspect"],
                        "description": "Execution mode (default: infer).",
                    },
                    "iterations": {"type": "integer", "description": "Number of timed iterations for benchmark mode."},
                    "device_id": {"type": "integer", "description": "NPU device ID (default: 0)."},
                },
                "required": ["om_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "desktop_vo_mode",
            "description": "Inspect or switch Orange Pi Ai Fly HDMI desktop (sample_gfbg / VO) coexistence mode without tearing down display drivers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["status", "decoupled", "attached", "check_gfbg"],
                        "description": "VO coexistence action: status, decoupled (enable libaifly_vo_guard.so coexistence), attached, or check_gfbg.",
                    }
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "camera_capture",
            "description": "Inspect MIPI CSI camera sensors (e.g., IMX219 visible/IR dual-CSI), check VI pipe state, or capture a frame.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["capture", "status", "list_sensors"],
                        "description": "Camera operation to perform.",
                    },
                    "sensor_id": {"type": "integer", "description": "MIPI CSI sensor index (0 or 1)."},
                    "output_path": {"type": "string", "description": "Output image path when action is capture."},
                    "resolution": {"type": "string", "description": "Capture resolution such as 1920x1080 or 3840x2160."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gpio_control",
            "description": "Read, write, configure direction, or scan I2C/pinmux on the Orange Pi Ai Fly 40-pin expansion header.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["read", "write", "set_dir", "i2c_scan", "pinmux_status"],
                        "description": "GPIO or 40-pin bus action.",
                    },
                    "pin": {"type": "integer", "description": "40-pin header physical or GPIO number."},
                    "value": {"type": "integer", "description": "Logic level (0 or 1) for write."},
                    "direction": {"type": "string", "enum": ["in", "out"], "description": "Pin direction for set_dir."},
                    "bus": {"type": "integer", "description": "I2C bus index (0, 2, 3, 4, or 5) for i2c_scan."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "service_control",
            "description": "Check status, view recent journal logs, or manage a systemd service on Orange Pi Ai Fly.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Systemd unit name (e.g., aifly-desktop-vo, ssh)."},
                    "action": {
                        "type": "string",
                        "enum": ["status", "start", "stop", "restart", "logs"],
                        "description": "Service management action.",
                    },
                    "lines": {"type": "integer", "description": "Number of log lines when action is logs."},
                },
                "required": ["service", "action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "proc_umap_inspect",
            "description": "Read Hi3403 MPP/SVP kernel diagnostics from /proc/umap/<module> (e.g., media-mem, vb, vo, vi, vpss, svp_npu, gfbg, sys).",
            "parameters": {
                "type": "object",
                "properties": {
                    "module": {
                        "type": "string",
                        "enum": ["media-mem", "vb", "vo", "vi", "vpss", "svp_npu", "gfbg", "sys", "venc", "vdec"],
                        "description": "The /proc/umap module name to inspect.",
                    },
                    "filter": {"type": "string", "description": "Optional substring filter for returned lines."},
                },
                "required": ["module"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_read",
            "description": "Read text contents from a file on the Orange Pi Ai Fly filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or relative file path."},
                    "start_line": {"type": "integer", "description": "Optional 1-based start line."},
                    "end_line": {"type": "integer", "description": "Optional 1-based end line."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_write",
            "description": "Create, overwrite, or append text/source code to a file on the board.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path to write."},
                    "content": {"type": "string", "description": "Full text content to write (use CDATA for multi-line or XML special chars)."},
                    "mode": {"type": "string", "enum": ["overwrite", "append"], "description": "Write mode (default: overwrite)."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell_exec",
            "description": "Execute a safe, non-destructive shell command on Orange Pi Ai Fly and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "cwd": {"type": "string", "description": "Optional working directory."},
                    "timeout_sec": {"type": "integer", "description": "Optional timeout in seconds."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_project",
            "description": "Configure and compile a C/C++ project on Orange Pi Ai Fly using CMake or Make.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string", "description": "Project root directory."},
                    "build_system": {"type": "string", "enum": ["cmake", "make"], "description": "Build system (default: cmake)."},
                    "target": {"type": "string", "description": "Optional specific build target."},
                    "clean": {"type": "boolean", "description": "Whether to clean before building."},
                    "jobs": {"type": "integer", "description": "Parallel compile jobs (e.g., 4)."},
                },
                "required": ["project_dir"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "network_status",
            "description": "Inspect board network interfaces (eth0/wlan0), routing table, DNS, open ports, or run ping connectivity tests.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["interfaces", "routes", "ping", "dns", "ports"],
                        "description": "Network diagnostic action.",
                    },
                    "target": {"type": "string", "description": "Host/IP for ping or interface name."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "storage_manage",
            "description": "Inspect storage usage, block devices (eMMC, M.2 NVMe SSD, TF card), mount points, or directory sizes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["df", "lsblk", "mounts", "du"],
                        "description": "Storage inspection action.",
                    },
                    "path": {"type": "string", "description": "Optional path for df or du."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "modelzoo_catalog",
            "description": "List, search, or inspect available Hi3403 / SS928V100 ModelZoo .om models and sample apps.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "search", "info"],
                        "description": "Catalog query action.",
                    },
                    "query": {"type": "string", "description": "Model name or keyword to search/inspect."},
                    "category": {
                        "type": "string",
                        "enum": ["detection", "classification", "segmentation", "pose", "ocr", "llm", "all"],
                        "description": "Optional model category filter.",
                    },
                },
                "required": ["action"],
            },
        },
    },
]

AIFLY_TOOL_NAMES = [t["function"]["name"] for t in AIFLY_TOOLS]


def format_param_value(val: Any) -> str:
    if isinstance(val, bool):
        s = "true" if val else "false"
    elif isinstance(val, (dict, list)):
        s = json.dumps(val, ensure_ascii=False)
    else:
        s = str(val)
    if "<" in s or "&" in s or "\n" in s:
        # Guard against rare embedded ']]>' inside CDATA
        safe = s.replace("]]>", "]]]]><![CDATA[>")
        return f"<![CDATA[{safe}]]>"
    return s


def format_tool_call(name: str, arguments: Optional[Dict[str, Any]] = None) -> str:
    parts = [f'<function name="{name}">']
    if arguments:
        for k, v in arguments.items():
            if v is None:
                continue
            parts.append(f'<param name="{k}">{format_param_value(v)}</param>')
    parts.append("</function>")
    return "".join(parts)


_FUNC_RE = re.compile(r'<function\s+name="([^"]+)">(.*?)</function>', re.DOTALL)
_PARAM_RE = re.compile(
    r'<param\s+name="([^"]+)">(?:<!\[CDATA\[(.*?)\]\]>|(.*?))</param>', re.DOTALL
)


def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Parse MiniCPM5 XML+CDATA <function ...><param ...>...</param></function> calls."""
    calls: List[Dict[str, Any]] = []
    for fm in _FUNC_RE.finditer(text):
        fname = fm.group(1).strip()
        body = fm.group(2)
        params: Dict[str, Any] = {}
        for pm in _PARAM_RE.finditer(body):
            pname = pm.group(1).strip()
            pval = pm.group(2) if pm.group(2) is not None else pm.group(3)
            params[pname] = pval
        calls.append({"name": fname, "arguments": params, "raw": fm.group(0)})
    return calls


def has_valid_tool_xml(text: str) -> Tuple[bool, List[Dict[str, Any]]]:
    """Return (is_valid, parsed_calls). Checks balanced <function>/<param> tags."""
    open_f = len(re.findall(r'<function\s+name="[^"]+">', text))
    close_f = text.count("</function>")
    calls = parse_tool_calls(text)
    if open_f == 0 and close_f == 0:
        return (False, [])
    if open_f != close_f or len(calls) != open_f:
        return (False, calls)
    for c in calls:
        raw = c["raw"]
        inner = raw[raw.find(">") + 1 : -len("</function>")]
        # Verify inner consists purely of valid <param ...>...</param> and whitespace
        stripped = _PARAM_RE.sub("", inner).strip()
        if stripped != "":
            return (False, calls)
    return (True, calls)


def build_tool_definitions_block(tools: Sequence[Dict[str, Any]]) -> str:
    lines = ["# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>"]
    for tool in tools:
        lines.append(json.dumps(tool, ensure_ascii=False))
    lines.append(
        "</tools>\n\nTool usage guidelines:\n"
        "- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n"
        "- When calling a function, return an XML object within <function ... </function> using:\n"
        '<function name="function-name"><param name="param-name">param-value</param></function>\n'
        "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: "
        '<param name="param-name"><![CDATA[...multi-line value...]]></param>'
    )
    return "\n".join(lines)


def render_prompt(
    messages: Sequence[Dict[str, Any]],
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
    bos_token: str = "<s>",
) -> str:
    """
    Render a conversation in 100% exact MiniCPM5-1B chat_template.jinja wire format.
    Note: tool calls inside assistant messages should already be embedded in message['content']
    using format_tool_call() (avoiding the stock jinja double-emission quirk).
    """
    out: List[str] = [bos_token]
    start_idx = 0

    if tools:
        tdef = build_tool_definitions_block(tools)
        out.append("<|im_start|>system\n")
        if messages and messages[0]["role"] == "system":
            sys_c = messages[0]["content"]
            if "<tool_def_sep>" in sys_c:
                out.append(sys_c.replace("<tool_def_sep>", tdef))
            else:
                out.append(sys_c + "\n\n" + tdef)
            start_idx = 1
        else:
            out.append(tdef.lstrip())
        out.append("<|im_end|>\n")
    else:
        if messages and messages[0]["role"] == "system":
            out.append("<|im_start|>system\n" + messages[0]["content"] + "<|im_end|>\n")
            start_idx = 1

    i = start_idx
    n = len(messages)
    while i < n:
        msg = messages[i]
        role = msg["role"]
        content = msg.get("content") or ""
        if role == "user" or role == "system":
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            i += 1
        elif role == "tool":
            out.append("<|im_start|>user")
            while i < n and messages[i]["role"] == "tool":
                tc = messages[i].get("content", "")
                if not isinstance(tc, str):
                    tc = json.dumps(tc, ensure_ascii=False)
                out.append(f"\n<tool_response>\n{tc}\n</tool_response>")
                i += 1
            out.append("<|im_end|>\n")
        elif role == "assistant":
            think = msg.get("reasoning_content")
            if think is not None and think != "":
                body = f"<think>\n{think.strip(chr(10))}\n</think>\n\n{content.lstrip(chr(10))}"
            elif content.startswith("<think>"):
                body = content
            else:
                # Direct fast-mode assistant turn matches generation prompt <think>\n\n</think>\n\n
                if msg.get("no_think_prefix"):
                    body = content
                else:
                    body = f"<think>\n\n</think>\n\n{content}"
            out.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
            i += 1
        else:
            raise ValueError(f"Unsupported role: {role}")

    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
        if enable_thinking:
            out.append("<think>\n")
        else:
            out.append("<think>\n\n</think>\n\n")
    return "".join(out)


# ---- Strict 6-gram normalization & zero-leakage auditing ----
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9_]+")


def normalize_units(text: str) -> List[str]:
    """Tokenize into lowercase ASCII word units + individual CJK characters."""
    return _TOKEN_RE.findall(text.lower())


def extract_6grams(text: str) -> Set[str]:
    units = normalize_units(text)
    if len(units) < 6:
        return set()
    return {" ".join(units[i : i + 6]) for i in range(len(units) - 5)}


def has_6gram_overlap(text: str, blocklist: Set[str]) -> bool:
    units = normalize_units(text)
    if len(units) < 6:
        return False
    for i in range(len(units) - 5):
        if " ".join(units[i : i + 6]) in blocklist:
            return True
    return False


if __name__ == "__main__":
    # Self-test against stock MiniCPM5 tokenizer chat_template
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "OpenBMB/MiniCPM5-1B"
    )
    msgs = [
        {"role": "system", "content": SYSTEM_PERSONA},
        {"role": "user", "content": "Check board status"},
    ]
    ours = render_prompt(msgs, tools=AIFLY_TOOLS[:2], add_generation_prompt=True, enable_thinking=False)
    ref = tok.apply_chat_template(
        msgs, tools=AIFLY_TOOLS[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    assert ours == ref, f"MISMATCH!\nOURS:\n{ours[:400]}\nREF:\n{ref[:400]}"
    # Test CDATA round-trip
    fc = format_tool_call("file_write", {"path": "/tmp/a.c", "content": "#include <stdio.h>\nint main(){return 0&1;}"})
    ok, parsed = has_valid_tool_xml(fc)
    assert ok and len(parsed) == 1
    assert parsed[0]["name"] == "file_write"
    assert "#include <stdio.h>" in parsed[0]["arguments"]["content"]
    print("wire_format.py self-test PASSED (exact chat_template match + CDATA roundtrip)!")
