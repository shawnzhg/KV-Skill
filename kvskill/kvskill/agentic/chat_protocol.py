"""Torch-free chat-protocol helpers shared by the HF θ-server and the vLLM."""
from __future__ import annotations

import json
import os
import re


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNCTION_RE = re.compile(r"<function=([^>\n]+)>(.*?)</function>", re.DOTALL)
_FUNCTION_OPEN_RE = re.compile(r"<function=([^>\n]+)>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.DOTALL)


def _strip_one_newline(value: str) -> str:
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    return value


def parse_qwen_tool_calls(text: str) -> tuple[str, list[dict]]:
    tool_calls: list[dict] = []
    for block in _TOOL_CALL_RE.findall(text or ""):
        m = _FUNCTION_RE.search(block)
        if m:
            name, inner = m.group(1).strip(), m.group(2)
        else:
            mo = _FUNCTION_OPEN_RE.search(block)
            if not mo:
                continue
            name, inner = mo.group(1).strip(), block[mo.end():]
        args: dict[str, str] = {}
        for pm in _PARAM_RE.finditer(inner):
            args[pm.group(1).strip()] = _strip_one_newline(pm.group(2)).strip()
        tool_calls.append({
            "id": f"call_{len(tool_calls)}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    content = _TOOL_CALL_RE.sub("", text or "").strip()
    return content, tool_calls


def _normalize_history_tool_calls(messages):
    out = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls"):
            m = dict(m)
            new_tcs = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                fn = dict(tc.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                tc["function"] = fn
                new_tcs.append(tc)
            m["tool_calls"] = new_tcs
        out.append(m)
    return out


def thinking_kwargs() -> dict:
    if os.environ.get("KVSKILL_THINKING", "").lower() == "off":
        return {"enable_thinking": False}
    return {}
