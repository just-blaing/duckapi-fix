from __future__ import annotations
import json
import re
from dataclasses import dataclass
from typing import Optional

_TOOL_CALL_RE = re.compile(
    r"<tool_call\s+name=\"([^\"]+)\"\s*>(.*?)</tool_call>", re.DOTALL
)


@dataclass
class ToolCall:
    name: str
    input: dict


def parse_tool_call(text: str) -> Optional[ToolCall]:
    m = _TOOL_CALL_RE.search(text)
    if not m:
        return None
    name = m.group(1)
    raw = m.group(2).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
    try:
        inp = json.loads(raw)
    except json.JSONDecodeError:
        inp = {"input": raw}
    if not isinstance(inp, dict):
        inp = {"input": raw}
    return ToolCall(name=name, input=inp)


def split_text_and_tool(text: str):
    m = _TOOL_CALL_RE.search(text)
    if not m:
        return text.strip(), None
    preamble = text[: m.start()].strip()
    tc = parse_tool_call(text)
    return preamble, tc
