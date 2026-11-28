from __future__ import annotations
import os
import re
from dataclasses import dataclass
from typing import List, Optional

KNOWN_TOOLS = {
    "Read",
    "Write",
    "Edit",
    "Bash",
    "Glob",
    "Grep",
    "WebFetch",
}


@dataclass
class RoutedToolCall:
    name: str
    input: dict


def _read_args(text: str) -> Optional[dict]:
    m = re.search(r'\b(?:read|cat|show|open|display|print|view)\b\s+(?:the\s+|me\s+)?(?:file\s+)?[`"\'"]?([^\s`"\'"]+\.\w+|/[^`"\'"\s]+)[`"\'"]?', text, re.IGNORECASE)
    if m:
        return {"file_path": m.group(1)}
    return None


def _write_args(text: str) -> Optional[dict]:
    m = re.search(r'\bwrite\b[^`"\'"]*[`"\'"]?([^\s`"\'"]+\.\w+|/[^`"\'"\s]+)[`"\'"]?', text, re.IGNORECASE)
    if m:
        return {"file_path": m.group(1), "content": ""}
    return None


def _edit_args(text: str) -> Optional[dict]:
    m = re.search(r'\bedit\b[^`"\'"]*[`"\'"]?([^\s`"\'"]+\.\w+|/[^`"\'"\s]+)[`"\'"]?', text, re.IGNORECASE)
    if m:
        return {"file_path": m.group(1), "old_string": "", "new_string": ""}
    return None


def _bash_args(text: str) -> Optional[dict]:
    m = re.search(r'```(?:sh|bash|shell|zsh|cmd)?\s*\n(.*?)```', text, re.DOTALL | re.IGNORECASE)
    if m:
        return {"command": m.group(1).strip()}
    m = re.search(r'\b(?:run|execute)\b\s*(?:the\s+)?(?:command\s+)?[:`"\'"]?\s*([^`"\'"\n]{2,300})', text, re.IGNORECASE)
    if m:
        cmd = m.group(1).strip().strip('`"\'"')
        if cmd:
            return {"command": cmd}
    return None


def _glob_args(text: str) -> Optional[dict]:
    m = re.search(
        r'\b(?:glob|find\s+files?\s+matching|list\s+(?:all\s+)?files?\s+matching)\b\s+(\S*[\*\/]\S*|\*\S*|\S+\.\w+)',
        text, re.IGNORECASE,
    )
    if m:
        return {"pattern": m.group(1)}
    return None


def _grep_args(text: str) -> Optional[dict]:
    m = re.search(r'\b(?:grep|search\s+for|find)\b[^`"\'"]*?["\']([^"\']+)["\']', text, re.IGNORECASE)
    if not m:
        m = re.search(r'\b(?:grep|search\s+for)\b\s+([^\s`"\'"]+)(?:\s+(?:in|under|within)\s+([`"\'"]?[^\s`"\'"]+[`"\'"]?))?', text, re.IGNORECASE)
        if m:
            pattern = m.group(1)
            path = m.group(2)
            args = {"pattern": pattern}
            if path:
                args["path"] = path.strip('`"\'"')
            return args
    if m:
        pattern = m.group(1)
        path_m = re.search(r'\b(?:in|under|within)\s+([`"\'"]?[^\s`"\'"]+[`"\'"]?)', text, re.IGNORECASE)
        args = {"pattern": pattern}
        if path_m:
            args["path"] = path_m.group(1).strip('`"\'"')
        return args
    return None


def _webfetch_args(text: str) -> Optional[dict]:
    m = re.search(r'(https?://[^\s`"\'")\]]+)', text)
    if m and re.search(r'\b(?:fetch|web\s*fetch|open\s+url|visit)\b', text, re.IGNORECASE):
        return {"url": m.group(1)}
    return None


_INTENTS = {
    "Read": _read_args,
    "Write": _write_args,
    "Edit": _edit_args,
    "Bash": _bash_args,
    "Glob": _glob_args,
    "Grep": _grep_args,
    "WebFetch": _webfetch_args,
}


def _last_user_text(messages: List[dict]) -> str:
    for m in reversed(messages):
        role = m.get("role", "")
        if role not in ("user", "tool"):
            continue
        content = m.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(block.get("text", ""))
                    elif block.get("type") == "tool_result":
                        return ""
                elif isinstance(block, str):
                    parts.append(block)
            return " ".join(parts)
        return ""
    return ""


def route_intent(messages: List[dict], tools: List[dict]) -> Optional[RoutedToolCall]:
    if not tools:
        return None
    client_tool_names = set()
    for t in tools:
        name = None
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            name = t["function"].get("name")
        else:
            name = t.get("name")
        if name:
            client_tool_names.add(name)

    text = _last_user_text(messages)
    if not text.strip():
        return None

    order = ["Read", "Glob", "Grep", "Write", "Edit", "WebFetch", "Bash"]
    for name in order:
        if name not in client_tool_names or name not in _INTENTS:
            continue
        args = _INTENTS[name](text)
        if args:
            return RoutedToolCall(name=name, input=args)
    return None


def has_tool_result(messages: List[dict]) -> bool:
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        if role == "tool":
            return True
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    return True
    return False
