from __future__ import annotations
import asyncio
import base64
import json
import logging
import os
import time
from collections import deque
from typing import Any, List, Optional, Union
from uuid import uuid4
from fastapi.responses import JSONResponse, Response, StreamingResponse
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from dotenv import load_dotenv
from pydantic import BaseModel
from duckai import (
    DEFAULT_MODEL,
    DuckAIError,
    DuckAIRateLimit,
    DuckAISession,
    MODEL_LABELS,
    Thought,
    fetch_model_catalog,
    resolve_model,
)
from tools import split_text_and_tool
from toolrouter import has_tool_result, route_intent

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("duckai2api")
LOG_BUFFER: deque = deque(maxlen=500)


class _TailHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            LOG_BUFFER.append({
                "ts": time.time(),
                "time": time.strftime("%H:%M:%S", time.localtime(record.created)),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            })
        except Exception:
            pass


class _QuietPolls(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not any(x in msg for x in ("/api/status", "/api/usage", "/api/logs"))

logging.getLogger("uvicorn.access").addFilter(_QuietPolls())
_tail = _TailHandler()
for _name in ("duckai2api", "uvicorn", "uvicorn.error", "uvicorn.access"):
    logging.getLogger(_name).addHandler(_tail)
logging.getLogger().addHandler(_tail)
API_KEY = os.getenv("DUCKAI_API_KEY", "").strip()
_proxy_pool = os.getenv("DUCKAI_PROXIES", "").strip() or os.getenv("DUCKAI_PROXY", "").strip()
PROXIES = [p.strip() for p in _proxy_pool.split(",") if p.strip()] or None
DEFAULT = os.getenv("DUCKAI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
NEW_CHAT = os.getenv("DUCKAI_NEW_CHAT", "0").strip() == "1"
TOOL_ROUTING = os.getenv("DUCKAI_TOOL_ROUTING", "0").strip() == "1"
PORT = int(os.getenv("PORT", "8080"))
_BOOT_TS = time.time()
_active_requests = 0


def _id() -> str:
    return f"chatcmpl-{uuid4().hex[:24]}"


def _created() -> int:
    return int(time.time())


def _anthropic_block_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype == "text":
                    parts.append(block.get("text", ""))
                elif btype == "image":
                    continue
                elif btype == "tool_result":
                    inner = block.get("content", "")
                    if isinstance(inner, str):
                        parts.append(f"[tool_result {block.get('tool_use_id', '')}]: {inner}")
                    elif isinstance(inner, list):
                        parts.append(f"[tool_result {block.get('tool_use_id', '')}]: {_anthropic_block_text(inner)}")
                elif btype == "tool_use":
                    parts.append(
                        f'[tool_call name="{block.get("name", "")}"] '
                        f"{json.dumps(block.get('input', {}), ensure_ascii=False)}"
                    )
                elif btype == "input_json_delta" and "partial_json" in block:
                    parts.append(block.get("partial_json", ""))
        return "\n".join(p for p in parts if p)
    return str(content)


def _role_label(role: str) -> str:
    return {"user": "Human", "assistant": "Assistant", "system": "System"}.get(role, "Human")


def flatten_conversation(system: Any, messages: List[dict]) -> str:
    parts: List[str] = []
    if system:
        sys_text = _anthropic_block_text(system)
        if sys_text:
            parts.append(sys_text)
    for m in messages:
        role = m.get("role", "user")
        text = _anthropic_block_text(m.get("content", ""))
        if role == "tool":
            tool_id = m.get("tool_call_id", "")
            label = f"[tool_result {tool_id}]"
        else:
            label = _role_label(role)
        if text.strip():
            parts.append(f"{label}: {text}")
    return "\n\n".join(parts).strip()


def _to_anthropic_tool(openai_tool: dict) -> dict:
    if openai_tool.get("type") == "function" and "function" in openai_tool:
        fn = openai_tool["function"]
        return {
            "name": fn.get("name", "tool"),
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters", {}),
        }
    return openai_tool


def build_anthropic_prompt(system: Any, messages: List[dict]) -> str:
    return flatten_conversation(system, messages)

app = FastAPI(title="DuckAI2API")
import dashboard
app.include_router(dashboard.router)
_sessions: dict = {}


async def _drain_then_exit() -> None:
    import os
    deadline = time.monotonic() + 10
    while _active_requests > 0 and time.monotonic() < deadline:
        await asyncio.sleep(0.1)
    if _active_requests:
        logger.warning("shutdown: %d request(s) still active, exiting anyway",
                       _active_requests)
    await _close_sessions()
    os._exit(0)


class _ActiveRequestTracker:

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        global _active_requests
        _active_requests += 1
        released = False

        async def counting_send(message) -> None:
            global _active_requests
            nonlocal released
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                released = True
                _active_requests -= 1
            await send(message)

        try:
            await self.app(scope, receive, counting_send)
        finally:
            if not released:
                _active_requests -= 1

app.add_middleware(_ActiveRequestTracker)


async def get_session(model: str) -> DuckAISession:
    global _sessions
    if model not in _sessions:
        _sessions[model] = DuckAISession(model=model, proxies=PROXIES, new_chat=NEW_CHAT)
    return _sessions[model]


@app.on_event("startup")
async def _prewarm_default_model() -> None:
    try:
        sess = await get_session(DEFAULT)
        await sess.prewarm()
    except Exception as e:
        logger.warning("startup prewarm skipped: %s", e)


@app.on_event("shutdown")
async def _close_sessions() -> None:
    for model, sess in list(_sessions.items()):
        try:
            await sess.close()
            logger.info("closed session %s", model)
        except Exception as e:
            logger.warning("close failed for %s: %s", model, e)

CATALOG_TTL = 3600.0
catalog_retry = 30.0
_catalog: List[dict] = []
_catalog_ts = 0.0
_catalog_fail_ts = 0.0


async def get_catalog() -> List[dict]:
    global _catalog, _catalog_ts, _catalog_fail_ts
    now = time.time()
    if _catalog and now - _catalog_ts < CATALOG_TTL:
        return _catalog
    if now - _catalog_fail_ts < catalog_retry:
        return _catalog
    models: List[dict] = []
    try:
        sess = await get_session(DEFAULT)
        models = await sess.fetch_models()
    except Exception as e:
        logger.warning("model catalog via browser failed: %s", e)
        try:
            proxy = PROXIES[0] if PROXIES else None
            models = await asyncio.to_thread(fetch_model_catalog, 10.0, proxy)
        except Exception as err:
            logger.warning("model catalog direct fetch failed: %s", err)
    if models:
        _catalog, _catalog_ts, _catalog_fail_ts = models, now, 0.0
    else:
        _catalog_fail_ts = now
    return _catalog


def require_key(authorization: str = Header(default="")) -> None:
    if not API_KEY:
        return
    if not authorization.startswith("Bearer ") or authorization.split(" ", 1)[1] != API_KEY:
        raise HTTPException(status_code=401, detail="invalid API key")

_REASONING_MAP = {"minimal": "none", "none": "none", "low": "low", "medium": "medium", "high": "medium"}


def pull_files(messages: list) -> List[dict]:
    found = []
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if not isinstance(content, list):
            continue
        for b in content:
            if not isinstance(b, dict):
                continue
            mime, data = None, None
            src = b.get("source")
            if isinstance(src, dict) and src.get("type") == "base64":
                mime, data = src.get("media_type"), src.get("data")
            elif b.get("type") in ("image_url", "input_image"):
                url = b.get("image_url")
                if isinstance(url, dict):
                    url = url.get("url")
                if isinstance(url, str) and url.startswith("data:") and ";base64," in url:
                    head, data = url.split(";base64,", 1)
                    mime = head[5:]
            if not mime or not data:
                continue
            try:
                raw = base64.b64decode(data)
            except ValueError:
                continue
            found.append({"name": f"file{len(found) + 1}.{mime.split('/')[-1]}", "mime": mime, "data": raw})
    return found


def build_rewrite(model: Optional[str] = None, reasoning_effort: Optional[str] = None, thinking: bool = False, duckai: Optional[dict] = None, search: bool = False) -> Optional[dict]:
    rw: dict = {}
    if model:
        rw["model"] = model
    if search:
        rw["canUseTools"] = True
        rw["toolChoice"] = {"WebSearch": True}
    if isinstance(duckai, dict):
        if duckai.get("reasoningEffort"):
            rw["reasoningEffort"] = str(duckai["reasoningEffort"])
        if duckai.get("canUseTools") is not None:
            rw["canUseTools"] = bool(duckai["canUseTools"])
        if isinstance(duckai.get("toolChoice"), dict):
            rw["toolChoice"] = duckai["toolChoice"]
    if reasoning_effort:
        mapped = _REASONING_MAP.get(str(reasoning_effort).strip().lower())
        if mapped:
            rw.setdefault("reasoningEffort", mapped)
    if thinking:
        rw.setdefault("reasoningEffort", "low")
    return rw or None


class ChatMessage(BaseModel):
    role: str
    content: Union[str, List[Any]]


class ChatCompletionRequest(BaseModel):
    model: str = DEFAULT
    messages: List[ChatMessage]
    stream: Optional[bool] = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    tools: Optional[List[dict]] = None
    reasoning_effort: Optional[str] = None
    web_search: Optional[bool] = False
    duckai: Optional[dict] = None


async def _openai_stream(session: DuckAISession, prompt: str, model: str, chat_id: str, rewrite: Optional[dict] = None, files=None):
    def chunk_obj(delta: dict, finish):
        return {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": _created(),
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    try:
        yield f"data: {json.dumps(chunk_obj({'role': 'assistant', 'content': ''}, None))}\n\n"
        async for token in session.send_stream(prompt, rewrite=rewrite, files=files):
            if isinstance(token, Thought):
                continue
            yield f"data: {json.dumps(chunk_obj({'content': token}, None))}\n\n"
        yield f"data: {json.dumps(chunk_obj({}, 'stop'))}\n\n"
        yield "data: [DONE]\n\n"
    except (DuckAIRateLimit, DuckAIError) as e:
        err = {"error": {"message": str(e), "type": "server_error"}}
        yield f"data: {json.dumps(err)}\n\n"
    except Exception as e:
        err = {"error": {"message": f"stream failed: {e}", "type": "server_error"}}
        yield f"data: {json.dumps(err)}\n\n"


@app.post("/v1/chat/completions", dependencies=[Depends(require_key)])
async def chat_completions(request: ChatCompletionRequest):
    system = None
    turns = []
    for m in request.messages:
        if m.role == "system":
            system = m.content
        else:
            turns.append({"role": m.role, "content": m.content})
    prompt = flatten_conversation(system, turns)
    files = pull_files(turns[-1:])
    if not prompt.strip() and not request.tools and not files:
        raise HTTPException(status_code=400, detail="empty prompt")
    if files and not prompt.strip():
        prompt = "Describe the attached file."
    model = resolve_model(request.model)
    def _tname(t: dict) -> str:
        return (t.get("function") or {}).get("name") or t.get("name") or "?"
    logger.info(
        "REQ /v1/chat/completions model=%s->%s stream=%s msgs=%d prompt_len=%d tools=[%s] last_user=%r",
        request.model, model, request.stream, len(turns), len(prompt),
        ",".join(_tname(t) for t in (request.tools or [])),
        (json.dumps(turns[-1]["content"], ensure_ascii=False)[:160] if turns else ""),
    )
    if TOOL_ROUTING and request.tools and not has_tool_result(turns):
        routed = route_intent(turns, request.tools)
        if routed is not None:
            logger.info("ROUTED tool=%s input=%s (Duck.ai not called)", routed.name, routed.input)
            return {
                "id": _id(),
                "object": "chat.completion",
                "created": _created(),
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": f"call_{uuid4().hex[:24]}",
                            "type": "function",
                            "function": {
                                "name": routed.name,
                                "arguments": json.dumps(routed.input, ensure_ascii=False),
                            },
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
    session = await get_session(model)
    rewrite = build_rewrite(model=model, reasoning_effort=request.reasoning_effort, duckai=request.duckai, search=bool(request.web_search))
    if request.stream:
        return StreamingResponse(
            _openai_stream(session, prompt, model, _id(), rewrite, files), media_type="text/event-stream"
        )
    try:
        result = await session.send(prompt, rewrite=rewrite, files=files)
    except DuckAIRateLimit as e:
        raise HTTPException(status_code=429, detail=str(e))
    except DuckAIError as e:
        raise HTTPException(status_code=502, detail=str(e))
    msg = {"role": "assistant", "content": result.strip()}
    finish = "stop"
    preamble, tc = split_text_and_tool(result)
    if tc is not None:
        msg["content"] = preamble or None
        msg["tool_calls"] = [{
            "id": f"call_{uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": tc.name, "arguments": json.dumps(tc.input, ensure_ascii=False)},
        }]
        finish = "tool_calls"
    return {
        "id": _id(),
        "object": "chat.completion",
        "created": _created(),
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _responses_input_text(inp):
    if inp is None:
        return ""
    if isinstance(inp, str):
        return inp.strip()
    if isinstance(inp, list):
        parts: List[str] = []
        for item in inp:
            if not isinstance(item, dict):
                continue
            role = item.get("role") or "user"
            content = item.get("content", "")
            text = _anthropic_block_text(content) if not isinstance(content, str) else content
            if role == "tool":
                label = f"[tool_result {item.get('tool_call_id', '')}]"
            else:
                label = _role_label(role)
            if text.strip():
                parts.append(f"{label}: {text}")
        return "\n\n".join(parts).strip()
    return str(inp).strip()


@app.post("/v1/responses", dependencies=[Depends(require_key)])
async def openai_responses(request: Request):
    raw = await request.json()
    model = resolve_model(raw.get("model"))
    tools = raw.get("tools") or []
    prompt = _responses_input_text(raw.get("input"))
    inp = raw.get("input")
    files = pull_files(inp[-1:]) if isinstance(inp, list) else []
    if files and not prompt:
        prompt = "Describe the attached file."
    if TOOL_ROUTING and tools:
        resp_items = raw.get("input") or []
        route_msgs = []
        if isinstance(resp_items, list):
            for it in resp_items:
                if isinstance(it, dict):
                    role = it.get("role") or ("user" if it.get("type") == "message" else "user")
                    content = it.get("content", "")
                    if isinstance(content, list):
                        content = " ".join(
                            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
                        )
                    route_msgs.append({"role": role, "content": content})
        if not has_tool_result(route_msgs):
            routed = route_intent(route_msgs, tools)
            if routed is not None:
                return {
                    "id": f"resp_{uuid4().hex[:24]}",
                    "object": "response",
                    "created_at": _created(),
                    "model": model,
                    "status": "completed",
                    "output": [{
                        "type": "function_call",
                        "id": f"fc_{uuid4().hex[:24]}",
                        "name": routed.name,
                        "arguments": json.dumps(routed.input, ensure_ascii=False),
                    }],
                    "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                }
    if not prompt:
        raise HTTPException(status_code=400, detail="empty input")
    stream = bool(raw.get("stream", False))
    session = await get_session(model)
    reasoning = raw.get("reasoning") or {}
    rewrite = build_rewrite(
        model=model,
        reasoning_effort=reasoning.get("effort") if isinstance(reasoning, dict) else None,
        duckai=raw.get("duckai"),
        search=bool(raw.get("web_search")),
    )
    resp_id = f"resp_{uuid4().hex[:24]}"

    if not stream:
        try:
            result = await session.send(prompt, rewrite=rewrite, files=files)
        except DuckAIRateLimit as e:
            raise HTTPException(status_code=429, detail=str(e))
        except DuckAIError as e:
            raise HTTPException(status_code=502, detail=str(e))
        preamble, tc = split_text_and_tool(result)
        output = []
        if preamble:
            output.append({
                "type": "message",
                "id": f"msg_{uuid4().hex[:24]}",
                "role": "assistant",
                "content": [{"type": "output_text", "text": preamble}],
            })
        if tc is not None:
            output.append({
                "type": "function_call",
                "id": f"fc_{uuid4().hex[:24]}",
                "name": tc.name,
                "arguments": json.dumps(tc.input, ensure_ascii=False),
            })
        if not output:
            output.append({
                "type": "message",
                "id": f"msg_{uuid4().hex[:24]}",
                "role": "assistant",
                "content": [{"type": "output_text", "text": result.strip()}],
            })
        return {
            "id": resp_id,
            "object": "response",
            "created_at": _created(),
            "model": model,
            "status": "completed",
            "output": output,
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        }

    async def _resp_stream():
        yield f"data: {json.dumps({'type': 'response.created', 'response': {'id': resp_id, 'object': 'response', 'status': 'in_progress', 'model': model, 'output': []}})}\n\n"
        try:
            async for token in session.send_stream(prompt, rewrite=rewrite, files=files):
                if isinstance(token, Thought):
                    continue
                yield f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': token})}\n\n"
        except (DuckAIRateLimit, DuckAIError) as e:
            yield f"data: {json.dumps({'type': 'error', 'error': {'message': str(e), 'type': 'server_error'}})}\n\n"
            return
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': {'message': f'stream failed: {e}', 'type': 'server_error'}})}\n\n"
            return
        yield f"data: {json.dumps({'type': 'response.completed', 'response': {'id': resp_id, 'object': 'response', 'status': 'completed', 'model': model, 'output': []}})}\n\n"

    return StreamingResponse(_resp_stream(), media_type="text/event-stream")


def _build_anthropic_message(msg_id: str, model: str, result: str, tool_use=None) -> dict:
    if tool_use is not None:
        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{
                "type": "tool_use",
                "id": f"toolu_{uuid4().hex[:24]}",
                "name": tool_use.name,
                "input": tool_use.input,
            }],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
    preamble, tc = split_text_and_tool(result)
    if tc is None:
        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": result.strip()}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
    content = []
    if preamble:
        content.append({"type": "text", "text": preamble})
    content.append({
        "type": "tool_use",
        "id": f"toolu_{uuid4().hex[:24]}",
        "name": tc.name,
        "input": tc.input,
    })
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


@app.get("/v1/models", dependencies=[Depends(require_key)])
async def list_models():
    catalog = await get_catalog()
    data = []
    for m in catalog:
        tiers = m.get("accessTier") or []
        data.append(
            {
                "id": m.get("id"),
                "object": "model",
                "created": _created(),
                "owned_by": "duck.ai",
                "display_name": m.get("name") or m.get("id"),
                "access": "free" if "free" in tiers else "paid",
                "capabilities": {
                    "image_upload": bool(m.get("supportsImageUpload")),
                    "reasoning_effort": m.get("supportedReasoningEffort") or [],
                    "tools": m.get("supportedTools") or [],
                    "file_types": m.get("supportedFileTypes") or [],
                },
            }
        )
    if not data:
        data = [
            {
                "id": mid,
                "object": "model",
                "created": _created(),
                "owned_by": "duck.ai",
                "display_name": label,
                "access": "free",
                "capabilities": {},
            }
            for mid, label in MODEL_LABELS.items()
        ]
    return {"object": "list", "data": data}


@app.post("/v1/messages", dependencies=[Depends(require_key)])
async def anthropic_messages(request: Request):
    raw = await request.json()
    model = resolve_model(raw.get("model"))
    system = raw.get("system")
    tools = raw.get("tools") or []
    messages = raw.get("messages") or []
    prompt = build_anthropic_prompt(system, messages)
    files = pull_files(messages[-1:])
    if files and not prompt.strip():
        prompt = "Describe the attached file."
    if TOOL_ROUTING and tools and not has_tool_result(messages):
        routed = route_intent(messages, tools)
        if routed is not None:
            return _build_anthropic_message(
                f"msg_{uuid4().hex[:24]}", model, "", tool_use=routed
            )
    stream = bool(raw.get("stream", False))
    session = await get_session(model)
    thinking = raw.get("thinking")
    rewrite = build_rewrite(
        model=model,
        thinking=isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive"),
        duckai=raw.get("duckai"),
        search=bool(raw.get("web_search")),
    )
    msg_id = f"msg_{uuid4().hex[:24]}"
    if not stream:
        try:
            result = await session.send(prompt, rewrite=rewrite, files=files)
        except DuckAIRateLimit as e:
            return _anthropic_error(429, "rate_limit_error", str(e))
        except DuckAIError as e:
            return _anthropic_error(502, "api_error", str(e))
        return _build_anthropic_message(msg_id, model, result)

    async def _anthropic_stream():
        yield _sse("message_start", {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        })
        yield _sse("content_block_start", {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        })
        try:
            async for token in session.send_stream(prompt, rewrite=rewrite, files=files):
                if isinstance(token, Thought):
                    continue
                yield _sse("content_block_delta", {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": token},
                })
        except (DuckAIRateLimit, DuckAIError) as e:
            yield _sse("error", {"type": "error", "error": {"type": "rate_limit_error", "message": str(e)}})
            return
        except Exception as e:
            yield _sse("error", {"type": "error", "error": {"type": "api_error", "message": f"stream failed: {e}"}})
            return
        yield _sse("content_block_stop", {"type": "content_block_stop", "index": 0})
        yield _sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 0},
        })
        yield _sse("message_stop", {"type": "message_stop"})

    return StreamingResponse(_anthropic_stream(), media_type="text/event-stream")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _anthropic_error(status: int, etype: str, message: str):
    return JSONResponse(
        status_code=status,
        content={"type": "error", "error": {"type": etype, "message": message}},
    )

_IMAGES: dict = {}
_IMAGE_CAP = 50


def _store_image(b64: str) -> str:
    raw = base64.b64decode(b64)
    mime = "image/jpeg" if b64.startswith("/9j/") else "image/png" if b64.startswith("iVBOR") else "image/png"
    img_id = f"img_{uuid4().hex[:24]}"
    _IMAGES[img_id] = {"bytes": raw, "mime": mime}
    while len(_IMAGES) > _IMAGE_CAP:
        _IMAGES.pop(next(iter(_IMAGES)))
    return img_id


class ImageRequest(BaseModel):
    model: str = DEFAULT
    prompt: str
    n: Optional[int] = 1
    size: Optional[str] = None
    response_format: Optional[str] = "url"


@app.post("/v1/images/generations", dependencies=[Depends(require_key)])
async def images_generations(request: ImageRequest):
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="empty prompt")
    model = resolve_model(request.model)
    count = max(1, min(int(request.n or 1), 4))
    session = await get_session(model)
    data = []
    for _ in range(count):
        try:
            result = await session.send_image(request.prompt, size=request.size)
        except DuckAIRateLimit as e:
            raise HTTPException(status_code=429, detail=str(e))
        except DuckAIError as e:
            raise HTTPException(status_code=502, detail=str(e))
        b64 = result["b64"]
        entry = {}
        if request.response_format == "b64_json":
            entry["b64_json"] = b64
        else:
            img_id = _store_image(b64)
            entry["url"] = f"/v1/images/content/{img_id}"
        if result.get("gen_prompt"):
            entry["revised_prompt"] = result["gen_prompt"]
        data.append(entry)
    return {"created": _created(), "data": data}


@app.get("/v1/images/content/{img_id}")
async def images_content(img_id: str, request: Request,
                         authorization: str = Header(default="")):
    if API_KEY:
        ok = authorization.startswith("Bearer ") and authorization.split(" ", 1)[1] == API_KEY
        if not ok:
            if request.query_params.get("key") != API_KEY:
                raise HTTPException(status_code=401, detail="invalid API key")
    item = _IMAGES.get(img_id)
    if not item:
        raise HTTPException(status_code=404, detail="image not found (expired from cache)")
    return Response(content=item["bytes"], media_type=item["mime"])


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
