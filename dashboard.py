from __future__ import annotations
import asyncio
import base64
import json
import re
import time
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
import duckai
import stats
from duckai import DuckAIRateLimit, DuckAIError

HERE = Path(__file__).resolve().parent


def _require_key(authorization: str = Header(default="")) -> None:
    from fastapi import HTTPException
    from main import API_KEY
    if not API_KEY:
        return
    if not authorization.startswith("Bearer ") or authorization.split(" ", 1)[1] != API_KEY:
        raise HTTPException(status_code=401, detail="invalid API key")


router = APIRouter(dependencies=[Depends(_require_key)])


def _sessions() -> dict:
    import main
    return main._sessions


def _mask_proxy(proxy: Optional[str]) -> str:
    if not proxy:
        return "direct"
    m = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", proxy.strip())
    if "@" in m:
        m = "***@" + m.rsplit("@", 1)[1]
    return m


def _session_state() -> List[dict]:
    now = time.monotonic()
    out: List[dict] = []
    for model, pool in _sessions().items():
        for idx, s in getattr(pool, "_sessions", {}).items():
            proxy = pool.proxies[idx] if idx < len(pool.proxies) else None
            age = round(now - s._page_opened_at, 1) if s._page_opened_at else None
            out.append({
                "model": model,
                "proxy_index": idx,
                "proxy": _mask_proxy(proxy),
                "ready": bool(s._ready),
                "banned": bool(s.banned),
                "page_open": s.page is not None,
                "page_age_s": age,
                "new_chat": bool(s.new_chat),
            })
    return out


@router.get("/")
async def index():
    f = HERE / "dashboard.html"
    if not f.exists():
        raise HTTPException(status_code=500, detail="dashboard.html is missing")
    return FileResponse(f)


@router.get("/api/status")
async def status():
    import main
    pools = _sessions()
    return {
        "uptime_s": round(time.time() - main._BOOT_TS, 1),
        "port": main.PORT,
        "auth_required": bool(main.API_KEY),
        "config": {
            "default_model": main.DEFAULT,
            "new_chat": main.NEW_CHAT,
            "tool_routing": main.TOOL_ROUTING,
            "rewrite_ok": duckai._REWRITE_OK,
            "proxy_count": len(main.PROXIES or []) or 1,
        },
        "warm": {
            "min_s": duckai.WARM_MIN,
            "max_s": duckai.WARM_MAX,
            "prewarm": duckai.PREWARM,
        },
        "sessions": _session_state(),
    }


@router.get("/api/logs")
async def logs(limit: int = 200):
    import main
    return {"records": list(main.LOG_BUFFER)[-max(1, min(limit, 500)):]}


class FileIn(BaseModel):
    name: str
    mime: str
    b64: str


class ChatTurn(BaseModel):
    model: str
    prompt: str
    stream: bool = True
    files: List[FileIn] = []
    effort: Optional[str] = None
    search: bool = False
    custom: Optional[str] = None


@router.post("/api/chat")
async def chat(turn: ChatTurn):
    import main
    from duckai import DuckAISession, resolve_model

    if not turn.prompt.strip() and not turn.files:
        raise HTTPException(status_code=400, detail="empty prompt")

    model = resolve_model(turn.model)
    session = await main.get_session(model)
    prompt = turn.prompt.strip() or "Describe the attached file."
    if turn.custom and turn.custom.strip():
        prompt = turn.custom.strip() + "\n\n" + prompt
    duck = {"reasoningEffort": turn.effort} if turn.effort else None
    rewrite = None
    if duck or turn.search:
        rewrite = main.build_rewrite(model=model, duckai=duck, search=turn.search)
    files = [{"name": f.name, "mime": f.mime, "data": base64.b64decode(f.b64)} for f in turn.files]
    t0 = time.perf_counter()

    async def gen():
        first = None
        chunks = 0
        yield f"data: {json.dumps({'type': 'meta', 'model': model})}\n\n"
        try:
            async for tok in session.send_stream(prompt, rewrite=rewrite, files=files):
                if isinstance(tok, duckai.Thought):
                    yield f"data: {json.dumps({'type': 'thought', 'text': tok})}\n\n"
                    continue
                now = time.perf_counter()
                if first is None:
                    first = now - t0
                    yield f"data: {json.dumps({'type': 'first_token', 'seconds': round(first, 2)})}\n\n"
                chunks += 1
                yield f"data: {json.dumps({'type': 'token', 'text': tok})}\n\n"
            total = time.perf_counter() - t0
            yield f"data: {json.dumps({'type': 'done', 'first_token_s': round(first or 0, 2), 'total_s': round(total, 2), 'tokens': chunks})}\n\n"
            yield "data: [DONE]\n\n"
        except DuckAIRateLimit as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
        except DuckAIError as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': f'stream failed: {e}'})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/api/usage")
async def usage():
    return {"days": stats.last(14)}


class ImageTurn(BaseModel):
    prompt: str
    size: Optional[str] = None


@router.post("/api/images")
async def images(turn: ImageTurn):
    import main
    from duckai import resolve_model

    if not turn.prompt.strip():
        raise HTTPException(status_code=400, detail="empty prompt")

    session = await main.get_session(resolve_model("gpt-image-1"))
    t0 = time.perf_counter()
    try:
        result = await session.send_image(turn.prompt, size=turn.size)
    except DuckAIRateLimit as e:
        raise HTTPException(status_code=429, detail=str(e))
    except DuckAIError as e:
        raise HTTPException(status_code=502, detail=str(e))

    b64 = result.get("b64")
    if not b64:
        raise HTTPException(status_code=502, detail=result.get("text") or "no image returned")
    return {
        "b64": b64,
        "revised_prompt": result.get("gen_prompt"),
        "seconds": round(time.perf_counter() - t0, 1),
    }


@router.get("/api/models")
async def models():
    import main
    catalog = await main.get_catalog()
    if catalog:
        return {"data": [
            {
                "id": m.get("id"),
                "name": m.get("name") or m.get("id"),
                "access": "free" if "free" in (m.get("accessTier") or []) else "paid",
                "reasoning_effort": m.get("supportedReasoningEffort") or [],
                "image_upload": bool(m.get("supportsImageUpload")),
                "tools": m.get("supportedTools") or [],
                "file_types": m.get("supportedFileTypes") or [],
            }
            for m in catalog
        ]}
    return {"data": [
        {"id": mid, "name": label, "access": "unknown", "reasoning_effort": [], "image_upload": False,
         "tools": [], "file_types": []}
        for mid, label in duckai.MODEL_LABELS.items()
    ]}


@router.post("/api/shutdown")
async def shutdown(request: Request):
    import main
    request.app.state._stopping = True
    asyncio.get_running_loop().call_later(0.25, asyncio.create_task, main._drain_then_exit())
    return {"status": "stopping"}
