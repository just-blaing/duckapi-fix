from __future__ import annotations
import asyncio
import json
import logging
import os
import re
import urllib.request
from typing import AsyncIterator, List, Optional
from playwright.async_api import async_playwright
import stats

logger = logging.getLogger("duckai")
BASE = os.getenv("DUCKAI_BASE", "https://duck.ai")
CHROME_PATH = os.getenv("DUCKAI_CHROME_PATH", r"C:\Program Files\Google\Chrome\Application\chrome.exe")
HEADLESS = os.getenv("DUCKAI_HEADLESS", "1").strip().lower() not in ("0", "false", "no", "off")
REAL_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36"
)
MODEL_LABELS = {
    "gpt-6-luna": "GPT-6 Luna",
    "gpt-5.6-terra": "GPT-5.6 Terra",
    "gpt-5.6-sol": "GPT-5.6 Sol",
    "gpt-5.4-mini": "GPT-5.4 mini",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "claude-opus-5-5": "Claude Opus 5.5",
    "mistral-small-2603": "Mistral Small 4",
    "tinfoil/gpt-oss-120b": "gpt-oss 120B",
    "tinfoil/gemma4-31b": "Gemma 4 31B",
}
DEFAULT_MODEL = "gpt-6-luna"
MODEL_ALIASES = {
    "gpt-6": "gpt-6-luna",
    "gpt-5.6": "gpt-6-luna",
    "gpt-5.6-luna": "gpt-6-luna",
    "gpt-5.4": "gpt-5.4-mini",
    "gpt-5.5": "gpt-5.4-mini",
    "gpt-5": "gpt-5.4-mini",
    "gpt-4o": "gpt-5.4-mini",
    "gpt-4o-mini": "gpt-5.4-mini",
    "o3-mini": "gpt-5.4-mini",
    "claude-3-5-sonnet": "claude-sonnet-5-5",
    "claude-3.7-sonnet": "claude-sonnet-5-5",
    "claude-sonnet": "claude-sonnet-5-5",
    "claude-3-haiku": "claude-haiku-5-5",
    "claude-3-5-haiku": "claude-haiku-5-5",
    "claude-haiku": "claude-haiku-5-5",
    "claude-3-opus": "claude-opus-5-5",
    "claude-opus": "claude-opus-5-5",
    "mistral-small": "mistral-small-2603",
    "gpt-oss-120b": "tinfoil/gpt-oss-120b",
    "gemma4-31b": "tinfoil/gemma4-31b",
    "gpt-image-1": "gpt-6-luna",
    "gpt-image-2": "gpt-6-luna",
    "dall-e-3": "gpt-6-luna",
}
MODEL_FAMILY = {
    "gpt-6": "gpt-6-luna",
    "gpt-5.6": "gpt-6-luna",
    "gpt-5.4": "gpt-5.4-mini",
    "claude-sonnet": "claude-sonnet-5-5",
    "claude-haiku": "claude-haiku-5-5",
    "claude-opus": "claude-opus-5-5",
    "claude": "claude-sonnet-5-5",
    "mistral": "mistral-small-2603",
    "gpt-oss": "tinfoil/gpt-oss-120b",
    "gemma": "tinfoil/gemma4-31b",
}


def resolve_model(name: str | None) -> str:
    if not name:
        return DEFAULT_MODEL
    n = name.strip()
    if n in MODEL_LABELS:
        return n
    low = n.lower()
    if low in MODEL_ALIASES:
        return MODEL_ALIASES[low]
    if low in _LIVE_MODELS:
        return _LIVE_MODELS[low]
    for k, v in MODEL_ALIASES.items():
        if k.lower() == low:
            return v
    for fam in sorted(MODEL_FAMILY, key=len, reverse=True):
        if low.startswith(fam):
            return MODEL_FAMILY[fam]
    return n

_LIVE_MODELS: dict = {}


def note_live_models(models: List[dict]) -> None:
    global _LIVE_MODELS
    out = {}
    for m in models:
        mid = (m.get("id") or "").strip()
        if mid:
            out[mid.lower()] = mid
    if out:
        _LIVE_MODELS = out


def parse_models(data) -> List[dict]:
    models = data.get("models") if isinstance(data, dict) else data
    if not isinstance(models, list):
        return []
    return [m for m in models if isinstance(m, dict)]


def fetch_model_catalog(timeout: float = 10.0, proxy: Optional[str] = None) -> List[dict]:
    url = f"{BASE}/duckchat/v1/models"
    req = urllib.request.Request(url, headers={"accept": "application/json", "user-agent": REAL_UA})
    handlers = []
    if proxy and proxy.lower().startswith(("http://", "https://")):
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    with urllib.request.build_opener(*handlers).open(req, timeout=timeout) as r:
        models = parse_models(json.loads(r.read().decode("utf-8")))
    note_live_models(models)
    return models


class DuckAIError(Exception):
    pass


class DuckAIRateLimit(DuckAIError):
    pass


class _Null:
    banned = False

_NULL = _Null()


def _normalize_proxy(proxy: str | None) -> dict:
    if not proxy:
        return {}
    p = proxy.strip()
    m = re.match(
        r"^(?P<scheme>[a-zA-Z][a-zA-Z0-9+.\-]*)://(?:(?P<user>[^:@]+):(?P<pwd>[^@]*)@)?(?P<host>.+)$",
        p,
    )
    if not m:
        return {"server": f"http://{p}"}
    server = f"{m.group('scheme')}://{m.group('host')}"
    out: dict = {"server": server}
    if m.group("user"):
        out["username"] = m.group("user")
        out["password"] = m.group("pwd") or ""
    return out

_INIT_SCRIPT = r"""
Object.defineProperty(navigator,'webdriver',{get:()=>undefined});
window.__duckai = {chunks:[], done:false, err:null, rewrite:null, rewriteApplied:false};
(function(){
  const O = window.fetch;
  window.fetch = async function(u,o){
    o = o || {};
    if(typeof u === 'string' && u.includes('/duckchat/v1/chat')){
      const D = window.__duckai;
      D.chunks = []; D.done = false; D.err = null;
      const rw = D.rewrite; D.rewrite = null;
      if(rw && typeof o.body === 'string'){
        try{
          const j = JSON.parse(o.body);
          if(rw.model) j.model = rw.model;
          if(rw.reasoningEffort) j.reasoningEffort = rw.reasoningEffort;
          if(rw.canUseTools !== undefined) j.canUseTools = rw.canUseTools;
          if(rw.toolChoice){
            j.metadata = Object.assign({}, j.metadata);
            j.metadata.toolChoice = Object.assign({}, j.metadata.toolChoice, rw.toolChoice);
          }
          o = Object.assign({}, o, {body: JSON.stringify(j)});
          D.rewriteApplied = true;
        }catch(e){}
      }
      const r = await O.call(this, u, o);
      try{
        const reader = r.clone().body.getReader();
        const dec = new TextDecoder();
        (async function pump(){
          try{
            while(true){
              const {value,done} = await reader.read();
              if(done){ D.chunks.push(dec.decode()); D.done=true; break; }
              const s = dec.decode(value,{stream:true});
              D.chunks.push(s);
              if(s.indexOf('"action":"error"') !== -1) D.err = s;
            }
          }catch(e){ D.err = String(e); D.done = true; }
        })();
      }catch(e){ D.err = String(e); D.done = true; }
      return r;
    }
    return O.apply(this, arguments);
  };
})();
"""

_RESET_JS = r"""
(rw) => { window.__duckai = {chunks:[], done:false, err:null, rewrite: rw, rewriteApplied:false}; }
"""

_POLL_JS = r"""
(n) => {
  const D = window.__duckai || {chunks:[],done:false,err:null};
  const text = D.chunks.slice(n).join('');
  return {n: D.chunks.length, text, done: D.done, err: D.err, rewriteApplied: !!D.rewriteApplied};
}
"""

_models_js = r"""
async () => {
  const r = await fetch('/duckchat/v1/models', {headers: {accept: 'application/json'}});
  return {status: r.status, text: await r.text()};
}
"""


def _parse_event(line: str) -> Optional[dict]:
    line = line.strip()
    if not line.startswith("{"):
        if line.startswith("data:"):
            line = line[5:].strip()
        else:
            return None
    if line == "[DONE]" or not line.startswith("{"):
        return None
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


class Thought(str):
    pass


def _thought(ev: dict) -> Optional[str]:
    if ev.get("role") != "reasoning":
        return None
    st = ev.get("state")
    if st == "text-delta":
        return ev.get("text") or None
    if st == "part-start" and ev.get("partIndex"):
        return "\n\n"
    return None


_REWRITE_OK = True
_PROMPT_FALLBACK_LIMIT = 12000
WARM_MIN = float(os.getenv("DUCKAI_WARM_MIN", "2.0"))
WARM_MAX = float(os.getenv("DUCKAI_WARM_MAX", "7.0"))
PREWARM = os.getenv("DUCKAI_PREWARM", "1") not in ("0", "false", "False")


def _clamp_prompt(prompt: str, limit: int) -> str:
    marker = "\n…[context truncated]…\n"
    if limit <= len(marker) + 40:
        return prompt[:limit]
    head_n = max(1, limit // 10)
    tail_n = limit - head_n - len(marker)
    return prompt[:head_n] + marker + prompt[-tail_n:]


class _BrowserSession:

    def __init__(self, model: str, proxy: Optional[str], timeout: float, new_chat: bool = False) -> None:
        self.model = model
        self.proxy = proxy
        self.timeout = timeout
        self.new_chat = new_chat
        self._pw = None
        self.browser = None
        self.ctx = None
        self.page = None
        self._last_prompt: Optional[str] = None
        self._ready = False
        self.banned = False
        self._terms_ok = False
        self._page_opened_at = 0.0
        self._lock = asyncio.Lock()

    async def _ensure_ready(self) -> None:
        if self._ready:
            return
        self._pw = await async_playwright().start()
        launch: dict = {"headless": HEADLESS, "channel": "chrome"}
        if CHROME_PATH and os.path.exists(CHROME_PATH):
            launch["executable_path"] = CHROME_PATH
        launch["args"] = ["--disable-blink-features=AutomationControlled"]
        if self.proxy:
            launch["proxy"] = _normalize_proxy(self.proxy)
        self.browser = await self._pw.chromium.launch(**launch)
        self.ctx = await self.browser.new_context(user_agent=REAL_UA)
        await self.ctx.add_init_script(_INIT_SCRIPT)
        self._terms_ok = False
        self._ready = True

    async def _drop_page(self) -> None:
        if self.page is not None:
            try:
                await self.page.close()
            except Exception:
                pass
            self.page = None
        self._last_prompt = None

    async def _reset(self) -> None:
        await self._drop_page()
        try:
            if self.browser:
                await self.browser.close()
        except Exception:
            pass
        try:
            if self._pw:
                await self._pw.stop()
        except Exception:
            pass
        self.browser = None
        self.ctx = None
        self._pw = None
        self._ready = False

    async def _open_warmed_page(self):
        await self._ensure_ready()
        page = await self.ctx.new_page()
        await page.goto(BASE, wait_until="domcontentloaded", timeout=60000)
        self._page_opened_at = asyncio.get_event_loop().time()
        await self._wait_warm(page)
        self.page = page
        self._last_prompt = None
        return page

    async def _wait_warm(self, page, budget: float = 7.0) -> None:
        loop = asyncio.get_event_loop()
        deadline = loop.time() + budget
        while loop.time() < deadline:
            if loop.time() - self._page_opened_at >= WARM_MIN:
                try:
                    if await page.query_selector("textarea") is not None:
                        return
                except Exception:
                    return
            await page.wait_for_timeout(200)

    async def fetch_models(self) -> List[dict]:
        res = None
        for attempt in (0, 1):
            page = self.page
            if page is None or page.is_closed():
                async with self._lock:
                    if self.page is None or self.page.is_closed():
                        await self._open_warmed_page()
                    page = self.page
            try:
                res = await page.evaluate(_models_js)
                break
            except Exception:
                if attempt:
                    raise
        status = res["status"]
        text = res["text"]
        if status == 418 or "ERR_BN_LIMIT" in text:
            raise DuckAIRateLimit("duck.ai ERR_BN_LIMIT on models fetch (ip/fingerprint banned)")
        if status != 200:
            raise DuckAIError(f"models endpoint returned {status}")
        try:
            models = parse_models(json.loads(text))
        except json.JSONDecodeError:
            raise DuckAIError("models endpoint returned non-json")
        if not models:
            raise DuckAIError("models endpoint returned an empty list")
        note_live_models(models)
        return models

    def _continuation(self, prompt: str) -> Optional[str]:
        if self._last_prompt is None or self.page is None:
            return None
        if not prompt.startswith(self._last_prompt):
            return None
        tail = prompt[len(self._last_prompt):].strip()
        marks = list(re.finditer(r"(?m)^Human: ", tail))
        if len(marks) != 1:
            return None
        new_text = tail[marks[0].end():].strip()
        return new_text or None

    async def _open_chooser(self, page):
        main_btn = await page.query_selector('[data-testid="duckai-attach-button"]')
        if main_btn is not None:
            try:
                async with page.expect_file_chooser(timeout=3000) as fc:
                    await main_btn.click(force=True)
                return await fc.value
            except Exception:
                pass
        hints = ("attach", "upload", "photo", "file", "image", "add")
        for btn in await page.query_selector_all("button"):
            a = ((await btn.get_attribute("aria-label")) or "").lower()
            t = ((await btn.inner_text()) or "").strip()
            if not (any(h in a for h in hints) or t == "+"):
                continue
            try:
                async with page.expect_file_chooser(timeout=2500) as fc:
                    await btn.click(force=True)
                return await fc.value
            except Exception:
                pass
            entry = page.get_by_text(re.compile(r"photo|file|upload|attach|image", re.I)).first
            try:
                async with page.expect_file_chooser(timeout=2500) as fc:
                    await entry.click(force=True, timeout=1500)
                return await fc.value
            except Exception:
                await page.keyboard.press("Escape")
        raise DuckAIError("duck.ai attach control not found (page layout changed)")

    async def _attach(self, page, files) -> None:
        for f in files:
            item = {"name": f["name"], "mimeType": f["mime"], "buffer": f["data"]}
            inp = await page.query_selector("input[type=file][name=upload], input[type=file]")
            if inp is not None:
                await inp.set_input_files(item)
            else:
                chooser = await self._open_chooser(page)
                await chooser.set_files(item)
            await page.wait_for_timeout(800 + min(len(f["data"]) // 1000, 5000))

    async def _trigger_send(self, page, prompt: str, files=None) -> None:
        ta = await page.query_selector("textarea")
        if ta is None:
            raise DuckAIError("duck.ai textarea not found (page layout changed)")
        if files:
            await self._attach(page, files)
        raw = await ta.get_attribute("maxlength")
        limit = int(raw) if raw and raw.isdigit() and int(raw) > 0 else _PROMPT_FALLBACK_LIMIT
        if len(prompt) > limit:
            logger.warning("prompt %d chars exceeds duck.ai limit %d; truncating (head+tail kept)", len(prompt), limit)
            prompt = _clamp_prompt(prompt, limit)
        await ta.click()
        await ta.fill(prompt)
        await page.wait_for_timeout(300)
        sent = False
        for btn in await page.query_selector_all("button"):
            t = (await btn.inner_text() or "").strip()
            a = await btn.get_attribute("aria-label") or ""
            if t in ("Ask", "Send", "问", "发送") or a in ("Ask", "Send", "问", "发送"):
                await btn.click(force=True)
                sent = True
                break
        if not sent:
            await ta.press("Enter")
        await self._accept_terms(page)

    async def _accept_terms(self, page) -> None:
        if self._terms_ok:
            return
        labels = ("Continue", "Продолжить")
        for _ in range(12):
            await page.wait_for_timeout(300)
            for btn in await page.query_selector_all("button"):
                a = (await btn.get_attribute("aria-label") or "").strip()
                t = (await btn.inner_text() or "").strip()
                if a in labels or t in labels:
                    await btn.click(force=True)
                    self._terms_ok = True
                    logger.info("accepted duck.ai terms card")
                    return

    async def _iter_events(self, prompt: str, timeout: float, rewrite: Optional[dict], files=None) -> AsyncIterator[dict]:
        global _REWRITE_OK
        page_alive = self.page is not None and not self.page.is_closed()
        text = None
        if page_alive and not self.new_chat:
            text = self._continuation(prompt)
        if text is None:
            if page_alive:
                await self._drop_page()
            page = await self._open_warmed_page()
            text = prompt
        else:
            page = self.page

        await page.evaluate(_RESET_JS, rewrite if (rewrite and _REWRITE_OK) else None)
        try:
            await self._trigger_send(page, text, files)
        except Exception:
            await self._drop_page()
            raise
        buf = ""
        idx = 0
        saw_data = False
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            st = await page.evaluate(_POLL_JS, idx)
            idx = st["n"]
            if st.get("err"):
                if st["err"].startswith("Error:") or st["err"].startswith("TypeError"):
                    await self._drop_page()
                    raise DuckAIError(f"duck.ai stream read failed: {st['err']}")
                if rewrite and st.get("rewriteApplied") and "ERR_CHALLENGE" in st["err"]:
                    _REWRITE_OK = False
                    logger.warning("rewritten chat body drew ERR_CHALLENGE; body rewrite disabled")
                    await self._drop_page()
                    raise _RewriteRejected()
                self._raise_err(st["err"])
            new = st.get("text") or ""
            if new:
                if not saw_data and rewrite:
                    logger.info("rewrite %s: %s", "applied" if st.get("rewriteApplied") else "NOT applied", rewrite)
                saw_data = True
                buf += new
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    ev = _parse_event(line)
                    if ev is not None:
                        yield ev
            if st.get("done"):
                if buf.strip():
                    ev = _parse_event(buf)
                    if ev is not None:
                        yield ev
                if not saw_data:
                    await self._drop_page()
                    raise DuckAIError("Duck.ai closed the stream without a reply")
                self._last_prompt = prompt
                return
            await page.wait_for_timeout(200 if saw_data else 500)
        await self._drop_page()
        raise DuckAIError("timed out waiting for Duck.ai reply")

    async def send_stream_ui(self, prompt: str, timeout: float = 120.0, rewrite: Optional[dict] = None, files=None) -> AsyncIterator[str]:
        out = 0
        try:
            for attempt in (0, 1):
                try:
                    async with self._lock:
                        async for ev in self._iter_events(prompt, timeout, rewrite, files):
                            th = _thought(ev)
                            if th:
                                yield Thought(th)
                                continue
                            msg = ev.get("message")
                            if msg:
                                out += len(msg)
                                yield msg
                            elif ev.get("role") == "tool-invocation":
                                logger.info("duck tool: %s %s %s", ev.get("state"), ev.get("toolName"), str(ev.get("toolArguments"))[:150])
                    if not out:
                        logger.warning("duck.ai stream ended with no answer text")
                    return
                except _RewriteRejected:
                    if attempt == 0 and rewrite:
                        continue
                    raise
        finally:
            stats.add(len(prompt), out)

    async def send_ui(self, prompt: str, timeout: float = 120.0, rewrite: Optional[dict] = None, files=None) -> str:
        parts: List[str] = []
        async for tok in self.send_stream_ui(prompt, timeout, rewrite, files):
            if not isinstance(tok, Thought):
                parts.append(tok)
        return "".join(parts)
    _IMAGE_INSTRUCTION = (
        "请直接调用图像生成工具，根据以下描述生成一张图片，不要反问、不要解释过程。"
        "图像描述：{prompt}{size_hint}"
    )

    async def send_image_ui(
        self,
        prompt: str,
        timeout: float = 180.0,
        size: Optional[str] = None,
        rewrite_model: Optional[str] = None,
    ) -> dict:
        hint = ""
        if size:
            dims = re.split(r"[x×]", str(size))
            try:
                w, h = int(dims[0]), int(dims[1])
                hint = "（构图：横版宽幅）" if w > h else "（构图：竖版）" if h > w else "（构图：方形）"
            except (ValueError, IndexError):
                pass
        instruction = self._IMAGE_INSTRUCTION.format(prompt=prompt, size_hint=hint)
        rewrite = {"model": rewrite_model} if rewrite_model else None
        result = {"b64": None, "title": None, "gen_prompt": None, "text": ""}
        for attempt in (0, 1):
            try:
                async with self._lock:
                    async for ev in self._iter_events(instruction, timeout, rewrite):
                        if ev.get("message"):
                            result["text"] += ev["message"]
                        if ev.get("role") == "tool-invocation" and ev.get("state") == "call":
                            try:
                                result["gen_prompt"] = json.loads(ev.get("toolArguments") or "{}").get("imageGenPrompt")
                            except json.JSONDecodeError:
                                pass
                        data = ev.get("data")
                        if isinstance(data, dict):
                            if data.get("type") == "image-title":
                                result["title"] = data.get("title") or result["title"]
                            img = data.get("b64Image")
                            if img and data.get("status") == "success":
                                result["b64"] = img
                break
            except _RewriteRejected:
                if attempt == 0 and rewrite:
                    continue
                raise
        stats.add(len(instruction), len(result["text"]))
        if not result["b64"]:
            raise DuckAIError("Duck.ai returned no image (the model may have answered in text)")
        return result

    @staticmethod
    def _raise_err(text: str) -> None:
        m = re.search(r'"type"\s*:\s*"([^"]+)"', text)
        typ = m.group(1) if m else "error"
        if "ERR_BN_LIMIT" in text:
            raise DuckAIRateLimit("Duck.ai ERR_BN_LIMIT (IP/fingerprint banned)")
        if "ERR_CHALLENGE" in text:
            raise DuckAIError("Duck.ai ERR_CHALLENGE (challenge required)")
        raise DuckAIError(f"Duck.ai error: {typ}")

    async def close(self) -> None:
        try:
            if self.browser:
                await self.browser.close()
            if self._pw:
                await self._pw.stop()
        except Exception:
            pass


class _RewriteRejected(DuckAIError):
    pass


class DuckAISession:

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        proxies: Optional[List[str]] = None,
        timeout: float = 120.0,
        new_chat: bool = False,
    ) -> None:
        self.model = model
        self.timeout = timeout
        self.new_chat = new_chat
        if not proxies:
            self.proxies: List[Optional[str]] = [None]
        elif isinstance(proxies, str):
            self.proxies = [p.strip() or None for p in proxies.split(",")]
        else:
            self.proxies = [p.strip() or None for p in proxies]
        self._sessions: dict = {}
        self._order = list(range(len(self.proxies)))
        self._idx = 0

    def _next_proxy_index(self) -> Optional[int]:
        healthy = [i for i in self._order if not self._sessions.get(i, _NULL).banned]
        if not healthy:
            return None
        for i in range(len(self._order)):
            cand = (self._idx + i) % len(self._order)
            if not self._sessions.get(cand, _NULL).banned:
                self._idx = cand
                return cand
        return healthy[0]

    async def _session_for(self, idx: int) -> _BrowserSession:
        if idx not in self._sessions:
            self._sessions[idx] = _BrowserSession(
                self.model, self.proxies[idx], self.timeout, new_chat=self.new_chat
            )
        return self._sessions[idx]

    async def prewarm(self) -> None:
        if not PREWARM:
            return
        t0 = asyncio.get_event_loop().time()
        try:
            idx = self._next_proxy_index()
            if idx is None:
                return
            s = await self._session_for(idx)
            await s._ensure_ready()
            await s._open_warmed_page()
            logger.info("prewarmed browser+page in %.1fs", asyncio.get_event_loop().time() - t0)
        except Exception as e:
            logger.warning("prewarm failed (%s); serving lazily instead", e)

    async def fetch_models(self) -> List[dict]:
        idx = self._next_proxy_index()
        if idx is None:
            raise DuckAIRateLimit("all sessions failed (Duck.ai ban)")
        return await (await self._session_for(idx)).fetch_models()

    async def send(self, prompt: str, rewrite: Optional[dict] = None, max_rotations: int = 2, files=None) -> str:
        last_err: Optional[Exception] = None
        for _ in range(max(1, max_rotations)):
            idx = self._next_proxy_index()
            if idx is None:
                raise DuckAIRateLimit("all sessions failed (Duck.ai ban)")
            try:
                return await (await self._session_for(idx)).send_ui(prompt, self.timeout, rewrite, files)
            except DuckAIRateLimit as e:
                last_err = e
                self._sessions.get(idx).banned = True
                continue
            except DuckAIError:
                raise
            except Exception as e:
                await self._sessions[idx]._reset()
                raise DuckAIError(f"browser transport failed: {e}")
        raise last_err or DuckAIRateLimit("all sessions failed")

    async def send_stream(self, prompt: str, rewrite: Optional[dict] = None, max_rotations: int = 2, files=None) -> AsyncIterator[str]:
        last_err: Optional[Exception] = None
        for _ in range(max(1, max_rotations)):
            idx = self._next_proxy_index()
            if idx is None:
                raise DuckAIRateLimit("all sessions failed (Duck.ai ban)")
            try:
                async for tok in (await self._session_for(idx)).send_stream_ui(prompt, self.timeout, rewrite, files):
                    yield tok
                return
            except DuckAIRateLimit as e:
                last_err = e
                self._sessions.get(idx).banned = True
                continue
            except DuckAIError:
                raise
            except Exception as e:
                await self._sessions[idx]._reset()
                raise DuckAIError(f"browser transport failed: {e}")
        raise last_err or DuckAIRateLimit("all sessions failed")

    async def send_image(self, prompt: str, size: Optional[str] = None, max_rotations: int = 2) -> dict:
        last_err: Optional[Exception] = None
        for _ in range(max(1, max_rotations)):
            idx = self._next_proxy_index()
            if idx is None:
                raise DuckAIRateLimit("all sessions failed (duck.ai ban)")
            try:
                return await (await self._session_for(idx)).send_image_ui(
                    prompt, timeout=180.0, size=size, rewrite_model=self.model
                )
            except DuckAIRateLimit as e:
                last_err = e
                self._sessions.get(idx).banned = True
                continue
            except DuckAIError:
                raise
            except Exception as e:
                await self._sessions[idx]._reset()
                raise DuckAIError(f"browser transport failed: {e}")
        raise last_err or DuckAIRateLimit("all sessions failed")

    async def close(self) -> None:
        for s in self._sessions.values():
            await s.close()
