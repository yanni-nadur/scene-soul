import asyncio
import json
from typing import AsyncIterator

import httpx

from backend.chat_trace import async_latency_span
from backend.config import CONFIG
from backend.models import ChatMessage
from backend.think_filter import ThinkStreamFilter, clean_model_output_for_chat


def format_ollama_error(exc: BaseException) -> str:
    if isinstance(exc, asyncio.TimeoutError):
        return (
            "Ollama timed out (model may be reloading after the previous image). "
            "Wait a moment and try again. If this keeps happening, avoid clicking "
            "the black CMD window while generating."
        )
    if isinstance(exc, httpx.TimeoutException):
        return "Ollama request timed out. The model may still be loading."
    if isinstance(exc, httpx.ConnectError):
        return "Cannot connect to Ollama. Is it running at http://127.0.0.1:11434?"
    if isinstance(exc, httpx.HTTPStatusError):
        body = ""
        try:
            body = exc.response.text[:200]
        except Exception:
            pass
        return f"Ollama HTTP {exc.response.status_code}: {body or exc}"
    text = str(exc).strip()
    return text or exc.__class__.__name__


class OllamaClient:
    def __init__(self) -> None:
        cfg = CONFIG["ollama"]
        self.base_url = cfg["base_url"].rstrip("/")
        self.model = cfg["model"]
        self.fallback_model = cfg.get("fallback_model")
        raw_sync = (cfg.get("sync_model") or "").strip()
        self.sync_model = raw_sync if raw_sync else self.model
        self.sync_fallback_to_chat = bool(cfg.get("sync_fallback_to_chat", True))
        self.think = cfg.get("think", False)
        self._lock = asyncio.Lock()

    def _chat_options(self) -> dict:
        cfg = CONFIG.get("chat") or {}
        opts: dict = {}
        for key in ("temperature", "top_p", "repeat_penalty", "num_predict"):
            if key in cfg and cfg[key] is not None:
                opts[key] = cfg[key]
        if str(cfg.get("quality_mode", "fast")).strip().lower() == "heavy":
            heavy_map = {
                "heavy_temperature": "temperature",
                "heavy_top_p": "top_p",
                "heavy_repeat_penalty": "repeat_penalty",
                "heavy_num_predict": "num_predict",
            }
            for src, dst in heavy_map.items():
                if src in cfg and cfg[src] is not None:
                    opts[dst] = cfg[src]
        return opts

    def _chat_payload(
        self,
        messages: list[dict],
        stream: bool,
        *,
        model: str | None = None,
        use_chat_options: bool = True,
    ) -> dict:
        payload: dict = {
            "model": model or self.model,
            "messages": messages,
            "stream": stream,
        }
        # API flag + /no_think in prompts (Qwen3 may still leak without both).
        if not self.think:
            payload["think"] = False
        if use_chat_options:
            opts = self._chat_options()
            if opts:
                payload["options"] = opts
        return payload

    async def _post_chat(self, payload: dict, timeout: float = 300.0) -> httpx.Response:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
            if response.status_code == 404 and self.fallback_model:
                payload["model"] = self.fallback_model
                response = await client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            return response

    async def chat(
        self,
        messages: list[dict],
        timeout: float = 300.0,
        *,
        model: str | None = None,
        use_chat_options: bool = True,
        options_override: dict | None = None,
    ) -> str:
        async with self._lock:
            async with async_latency_span("ollama_chat"):
                payload = self._chat_payload(
                    messages,
                    stream=False,
                    model=model,
                    use_chat_options=use_chat_options,
                )
                if options_override:
                    payload.setdefault("options", {}).update(options_override)
                response = await self._post_chat(payload, timeout=timeout)
                data = response.json()
                msg = data.get("message", {})
                content = msg.get("content") or ""
                if self.think:
                    content = content + (msg.get("thinking") or "")
                else:
                    # Some builds put reasoning in `thinking` even when think:false.
                    leaked = (msg.get("thinking") or "").strip()
                    if leaked and leaked not in content:
                        content = f"{content}\n{leaked}" if content else leaked
                return clean_model_output_for_chat(content)

    async def chat_sync(self, messages: list[dict], timeout: float = 300.0) -> str:
        """Context sync: smaller NSFW-aware model, no chat sampling options."""
        try:
            return await self.chat(
                messages,
                timeout=timeout,
                model=self.sync_model,
                use_chat_options=False,
            )
        except Exception:
            if self.sync_fallback_to_chat and self.sync_model != self.model:
                return await self.chat(
                    messages,
                    timeout=timeout,
                    model=self.model,
                    use_chat_options=False,
                )
            raise

    def stream_chat(self, messages: list[dict]) -> AsyncIterator[str]:
        return self._stream_chat(self._chat_payload(messages, stream=True))

    async def _stream_chat(self, payload: dict) -> AsyncIterator[str]:
        async with httpx.AsyncClient(timeout=300.0) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
            ) as response:
                if response.status_code == 404 and self.fallback_model:
                    payload["model"] = self.fallback_model
                    async with client.stream(
                        "POST",
                        f"{self.base_url}/api/chat",
                        json=payload,
                    ) as fallback_response:
                        fallback_response.raise_for_status()
                        async for chunk in self._iter_stream(fallback_response):
                            yield chunk
                    return

                response.raise_for_status()
                async for chunk in self._iter_stream(response):
                    yield chunk

    async def _iter_stream(self, response: httpx.Response) -> AsyncIterator[str]:
        filt = ThinkStreamFilter()
        async for line in response.aiter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = data.get("message", {})
            chunk = msg.get("content") or ""
            if not chunk.strip():
                chunk = msg.get("thinking") or ""
            if chunk:
                out = filt.feed(chunk)
                if out:
                    yield out
            if data.get("done"):
                tail = filt.finish()
                if tail:
                    yield tail
                break

    async def unload_model(self) -> None:
        """Free GPU VRAM before Stable Diffusion generation."""
        async with self._lock:
            payload = {
                "model": self.model,
                "prompt": "",
                "keep_alive": 0,
            }
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    await client.post(f"{self.base_url}/api/generate", json=payload)
            except httpx.HTTPError:
                pass

    async def is_model_loaded(self) -> bool:
        """True if this chat model is currently in Ollama memory."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/api/ps")
                response.raise_for_status()
                models = response.json().get("models") or []
        except httpx.HTTPError:
            return False

        target = self.model.split(":")[0]
        for entry in models:
            name = (entry.get("model") or entry.get("name") or "").split(":")[0]
            if name == target:
                return True
        return False

    async def warm_model(self) -> None:
        """Pre-load chat model after an image freed VRAM (best-effort)."""
        if await self.is_model_loaded():
            return
        async with self._lock:
            if await self.is_model_loaded():
                return
            payload = {
                "model": self.model,
                "prompt": "ok",
                "stream": False,
                "keep_alive": "10m",
            }
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    await client.post(f"{self.base_url}/api/generate", json=payload)
            except httpx.HTTPError:
                pass

    def to_ollama_messages(
        self,
        system_prompt: str,
        history: list[ChatMessage],
        *,
        turn_suffix: str = "",
        prefix_messages: list[ChatMessage] | None = None,
    ) -> list[dict]:
        prompt = system_prompt
        if not self.think:
            prompt = f"{system_prompt}\n/no_think"
        messages = [{"role": "system", "content": prompt}]
        for msg in prefix_messages or []:
            role = "user" if msg.role == "user" else "assistant"
            messages.append({"role": role, "content": msg.content})
        for msg in history:
            role = "user" if msg.role == "user" else "assistant"
            content = msg.content
            if not self.think and role == "user" and msg is history[-1]:
                content = f"/no_think {content}"
                if turn_suffix.strip():
                    content = f"{content}\n\n{turn_suffix.strip()}"
            messages.append({"role": role, "content": content})
        return messages
