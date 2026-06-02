"""Defensive chat pipeline tracing (observe-only; never breaks chat)."""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Any
from uuid import uuid4

from backend.config import CONFIG

logger = logging.getLogger(__name__)

_trace_ctx: ContextVar[dict[str, Any] | None] = ContextVar("chat_trace_ctx", default=None)


def _debug_cfg() -> dict:
    return CONFIG.get("debug") or {}


def trace_enabled() -> bool:
    try:
        return bool(_debug_cfg().get("chat_trace_enabled", False))
    except Exception:
        return False


def latency_enabled() -> bool:
    try:
        return bool(_debug_cfg().get("latency_trace_enabled", False))
    except Exception:
        return False


def verbose_text() -> bool:
    try:
        return bool(_debug_cfg().get("chat_trace_verbose_text", False))
    except Exception:
        return False


def new_request_id() -> str:
    return str(uuid4())


def start_turn(
    *,
    request_id: str | None = None,
    character_id: str = "",
    session_id: str = "",
) -> str:
    """Initialize per-turn trace context. Returns request_id."""
    rid = request_id or new_request_id()
    if trace_enabled() or latency_enabled():
        try:
            _trace_ctx.set(
                {
                    "request_id": rid,
                    "character_id": character_id,
                    "session_id": session_id or character_id,
                    "ollama_call_ms": [],
                    "events": [],
                    "t0": time.perf_counter(),
                }
            )
        except Exception:
            pass
    return rid


def _ctx() -> dict[str, Any] | None:
    try:
        return _trace_ctx.get()
    except Exception:
        return None


def _safe_serialize(fields: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in fields.items():
        try:
            if val is None:
                out[key] = None
            elif isinstance(val, (str, int, float, bool)):
                if key in ("raw_first_output", "retry_raw_outputs") and isinstance(val, str):
                    if not verbose_text() and len(val) > 500:
                        out[key] = val[:500] + "…"
                    else:
                        out[key] = val
                elif isinstance(val, list) and key in ("parsed_bursts", "final_bursts", "retry_raw_outputs"):
                    out[key] = val
                else:
                    out[key] = val
            else:
                out[key] = json.loads(json.dumps(val, default=str))
        except Exception:
            out[key] = repr(val)[:200]
    return out


def chat_trace(event: str, **fields: Any) -> None:
    """Log structured trace line; never raises."""
    if not trace_enabled():
        return
    try:
        ctx = _ctx()
        payload: dict[str, Any] = {"event": event, **_safe_serialize(fields)}
        if ctx:
            payload["request_id"] = ctx.get("request_id")
            ctx.setdefault("events", []).append(payload)
        logger.info("chat_trace %s", json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass


def record_ollama_ms(ms: float) -> None:
    if not (trace_enabled() or latency_enabled()):
        return
    try:
        ctx = _ctx()
        if ctx is not None:
            ctx.setdefault("ollama_call_ms", []).append(round(ms, 2))
    except Exception:
        pass


def finish_turn(**fields: Any) -> None:
    """Emit final turn summary."""
    if not (trace_enabled() or latency_enabled()):
        return
    try:
        ctx = _ctx()
        total_ms = None
        if ctx and ctx.get("t0") is not None:
            total_ms = round((time.perf_counter() - ctx["t0"]) * 1000, 2)
        extra = dict(fields)
        if total_ms is not None:
            extra["total_ms"] = total_ms
        if ctx:
            extra.setdefault("ollama_call_ms", ctx.get("ollama_call_ms", []))
            extra.setdefault("request_id", ctx.get("request_id"))
        chat_trace("turn_done", **extra)
    except Exception:
        pass
    finally:
        try:
            _trace_ctx.set(None)
        except Exception:
            pass


@contextmanager
def latency_span(name: str):
    """Sync timing wrapper; re-raises exceptions unchanged."""
    if not latency_enabled():
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        try:
            ms = (time.perf_counter() - t0) * 1000
            if name == "ollama_chat":
                record_ollama_ms(ms)
            chat_trace("latency", span=name, ms=round(ms, 2))
        except Exception:
            pass


@asynccontextmanager
async def async_latency_span(name: str):
    """Async timing wrapper; re-raises exceptions unchanged."""
    if not latency_enabled():
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        try:
            ms = (time.perf_counter() - t0) * 1000
            if name == "ollama_chat":
                record_ollama_ms(ms)
            chat_trace("latency", span=name, ms=round(ms, 2))
        except Exception:
            pass
