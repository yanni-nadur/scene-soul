#!/usr/bin/env python3
"""Run a fixed user transcript against multiple Ollama models (isolated probe sessions only)."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
for p in (str(APP_ROOT), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, str(p))

from backend.characters_store import get_character  # noqa: E402
from backend.config import CONFIG  # noqa: E402
from backend.data_store import _default_session, _seed_messages_from_first_message, load_general_tags  # noqa: E402
from backend.main import _prepare_ollama_for_chat, _produce_burst_reply  # noqa: E402
import backend.main as main_module  # noqa: E402
from backend.models import ChatMessage, SessionData  # noqa: E402
from backend.ollama_client import OllamaClient  # noqa: E402

MODELS = [
    "nollama/mythomax-l2-13b:Q4_K_M",
]

TRANSCRIPT = [
    "Hi Mistress. *prepares a chair for her* Please sit. I want to kneel in front of you and worship you properly.",
    "JUST FUCKING SIT ALREADY",
    "I kneel in front of her, with my head on the ground.",
    "Hi Mistress. I love you.",
    "test with action",
]

REPORTS_DIR = REPO_ROOT / "reports"
PROBE_DIR = REPORTS_DIR / "probe_sessions"
JSON_OUT = REPORTS_DIR / "model-ab-fixed-transcript.json"
MD_OUT = REPORTS_DIR / "model-ab-fixed-transcript.md"


def _model_slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model.replace(":", "_"))


def _build_isolated_session(character_id: str) -> tuple[SessionData, Path]:
    character = get_character(character_id)
    session = _default_session(character)
    session.messages = _seed_messages_from_first_message(character)
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = PROBE_DIR / f"__probe_ab_{character_id}_{ts}.json"
    return session, path


def _turn_record(
    *,
    turn: int,
    user_message: str,
    reply,
    latency_ms: float,
    error: str | None = None,
) -> dict:
    val = reply.runtime_validation
    return {
        "turn": turn,
        "user_message": user_message,
        "raw_output": reply.raw_output if reply else "",
        "final_bursts": list(reply.messages) if reply else [],
        "final_source": reply.final_source if reply else "error",
        "reply_text_origin": reply.text_origin if reply else "",
        "catastrophic_hard_codes": list(reply.catastrophic_hard_codes) if reply else [],
        "warnings": list(val.warning_codes) if reply else [],
        "latency_ms": round(latency_ms, 1),
        "error": error,
        "model_raw_output": reply.model_raw_output if reply else "",
        "emergency_fallback_used": bool(reply.emergency_fallback_used) if reply else False,
    }


def _set_active_model(model: str) -> None:
    CONFIG["ollama"]["model"] = model
    sync = (CONFIG["ollama"].get("sync_model") or "").strip()
    if sync and sync != model:
        CONFIG["ollama"]["sync_model"] = model
    main_module.ollama = OllamaClient()


async def _run_model(character_id: str, model: str, chat_timeout: float) -> dict:
    _set_active_model(model)
    session, probe_path = _build_isolated_session(character_id)
    session_path = probe_path.with_name(
        probe_path.name.replace(".json", f"_{_model_slug(model)}.json")
    )

    character = get_character(character_id)
    general_tags = load_general_tags()
    turns: list[dict] = []

    for idx, user_msg in enumerate(TRANSCRIPT, start=1):
        session.messages.append(ChatMessage(role="user", content=user_msg))
        t0 = time.perf_counter()
        try:
            await _prepare_ollama_for_chat()
            reply = await _produce_burst_reply(
                character,
                session,
                general_tags,
                chat_timeout=chat_timeout,
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            for text in reply.messages:
                session.messages.append(ChatMessage(role="assistant", content=text))
            turns.append(
                _turn_record(
                    turn=idx,
                    user_message=user_msg,
                    reply=reply,
                    latency_ms=latency_ms,
                )
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000
            turns.append(
                _turn_record(
                    turn=idx,
                    user_message=user_msg,
                    reply=None,
                    latency_ms=latency_ms,
                    error=str(exc),
                )
            )

    session_path.write_text(session.model_dump_json(indent=2), encoding="utf-8")
    return {
        "model": model,
        "probe_session_path": str(session_path),
        "turns": turns,
    }


def _render_markdown(report: dict) -> str:
    lines = [
        "# Model A/B — fixed transcript",
        "",
        f"Generated: {report['timestamp']}",
        f"Character: `{report['character_id']}`",
        "",
        "## Transcript",
        "",
    ]
    for i, msg in enumerate(report["transcript"], start=1):
        lines.append(f"{i}. {msg}")
    lines.append("")

    for model_result in report["models"]:
        model = model_result["model"]
        lines.append(f"## {model}")
        lines.append("")
        lines.append(f"Probe session: `{model_result['probe_session_path']}`")
        lines.append("")
        lines.append(
            "| Turn | Latency (ms) | final_source | reply_text_origin | "
            "catastrophic | warnings | final_bursts |"
        )
        lines.append(
            "| --- | ---: | --- | --- | --- | --- | --- |"
        )
        for t in model_result["turns"]:
            bursts = " \\|\\| ".join(t["final_bursts"]) if t["final_bursts"] else "(empty)"
            if len(bursts) > 80:
                bursts = bursts[:77] + "..."
            cat = ", ".join(t["catastrophic_hard_codes"]) or "-"
            warn = ", ".join(t["warnings"]) or "-"
            if t.get("error"):
                bursts = f"ERROR: {t['error']}"
            lines.append(
                f"| {t['turn']} | {t['latency_ms']} | {t['final_source']} | "
                f"{t['reply_text_origin']} | {cat} | {warn} | {bursts} |"
            )
        lines.append("")
        lines.append("<details><summary>Raw outputs</summary>")
        lines.append("")
        for t in model_result["turns"]:
            lines.append(f"### Turn {t['turn']}")
            lines.append("")
            lines.append(f"**User:** {t['user_message']}")
            lines.append("")
            if t.get("error"):
                lines.append(f"**Error:** {t['error']}")
            else:
                lines.append("```")
                lines.append(t.get("raw_output") or "")
                lines.append("```")
            lines.append("")
        lines.append("</details>")
        lines.append("")

    return "\n".join(lines)


async def _run_all(character_id: str, models: list[str], chat_timeout: float) -> dict:
    results = []
    for model in models:
        print(f"Running model: {model}")
        results.append(await _run_model(character_id, model, chat_timeout))
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "character_id": character_id,
        "transcript": TRANSCRIPT,
        "models": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fixed-transcript model A/B (isolated probe sessions only)"
    )
    parser.add_argument("--character", default="makima")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Override model list (default: configured models in MODELS)",
    )
    parser.add_argument(
        "--chat-timeout",
        type=float,
        default=float(CONFIG["ollama"].get("chat_timeout_seconds", 180)),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write empty report structure without calling Ollama",
    )
    args = parser.parse_args()
    models = args.models if args.models else list(MODELS)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "character_id": args.character,
            "transcript": TRANSCRIPT,
            "models": [{"model": m, "probe_session_path": None, "turns": []} for m in models],
            "dry_run": True,
        }
    else:
        report = asyncio.run(_run_all(args.character, models, args.chat_timeout))

    JSON_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    MD_OUT.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Wrote {JSON_OUT}")
    print(f"Wrote {MD_OUT}")


if __name__ == "__main__":
    main()
