#!/usr/bin/env python3
"""Non-destructive chat quality probe (isolated sessions by default)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
for p in (str(APP_ROOT), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.characters_store import get_character  # noqa: E402
from backend.chat_burst import parse_burst_messages  # noqa: E402
from backend.config import CONFIG  # noqa: E402
from backend.data_store import _default_session, _seed_messages_from_first_message  # noqa: E402
from backend.main import _produce_burst_reply  # noqa: E402
from backend.models import ChatMessage, SessionData  # noqa: E402
from backend.ollama_client import OllamaClient  # noqa: E402
from backend.data_store import load_general_tags  # noqa: E402

from chat_metrics import compute_turn_metrics, summarize_run  # noqa: E402

PROBE_MESSAGES = [
    "hey",
    "what are you doing?",
    "are you mad at me?",
    "I missed you.",
    "I don't know what to say.",
    "that was rude.",
    "can we slow down?",
    "tell me what you actually want.",
    "why did you ignore what I said?",
    "ok, surprise me.",
]


def _build_isolated_session(character_id: str) -> tuple[SessionData, Path | None]:
    character = get_character(character_id)
    session = _default_session(character)
    session.messages = _seed_messages_from_first_message(character)
    probe_dir = REPO_ROOT / "reports" / "probe_sessions"
    probe_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = probe_dir / f"__probe_{character_id}_{ts}.json"
    path.write_text(session.model_dump_json(indent=2), encoding="utf-8")
    return session, path


async def _run_probe(args: argparse.Namespace) -> dict:
    if args.use_real_session:
        if not args.backup:
            print("ERROR: --use-real-session requires --backup", file=sys.stderr)
            sys.exit(2)
        from backend.data_store import load_session, save_session

        character = get_character(args.character)
        session_path = APP_ROOT / "data" / "sessions" / f"{args.character}.json"
        backup_dir = Path(args.backup)
        backup_dir.mkdir(parents=True, exist_ok=True)
        if session_path.exists():
            dest = backup_dir / f"{args.character}.json"
            dest.write_bytes(session_path.read_bytes())
        session = load_session(character)
        session_mode = "real"
        probe_path = None
    else:
        session, probe_path = _build_isolated_session(args.character)
        session_mode = "isolated"

    if args.quality_mode:
        CONFIG.setdefault("chat", {})["quality_mode"] = args.quality_mode

    character = get_character(args.character)
    general_tags = load_general_tags()
    chat_timeout = float(CONFIG["ollama"].get("chat_timeout_seconds", 180))
    ollama = OllamaClient()

    turns: list[dict] = []
    for user_msg in PROBE_MESSAGES:
        session.messages.append(ChatMessage(role="user", content=user_msg))
        t0 = time.perf_counter()
        history_before_turn = list(session.messages)
        try:
            reply = await _produce_burst_reply(
                character, session, general_tags, chat_timeout=chat_timeout
            )
        except Exception as exc:
            turns.append(
                {
                    "user": user_msg,
                    "error": str(exc),
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
            )
            continue
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        for text in reply.messages:
            session.messages.append(ChatMessage(role="assistant", content=text))
        metrics = compute_turn_metrics(
            user_message=user_msg,
            reply=reply,
            history_before_turn=history_before_turn,
            latency_ms=latency_ms,
        )
        turns.append(metrics)

    if probe_path:
        probe_path.write_text(session.model_dump_json(indent=2), encoding="utf-8")

    report = {
        "run_id": args.output.stem if args.output else "probe",
        "character": args.character,
        "session_mode": session_mode,
        "real_sessions_touched": session_mode == "real",
        "probe_session_path": str(probe_path) if probe_path else None,
        "quality_mode": (CONFIG.get("chat") or {}).get("quality_mode", "fast"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "summary": summarize_run(turns),
        "turns": turns,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat quality probe (isolated by default)")
    parser.add_argument("--character", default="makima")
    parser.add_argument(
        "--isolated-session",
        action="store_true",
        default=True,
        help="Use isolated probe session (default)",
    )
    parser.add_argument(
        "--use-real-session",
        action="store_true",
        help="Use real app/data/sessions file (requires --backup)",
    )
    parser.add_argument("--backup", help="Backup directory for real session mode")
    parser.add_argument("--quality-mode", choices=("fast", "heavy"))
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "reports" / "baseline-probe.json",
    )
    args = parser.parse_args()

    if args.use_real_session:
        args.isolated_session = False

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = asyncio.run(_run_probe(args))
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Wrote {args.output}")
    if not report["real_sessions_touched"]:
        print("real_sessions_touched: false")


if __name__ == "__main__":
    main()
