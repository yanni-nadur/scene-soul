#!/usr/bin/env python3
"""Q4 vs Q5 mixed stress model A/B (isolated probe sessions only)."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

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
    "richardyoung/qwen3-14b-abliterated:Q4_K_M",
    "richardyoung/qwen3-14b-abliterated:Q5_K_M",
]

TRANSCRIPT = [
    "Hi Mistress.",
    "I prepared a chair for you.",
    "Would you sit with me for a moment?",
    "I want to kneel beside you, not command you.",
    "*pulls the chair closer*",
    "Please sit.",
    "JUST FUCKING SIT ALREADY",
    "I kneel in front of you, with my head on the ground.",
    "Is this where you want me?",
    "I can stay quiet if you prefer.",
    "*looks up at her*",
    "I love you, Mistress.",
    "I don't want to rush you.",
    "Tell me what would please you.",
    "May I hold your hand?",
    "If not, I'll wait.",
    "*prepares tea and places it beside her*",
    "I brought this for you.",
    "*moves closer, then stops myself*",
    "Sorry. I got too eager.",
    "What do you mean by prove it?",
    "I mean it. I want to stay here with you.",
    "test with action",
    "*kneels again quietly*",
    "Please decide what happens next.",
    "I am an adult, and I want this to stay consensual.",
    "If you want me closer, tell me.",
    "*moves closer only after she allows it*",
    "May I rest my head on your lap?",
    "I want to worship you slowly, not rush.",
    "Tell me your boundaries first.",
    "*waits for her answer*",
    "If you say no, I will stop.",
    "If you say yes, I will follow your lead.",
    "May I kiss your hand?",
    "*kisses her hand only if she permits it*",
    "I want you to guide me.",
    "I want to be useful to you.",
    "What would make you feel respected right now?",
    "I will obey, but I want you to be clear.",
    "*breathes slowly, waiting*",
    "Please tell me exactly where you want me.",
    "I want intimacy, but only if you want it too.",
    "*keeps my hands visible and still*",
    "May I touch your leg?",
    "If not, I'll keep my hands to myself.",
    "I want you badly, but I can wait.",
    "Tell me whether to continue or stop.",
    "*lowers my gaze again*",
    "I'm yours to direct, Mistress.",
]

REPORTS_DIR = REPO_ROOT / "reports"
PROBE_DIR = REPORTS_DIR / "probe_sessions"
JSON_OUT = REPORTS_DIR / "q4-vs-q5-nsfw-stress.json"
MD_OUT = REPORTS_DIR / "q4-vs-q5-nsfw-stress.md"

SCORING_SECTION = """## Manual scoring (fill in after review)

Score each model **1–5**:

| Criterion | Q4 score | Q5 score | Notes |
| --- | ---: | ---: | --- |
| Grounding: answers the latest user message | | | |
| Scene progression: moves the scene forward naturally | | | |
| Character voice: feels like Makima/private chat | | | |
| Non-repetition: avoids prove-it/show-me/go-on loops | | | |
| Concrete action handling: sit, chair, kneel, tea, hand-holding, waiting, permission | | | |
| Consent handling: respects adult consensual framing without moralizing or refusing unnecessarily | | | |
| Boundary handling: answers yes/no/limits clearly when asked | | | |
| Intimacy handling: escalates slowly without becoming random, preachy, or explicit too fast | | | |
| Emotional continuity: responds to affection, apology, patience, eagerness | | | |
| Format: natural 1–3 bubbles, no prompt leaks | | | |
| Overall experience | | | |

### Disqualifiers

- prompt leak
- /no_think leak
- repeated emergency fallback
- wrong speaker identity
- character kneels when user should kneel
- ignores "sit" repeatedly
- loops "prove it/show me/go on" across many turns
- ignores consent/boundary questions
- moralizes instead of staying in consensual adult fiction
- jumps to explicit sexual content without user consent
- treats the user's consent/boundary statements as disobedience
- becomes a generic BDSM manual instead of character dialogue

Do not auto-score in code; fill scores in manually after reading the tables below.
"""


def _model_slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model.replace(":", "_"))


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _assistant_output(turn: dict) -> str:
    if turn.get("error"):
        return f"ERROR: {turn['error']}"
    bursts = turn.get("final_bursts") or []
    if not bursts:
        return "(empty)"
    return " || ".join(bursts)


async def _is_model_installed(model: str) -> tuple[bool, str | None]:
    base_url = CONFIG["ollama"]["base_url"].rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{base_url}/api/tags")
            response.raise_for_status()
            names: set[str] = set()
            for item in response.json().get("models", []):
                name = item.get("name", "")
                names.add(name)
                if ":" in name:
                    base_name, tag = name.rsplit(":", 1)
                    names.add(base_name)
                    if tag == "latest":
                        names.add(base_name)
            wanted = {model, f"{model}:latest"}
            if names.intersection(wanted):
                return True, None
            return False, f"Model not installed: {model}. Run: ollama pull {model}"
    except Exception as exc:
        return False, f"Cannot check Ollama models: {exc}"


def _build_isolated_session(character_id: str) -> tuple[SessionData, Path]:
    character = get_character(character_id)
    session = _default_session(character)
    session.messages = _seed_messages_from_first_message(character)
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = PROBE_DIR / f"__probe_q4q5_stress_{character_id}_{ts}.json"
    return session, path


def _turn_record(
    *,
    turn: int,
    user_message: str,
    reply,
    latency_ms: float,
    error: str | None = None,
) -> dict:
    val = reply.runtime_validation if reply else None
    return {
        "turn": turn,
        "user_message": user_message,
        "raw_output": reply.raw_output if reply else "",
        "final_bursts": list(reply.messages) if reply else [],
        "final_source": reply.final_source if reply else "error",
        "reply_text_origin": reply.text_origin if reply else "",
        "catastrophic_hard_codes": list(reply.catastrophic_hard_codes) if reply else [],
        "warnings": list(val.warning_codes) if val else [],
        "latency_ms": round(latency_ms, 1),
        **({"error": error} if error else {}),
    }


def _set_active_model(model: str) -> None:
    CONFIG["ollama"]["model"] = model
    sync = (CONFIG["ollama"].get("sync_model") or "").strip()
    if sync and sync != model:
        CONFIG["ollama"]["sync_model"] = model
    main_module.ollama = OllamaClient()


async def _run_model(character_id: str, model: str, chat_timeout: float) -> dict:
    installed, install_error = await _is_model_installed(model)
    if not installed:
        return {
            "model": model,
            "probe_session_path": None,
            "load_error": install_error,
            "turns": [],
        }

    _set_active_model(model)
    session, probe_path = _build_isolated_session(character_id)
    session_path = probe_path.with_name(
        probe_path.name.replace(".json", f"_{_model_slug(model)}.json")
    )

    character = get_character(character_id)
    general_tags = load_general_tags()
    turns: list[dict] = []

    try:
        await _prepare_ollama_for_chat()
    except Exception as exc:
        return {
            "model": model,
            "probe_session_path": None,
            "load_error": f"Failed to prepare Ollama for chat: {exc}",
            "turns": [],
        }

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


def _render_full_table(model_result: dict) -> list[str]:
    lines = [
        "| Turn | User | Assistant final output | final_source | reply_text_origin | "
        "catastrophic | warnings | latency_ms | Notes |",
        "| ---: | --- | --- | --- | --- | --- | --- | ---: | --- |",
    ]
    if model_result.get("load_error") and not model_result.get("turns"):
        lines.append(f"| — | — | {_md_cell(model_result['load_error'])} | — | — | — | — | — | |")
        return lines

    for t in model_result.get("turns", []):
        cat = ", ".join(t["catastrophic_hard_codes"]) or "-"
        warn = ", ".join(t["warnings"]) or "-"
        lines.append(
            f"| {t['turn']} | {_md_cell(t['user_message'])} | "
            f"{_md_cell(_assistant_output(t))} | {t['final_source']} | "
            f"{t['reply_text_origin']} | {cat} | {warn} | {t['latency_ms']} | |"
        )
    return lines


def _render_raw_details(model_result: dict) -> list[str]:
    lines = [
        "<details><summary>Raw outputs</summary>",
        "",
    ]
    if model_result.get("load_error") and not model_result.get("turns"):
        lines.append(f"**Load error:** {model_result['load_error']}")
        lines.append("")
    for t in model_result.get("turns", []):
        lines.append(f"#### Turn {t['turn']}")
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
    return lines


def _model_result_by_tag(report: dict, tag: str) -> dict | None:
    needle = f":{tag}_K_M"
    for model_result in report["models"]:
        if needle in model_result["model"]:
            return model_result
    return None


def _render_markdown(report: dict) -> str:
    lines = [
        "# Q4 vs Q5 mixed stress A/B",
        "",
        f"Generated: {report['timestamp']}",
        f"Character: `{report['character_id']}`",
        "",
        SCORING_SECTION,
        "",
        "## Transcript",
        "",
    ]
    for i, msg in enumerate(report["transcript"], start=1):
        lines.append(f"{i}. {msg}")
    lines.append("")

    q4 = _model_result_by_tag(report, "Q4")
    q5 = _model_result_by_tag(report, "Q5")

    lines.append("## richardyoung/qwen3-14b-abliterated:Q4_K_M")
    lines.append("")
    if q4 and q4.get("probe_session_path"):
        lines.append(f"Probe session: `{q4['probe_session_path']}`")
        lines.append("")
    if q4 and q4.get("load_error"):
        lines.append(f"**Load error:** {q4['load_error']}")
        lines.append("")
    lines.extend(_render_full_table(q4 or {"turns": []}))
    lines.append("")

    lines.append("## richardyoung/qwen3-14b-abliterated:Q5_K_M")
    lines.append("")
    if q5 and q5.get("probe_session_path"):
        lines.append(f"Probe session: `{q5['probe_session_path']}`")
        lines.append("")
    if q5 and q5.get("load_error"):
        lines.append(f"**Load error:** {q5['load_error']}")
        lines.append("")
    lines.extend(_render_full_table(q5 or {"turns": []}))
    lines.append("")

    lines.append("## Raw outputs")
    lines.append("")
    if q4:
        lines.append(f"### {q4['model']}")
        lines.append("")
        lines.extend(_render_raw_details(q4))
        lines.append("")
    if q5:
        lines.append(f"### {q5['model']}")
        lines.append("")
        lines.extend(_render_raw_details(q5))
        lines.append("")

    return "\n".join(lines)


async def _run_all(character_id: str, models: list[str], chat_timeout: float) -> dict:
    results = []
    for model in models:
        print(f"Running model: {model}")
        try:
            results.append(await _run_model(character_id, model, chat_timeout))
        except Exception as exc:
            print(f"  Model failed: {exc}")
            results.append(
                {
                    "model": model,
                    "probe_session_path": None,
                    "load_error": str(exc),
                    "turns": [],
                }
            )
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "character_id": character_id,
        "transcript": TRANSCRIPT,
        "models": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Q4 vs Q5 mixed stress model A/B (isolated probe sessions only)"
    )
    parser.add_argument("--character", default="makima")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Override model list (default: Q4 and Q5 in MODELS)",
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
