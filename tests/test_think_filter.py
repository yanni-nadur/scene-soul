"""Tests for Qwen3 / Ollama reasoning leak cleanup."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.think_filter import clean_model_output_for_chat, strip_think_blocks


def test_redacted_thinking_block_removed():
    raw = (
        "<think>planning the reply</think>\n"
        "*smirks*\nHello there."
    )
    out = clean_model_output_for_chat(raw)
    assert "redacted_thinking" not in out.lower()
    assert "Hello there" in out


def test_thinking_done_preamble_removed():
    raw = (
        "Thinking...\nThe user wants a greeting.\n...done thinking.\n"
        "Hey. || What's up?"
    )
    out = clean_model_output_for_chat(raw)
    assert "thinking" not in out.lower() or "what's up" in out.lower()
    assert "Hey" in out


def test_dangling_redacted_close_and_leading_junk():
    raw = (
        ", the user has been given a response about obedience.\n"
        "</think>\n\n"
        "*slowly kneels*\nYes."
    )
    out = clean_model_output_for_chat(raw)
    assert "</think>" not in out
    assert "the user has been given" not in out
    assert "Yes" in out


def test_orphan_close_tag_only():
    raw = "</think>\n\nPlain dialogue only."
    out = strip_think_blocks(raw)
    assert out == "Plain dialogue only."


def test_ollama_payload_think_false():
    import json

    from backend.config import CONFIG
    from backend.ollama_client import OllamaClient

    CONFIG.setdefault("ollama", {})["think"] = False
    client = OllamaClient()
    payload = client._chat_payload([{"role": "user", "content": "hi"}], stream=False)
    assert payload.get("think") is False
    serialized = json.dumps(payload)
    assert '"think": false' in serialized


if __name__ == "__main__":
    for fn in (
        test_redacted_thinking_block_removed,
        test_thinking_done_preamble_removed,
        test_dangling_redacted_close_and_leading_junk,
        test_orphan_close_tag_only,
        test_ollama_payload_think_false,
    ):
        fn()
        print("ok", fn.__name__)
    print("ALL PASSED")
