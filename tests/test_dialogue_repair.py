"""Dialogue repair tests."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.chat_roleplay import format_roleplay_block
from backend.dialogue_repair import repair_dialogue_paragraph, repair_roleplay_message


def test_repair_broken_name_list():
    raw = """How about...

Slutboy

. Or...

Fuckmeboy

. Or...

Dickslut

."""
    assert repair_dialogue_paragraph(raw) == (
        "How about... Slutboy. Or... Fuckmeboy. Or... Dickslut."
    )


def test_format_roleplay_block_merges_dialogue_lines():
    raw = """*leans forward, her fingers tightening around the leash as she smirks*

More? Oh, how delightful.

*her voice drops to a sultry purr, almost teasing*

How about...

Slutboy

. Or...

Fuckmeboy

. Or...

Dickslut

.

Your choice. But speak."""
    out = format_roleplay_block(raw)
    assert "*leans forward" in out
    assert "*her voice drops" in out
    assert "More? Oh, how delightful." in out
    assert "How about... Slutboy. Or... Fuckmeboy. Or... Dickslut." in out
    assert "Your choice. But speak." in out
    assert "\n.\n" not in out


def test_repair_roleplay_message_preserves_actions():
    raw = (
        "*steps closer*\n\n"
        "Hello.\n\n"
        "Line one\n"
        "Line two\n\n"
        "*smirks*"
    )
    out = repair_roleplay_message(raw)
    assert out.startswith("*steps closer*")
    assert "*smirks*" in out
    assert "Line one Line two" in out
