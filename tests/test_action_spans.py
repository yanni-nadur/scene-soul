"""Action span detection — asterisks for actions vs emphasis."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.action_spans import is_action_span, strip_non_action_asterisks
from backend.chat_roleplay import clean_roleplay_output, format_roleplay_block


def test_emphasis_labels_are_not_actions():
    assert not is_action_span("Slaveboy")
    assert not is_action_span("Toyslut")
    assert not is_action_span("Pussyboy")


def test_physical_narration_is_action():
    inner = (
        "leans back with a slow, deliberate exhale, her fingers tracing the leash as she smirks"
    )
    assert is_action_span(inner)
    assert is_action_span("steps closer")
    assert is_action_span("chuckles")


def test_strip_non_action_asterisks_inline():
    raw = "How about... *Slaveboy* . Or *Toyslut* . Or *Pussyboy* ."
    assert strip_non_action_asterisks(raw) == "How about... Slaveboy . Or Toyslut . Or Pussyboy ."


def test_format_roleplay_keeps_real_actions():
    raw = (
        "*leans back with a slow exhale, her fingers tracing the leash as she smirks*\n\n"
        "More vulgar? How... eager.\n\n"
        "How about... *Slaveboy* . Or *Toyslut* ."
    )
    out = format_roleplay_block(raw)
    assert "*leans back with a slow exhale" in out
    assert "*Slaveboy*" not in out
    assert "Slaveboy" in out


def test_clean_roleplay_output_strips_emphasis():
    raw = "Hello. *Slaveboy* there."
    cleaned = clean_roleplay_output(raw)
    assert "*Slaveboy*" not in cleaned
    assert "Slaveboy" in cleaned


def test_clean_roleplay_output_repairs_broken_lines():
    raw = """How about...

Slutboy

. Or...

Fuckmeboy"""
    cleaned = clean_roleplay_output(raw)
    assert cleaned == "How about... Slutboy. Or... Fuckmeboy"
