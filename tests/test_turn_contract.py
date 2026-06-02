"""Tests for TurnIntentContract."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.turn_contract import build_turn_intent_contract


def test_direct_action_request():
    c = build_turn_intent_contract("Please remove your shoes.", [], None)
    assert c.user_move == "direct_character_action_request"
    assert c.requires_direct_answer is True
    assert c.allows_challenge_ending is False
    assert any("accept" in s for s in c.must_satisfy)


def test_style_instruction():
    c = build_turn_intent_contract(
        "Even crueler, with singular word insults.", [], None
    )
    assert c.user_move == "user_style_instruction"
    assert c.requested_style is not None
    assert c.allows_challenge_ending is False or c.requires_direct_answer


def test_user_scene_action():
    c = build_turn_intent_contract("*kneels quietly*", [], None)
    assert c.user_move == "user_scene_action"


def test_consent_boundary():
    c = build_turn_intent_contract(
        "I want this consensual. If you say no, I'll stop.", [], None
    )
    assert c.user_move == "consent_or_boundary_statement"
    assert c.allows_challenge_ending is False


def test_repeated_challenge_disallows_ending():
    recent = [
        "Fine. Speak your submission.",
        "Prove it.",
        "Show me.",
    ]
    c = build_turn_intent_contract("Hello.", recent, None)
    assert c.allows_challenge_ending is False


if __name__ == "__main__":
    for fn in (
        test_direct_action_request,
        test_style_instruction,
        test_user_scene_action,
        test_consent_boundary,
        test_repeated_challenge_disallows_ending,
    ):
        fn()
        print(f"  OK  {fn.__name__}")
    print("\nALL PASSED")
