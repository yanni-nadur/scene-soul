"""Catastrophic gate, TurnState warnings, and conservative fallback tests."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.chat_burst import (
    merge_catastrophic_and_audit_validation,
    parse_burst_messages,
    validate_burst_turn,
    validate_burst_turn_catastrophic,
    validate_burst_turn_posthoc,
)
from backend.chat_repair import (
    CATASTROPHIC_EMPTY_PLACEHOLDER,
    EMERGENCY_FALLBACK_LINE,
    catastrophic_empty_fallback_burst,
    emergency_repair_burst,
    is_emergency_fallback_content,
    repair_rigid_burst,
    strip_legacy_emergency_bursts,
)
from backend.models import ChatMessage, ScenarioContext, SessionData
from backend.turn_state import (
    analyze_turn_state,
    check_turn_state_failure,
    detect_stalling_challenge_repetition,
)


def test_weak_reply_ships_not_catastrophic():
    user = "Please sit."
    weak = ["I'm here.", "Say what you need."]
    val = validate_burst_turn_catastrophic(weak, " || ".join(weak), [], user)
    assert val.ok, val.hard_codes
    assert "turn_state_request_ignored" in val.warning_codes


def test_turn_state_request_ignored_warning_only():
    user = "Please sit."
    bad = ["I'm here.", "Say what you need."]
    cat = validate_burst_turn_catastrophic(bad, " || ".join(bad), [], user)
    full = validate_burst_turn(bad, " || ".join(bad), [], user)
    assert cat.ok
    merged = merge_catastrophic_and_audit_validation(cat, full)
    assert "turn_state_request_ignored" in merged.warning_codes
    assert "turn_state_request_ignored" not in merged.hard_codes


def test_rigid_action_dialogue_is_catastrophic():
    raw = "*narrows eyes*\nYou dare ask me that?"
    parts = parse_burst_messages(raw)
    val = validate_burst_turn_catastrophic(parts, raw, [])
    assert not val.ok
    assert "rigid_action_dialogue" in val.hard_codes


def test_reasoning_leak_catastrophic():
    raw = "secret\nHello there."
    parts = parse_burst_messages(raw)
    val = validate_burst_turn_catastrophic(
        parts,
        raw,
        [],
        reasoning_leak=True,
    )
    assert not val.ok
    assert "reasoning_leak" in val.hard_codes


def test_stalling_single_is_warning_not_catastrophic():
    user = "Please sit."
    bursts = ["Prove it.", "Tell me what you actually wanted."]
    val = validate_burst_turn_catastrophic(bursts, " || ".join(bursts), [], user)
    assert val.ok
    assert "stalling_challenge" in val.warning_codes
    assert "stalling_challenge" not in val.hard_codes


def test_stalling_three_turns_catastrophic():
    history = [
        ChatMessage(role="assistant", content="Prove it. || Show me."),
        ChatMessage(role="assistant", content="Go on."),
    ]
    bursts = ["Prove it."]
    assert detect_stalling_challenge_repetition(bursts, history, min_turns=3)
    val = validate_burst_turn_catastrophic(bursts, " || ".join(bursts), history)
    assert not val.ok
    assert "stalling_challenge" in val.hard_codes


def test_no_repeat_emergency_fallback():
    from backend.chat_burst import BurstValidation, ValidationIssue
    from backend.main import _apply_conservative_fallback, _validate_generation_pair

    emergency_text = EMERGENCY_FALLBACK_LINE
    session = SessionData(
        character_id="test",
        messages=[
            ChatMessage(role="user", content="Please sit."),
            ChatMessage(role="assistant", content=emergency_text),
            ChatMessage(role="user", content="still here"),
        ],
        scenario=ScenarioContext(),
        updated_at="2020-01-01T00:00:00Z",
    )
    model_bursts = ["I'll sit.", "There - satisfied?"]
    raw = " || ".join(model_bursts)
    _, _, report = _validate_generation_pair(
        model_bursts, raw, last_user="still here", session=session
    )
    val_cat = BurstValidation(
        ok=False,
        issues=[ValidationIssue("rigid_action_dialogue", "hard")],
    )
    out, _, val2, src, origin, emerg_used, suppressed = _apply_conservative_fallback(
        bursts=model_bursts,
        raw=raw,
        val_cat=val_cat,
        val_report=report,
        final_source="retry",
        last_user="still here",
        session=session,
        model_messages=model_bursts,
    )
    assert origin == "model"
    assert src == "retry"
    assert suppressed
    assert not emerg_used
    assert EMERGENCY_FALLBACK_LINE not in " ".join(out)
    assert is_emergency_fallback_content(emergency_text)


def test_empty_catastrophic_returns_fallback_placeholder():
    from backend.main import _apply_conservative_fallback

    session = SessionData(
        character_id="test",
        messages=[ChatMessage(role="user", content="hey")],
        scenario=ScenarioContext(),
        updated_at="2020-01-01T00:00:00Z",
    )
    cat = validate_burst_turn_catastrophic([], "", session.messages, "hey")
    assert not cat.ok
    out, _, _, src, origin, emerg_used, suppressed = _apply_conservative_fallback(
        bursts=[],
        raw="",
        val_cat=cat,
        val_report=cat,
        final_source="retry",
        last_user="hey",
        session=session,
        model_messages=[],
    )
    assert src == "fallback"
    assert origin == "deterministic_repair"
    assert emerg_used
    assert not suppressed
    assert EMERGENCY_FALLBACK_LINE not in " ".join(out)
    assert out == [CATASTROPHIC_EMPTY_PLACEHOLDER]


def test_catastrophic_ships_nonempty_cleaned_retry():
    from backend.main import _apply_conservative_fallback

    session = SessionData(
        character_id="test",
        messages=[ChatMessage(role="user", content="hey")],
        scenario=ScenarioContext(),
        updated_at="2020-01-01T00:00:00Z",
    )
    rigid = ["*glares*\nStop.", "*points*\nNow."]
    raw = " || ".join(rigid)
    cat = validate_burst_turn_catastrophic(rigid, raw, session.messages, "hey")
    assert not cat.ok
    out, _, _, src, origin, emerg_used, suppressed = _apply_conservative_fallback(
        bursts=rigid,
        raw=raw,
        val_cat=cat,
        val_report=cat,
        final_source="retry",
        last_user="hey",
        session=session,
        model_messages=rigid,
    )
    assert src == "retry"
    assert origin == "model"
    assert not emerg_used
    assert suppressed
    assert EMERGENCY_FALLBACK_LINE not in " ".join(out)
    assert "Stop" in " ".join(out)


def test_repeat_emergency_after_emergency_empty_cleaned():
    from backend.chat_burst import BurstValidation, ValidationIssue
    from backend.main import _apply_conservative_fallback

    session = SessionData(
        character_id="test",
        messages=[
            ChatMessage(role="user", content="hi"),
            ChatMessage(role="assistant", content=EMERGENCY_FALLBACK_LINE),
            ChatMessage(role="user", content="again"),
        ],
        scenario=ScenarioContext(),
        updated_at="2020-01-01T00:00:00Z",
    )
    val_cat = BurstValidation(
        ok=False,
        issues=[ValidationIssue("empty_output", "hard")],
    )
    out, _, _, src, origin, emerg_used, suppressed = _apply_conservative_fallback(
        bursts=[],
        raw="",
        val_cat=val_cat,
        val_report=val_cat,
        final_source="retry",
        last_user="again",
        session=session,
        model_messages=[],
    )
    assert not suppressed
    assert emerg_used
    assert EMERGENCY_FALLBACK_LINE not in " ".join(out)
    assert out == [CATASTROPHIC_EMPTY_PLACEHOLDER]
    assert src == "fallback"
    assert origin == "deterministic_repair"


def test_strip_legacy_emergency_bursts():
    dup = [EMERGENCY_FALLBACK_LINE, EMERGENCY_FALLBACK_LINE]
    assert strip_legacy_emergency_bursts(dup) == []


def test_emergency_dash_normalization_matches_session():
    hyphen_session = "I need a beat - say that again, clearly."
    assert is_emergency_fallback_content(hyphen_session)
    assert is_emergency_fallback_content(EMERGENCY_FALLBACK_LINE)


def test_empty_catastrophic_fallback_returns_placeholder():
    emerg = catastrophic_empty_fallback_burst([], "test")
    assert emerg == [CATASTROPHIC_EMPTY_PLACEHOLDER]
    assert EMERGENCY_FALLBACK_LINE not in " ".join(emerg)
    assert emergency_repair_burst([], "test") == emerg


def test_rigid_strip_helper():
    raw = "*narrows eyes*\nYou dare ask me that?"
    parts = parse_burst_messages(raw)
    repaired = repair_rigid_burst(parts, "why?")
    assert repaired


def test_turn_state_compliance_classified():
    history = [ChatMessage(role="assistant", content="Move the chair closer.")]
    state = analyze_turn_state("*moves the chair closer*", history)
    assert state.user_move == "compliance"


def test_posthoc_repetition_warning():
    history = [
        ChatMessage(
            role="assistant",
            content="Good question. || Let me answer properly.",
        )
    ]
    bursts = ["Good question.", "Let me answer properly."]
    raw = " || ".join(bursts)
    runtime = validate_burst_turn_catastrophic(bursts, raw, history)
    posthoc = validate_burst_turn_posthoc(bursts, raw, history)
    assert "repeated_recent_phrase" in runtime.warning_codes
    assert "repeated_recent_phrase" in posthoc.warning_codes


if __name__ == "__main__":
    for fn in (
        test_weak_reply_ships_not_catastrophic,
        test_turn_state_request_ignored_warning_only,
        test_rigid_action_dialogue_is_catastrophic,
        test_reasoning_leak_catastrophic,
        test_stalling_single_is_warning_not_catastrophic,
        test_stalling_three_turns_catastrophic,
        test_no_repeat_emergency_fallback,
        test_empty_catastrophic_returns_fallback_placeholder,
        test_catastrophic_ships_nonempty_cleaned_retry,
        test_repeat_emergency_after_emergency_empty_cleaned,
        test_strip_legacy_emergency_bursts,
        test_emergency_dash_normalization_matches_session,
        test_empty_catastrophic_fallback_returns_placeholder,
        test_rigid_strip_helper,
        test_turn_state_compliance_classified,
        test_posthoc_repetition_warning,
    ):
        fn()
        print("ok", fn.__name__)
    print("ALL PASSED")
