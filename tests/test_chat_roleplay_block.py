"""Roleplay-block response mode tests."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.chat_burst import validate_burst_turn_catastrophic
from backend.chat_repair import (
    CATASTROPHIC_EMPTY_PLACEHOLDER,
    EMERGENCY_FALLBACK_LINE,
)
from backend.chat_roleplay import (
    ROLEPLAY_BLOCK_GLOBAL_RULES,
    build_roleplay_retry_instruction,
    build_roleplay_turn_instruction,
    clean_roleplay_output,
    format_roleplay_block,
    get_response_mode,
    has_prompt_leak,
    roleplay_to_messages,
    sync_outfit_from_confirmed_roleplay_text,
    validate_roleplay_block_catastrophic,
)
from backend.models import ChatMessage
from backend.roleplay_quality import (
    audit_roleplay_against_contract,
    build_contract_retry_instruction,
)
from backend.turn_contract import build_turn_intent_contract
from backend.image_prompt import build_sd_prompt
from backend.main import (
    _apply_roleplay_conservative_fallback,
    _apply_roleplay_outfit_sync,
    _validate_roleplay_pair,
)
from backend.prompt_builder import build_system_prompt
from backend.models import Character, GeneralTags, ScenarioContext, SessionData
from backend.scene_state import apply_roleplay_scene_update


def test_get_response_mode_defaults_burst():
    from backend.config import CONFIG

    original = (CONFIG.get("chat") or {}).get("response_mode")
    try:
        CONFIG.setdefault("chat", {})["response_mode"] = "burst"
        assert get_response_mode() == "burst"
        CONFIG["chat"]["response_mode"] = "roleplay_block"
        assert get_response_mode() == "roleplay_block"
        CONFIG["chat"]["response_mode"] = "invalid"
        assert get_response_mode() == "burst"
    finally:
        if original is None:
            CONFIG.get("chat", {}).pop("response_mode", None)
        else:
            CONFIG["chat"]["response_mode"] = original


def test_roleplay_returns_one_message():
    block = (
        "*She glances down, unhurried.*\n\n"
        "You wanted an answer. Here it is.\n\n"
        "Stay where you are."
    )
    messages = roleplay_to_messages(block)
    assert len(messages) == 1
    assert messages[0] == block


def test_multiline_preserved():
    raw = "Line one.\n\n*steps closer*\n\nLine three."
    cleaned = clean_roleplay_output(raw)
    assert "\n\n" in cleaned
    assert "*steps closer*" in cleaned


def test_accidental_bursts_normalized_to_paragraphs():
    raw = "First part. || Second part. || Third."
    cleaned = clean_roleplay_output(raw)
    assert "||" not in cleaned
    assert "First part." in cleaned
    assert "Third." in cleaned
    assert len(roleplay_to_messages(cleaned)) == 1


def test_burst_validators_bypassed_for_rigid_shape():
    rigid = "*narrows eyes*\nYou dare ask me that?"
    burst_val = validate_burst_turn_catastrophic([rigid], rigid, [])
    roleplay_val = validate_roleplay_block_catastrophic(rigid, [])
    assert not burst_val.ok
    assert "rigid_action_dialogue" in burst_val.hard_codes
    assert roleplay_val.ok


def test_too_many_bubbles_bypassed_in_roleplay():
    parts = ["One.", "Two.", "Three.", "Four.", "Five."]
    raw = " || ".join(parts)
    burst_val = validate_burst_turn_catastrophic(parts, raw, [])
    roleplay_val = validate_roleplay_block_catastrophic(clean_roleplay_output(raw), [])
    assert "too_many_bubbles" in burst_val.hard_codes
    assert roleplay_val.ok


def test_prompt_leak_caught():
    leaked = (
        "You are roleplaying as the character described below. "
        "*smirks* Hello."
    )
    assert has_prompt_leak(leaked)
    val = validate_roleplay_block_catastrophic(leaked, [])
    assert not val.ok
    assert "prompt_leak" in val.hard_codes


def test_thinking_leak_caught():
    val = validate_roleplay_block_catastrophic("Hello there.", [], reasoning_leak=True)
    assert not val.ok
    assert "reasoning_leak" in val.hard_codes


def test_no_think_stripped_and_control_leak_caught_if_remaining():
    raw = "/no_think *looks up* Hello."
    cleaned = clean_roleplay_output(raw)
    assert "/no_think" not in cleaned.lower()
    assert "Hello." in cleaned
    val_dirty = validate_roleplay_block_catastrophic("/no_think only", [])
    assert not val_dirty.ok
    assert "control_leak" in val_dirty.hard_codes


def test_empty_output_catastrophic():
    val = validate_roleplay_block_catastrophic("", [])
    assert not val.ok
    assert "empty_output" in val.hard_codes


def test_retry_instruction_has_no_burst_separators():
    msg = build_roleplay_retry_instruction(reasons=["prompt_leak"])
    assert "||" in msg
    assert "Do not use ||" in msg or "do not use ||" in msg.lower()


def test_retry_no_emergency_line():
    bad = EMERGENCY_FALLBACK_LINE
    val_cat, val_report = _validate_roleplay_pair(bad, last_user="Hi.")
    (
        result,
        _raw,
        _val,
        _src,
        _origin,
        emergency_used,
        _suppressed,
    ) = _apply_roleplay_conservative_fallback(
        block=bad,
        val_cat=val_cat,
        val_report=val_report,
        final_source="retry",
    )
    assert EMERGENCY_FALLBACK_LINE not in " ".join(result)
    assert emergency_used or not result or result[0] != EMERGENCY_FALLBACK_LINE


def test_catastrophic_empty_placeholder_not_emergency_line():
    val_cat, val_report = _validate_roleplay_pair("", last_user="Hi.")
    result, raw, _, src, _, emergency_used, _ = _apply_roleplay_conservative_fallback(
        block="",
        val_cat=val_cat,
        val_report=val_report,
        final_source="retry",
    )
    assert emergency_used
    assert src == "fallback"
    assert result == [CATASTROPHIC_EMPTY_PLACEHOLDER]
    assert EMERGENCY_FALLBACK_LINE not in raw


def test_api_shape_single_content_contract():
    """Document expected SSE payload: one content field, not a burst list."""
    block = "Paragraph one.\n\nParagraph two."
    payload = {"content": block, "response_mode": "roleplay_block"}
    assert payload["response_mode"] == "roleplay_block"
    assert "messages" not in payload
    assert payload["content"].count("\n\n") >= 1


def test_format_roleplay_block_multiple_inline_actions():
    raw = "Dialogue one. *steps closer* Dialogue two. *glances over* Dialogue three."
    expected = (
        "Dialogue one.\n\n"
        "*steps closer*\n\n"
        "Dialogue two.\n\n"
        "*glances over*\n\n"
        "Dialogue three."
    )
    assert format_roleplay_block(raw) == expected


def test_format_roleplay_block_action_at_start():
    raw = "*steps closer* Dialogue after."
    expected = "*steps closer*\n\nDialogue after."
    assert format_roleplay_block(raw) == expected


def test_format_roleplay_block_action_at_end():
    raw = "Dialogue before. *smirks slowly*"
    expected = "Dialogue before.\n\n*smirks slowly*"
    assert format_roleplay_block(raw) == expected


def test_format_roleplay_block_idempotent():
    raw = "Dialogue one. *action one* Dialogue two."
    once = format_roleplay_block(raw)
    twice = format_roleplay_block(once)
    assert once == twice


def test_format_roleplay_block_preserves_all_actions():
    raw = "A. *steps left* B. *glances over* C. *smirks*"
    out = format_roleplay_block(raw)
    assert "*steps left*" in out
    assert "*glances over*" in out
    assert "*smirks*" in out
    assert out.count("*") == 6


def test_roleplay_sse_content_is_formatted():
    raw = "Hello. *steps closer* Stay."
    formatted = clean_roleplay_output(raw)
    assert formatted == format_roleplay_block(raw)
    assert "\n\n*steps closer*\n\n" in formatted
    result, raw_out, _, _, _, _, _ = _apply_roleplay_conservative_fallback(
        block=raw,
        val_cat=validate_roleplay_block_catastrophic(formatted, []),
        val_report=validate_roleplay_block_catastrophic(formatted, []),
        final_source="first_pass",
    )
    assert result[0] == formatted
    assert raw_out == formatted


MAKima_OUTFIT = [
    "white dress shirt",
    "black necktie",
    "black trousers",
    "black dress shoes",
    "rolled sleeves",
    "fitted clothing",
    "business attire",
    "professional",
    "immaculate appearance",
    "polished shoes",
    "neat braid",
    "government agent aesthetic",
]


def test_outfit_sync_removes_shoes_generic():
    assistant = (
        "Very well.\n\n"
        "*she lifts her foot and removes her shoe, then the other, placing them neatly beside her*"
    )
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(MAKima_OUTFIT, assistant)
    assert "black dress shoes" in removed
    assert "polished shoes" in removed
    assert "black dress shoes" not in updated
    assert "polished shoes" not in updated
    assert "black necktie" in updated


def test_outfit_sync_removes_jacket_generic():
    outfit = MAKima_OUTFIT + ["black jacket"]
    assistant = "*she shrugs off her jacket and sets it over the chair*"
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(outfit, assistant)
    assert "black jacket" in removed
    assert "black jacket" not in updated


def test_outfit_sync_removes_necktie_alias():
    assistant = "*she loosens and removes her tie, letting it fall to her lap*"
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(MAKima_OUTFIT, assistant)
    assert "black necktie" in removed
    assert "black necktie" not in updated


def test_outfit_sync_removes_gloves_plural():
    outfit = MAKima_OUTFIT + ["white gloves"]
    assistant = "*she pulls off her gloves and sets them aside*"
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(outfit, assistant)
    assert "white gloves" in removed
    assert "white gloves" not in updated


def test_outfit_sync_touching_item_does_not_remove():
    assistant = "*her fingers trace the edge of her black dress shoes*"
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(MAKima_OUTFIT, assistant)
    assert removed == []
    assert updated == MAKima_OUTFIT


def test_outfit_sync_refusal_does_not_remove():
    assistant = "No.\n\n*she will not remove her shoes, keeping them on*"
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(MAKima_OUTFIT, assistant)
    assert removed == []
    assert "black dress shoes" in updated


def test_user_request_alone_does_not_remove():
    user_request = "Please remove your shoes."
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(MAKima_OUTFIT, user_request)
    assert removed == []
    assert updated == MAKima_OUTFIT


def test_roleplay_reply_updates_scenario_current_outfit():
    session = SessionData(
        character_id="makima",
        scenario=ScenarioContext(current_outfit=list(MAKima_OUTFIT)),
        updated_at="2026-01-01T00:00:00Z",
    )
    assistant = (
        "*she slips off her black dress shoes and sets them beside the chair*"
    )
    formatted = format_roleplay_block(assistant)
    _apply_roleplay_outfit_sync(session, formatted)
    assert "black dress shoes" not in session.scenario.current_outfit
    assert "polished shoes" not in session.scenario.current_outfit


def test_image_prompt_no_removed_outfit_tag():
    character = Character(
        id="makima",
        name="Makima",
        appearance="1girl, adult woman, auburn hair",
        personality="test",
        initial_outfit="black dress shoes, polished shoes, black necktie",
        first_message="Hi.",
    )
    scenario = ScenarioContext(current_outfit=list(MAKima_OUTFIT))
    general = GeneralTags(tags=["anime style"])

    _, scene_before, _ = build_sd_prompt(character, scenario, general)
    assert "black dress shoes" in scene_before
    assert "polished shoes" in scene_before

    assistant = "*she removes one shoe, then the other*"
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(
        scenario.current_outfit, assistant
    )
    scenario.current_outfit = updated
    assert removed

    _, scene_after, _ = build_sd_prompt(character, scenario, general)
    assert "black dress shoes" not in scene_after.lower()
    assert "polished shoes" not in scene_after.lower()


def test_outfit_sync_live_unbuckles_shoes_and_places_them():
    assistant = (
        "*Her gaze flickers with mild amusement, then she slowly unbuckles her "
        "polished black dress shoes with deliberate precision, placing them neatly "
        "beside her chair.*"
    )
    updated, removed, trace = sync_outfit_from_confirmed_roleplay_text(
        MAKima_OUTFIT, assistant
    )
    assert trace["removal_pattern_group"] == ["B"]
    assert "black dress shoes" in removed
    assert "polished shoes" in removed
    assert "black dress shoes" not in updated
    assert "polished shoes" not in updated


def test_outfit_sync_live_unbuckles_shoes_without_asterisks():
    """Live failure case: prose block without *...* wrappers."""
    assistant = (
        "Her gaze flickers with mild amusement, then she slowly unbuckles her "
        "polished black dress shoes with deliberate precision, placing them neatly "
        "beside her chair."
    )
    updated, removed, trace = sync_outfit_from_confirmed_roleplay_text(
        MAKima_OUTFIT, assistant
    )
    assert trace["removal_pattern_group"] == ["B"]
    assert "black dress shoes" in removed
    assert "polished shoes" in removed


def test_outfit_sync_unfastens_jacket_and_drapes_it():
    outfit = MAKima_OUTFIT + ["black jacket"]
    assistant = "*she unfastens her black jacket and drapes it over the chair*"
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(outfit, assistant)
    assert "black jacket" in removed
    assert "black jacket" not in updated


def test_outfit_sync_loosens_tie_and_lets_it_fall():
    assistant = "*she loosens her tie and lets it fall onto the desk*"
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(
        MAKima_OUTFIT, assistant
    )
    assert "black necktie" in removed
    assert "black necktie" not in updated


def test_outfit_sync_steps_out_of_heels():
    assistant = "*she steps out of her heels and leaves them on the floor*"
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(
        MAKima_OUTFIT, assistant
    )
    assert "black dress shoes" in removed
    assert "polished shoes" in removed


def test_outfit_sync_unbuckles_without_separation_does_not_remove():
    assistant = "*she unbuckles the strap of her shoe, then smiles at you*"
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(
        MAKima_OUTFIT, assistant
    )
    assert removed == []
    assert "black dress shoes" in updated


def test_outfit_sync_touches_shoes_does_not_remove():
    assistant = "*her fingers trace the edge of her black dress shoes*"
    updated, removed, _trace = sync_outfit_from_confirmed_roleplay_text(
        MAKima_OUTFIT, assistant
    )
    assert removed == []
    assert "black dress shoes" in updated


def test_prompt_contains_turn_contract():
    msgs = [ChatMessage(role="user", content="Please remove your shoes.")]
    instr = build_roleplay_turn_instruction(msgs)
    assert "Turn contract:" in instr
    assert "direct_character_action_request" in instr
    assert "Challenge ending allowed" in instr


def test_prompt_contains_anti_challenge_rule():
    msgs = [ChatMessage(role="user", content="Hi.")]
    instr = build_roleplay_turn_instruction(msgs)
    assert "Prove it" in instr or "Speak" in ROLEPLAY_BLOCK_GLOBAL_RULES


def test_style_instruction_in_prompt():
    msgs = [ChatMessage(role="user", content="Singular word insults only.")]
    instr = build_roleplay_turn_instruction(msgs)
    assert "Requested style:" in instr


def test_prompt_includes_removed_items_as_negative_continuity():
    character = Character(
        id="makima",
        name="Makima",
        appearance="1girl",
        personality="test",
        initial_outfit="black dress shoes, polished shoes",
        first_message="Hi.",
    )
    session = SessionData(
        character_id="makima",
        scenario=ScenarioContext(
            current_outfit=["black dress shoes", "polished shoes", "white shirt"]
        ),
        updated_at="2026-01-01T00:00:00Z",
    )
    apply_roleplay_scene_update(
        session,
        character,
        "*she removes her black dress shoes and polished shoes, setting them beside the chair*",
    )
    prompt = build_system_prompt(
        character,
        session.scenario,
        GeneralTags(tags=[]),
        response_mode="roleplay_block",
        scene_state=session.scene_state,
    )
    assert "Character is NOT wearing:" in prompt
    assert "black dress shoes" in prompt
    assert "polished shoes" in prompt


def test_audit_repeated_speak_fails():
    contract = build_turn_intent_contract("Singular word insults.", [], None)
    contract.allows_challenge_ending = False
    audit = audit_roleplay_against_contract(
        "Fine.\n\nSpeak.",
        contract,
        ["Speak your submission.", "Prove it."],
    )
    assert audit.hard_fail
    assert audit.repeated_challenge_ending


def test_contract_retry_contains_reasons():
    contract = build_turn_intent_contract("Remove your shoes.", [], None)
    from backend.roleplay_quality import RoleplayQualityAudit

    audit = RoleplayQualityAudit(
        ok=False,
        hard_fail=True,
        reasons=["ignored_direct_action"],
    )
    msg = build_contract_retry_instruction(contract, audit)
    assert "ignored_direct_action" in msg
    assert "Turn contract" in msg or "must satisfy" in msg.lower()


def test_outfit_sync_almost_removes_but_stops_does_not_remove():
    assistant = "*she almost removes her shoes, then stops*"
    updated, removed, trace = sync_outfit_from_confirmed_roleplay_text(
        MAKima_OUTFIT, assistant
    )
    assert trace["negation_detected"] is True
    assert removed == []
    assert "black dress shoes" in updated


if __name__ == "__main__":
    tests = [
        test_get_response_mode_defaults_burst,
        test_roleplay_returns_one_message,
        test_multiline_preserved,
        test_accidental_bursts_normalized_to_paragraphs,
        test_burst_validators_bypassed_for_rigid_shape,
        test_too_many_bubbles_bypassed_in_roleplay,
        test_prompt_leak_caught,
        test_thinking_leak_caught,
        test_no_think_stripped_and_control_leak_caught_if_remaining,
        test_empty_output_catastrophic,
        test_retry_instruction_has_no_burst_separators,
        test_retry_no_emergency_line,
        test_catastrophic_empty_placeholder_not_emergency_line,
        test_api_shape_single_content_contract,
        test_format_roleplay_block_multiple_inline_actions,
        test_format_roleplay_block_action_at_start,
        test_format_roleplay_block_action_at_end,
        test_format_roleplay_block_idempotent,
        test_format_roleplay_block_preserves_all_actions,
        test_roleplay_sse_content_is_formatted,
        test_outfit_sync_removes_shoes_generic,
        test_outfit_sync_removes_jacket_generic,
        test_outfit_sync_removes_necktie_alias,
        test_outfit_sync_removes_gloves_plural,
        test_outfit_sync_touching_item_does_not_remove,
        test_outfit_sync_refusal_does_not_remove,
        test_user_request_alone_does_not_remove,
        test_roleplay_reply_updates_scenario_current_outfit,
        test_image_prompt_no_removed_outfit_tag,
        test_outfit_sync_live_unbuckles_shoes_and_places_them,
        test_outfit_sync_live_unbuckles_shoes_without_asterisks,
        test_outfit_sync_unfastens_jacket_and_drapes_it,
        test_outfit_sync_loosens_tie_and_lets_it_fall,
        test_outfit_sync_steps_out_of_heels,
        test_outfit_sync_unbuckles_without_separation_does_not_remove,
        test_outfit_sync_touches_shoes_does_not_remove,
        test_outfit_sync_almost_removes_but_stops_does_not_remove,
        test_prompt_contains_turn_contract,
        test_prompt_contains_anti_challenge_rule,
        test_style_instruction_in_prompt,
        test_prompt_includes_removed_items_as_negative_continuity,
        test_audit_repeated_speak_fails,
        test_contract_retry_contains_reasons,
    ]
    for fn in tests:
        fn()
        print(f"  OK  {fn.__name__}")
    print("\nALL PASSED")
