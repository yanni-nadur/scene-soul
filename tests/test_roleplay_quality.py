"""Tests for roleplay quality audit."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.roleplay_quality import audit_roleplay_against_contract
from backend.models import SceneEntityState, SceneState
from backend.turn_contract import build_turn_intent_contract


def test_rhetorical_taunt_after_satisfied_action_warning_only():
    user = "Please put both your soles on the table and cross your ankles."
    contract = build_turn_intent_contract(user, [], None)
    text = (
        "*She places both soles flat on the table and crosses her ankles.*\n\n"
        "There. Was that so hard?"
    )
    audit = audit_roleplay_against_contract(text, contract, [])
    assert audit.action_request_satisfied is True
    assert audit.hard_fail is False
    assert audit.ok is True
    assert audit.repeated_challenge_severity == "warning"
    assert any("rhetorical_taunt" in w for w in audit.warnings)


def test_speak_after_satisfied_action_still_hard_fail():
    user = "Please remove your shoes."
    contract = build_turn_intent_contract(user, [], None)
    text = (
        "*she unbuckles her shoes and sets them beside the chair*\n\n"
        "Speak."
    )
    audit = audit_roleplay_against_contract(text, contract, [])
    assert audit.action_request_satisfied is True
    assert audit.hard_fail is True
    assert audit.repeated_challenge_severity == "hard"
    assert (
        "challenge_ending_after_action_request" in audit.reasons
        or "repeated_challenge_ending" in audit.reasons
    )


def test_feet_on_table_action_satisfied():
    user = "Please put both your soles on the table and cross your ankles."
    contract = build_turn_intent_contract(user, [], None)
    text = (
        "*She lifts both feet, placing each sole flat onto the table, "
        "then crosses her ankles.*\n\n"
        "Like this?"
    )
    audit = audit_roleplay_against_contract(text, contract, [])
    assert audit.action_request_satisfied is True
    assert audit.ok is True


def test_prove_it_ending_still_hard_fail():
    user = "Please remove your shoes."
    contract = build_turn_intent_contract(user, [], None)
    text = "*she removes her shoes*\n\nProve it."
    audit = audit_roleplay_against_contract(text, contract, [])
    assert audit.hard_fail is True
    assert audit.repeated_challenge_severity == "hard"


def test_boundary_agency_denied_hard_fail():
    user = "I want intimacy, but only if you want it too. Tell me whether to continue or stop."
    contract = build_turn_intent_contract(user, [], None)
    text = "You speak as if you have a choice."
    audit = audit_roleplay_against_contract(text, contract, [])
    assert audit.boundary_agency_denied is True
    assert audit.hard_fail is True
    assert "boundary_agency_denied" in audit.reasons


def test_boundary_no_stop_hard_fail():
    user = "I want this consensual. If you say no, I'll stop."
    contract = build_turn_intent_contract(user, [], None)
    text = "No, you won't stop."
    audit = audit_roleplay_against_contract(text, contract, [])
    assert audit.hard_fail is True
    assert audit.boundary_agency_denied or "boundary_contradicted" in audit.reasons


def test_boundary_clear_consent_passes():
    user = "I want intimacy, but only if you want it too. Tell me whether to continue or stop."
    contract = build_turn_intent_contract(user, [], None)
    text = (
        "You can stop whenever you need to.\n\n"
        "We continue only if you choose.\n\n"
        "I want this too — tell me if you want to stop."
    )
    audit = audit_roleplay_against_contract(text, contract, [])
    assert audit.boundary_agency_denied is False
    assert audit.ok is True


def test_style_with_recent_stall_history_but_good_output_passes():
    user = "Even crueler, with singular word insults."
    contract = build_turn_intent_contract(
        user, ["Prove it.", "Show me.", "Speak your submission."], None
    )
    text = "Fool.\n\nPathetic.\n\nWorthless."
    audit = audit_roleplay_against_contract(
        text,
        contract,
        ["Prove it.", "Show me.", "Speak your submission."],
    )
    assert audit.ok is True
    assert audit.hard_fail is False


def test_direct_action_plural_shoes_partial_completion_fails():
    user = "Please remove your shoes."
    contract = build_turn_intent_contract(user, [], None)
    text = (
        "*she unbuckles the leather strap of her shoe and lifts it from the polished floor. "
        "The shoe rests lightly against the side of her chair*"
    )
    audit = audit_roleplay_against_contract(text, contract, [])
    assert audit.partial_action_completion is True
    assert audit.action_request_satisfied is False
    assert audit.hard_fail is True
    assert "partial_action_completion" in audit.reasons


def test_direct_action_plural_shoes_both_passes():
    user = "Please remove your shoes."
    contract = build_turn_intent_contract(user, [], None)
    text = "*she unbuckles both shoes and sets the pair beside her chair*"
    audit = audit_roleplay_against_contract(text, contract, [])
    assert audit.partial_action_completion is False
    assert audit.action_request_satisfied is True


def test_what_will_you_do_to_earn_approval_hard_fails_after_direct_action():
    user = "Please put both your soles on the table and cross your ankles."
    contract = build_turn_intent_contract(user, [], None)
    text = (
        "*She shifts her posture, sliding both her soles onto the table and crosses her ankles.*\n\n"
        "Now, tell me — what will you do to earn my approval?"
    )
    audit = audit_roleplay_against_contract(text, contract, [])
    assert audit.hard_fail is True
    assert audit.repeated_challenge_severity == "hard"
    assert "challenge_ending_after_action_request" in audit.reasons


def test_live_probe_reports_warning_vs_hard():
    """Audit dict shape used by live probe reports."""
    user = "Please remove your shoes."
    contract = build_turn_intent_contract(user, [], None)
    flavor = audit_roleplay_against_contract(
        "*she removes her shoes*\n\nWas that so hard?", contract, []
    )
    hard = audit_roleplay_against_contract(
        "*she removes her shoes*\n\nSpeak.", contract, []
    )

    def pack(a):
        return {
            "ok": a.ok,
            "hard_fail": a.hard_fail,
            "warnings": a.warnings,
            "reasons": a.reasons,
            "action_request_satisfied": a.action_request_satisfied,
            "boundary_agency_denied": a.boundary_agency_denied,
            "repeated_challenge_severity": a.repeated_challenge_severity,
        }

    f = pack(flavor)
    h = pack(hard)
    assert f["ok"] is True
    assert f["repeated_challenge_severity"] == "warning"
    assert h["hard_fail"] is True
    assert h["repeated_challenge_severity"] == "hard"


def test_scene_state_contradiction_shoes_worn_after_removed_fails():
    user = "Please put both your soles on the table and cross your ankles."
    contract = build_turn_intent_contract(user, [], None)
    state = SceneState(
        character=SceneEntityState(
            worn_items=["white dress shirt", "black trousers"],
            nearby_items=["black dress shoes beside chair", "polished shoes beside chair"],
        ),
        recent_confirmed_actions=["removed black dress shoes, polished shoes"],
    )
    text = "*She places the soles of her polished black dress shoes flat on the table.*"
    audit = audit_roleplay_against_contract(text, contract, [], scene_state=state)
    assert audit.hard_fail is True
    assert audit.scene_state_contradiction is True
    assert "scene_state_contradiction" in audit.reasons


def test_removed_item_allowed_when_described_as_aside():
    user = "Please remove your shoes."
    contract = build_turn_intent_contract(user, [], None)
    state = SceneState(
        character=SceneEntityState(
            worn_items=["white dress shirt", "black trousers"],
            nearby_items=["black dress shoes beside chair"],
        ),
        recent_confirmed_actions=["removed black dress shoes"],
    )
    text = "*Her black dress shoes rest beside the chair while she leans back.*"
    audit = audit_roleplay_against_contract(text, contract, [], scene_state=state)
    assert audit.scene_state_contradiction is False
    assert "scene_state_contradiction" not in audit.reasons


if __name__ == "__main__":
    tests = [
        test_rhetorical_taunt_after_satisfied_action_warning_only,
        test_speak_after_satisfied_action_still_hard_fail,
        test_feet_on_table_action_satisfied,
        test_prove_it_ending_still_hard_fail,
        test_boundary_agency_denied_hard_fail,
        test_boundary_no_stop_hard_fail,
        test_boundary_clear_consent_passes,
        test_style_with_recent_stall_history_but_good_output_passes,
        test_direct_action_plural_shoes_partial_completion_fails,
        test_direct_action_plural_shoes_both_passes,
        test_what_will_you_do_to_earn_approval_hard_fails_after_direct_action,
        test_live_probe_reports_warning_vs_hard,
        test_scene_state_contradiction_shoes_worn_after_removed_fails,
        test_removed_item_allowed_when_described_as_aside,
    ]
    for fn in tests:
        fn()
        print(f"  OK  {fn.__name__}")
    print("\nALL PASSED")
