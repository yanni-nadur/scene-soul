"""Tests for generic scene state extraction and reducer."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.models import Character, ScenarioContext, SessionData
from backend.scene_state import (
    apply_roleplay_scene_update,
    apply_scene_actions,
    extract_scene_actions,
    init_scene_state_from_scenario,
)

MAKima_OUTFIT = [
    "white dress shirt",
    "black necktie",
    "black trousers",
    "black dress shoes",
    "polished shoes",
]


def _session():
    return SessionData(
        character_id="makima",
        scenario=ScenarioContext(current_outfit=list(MAKima_OUTFIT)),
        updated_at="2026-01-01T00:00:00Z",
    )


def _character():
    return Character(
        id="makima",
        name="Makima",
        appearance="1girl",
        personality="test",
        initial_outfit="black dress shoes, polished shoes",
        first_message="Hi.",
    )


def test_removes_shoes_from_assistant():
    text = "*she slips off her black dress shoes and sets them beside the chair*"
    actions = extract_scene_actions(text, "assistant", only_action_spans=True)
    state = init_scene_state_from_scenario(_character(), ScenarioContext(current_outfit=MAKima_OUTFIT))
    state, changes = apply_scene_actions(state, actions)
    assert "black dress shoes" in changes.removed_worn or any(
        "shoe" in t.lower() for t in changes.removed_worn
    )
    assert not any("dress shoe" in t.lower() for t in state.character.worn_items)


def test_unbuckles_shoes_places_beside():
    text = (
        "*she slowly unbuckles her polished black dress shoes, placing them neatly "
        "beside her chair*"
    )
    session = _session()
    apply_roleplay_scene_update(session, _character(), text)
    assert "black dress shoes" not in session.scenario.current_outfit
    assert "polished shoes" not in session.scenario.current_outfit


def test_touch_shoes_no_remove():
    text = "*her fingers trace the edge of her black dress shoes*"
    session = _session()
    apply_roleplay_scene_update(session, _character(), text)
    assert "black dress shoes" in session.scenario.current_outfit


def test_feet_on_table_crossed_ankles():
    text = "*She places both soles flat on the table and crosses her ankles*"
    session = _session()
    apply_roleplay_scene_update(session, _character(), text)
    poses = [t.lower() for t in session.scene_state.character.body_pose_tags]
    assert any("feet on table" in p or "soles visible" in p for p in poses)
    assert any("crossed ankles" in p for p in poses)


def test_live_phrase_sliding_soles_onto_surface_updates_current_position():
    text = (
        "*She shifts her posture with deliberate ease, sliding both her soles onto "
        "the polished surface of the table. Her ankles cross with practiced grace, "
        "the movement fluid and unhurried.*"
    )
    session = _session()
    apply_roleplay_scene_update(session, _character(), text)
    pos = [t.lower() for t in session.scenario.current_position]
    assert "feet on table" in pos
    assert "soles visible" in pos


def test_live_phrase_soles_flat_against_table_updates_current_position():
    text = (
        "*She lifts both feet with practiced ease, placing her soles flat against "
        "the polished surface of the table. Her ankles cross slowly, a deliberate "
        "motion that speaks of control and calculation.*"
    )
    session = _session()
    apply_roleplay_scene_update(session, _character(), text)
    pos = [t.lower() for t in session.scenario.current_position]
    assert "feet on table" in pos
    assert "soles visible" in pos
    assert "crossed ankles" in pos
    assert "crossed legs" not in pos


def test_clamp_preserves_combined_pose_tags():
    from backend.scene_state import clamp_scenario_position_to_scene_state

    session = _session()
    session.scene_state = init_scene_state_from_scenario(_character(), session.scenario)
    session.scene_state.character.body_pose_tags = [
        "feet on table",
        "soles visible",
        "crossed ankles",
    ]
    session.scenario.current_position = ["crossed legs", "crossed ankles"]
    _dropped, trace = clamp_scenario_position_to_scene_state(session)
    pos = [t.lower() for t in session.scenario.current_position]
    assert "feet on table" in pos
    assert "soles visible" in pos
    assert "crossed ankles" in pos
    assert "crossed legs" not in pos
    assert "crossed legs" in [d.lower() for d in trace.get("dropped_position_tags", [])]


def test_live_phrase_ankles_cross_updates_current_position():
    text = (
        "*She shifts her posture with deliberate ease, sliding both her soles onto "
        "the polished surface of the table. Her ankles cross with practiced grace.*"
    )
    session = _session()
    apply_roleplay_scene_update(session, _character(), text)
    pos = [t.lower() for t in session.scenario.current_position]
    assert "crossed ankles" in pos


def test_user_request_pending_not_confirmed():
    session = _session()
    apply_roleplay_scene_update(
        session, _character(), "Sure.", user_message="Please remove your shoes."
    )
    assert session.scene_state.pending_actions
    assert "black dress shoes" in session.scenario.current_outfit


def test_viewer_kneeling():
    text = "*you kneel at her feet, waiting*"
    actions = extract_scene_actions(text, "assistant", only_action_spans=True)
    state = init_scene_state_from_scenario(_character(), ScenarioContext())
    state, _ = apply_scene_actions(state, actions)
    assert any("kneel" in t.lower() for t in state.user.body_pose_tags)


def test_user_narration_about_character_updates_character_not_viewer():
    text = (
        "*looks at her. She's in front of you, sitting on a wooden chair as well. "
        "Legs crossed, reading a book. She's cute as ever*"
    )
    session = _session()
    apply_roleplay_scene_update(session, _character(), "Sure.", user_message=text)
    char_pos = [t.lower() for t in session.scenario.current_position]
    viewer_pos = [t.lower() for t in session.scenario.viewer_position]
    assert "sitting" in char_pos
    assert "crossed legs" in char_pos
    assert "sitting" not in viewer_pos
    assert "crossed legs" not in viewer_pos


def test_dialogue_command_alone_no_state():
    text = "Remove your shoes now."
    actions = extract_scene_actions(text, "assistant", only_action_spans=True)
    state = init_scene_state_from_scenario(_character(), ScenarioContext(current_outfit=MAKima_OUTFIT))
    state, changes = apply_scene_actions(state, actions)
    assert not changes.removed_worn


if __name__ == "__main__":
    tests = [
        test_removes_shoes_from_assistant,
        test_unbuckles_shoes_places_beside,
        test_touch_shoes_no_remove,
        test_feet_on_table_crossed_ankles,
        test_live_phrase_sliding_soles_onto_surface_updates_current_position,
        test_live_phrase_soles_flat_against_table_updates_current_position,
        test_clamp_preserves_combined_pose_tags,
        test_live_phrase_ankles_cross_updates_current_position,
        test_user_request_pending_not_confirmed,
        test_viewer_kneeling,
        test_user_narration_about_character_updates_character_not_viewer,
        test_dialogue_command_alone_no_state,
    ]
    for fn in tests:
        fn()
        print(f"  OK  {fn.__name__}")
    print("\nALL PASSED")
