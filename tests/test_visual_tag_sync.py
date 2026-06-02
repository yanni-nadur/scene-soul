"""Visual tag sync from confirmed roleplay_block action spans."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.image_prompt import build_sd_prompt
from backend.models import Character, GeneralTags, ScenarioContext
from backend.visual_tag_sync import sync_visual_tags_from_confirmed_roleplay_text


def _pos_tags(scenario: ScenarioContext) -> set[str]:
    return {t.lower() for t in scenario.current_position}


def _viewer_tags(scenario: ScenarioContext) -> set[str]:
    return {t.lower() for t in scenario.viewer_position}


def _scene_tags(scenario: ScenarioContext) -> set[str]:
    return {t.lower() for t in scenario.auxiliary_image_tags}


def test_visual_sync_soles_on_table_crossed_ankles():
    assistant = (
        "*She lifts both feet with a slow, deliberate grace, placing each sole flat "
        "onto the polished surface of the table. Her ankles cross with measured precision.*"
    )
    scenario = ScenarioContext(current_position=["standing"])
    updated, trace = sync_visual_tags_from_confirmed_roleplay_text(scenario, assistant)
    pos = _pos_tags(updated)
    assert "feet on table" in pos
    assert "soles visible" in pos
    assert "crossed ankles" in pos
    assert "feet raised" in pos
    assert trace["added_character_position_tags"]


def test_visual_sync_soles_on_table_without_asterisks():
    """Live-style prose without *...* wrappers."""
    assistant = (
        "She lifts both feet with a slow, deliberate grace, placing each sole flat "
        "onto the polished surface of the table. Her ankles cross with measured precision."
    )
    scenario = ScenarioContext()
    updated, _trace = sync_visual_tags_from_confirmed_roleplay_text(scenario, assistant)
    pos = _pos_tags(updated)
    assert "feet on table" in pos
    assert "soles visible" in pos
    assert "crossed ankles" in pos


def test_visual_sync_sitting_in_chair():
    assistant = "*She settles into the chair and leans back, watching you calmly.*"
    scenario = ScenarioContext(current_position=["standing", "kneeling"])
    updated, trace = sync_visual_tags_from_confirmed_roleplay_text(scenario, assistant)
    pos = _pos_tags(updated)
    assert "sitting" in pos
    assert "seated" in pos
    assert "in chair" in pos
    assert "leaning back" in pos
    assert "standing" not in pos
    assert "kneeling" not in pos
    assert "standing" in {t.lower() for t in trace["removed_conflicting_tags"]}


def test_visual_sync_leaning_forward():
    assistant = "*She leans forward, eyes narrowing slightly.*"
    scenario = ScenarioContext()
    updated, _trace = sync_visual_tags_from_confirmed_roleplay_text(scenario, assistant)
    assert "leaning forward" in _pos_tags(updated)


def test_visual_sync_viewer_kneeling():
    assistant = "*You kneel at her feet, waiting for permission.*"
    scenario = ScenarioContext()
    updated, _trace = sync_visual_tags_from_confirmed_roleplay_text(scenario, assistant)
    viewer = _viewer_tags(updated)
    assert "kneeling" in viewer
    assert "at character feet" in viewer
    assert "kneeling" not in _pos_tags(updated)


def test_visual_sync_item_on_table():
    assistant = "*She places the cup of tea on the table beside her hand.*"
    scenario = ScenarioContext()
    updated, trace = sync_visual_tags_from_confirmed_roleplay_text(scenario, assistant)
    scene = _scene_tags(updated)
    assert "cup on table" in scene or "tea on table" in scene
    assert trace["added_scene_tags"]


def test_visual_sync_no_update_from_dialogue_only():
    assistant = "Put your feet on the table."
    scenario = ScenarioContext(current_position=["standing"])
    updated, trace = sync_visual_tags_from_confirmed_roleplay_text(scenario, assistant)
    assert trace["detected_action_spans"] == []
    assert updated.current_position == ["standing"]
    assert not trace["added_character_position_tags"]


def test_visual_sync_no_update_from_user_request_only():
    user_request = "Put your soles on the table."
    scenario = ScenarioContext(current_position=["standing"])
    updated, trace = sync_visual_tags_from_confirmed_roleplay_text(scenario, user_request)
    assert not trace["added_character_position_tags"]
    assert not trace["added_scene_tags"]
    assert updated.current_position == ["standing"]


def test_image_prompt_includes_visual_tags():
    assistant = (
        "*She lifts both feet with a slow, deliberate grace, placing each sole flat "
        "onto the polished surface of the table. Her ankles cross with measured precision.*"
    )
    character = Character(
        id="makima",
        name="Makima",
        appearance="1girl, adult woman",
        personality="test",
        initial_outfit="black dress shoes",
        first_message="Hi.",
    )
    scenario = ScenarioContext(current_outfit=["black dress shoes"])
    scenario, _trace = sync_visual_tags_from_confirmed_roleplay_text(scenario, assistant)
    _, scene, _ = build_sd_prompt(character, scenario, GeneralTags(tags=[]))
    scene_low = scene.lower()
    assert "feet on table" in scene_low
    assert "soles visible" in scene_low
    assert "crossed ankles" in scene_low


if __name__ == "__main__":
    tests = [
        test_visual_sync_soles_on_table_crossed_ankles,
        test_visual_sync_soles_on_table_without_asterisks,
        test_visual_sync_sitting_in_chair,
        test_visual_sync_leaning_forward,
        test_visual_sync_viewer_kneeling,
        test_visual_sync_item_on_table,
        test_visual_sync_no_update_from_dialogue_only,
        test_visual_sync_no_update_from_user_request_only,
        test_image_prompt_includes_visual_tags,
    ]
    for fn in tests:
        fn()
        print(f"  OK  {fn.__name__}")
    print("\nALL PASSED")
