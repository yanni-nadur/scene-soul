"""Image prompt tags from SceneState."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.data_store import apply_scenario_patch
from backend.image_prompt import build_sd_prompt
from backend.models import Character, GeneralTags, ScenarioContext, SessionData
from backend.scene_state import apply_roleplay_scene_update, ensure_scene_state

MAKima_OUTFIT = [
    "white dress shirt",
    "black necktie",
    "black trousers",
    "black dress shoes",
    "polished shoes",
]


def _setup():
    character = Character(
        id="makima",
        name="Makima",
        appearance="1girl, adult woman",
        personality="test",
        initial_outfit="black dress shoes, polished shoes",
        first_message="Hi.",
    )
    session = SessionData(
        character_id="makima",
        scenario=ScenarioContext(current_outfit=list(MAKima_OUTFIT)),
        updated_at="2026-01-01T00:00:00Z",
    )
    general = GeneralTags(tags=[])
    return character, session, general


def test_removed_shoes_absent_from_prompt():
    character, session, general = _setup()
    assistant = "*she unbuckles her polished black dress shoes, placing them beside her chair*"
    apply_roleplay_scene_update(session, character, assistant)
    _, scene, _ = build_sd_prompt(
        character, session.scenario, general, scene_state=session.scene_state
    )
    low = scene.lower()
    assert "black dress shoes" not in low
    assert "polished shoes" not in low


def test_feet_on_table_in_prompt():
    character, session, general = _setup()
    assistant = "*She places both soles flat on the table and crosses her ankles*"
    apply_roleplay_scene_update(session, character, assistant)
    _, scene, _ = build_sd_prompt(
        character, session.scenario, general, scene_state=session.scene_state
    )
    low = scene.lower()
    assert "feet on table" in low or "soles visible" in low
    assert "crossed ankles" in low


def test_live_soles_flat_against_table_in_prompt():
    character, session, general = _setup()
    assistant = (
        "*She lifts both feet with practiced ease, placing her soles flat against "
        "the polished surface of the table. Her ankles cross slowly, a deliberate "
        "motion that speaks of control and calculation.*"
    )
    apply_roleplay_scene_update(session, character, assistant)
    pos = [t.lower() for t in session.scenario.current_position]
    assert "feet on table" in pos
    assert "soles visible" in pos
    assert "crossed ankles" in pos
    _, scene, _ = build_sd_prompt(
        character, session.scenario, general, scene_state=session.scene_state
    )
    low = scene.lower()
    assert "feet on table" in low
    assert "soles visible" in low
    assert "crossed ankles" in low


def test_live_sliding_soles_on_surface_in_prompt():
    character, session, general = _setup()
    assistant = (
        "*She shifts her posture with deliberate ease, sliding both her soles onto "
        "the polished surface of the table. Her ankles cross with practiced grace.*"
    )
    apply_roleplay_scene_update(session, character, assistant)
    _, scene, _ = build_sd_prompt(
        character, session.scenario, general, scene_state=session.scene_state
    )
    low = scene.lower()
    assert "feet on table" in low
    assert "soles visible" in low
    assert "crossed ankles" in low


def test_image_prompt_uses_current_position_pose_tags():
    character, session, general = _setup()
    assistant = (
        "*She shifts her posture with deliberate ease, sliding both her soles onto "
        "the polished surface of the table. Her ankles cross with practiced grace.*"
    )
    apply_roleplay_scene_update(session, character, assistant)
    pos = [t.lower() for t in session.scenario.current_position]
    assert "feet on table" in pos
    assert "soles visible" in pos
    assert "crossed ankles" in pos
    _, scene, _ = build_sd_prompt(
        character, session.scenario, general, scene_state=session.scene_state
    )
    low = scene.lower()
    for tag in ("feet on table", "soles visible", "crossed ankles"):
        assert tag in low


def test_context_sync_cannot_restore_removed_shoes():
    character, session, general = _setup()
    assistant = "*she removes her shoes and sets them aside*"
    apply_roleplay_scene_update(session, character, assistant)
    patch = {
        "current_outfit": MAKima_OUTFIT,
        "current_position": [],
        "viewer_position": [],
    }
    session.scenario = apply_scenario_patch(session.scenario, patch)
    from backend.scene_state import clamp_scenario_outfit_to_scene_state

    clamp_scenario_outfit_to_scene_state(session)
    assert "black dress shoes" not in session.scenario.current_outfit
    _, scene, _ = build_sd_prompt(
        character, session.scenario, general, scene_state=session.scene_state
    )
    assert "black dress shoes" not in scene.lower()


def test_sidebar_outfit_edit_used_in_image_prompt():
    """Scenario tags edited in the sidebar must drive image prompts, not stale scene_state."""
    character, session, general = _setup()
    apply_roleplay_scene_update(session, character, "*She removes her shirt and tie*")
    session.scenario.current_outfit = ["golden micro-bikini", "barefoot"]
    from backend.scene_state import apply_scenario_to_scene_state

    apply_scenario_to_scene_state(session, character)
    _, scene, _ = build_sd_prompt(
        character, session.scenario, general, scene_state=session.scene_state
    )
    low = scene.lower()
    assert "golden micro-bikini" in low
    assert "white dress shirt" not in low
    assert "black necktie" not in low
    assert session.scene_state.character.worn_items == ["golden micro-bikini", "barefoot"]


def test_sidebar_scene_tags_replace_stale_objects():
    character, session, general = _setup()
    apply_roleplay_scene_update(session, character, "*She places her shoes on the table*")
    session.scenario.auxiliary_image_tags = ["view from below", "formal setting"]
    from backend.scene_state import apply_scenario_to_scene_state

    apply_scenario_to_scene_state(session, character)
    assert session.scene_state.objects == []
    _, scene, _appearance = build_sd_prompt(
        character, session.scenario, general, scene_state=session.scene_state
    )
    low = scene.lower()
    assert "view from below" in low
    assert "black dress shoes on table" not in low


def test_position_tags_prefixed_for_sd_prompt():
    character, session, general = _setup()
    session.scenario.current_position = ["leaning back", "sitting on face"]
    session.scenario.viewer_position = ["laying down on the floor"]
    _, scene, _ = build_sd_prompt(
        character, session.scenario, general, scene_state=session.scene_state
    )
    low = scene.lower()
    assert "character: leaning back" in low
    assert "character: sitting on face" in low
    assert "viewer: laying down on the floor" in low


def test_appearance_tags_included_in_prompt():
    character, session, general = _setup()
    character.appearance = "1girl, auburn hair, golden eyes, makima (chainsaw man)"
    prompt, scene, appearance = build_sd_prompt(
        character, session.scenario, general, scene_state=session.scene_state
    )
    assert "auburn hair" in appearance
    assert "golden eyes" in appearance
    assert f"(({appearance}))" in prompt
    assert "auburn hair" not in scene.lower() or "1girl" not in scene  # appearance block separate


def test_required_general_tags_always_present():
    from backend.data_store import merge_required_general_tags, save_general_tags
    from backend.models import GeneralTags

    merged = merge_required_general_tags(["custom style"])
    low = [t.lower() for t in merged]
    assert "masterpiece" in low
    assert "best quality" in low
    assert "custom style" in low
    saved = save_general_tags(GeneralTags(tags=["only extra"]))
    assert "masterpiece" in [t.lower() for t in saved.tags]


if __name__ == "__main__":
    for fn in (
        test_removed_shoes_absent_from_prompt,
        test_feet_on_table_in_prompt,
        test_live_soles_flat_against_table_in_prompt,
        test_live_sliding_soles_on_surface_in_prompt,
        test_image_prompt_uses_current_position_pose_tags,
        test_context_sync_cannot_restore_removed_shoes,
        test_sidebar_outfit_edit_used_in_image_prompt,
        test_sidebar_scene_tags_replace_stale_objects,
        test_sidebar_scene_tags_replace_stale_objects,
        test_position_tags_prefixed_for_sd_prompt,
        test_appearance_tags_included_in_prompt,
        test_required_general_tags_always_present,
    ):
        fn()
        print(f"  OK  {fn.__name__}")
    print("\nALL PASSED")
