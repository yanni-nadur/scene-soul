"""Tests for hybrid scene state-diff sync."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.models import Character, ScenarioContext, SessionData
from backend.scene_state import ensure_scene_state, init_scene_state_from_scenario
from backend.scene_state_diff import (
    SceneDiffOperationModel,
    SceneStateDiff,
    apply_validated_diff,
    diff_to_scene_actions,
    needs_llm_extractor,
    sync_scene_state_deterministic,
    sync_scene_state_llm_diff_background,
    sync_scene_state_from_turn,
    validate_scene_diff_payload,
)

MAKima_OUTFIT = [
    "white dress shirt",
    "black necktie",
    "black trousers",
    "black dress shoes",
    "polished shoes",
]


def _character():
    return Character(
        id="makima",
        name="Makima",
        appearance="1girl",
        personality="test",
        initial_outfit="black dress shoes, polished shoes",
        first_message="Hi.",
    )


def _session():
    return SessionData(
        character_id="makima",
        scenario=ScenarioContext(current_outfit=list(MAKima_OUTFIT)),
        updated_at="2026-01-01T00:00:00Z",
    )


def _run(coro):
    return asyncio.run(coro)


def test_validate_rejects_malformed_and_invalid_operation():
    assert validate_scene_diff_payload(None)[0] is None
    assert validate_scene_diff_payload({"confirmed_actions": "bad"})[0] is None
    raw = {
        "confirmed_actions": [
            {
                "actor": "character",
                "operation": "teleport_away",
                "target": "shoes",
                "location": None,
                "confidence": 0.9,
            }
        ],
        "refused_actions": [],
        "ignored_requests": [],
        "notes": [],
    }
    diff, errors = validate_scene_diff_payload(raw)
    assert diff is None
    assert errors


def test_validate_rejects_low_confidence():
    raw = {
        "confirmed_actions": [
            {
                "actor": "character",
                "operation": "remove_worn_item",
                "target": "shoes",
                "location": None,
                "confidence": 0.4,
            }
        ],
        "refused_actions": [],
        "ignored_requests": [],
        "notes": [],
    }
    diff, errors = validate_scene_diff_payload(raw)
    assert diff is None
    assert any("low_confidence" in e for e in errors)


def test_compound_removal_via_validated_diff():
    session = _session()
    state = ensure_scene_state(session, _character())
    diff = SceneStateDiff(
        confirmed_actions=[
            SceneDiffOperationModel(
                actor="character",
                operation="remove_worn_item",
                target="shoes",
                location="beside chair",
                confidence=0.9,
            ),
            SceneDiffOperationModel(
                actor="character",
                operation="remove_worn_item",
                target="socks",
                location=None,
                confidence=0.88,
            ),
        ]
    )
    state, changes = apply_validated_diff(state, diff)
    assert any("shoe" in t.lower() for t in changes.removed_worn)
    assert not any("dress shoe" in t.lower() for t in state.character.worn_items)


def test_pose_and_object_placement_via_diff():
    session = _session()
    state = ensure_scene_state(session, _character())
    diff = SceneStateDiff(
        confirmed_actions=[
            SceneDiffOperationModel(
                actor="character",
                operation="add_pose_tag",
                target="feet on table",
                location=None,
                confidence=0.92,
            ),
            SceneDiffOperationModel(
                actor="character",
                operation="add_pose_tag",
                target="soles visible",
                location=None,
                confidence=0.9,
            ),
            SceneDiffOperationModel(
                actor="environment",
                operation="place_object",
                target="cup",
                location="on table",
                confidence=0.85,
            ),
        ]
    )
    state, changes = apply_validated_diff(state, diff)
    assert "feet on table" in state.character.body_pose_tags
    assert "soles visible" in state.character.body_pose_tags
    assert any(o.name == "cup" for o in state.objects)


def test_refusal_does_not_remove_worn():
    session = _session()
    state = ensure_scene_state(session, _character())
    diff = SceneStateDiff(
        confirmed_actions=[],
        refused_actions=[
            SceneDiffOperationModel(
                actor="character",
                operation="remove_worn_item",
                target="shoes",
                location=None,
                confidence=0.95,
            )
        ],
    )
    state, changes = apply_validated_diff(state, diff)
    assert not changes.removed_worn
    assert "black dress shoes" in state.character.worn_items


def test_user_request_alone_pending_not_applied():
    session = _session()
    char = _character()

    async def _go():
        return await sync_scene_state_from_turn(
            session,
            char,
            user_message="Please remove your shoes.",
            assistant_text="Not today.",
            ollama=None,
        )

    _run(_go())
    assert session.scene_state.pending_actions
    assert "black dress shoes" in session.scenario.current_outfit


def test_almost_stops_not_applied_without_llm():
    session = _session()
    char = _character()
    text = "*she almost removes her shoes but stops and keeps them on*"

    async def _go():
        return await sync_scene_state_from_turn(
            session,
            char,
            user_message="",
            assistant_text=text,
            ollama=None,
        )

    _, changes, trace = _run(_go())
    assert not changes.removed_worn
    assert "black dress shoes" in session.scenario.current_outfit


def test_paraphrased_removal_uses_llm_diff():
    session = _session()
    char = _character()
    assistant = (
        "*With deliberate care she works the footwear free from her feet "
        "and sets them neatly aside.*"
    )
    mock_diff = SceneStateDiff(
        confirmed_actions=[
            SceneDiffOperationModel(
                actor="character",
                operation="remove_worn_item",
                target="shoes",
                location="beside chair",
                confidence=0.91,
            )
        ]
    )
    mock_ollama = AsyncMock()

    async def _go():
        with patch(
            "backend.scene_state_diff.extract_llm_scene_diff",
            new_callable=AsyncMock,
            return_value=(mock_diff, {"ok": True}),
        ):
            _state, changes, trace, need_llm = await sync_scene_state_deterministic(
                session,
                char,
                user_message="Please remove your shoes.",
                assistant_text=assistant,
            )
            assert need_llm is True
            changed, llm_changes, llm_trace = await sync_scene_state_llm_diff_background(
                session,
                char,
                user_message="Please remove your shoes.",
                assistant_text=assistant,
                ollama=mock_ollama,
            )
            assert changed is True
            return llm_changes, llm_trace

    changes, trace = _run(_go())
    assert trace.get("llm", {}).get("ok") is True
    assert changes.removed_worn
    assert not any("dress shoe" in t.lower() for t in session.scenario.current_outfit)


def test_deterministic_sync_immediate_no_llm():
    session = _session()
    char = _character()
    assistant = "*she slips off her shoes and sets them beside the chair*"

    async def _go():
        return await sync_scene_state_deterministic(
            session,
            char,
            user_message="Please remove your shoes.",
            assistant_text=assistant,
        )

    _state, changes, _trace, _need_llm = _run(_go())
    assert changes.removed_worn
    assert "black dress shoes" not in [t.lower() for t in session.scenario.current_outfit]


def test_deterministic_sync_soles_table_immediate():
    session = _session()
    char = _character()
    assistant = "*She places both soles on the table and crosses her ankles, leaning back.*"

    async def _go():
        return await sync_scene_state_deterministic(
            session,
            char,
            user_message="Please put both your soles on the table and cross your ankles.",
            assistant_text=assistant,
        )

    _state, _changes, _trace, _need_llm = _run(_go())
    pos = [t.lower() for t in session.scenario.current_position]
    assert "feet on table" in pos
    assert "soles visible" in pos
    assert "crossed ankles" in pos


def test_timeout_keeps_deterministic_state():
    session = _session()
    char = _character()
    assistant = "*she removes her shoes and sets them beside the chair*"

    async def _go():
        _state, _changes, _trace, need_llm = await sync_scene_state_deterministic(
            session,
            char,
            user_message="Please remove your shoes.",
            assistant_text=assistant,
        )
        before = list(session.scenario.current_outfit)
        with patch(
            "backend.scene_state_diff.extract_llm_scene_diff",
            new_callable=AsyncMock,
            side_effect=TimeoutError(),
        ):
            changed, _llm_changes, _llm_trace = await sync_scene_state_llm_diff_background(
                session,
                char,
                user_message="Please remove your shoes.",
                assistant_text=assistant,
                ollama=AsyncMock(),
            )
        after = list(session.scenario.current_outfit)
        return changed, before, after

    changed, before, after = _run(_go())
    assert changed is False
    assert before == after


def test_chat_response_does_not_wait_for_llm_diff():
    from backend.main import _apply_roleplay_scenario_sync

    session = _session()
    char = _character()
    assistant = "*With deliberate care she works the footwear free from her feet and sets them neatly aside.*"

    async def _go():
        from backend.scene_state import AppliedChanges

        async def slow_bg(*args, **kwargs):
            await asyncio.sleep(0.2)
            return False, AppliedChanges(), {"llm": {"ok": False}, "unhandled": []}

        with patch("backend.main.llm_extractor_enabled", return_value=True), patch(
            "backend.main.llm_background_enabled", return_value=True
        ), patch("backend.main.sync_scene_state_llm_diff_background", side_effect=slow_bg):
            t0 = asyncio.get_running_loop().time()
            await _apply_roleplay_scenario_sync(
                session,
                char,
                assistant,
                user_message="Please remove your shoes.",
            )
            elapsed = asyncio.get_running_loop().time() - t0
            return elapsed

    elapsed = _run(_go())
    assert elapsed < 0.15


def test_background_llm_diff_patches_later():
    from backend.main import _apply_roleplay_scenario_sync

    session = _session()
    char = _character()
    assistant = "*With deliberate care she works the footwear free from her feet and sets them neatly aside.*"

    async def _go():
        async def bg_patch(_session, _char, **kwargs):
            await asyncio.sleep(0.02)
            _session.scene_state.character.worn_items = [
                t for t in _session.scene_state.character.worn_items if "shoe" not in t.lower()
            ]
            _session.scenario.current_outfit = list(_session.scene_state.character.worn_items)
            from backend.scene_state import AppliedChanges

            return True, AppliedChanges(removed_worn=["black dress shoes"]), {"llm": {"ok": True}, "unhandled": []}

        with patch("backend.main.llm_extractor_enabled", return_value=True), patch(
            "backend.main.llm_background_enabled", return_value=True
        ), patch("backend.main.sync_scene_state_llm_diff_background", side_effect=bg_patch):
            await _apply_roleplay_scenario_sync(
                session,
                char,
                assistant,
                user_message="Please remove your shoes.",
            )
            await asyncio.sleep(0.06)
            return list(session.scenario.current_outfit)

    outfit = _run(_go())
    assert not any("shoe" in t.lower() for t in outfit)


def test_canonical_path_same_for_manual_style_turn():
    """Manual-style last turn sync matches automatic post-reply sync entrypoint."""
    session = _session()
    char = _character()
    session.messages = []  # not required for sync
    assistant = "*she slips off her shoes and sets them beside the chair*"

    async def auto():
        return await sync_scene_state_from_turn(
            session,
            char,
            user_message="Please remove your shoes.",
            assistant_text=assistant,
            ollama=None,
        )

    _, changes_auto, trace_auto = _run(auto())
    assert trace_auto.get("path") == "scene_state_diff"
    assert changes_auto.removed_worn

    session2 = _session()
    session2.scene_state = init_scene_state_from_scenario(char, session2.scenario)

    async def manual():
        return await sync_scene_state_from_turn(
            session2,
            char,
            user_message="Please remove your shoes.",
            assistant_text=assistant,
            ollama=None,
        )

    _, changes_manual, trace_manual = _run(manual())
    assert trace_manual.get("path") == "scene_state_diff"
    assert changes_manual.removed_worn


def test_needs_llm_when_pending_unresolved():
    from backend.models import SceneAction
    from backend.scene_state import AppliedChanges

    pending = [
        SceneAction(actor="character", verb="unknown", target="shoes", certainty="requested", source="user")
    ]
    assert needs_llm_extractor(
        pending_before=pending,
        pending_after=pending,
        changes=AppliedChanges(),
        assistant_text="Maybe later.",
        assistant_deterministic_actions=[],
    )


def test_diff_blocks_user_confirmed_clothing_removal():
    diff = SceneStateDiff(
        confirmed_actions=[
            SceneDiffOperationModel(
                actor="user",
                operation="remove_worn_item",
                target="shoes",
                location=None,
                confidence=0.99,
            )
        ]
    )
    actions = diff_to_scene_actions(diff)
    assert actions == []


if __name__ == "__main__":
    tests = [
        test_validate_rejects_malformed_and_invalid_operation,
        test_validate_rejects_low_confidence,
        test_compound_removal_via_validated_diff,
        test_pose_and_object_placement_via_diff,
        test_refusal_does_not_remove_worn,
        test_user_request_alone_pending_not_applied,
        test_almost_stops_not_applied_without_llm,
        test_paraphrased_removal_uses_llm_diff,
        test_deterministic_sync_immediate_no_llm,
        test_deterministic_sync_soles_table_immediate,
        test_chat_response_does_not_wait_for_llm_diff,
        test_background_llm_diff_patches_later,
        test_timeout_keeps_deterministic_state,
        test_canonical_path_same_for_manual_style_turn,
        test_needs_llm_when_pending_unresolved,
        test_diff_blocks_user_confirmed_clothing_removal,
    ]
    for fn in tests:
        fn()
        print(f"  OK  {fn.__name__}")
    print("\nALL PASSED")
