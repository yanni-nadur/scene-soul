"""Tag parsing and role routing tests."""

from __future__ import annotations

import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from backend.context_sync import _sanitize_patch
from backend.models import GeneralTags
from backend.tag_parse import flatten_tags, normalize_tag_field
from backend.tag_roles import deterministic_tags_from_turn, merge_turn_tags, route_position_tags


def test_flatten_splits_compound_strings():
    assert flatten_tags("sitting, crossed legs, looking at her") == [
        "sitting",
        "crossed legs",
        "looking at her",
    ]
    assert flatten_tags(["blue eyes, quiet intensity, curious"]) == [
        "blue eyes",
        "quiet intensity",
        "curious",
    ]
    assert flatten_tags(["one", "two, three"]) == ["one", "two", "three"]


def test_user_narration_routes_character_not_viewer():
    user = (
        "*looks at her. She's currently sitting on a wooden chair from the library, "
        "legs crossed. She's expressionless, like usual*"
    )
    assistant = (
        "*slowly lifts her gaze from the book, her blue eyes settling on you with a quiet intensity*"
    )
    det = deterministic_tags_from_turn(user, assistant)
    assert "sitting" in det["current_position"]
    assert "crossed legs" in det["current_position"]
    assert "sitting" not in det["viewer_position"]
    assert "crossed legs" not in det["viewer_position"]
    assert "blue eyes" in det["character_expression"]
    assert "quiet intensity" in det["character_expression"]


def test_in_front_of_you_narration_routes_character_not_viewer():
    user = (
        "*looks at her. She's in front of you, sitting on a wooden chair as well. "
        "Legs crossed, reading a book. She's cute as ever*"
    )
    char, viewer = route_position_tags(
        ["sitting", "crossed legs"],
        ["sitting", "crossed legs"],
        user_text=user,
    )
    assert "sitting" in char
    assert "crossed legs" in char
    assert "sitting" not in viewer
    assert "crossed legs" not in viewer


def test_misplaced_llm_tags_are_rerouted_and_split():
    user = (
        "*looks at her. She's currently sitting on a wooden chair from the library, "
        "legs crossed. She's expressionless, like usual*"
    )
    assistant = "*She leans forward slightly.*"
    llm_patch = {
        "viewer_position": ["sitting, crossed legs, looking at her"],
        "character_expression": ["blue eyes, quiet intensity, curious"],
    }
    sanitized = _sanitize_patch(
        llm_patch,
        GeneralTags(tags=[]),
        keys={"viewer_position", "character_expression", "current_position"},
    )
    merged = merge_turn_tags(sanitized, user, assistant)
    assert "sitting" in merged["current_position"]
    assert "crossed legs" in merged["current_position"]
    assert "sitting" not in merged.get("viewer_position", [])
    assert "crossed legs" not in merged.get("viewer_position", [])
    assert "looking at her" not in merged.get("viewer_position", [])
    expr = merged["character_expression"]
    assert "blue eyes" in expr and "quiet intensity" in expr and "curious" in expr
    assert all("," not in t for t in expr)


def test_viewer_first_person_stays_viewer():
    user = "*I kneel at her feet, waiting.*"
    char, viewer = route_position_tags([], ["kneeling", "at character feet"], user_text=user)
    assert "kneeling" in viewer
    assert "kneeling" not in char


def test_expression_field_normalizes():
    tags = normalize_tag_field(["smirk, looking at viewer"], field="character_expression")
    assert tags == ["smirk", "looking at viewer"]


if __name__ == "__main__":
    test_flatten_splits_compound_strings()
    test_user_narration_routes_character_not_viewer()
    test_in_front_of_you_narration_routes_character_not_viewer()
    test_misplaced_llm_tags_are_rerouted_and_split()
    test_viewer_first_person_stays_viewer()
    test_expression_field_normalizes()
    print("ok")
