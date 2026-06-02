import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from backend.tag_normalize import (
    normalize_stored_character_position_tags,
    normalize_stored_viewer_position_tags,
    prefix_character_position_tags_for_prompt,
    prefix_viewer_tags_for_prompt,
)


def test_stored_tags_strip_legacy_prefixes():
    viewer = normalize_stored_viewer_position_tags(["viewer kneeling", "viewer: on floor"])
    assert viewer == ["kneeling", "on floor"]
    char = normalize_stored_character_position_tags(
        ["character: leaning back", "viewer kneeling"]
    )
    assert char == ["leaning back"]


def test_prompt_prefixes_use_colon_form():
    assert prefix_character_position_tags_for_prompt(["leaning back"]) == ["character: leaning back"]
    assert prefix_viewer_tags_for_prompt(["laying down on the floor"]) == [
        "viewer: laying down on the floor"
    ]


if __name__ == "__main__":
    test_stored_tags_strip_legacy_prefixes()
    test_prompt_prefixes_use_colon_form()
    print("ok")
