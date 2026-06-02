"""Prompt builder tests — example dialogue priming."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.models import Character, ExampleDialogue, GeneralTags, ScenarioContext
from backend.prompt_builder import (
    STYLE_EXAMPLES,
    build_example_few_shot_messages,
    build_system_prompt,
    normalize_example_text,
)


def _sample_character(**overrides) -> Character:
    base = dict(
        id="test",
        name="Test",
        appearance="1girl",
        personality="A long personality block that should not override examples.",
        initial_outfit="dress",
        first_message="Hi.",
        example_dialogues=[],
    )
    base.update(overrides)
    return Character(**base)


def test_prompt_omits_generic_style_examples_when_character_has_examples():
    character = _sample_character(
        example_dialogues=[
            ExampleDialogue(mode="solo", character="Line one.\n\nLine two."),
        ]
    )
    prompt = build_system_prompt(
        character,
        ScenarioContext(),
        GeneralTags(tags=[]),
        response_mode="burst",
    )
    assert "PRIMARY STYLE SOURCE" in prompt
    assert "Line one.\n\nLine two." in prompt
    assert "Personality (secondary to example dialogues)" in prompt
    assert STYLE_EXAMPLES.strip() not in prompt


def test_prompt_keeps_generic_style_examples_without_character_examples():
    character = _sample_character()
    prompt = build_system_prompt(
        character,
        ScenarioContext(),
        GeneralTags(tags=[]),
        response_mode="burst",
    )
    assert "Style examples (private chat" not in prompt
    assert "You are roleplaying as the character" in prompt
    assert "Personality (secondary" not in prompt


def test_normalize_example_text_splits_newlines_for_burst():
    raw = "Dumb bitch.\n\nLook at you."
    assert normalize_example_text(raw, response_mode="burst") == "Dumb bitch. || Look at you."
    assert normalize_example_text(raw, response_mode="roleplay_block") == raw


def test_build_example_few_shot_messages_duo_and_solo():
    character = _sample_character(
        example_dialogues=[
            ExampleDialogue(mode="duo", user="hey", character="Hi there."),
            ExampleDialogue(mode="solo", character="Solo line.\n\nSecond line."),
        ]
    )
    messages = build_example_few_shot_messages(character, response_mode="burst", max_pairs=4)
    assert len(messages) == 4
    assert messages[0].role == "user" and messages[0].content == "hey"
    assert messages[1].role == "assistant" and messages[1].content == "Hi there."
    assert messages[2].role == "user" and messages[2].content == "..."
    assert messages[3].content == "Solo line. || Second line."
