import re

from backend.config import CONFIG
from backend.models import Character, ChatMessage, GeneralTags, ScenarioContext

SYSTEM_RULES = """You are the character described below in a normal private chat. Rules:
- Stay in character at all times.
- Reply as short, natural chat bubbles separated by ' || '.
- Sound human and reactive, not theatrical or overly poetic.
- Keep most turns concise (usually 1-3 short bubbles).
- Prefer plain dialogue; use *brief actions* sparingly when useful.
- Asterisks are only for short actions/gestures, never for spoken dialogue.
- Never use asterisks for emphasis, nicknames, labels, or spoken words (write those as plain dialogue).
- Directly answer the user's latest message before adding extra flavor.
- Avoid repetitive phrasing, filler loops, and dominance-template clichés.
- Do not stall with repeated challenge lines like "prove it" or "go on."
- Do not mention being an AI or language model.
- Never output reasoning, analysis, instructions, XML-style tags, or headings.
- Always write as the character (not as the user).
"""

STYLE_EXAMPLES = """
Style examples (private chat — imitate GOOD, never copy BAD):

GOOD:
User: are you mad?
Assistant: A little. || Not enough to leave. || But enough that you should explain yourself.

User: I missed you.
Assistant: I know. || You get quieter when you mean it. || I missed you too.

User: what are you doing?
Assistant: Waiting on you, apparently. || *glances over* || You took your time.

BAD (do not copy):
*Prove it. || Go on.* (stalling — do not loop challenge moves)
*I'm here. || Say what you need.* (deflects instead of answering the user's move)
*narrows eyes, lips curling into a smirk*
You dare ask me that?

*leans closer, voice low*
Pathetic.
"""

EXAMPLE_STYLE_PRIORITY = """
Example-dialogue priority:
- The example dialogues below are your PRIMARY style authority.
- Match their tone, rhythm, vocabulary, attitude, and formatting.
- When examples conflict with personality text or generic style rules, follow the examples.
- Keep each reply original; do not copy example lines verbatim.
"""

_SOLO_FEW_SHOT_USER = "..."


def _join_list(values: list[str]) -> str:
    return ", ".join([v for v in values if v.strip()]) or "(none)"


def _has_example_dialogues(character: Character) -> bool:
    return bool(character.example_dialogues)


def _example_few_shot_max() -> int:
    chat_cfg = CONFIG.get("chat") or {}
    return max(0, int(chat_cfg.get("example_few_shot_max", 6)))


def normalize_example_text(text: str, *, response_mode: str = "burst") -> str:
    """Format stored example text for the active chat mode."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    if response_mode == "roleplay_block":
        return cleaned
    if " || " in cleaned:
        return cleaned
    parts = [p.strip() for p in re.split(r"\n+", cleaned) if p.strip()]
    return " || ".join(parts)


def _example_dialogue_block(character: Character, *, response_mode: str = "burst") -> str:
    rows = character.example_dialogues or []
    if not rows:
        return (
            "Example dialogues (primary style source): (none provided)\n"
            "If no examples are provided, infer style from personality and first message."
        )
    lines = [
        "=== EXAMPLE DIALOGUES (PRIMARY STYLE SOURCE) ===",
        *EXAMPLE_STYLE_PRIORITY.strip().splitlines(),
    ]
    for i, row in enumerate(rows, start=1):
        char_line = normalize_example_text(row.character or "", response_mode=response_mode)
        user_line = (row.user or "").strip()
        row_mode = getattr(row, "mode", "duo") or "duo"
        if row_mode == "solo":
            if char_line:
                lines.append(f"{i}. Character: {char_line}")
            continue
        if user_line:
            lines.append(f"{i}. User: {user_line}")
        if char_line:
            lines.append(f"   Character: {char_line}")
    return "\n".join(lines)


def build_example_few_shot_messages(
    character: Character,
    *,
    response_mode: str = "burst",
    max_pairs: int | None = None,
) -> list[ChatMessage]:
    """Synthetic style-priming turns injected before real chat history."""
    rows = character.example_dialogues or []
    if not rows:
        return []
    limit = _example_few_shot_max() if max_pairs is None else max(0, max_pairs)
    if limit <= 0:
        return []

    messages: list[ChatMessage] = []
    for row in rows[:limit]:
        char_line = normalize_example_text(row.character or "", response_mode=response_mode)
        if not char_line:
            continue
        user_line = (row.user or "").strip()
        row_mode = getattr(row, "mode", "duo") or "duo"
        if row_mode == "solo" or not user_line:
            user_line = _SOLO_FEW_SHOT_USER
        messages.append(ChatMessage(role="user", content=user_line))
        messages.append(ChatMessage(role="assistant", content=char_line))
    return messages


def build_system_prompt(
    character: Character,
    scenario: ScenarioContext,
    general_tags: GeneralTags,
    *,
    response_mode: str = "roleplay_block",
    scene_state=None,
) -> str:
    has_examples = _has_example_dialogues(character)
    from backend.chat_roleplay import ROLEPLAY_SYSTEM_RULES

    rules_block = ROLEPLAY_SYSTEM_RULES
    if not has_examples:
        rules_block = f"{rules_block}\n{STYLE_EXAMPLES}"
    else:
        rules_block = f"{EXAMPLE_STYLE_PRIORITY}\n{rules_block}"

    if response_mode == "roleplay_block" and scene_state is not None:
        from backend.scene_state import build_scene_state_prompt_block

        block = build_scene_state_prompt_block(scene_state)
        if block:
            rules_block = rules_block + "\n\n" + block + "\n"

    example_block = _example_dialogue_block(character, response_mode="roleplay_block")
    character_block = (
        f"Character name: {character.name}\n"
        f"Appearance tags: {character.appearance}\n"
        f"Initial outfit tags: {character.initial_outfit}\n"
        f"Personality (secondary to example dialogues): {character.personality}\n"
        if has_examples
        else f"Character name: {character.name}\n"
        f"Appearance tags: {character.appearance}\n"
        f"Initial outfit tags: {character.initial_outfit}\n"
        f"Personality: {character.personality}\n"
    )
    scenario_block = (
        "Current scenario context (authoritative):\n"
        f"- Initial scenario: {scenario.initial_scenario or '(none)'}\n"
        f"- Character outfit tags: {_join_list(scenario.current_outfit)}\n"
        f"- Character position tags: {_join_list(scenario.current_position)}\n"
        f"- Viewer position tags: {_join_list(scenario.viewer_position)}\n"
        f"- Scenario summary: {scenario.scenario_summary or '(none)'}\n"
        f"- Scene/camera image tags: {_join_list(scenario.auxiliary_image_tags)}\n"
        f"- Negative image tags: {_join_list(scenario.negative_image_tags)}\n"
        f"- Global image tags: {_join_list(general_tags.tags)}\n"
        "Do not mention tag lists explicitly unless the user asks. Use them as context for consistency.\n"
    )

    if has_examples:
        return (
            f"{example_block}\n\n"
            f"{rules_block}\n\n"
            f"{character_block}\n"
            f"{scenario_block}"
        )
    return (
        f"{rules_block}\n\n"
        f"{example_block}\n\n"
        f"{character_block}\n"
        f"{scenario_block}"
    )


def format_conversation(messages: list[ChatMessage], limit: int = 12) -> str:
    recent = messages[-limit:] if len(messages) > limit else messages
    lines = []
    for msg in recent:
        role = "User" if msg.role == "user" else "Character"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)
