"""Role-aware pose/expression tag routing (character vs viewer)."""

from __future__ import annotations

import re

from backend.tag_normalize import (
    dedupe_tags,
    normalize_stored_character_position_tags,
    normalize_stored_viewer_position_tags,
)
from backend.tag_parse import flatten_tags

# Tags that only apply to the viewer/user POV figure.
_VIEWER_EXCLUSIVE_PHRASES = (
    "at character feet",
    "at character's feet",
    "at her feet",
    "at his feet",
    "in front of character",
    "behind character",
    "beside character",
    "face to face with character",
    "prostrate",
    "face down on floor",
    "crawling toward",
    "bowing to character",
)

# Tags that only apply to the character (not the viewer body).
_CHARACTER_EXCLUSIVE_PHRASES = (
    "looking at viewer",
    "looking at camera",
    "facing viewer",
    "pinching nipples",
    "covering breasts",
    "hands on hips",
    "arms behind back",
    "arms up",
    "hands behind head",
)

_GENERIC_POSE_WORDS = frozenset(
    {
        "standing",
        "sitting",
        "seated",
        "kneeling",
        "lying down",
        "reclining",
        "crouching",
        "leaning back",
        "leaning forward",
        "crossed legs",
        "crossed ankles",
        "legs crossed",
        "in chair",
        "on chair",
        "sitting on chair",
        "bowing",
        "all fours",
        "on stomach",
        "on back",
    }
)

_CHARACTER_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"she(?:'s|\s+is|\s+was|\s+s|\s+has|\s+had|\s+looks|\s+ sits|\s+ stands|\s+ kneels|\s+ lies)?|"
    r"her(?:\s+(?:legs|feet|hands|arms|body|pose|position|expression))?|"
    r"he(?:'s|\s+is|\s+was|\s+s|\s+has|\s+had|\s+looks|\s+ sits|\s+ stands|\s+ kneels|\s+ lies)?|"
    r"his(?:\s+(?:legs|feet|hands|arms|body|pose|position|expression))?|"
    r"they(?:'re|\s+are|\s+were|\s+have|\s+had)?|"
    r"the character"
    r")\b",
    re.I,
)

_VIEWER_FIRST_PERSON_RE = re.compile(
    r"\b(?:"
    r"i(?:'m|\s+am|\s+was|\s+kneel|\s+sit|\s+stand|\s+lie|\s+bow|\s+crawl)|"
    r"my(?:\s+(?:legs|feet|hands|knees|pose|position))?|"
    r"me(?:\s+(?:kneeling|sitting|standing|lying))?"
    r")\b",
    re.I,
)

_VIEWER_SECOND_PERSON_ACTION_RE = re.compile(
    r"\b(?:you kneel|you sit|you stand|you bow|you crawl|you lie|you're kneeling|you are kneeling)\b",
    re.I,
)


def mentions_character_subject(text: str) -> bool:
    return bool(_CHARACTER_SUBJECT_RE.search(text or ""))


def mentions_viewer_subject(text: str) -> bool:
    low = text or ""
    return bool(_VIEWER_FIRST_PERSON_RE.search(low) or _VIEWER_SECOND_PERSON_ACTION_RE.search(low))


def is_viewer_exclusive_tag(tag: str) -> bool:
    low = tag.lower().strip()
    return any(p in low for p in _VIEWER_EXCLUSIVE_PHRASES)


def is_character_exclusive_tag(tag: str) -> bool:
    low = tag.lower().strip()
    return any(p in low for p in _CHARACTER_EXCLUSIVE_PHRASES)


def is_valid_viewer_body_pose(tag: str) -> bool:
    """Drop gaze/narration fragments that are not SD body-pose tags."""
    low = tag.lower().strip()
    if not low:
        return False
    if re.search(r"\blooking at (?:her|him|the character|character)\b", low):
        return False
    if re.search(r"\bwatching (?:her|him|the character)\b", low):
        return False
    if low in {"looking at her", "looking at him", "looks at her", "looks at him"}:
        return False
    return True


def is_generic_pose_tag(tag: str) -> bool:
    low = tag.lower().strip()
    if low in _GENERIC_POSE_WORDS:
        return True
    return any(word in low for word in ("sitting", "standing", "kneeling", "crossed legs", "legs crossed"))


def _tag_in_text(tag: str, text: str) -> bool:
    low = text.lower()
    t = tag.lower().strip()
    if not t:
        return False
    if t in low:
        return True
    # "crossed legs" <-> "legs crossed"
    if t == "crossed legs" and "legs crossed" in low:
        return True
    if t == "legs crossed" and "crossed legs" in low:
        return True
    if t == "sitting" and re.search(r"\bsitting\b", low):
        return True
    if t == "in chair" and re.search(r"\b(?:on|in) (?:a )?(?:\w+ )*chair\b", low):
        return True
    if t == "sitting on chair" and re.search(r"\bsitting on .{0,40}chair\b", low):
        return True
    return False


def classify_pose_tag(
    tag: str,
    *,
    user_text: str = "",
    assistant_text: str = "",
) -> str:
    """Return 'character', 'viewer', or 'ambiguous'."""
    if is_viewer_exclusive_tag(tag):
        return "viewer"
    if is_character_exclusive_tag(tag):
        return "character"

    user_char = mentions_character_subject(user_text)
    user_viewer = mentions_viewer_subject(user_text)
    in_user_char = _tag_in_text(tag, user_text) and user_char
    in_user_viewer = _tag_in_text(tag, user_text) and user_viewer
    in_asst_char = _tag_in_text(tag, assistant_text) and mentions_character_subject(assistant_text)

    if in_user_char and not in_user_viewer:
        return "character"
    if in_user_viewer and not in_user_char:
        return "viewer"
    if in_asst_char:
        return "character"
    if user_char and is_generic_pose_tag(tag) and _tag_in_text(tag, user_text):
        return "character"
    if user_viewer and is_generic_pose_tag(tag) and _tag_in_text(tag, user_text):
        return "viewer"
    return "ambiguous"


def route_position_tags(
    current_position: list[str],
    viewer_position: list[str],
    *,
    user_text: str = "",
    assistant_text: str = "",
) -> tuple[list[str], list[str]]:
    """Move misplaced pose tags to the correct role bucket."""
    char_in = flatten_tags(current_position)
    viewer_in = flatten_tags(viewer_position)
    char_out: list[str] = []
    viewer_out: list[str] = []

    for tag in char_in:
        role = classify_pose_tag(tag, user_text=user_text, assistant_text=assistant_text)
        if role == "viewer":
            viewer_out.append(tag)
        else:
            char_out.append(tag)

    for tag in viewer_in:
        role = classify_pose_tag(tag, user_text=user_text, assistant_text=assistant_text)
        if role == "character":
            char_out.append(tag)
        else:
            viewer_out.append(tag)

    # When user narrates the character in third person, generic poses in viewer → character.
    if mentions_character_subject(user_text):
        char_keys = {t.lower().strip() for t in char_out}
        still_viewer: list[str] = []
        for tag in viewer_out:
            if is_generic_pose_tag(tag) and not is_viewer_exclusive_tag(tag):
                if _tag_in_text(tag, user_text) or tag.lower().strip() in char_keys:
                    char_out.append(tag)
                    continue
            still_viewer.append(tag)
        viewer_out = still_viewer

    return (
        normalize_stored_character_position_tags(char_out),
        normalize_stored_viewer_position_tags(
            [t for t in viewer_out if is_valid_viewer_body_pose(t)]
        ),
    )


def _extract_character_poses_from_text(text: str) -> list[str]:
    if not mentions_character_subject(text):
        return []
    low = (text or "").lower()
    tags: list[str] = []
    if re.search(
        r"\b(?:she|he|they)\s+(?:'s|is|was|are|were|'re)\s+(?:currently\s+)?sitting\b"
        r"|\bsitting on (?:a )?(?:\w+ )*chair\b",
        low,
    ):
        tags.extend(["sitting", "in chair"])
    if re.search(r"\bsitting on .{0,50}chair\b", low):
        tags.append("sitting on chair")
    if re.search(r"\b(?:stands?|standing)\b", low) and re.search(r"\b(?:she|he|they)\b", low):
        tags.append("standing")
    if re.search(r"\b(?:kneels?|kneeling)\b", low) and re.search(r"\b(?:she|he|they)\b", low):
        if not re.search(r"\byou kneel", low):
            tags.append("kneeling")
    if re.search(r"\blegs crossed\b|\bcrossed legs\b", low):
        tags.append("crossed legs")
    if re.search(r"\bcrossed ankles\b|\bankles crossed\b", low):
        tags.append("crossed ankles")
    if re.search(r"\bleaning back\b", low):
        tags.append("leaning back")
    if re.search(r"\bleaning forward\b", low):
        tags.append("leaning forward")
    if re.search(r"\b(?:lies?|lying) down\b", low):
        tags.extend(["lying down", "reclining"])
    return dedupe_tags(tags)


def _extract_viewer_poses_from_text(text: str) -> list[str]:
    if not mentions_viewer_subject(text):
        return []
    low = (text or "").lower()
    tags: list[str] = []
    if re.search(r"\b(?:i kneel|i'm kneeling|i am kneeling|you kneel|you're kneeling)\b", low):
        tags.append("kneeling")
    if re.search(r"\b(?:i sit|i'm sitting|i am sitting|you sit|you're sitting)\b", low):
        tags.append("sitting")
    if re.search(r"\b(?:i stand|i'm standing|you stand|you're standing)\b", low):
        tags.append("standing")
    if re.search(r"\b(?:i bow|you bow|bowing)\b", low) and mentions_viewer_subject(text):
        tags.append("bowing")
    if re.search(r"\bat (?:her|his|their|the character's) feet\b", low):
        tags.append("at character feet")
    return dedupe_tags(tags)


def _extract_expression_from_text(text: str) -> list[str]:
    if not mentions_character_subject(text):
        return []
    low = (text or "").lower()
    tags: list[str] = []
    for color in ("blue", "red", "green", "golden", "brown", "purple", "amber"):
        if re.search(rf"\b{color} eyes\b", low):
            tags.append(f"{color} eyes")
    if re.search(r"\bexpressionless\b|\bneutral expression\b|\bblank expression\b", low):
        tags.append("expressionless")
    if re.search(r"\b(?:quiet intensity|intense gaze)\b", low):
        tags.append("quiet intensity")
    if re.search(r"\bcurious\b|\bcuriosity\b", low):
        tags.append("curious")
    if re.search(r"\bfaint smile\b|\bslight smile\b|\bsmiling\b", low):
        tags.append("smiling")
    if re.search(r"\b(?:smirk|smirking)\b", low):
        tags.append("smirk")
    if re.search(r"\bblush(?:ing)?\b", low):
        tags.append("blush")
    return dedupe_tags(tags)


def _extract_scene_from_user_narration(text: str) -> list[str]:
    if not text.strip():
        return []
    low = text.lower()
    tags: list[str] = []
    if re.search(r"\b(?:wooden )?chair\b", low) and "library" in low:
        tags.extend(["wooden chair", "library background", "indoor setting"])
    elif re.search(r"\b(?:wooden )?chair\b", low):
        tags.append("wooden chair")
    elif "library" in low:
        tags.extend(["library background", "indoor setting"])
    if re.search(r"\bview from above\b", low):
        tags.append("view from above")
    if re.search(r"\bsoft lighting\b", low):
        tags.append("soft lighting")
    return dedupe_tags(tags)


def deterministic_tags_from_turn(
    user_text: str,
    assistant_text: str,
) -> dict[str, list[str]]:
    """Rule-based tags from the latest turn (ground truth for role + splitting)."""
    user_text = user_text or ""
    assistant_text = assistant_text or ""

    from backend.visual_tag_sync import (
        _extract_character_position_tags,
        _extract_scene_tags,
        _extract_viewer_position_tags,
    )
    from backend.chat_roleplay import _action_spans_for_outfit_sync

    char_pos: list[str] = []
    viewer_pos: list[str] = []
    expression: list[str] = []
    scene: list[str] = []

    char_pos.extend(_extract_character_poses_from_text(user_text))
    expression.extend(_extract_expression_from_text(user_text))
    scene.extend(_extract_scene_from_user_narration(user_text))
    viewer_pos.extend(_extract_viewer_poses_from_text(user_text))

    for span in _action_spans_for_outfit_sync(assistant_text):
        char_pos.extend(_extract_character_position_tags(span))
        viewer_pos.extend(_extract_viewer_position_tags(span))
        scene.extend(_extract_scene_tags(span))

    expression.extend(_extract_expression_from_text(assistant_text))
    if re.search(r"\bblue eyes\b", assistant_text, re.I):
        expression.append("blue eyes")
    if re.search(r"\bquiet intensity\b", assistant_text, re.I):
        expression.append("quiet intensity")
    if re.search(r"\bcurious\b|\bcuriosity\b", assistant_text, re.I):
        expression.append("curious")

    char_pos, viewer_pos = route_position_tags(
        char_pos,
        viewer_pos,
        user_text=user_text,
        assistant_text=assistant_text,
    )

    return {
        "current_position": char_pos,
        "viewer_position": viewer_pos,
        "character_expression": dedupe_tags(expression),
        "auxiliary_image_tags": dedupe_tags(scene),
    }


def merge_turn_tags(
    llm_patch: dict,
    user_text: str,
    assistant_text: str,
) -> dict:
    """Flatten LLM output, route roles, merge deterministic ground truth."""
    det = deterministic_tags_from_turn(user_text, assistant_text)

    char = flatten_tags(llm_patch.get("current_position"))
    viewer = flatten_tags(llm_patch.get("viewer_position"))
    expression = flatten_tags(llm_patch.get("character_expression"))
    auxiliary = flatten_tags(llm_patch.get("auxiliary_image_tags"))

    def _merge_prefer_deterministic(det_vals: list[str], llm_vals: list[str]) -> list[str]:
        det_set = {d.lower() for d in det_vals}
        return dedupe_tags(det_vals + [t for t in llm_vals if t.lower() not in det_set])

    char = _merge_prefer_deterministic(det["current_position"], char)
    viewer = _merge_prefer_deterministic(det["viewer_position"], viewer)
    expression = _merge_prefer_deterministic(det["character_expression"], expression)
    auxiliary = _merge_prefer_deterministic(det["auxiliary_image_tags"], auxiliary)

    char, viewer = route_position_tags(
        char,
        viewer,
        user_text=user_text,
        assistant_text=assistant_text,
    )

    merged: dict = {}
    if char:
        merged["current_position"] = char
    if viewer:
        merged["viewer_position"] = viewer
    if expression:
        merged["character_expression"] = expression
    if auxiliary:
        merged["auxiliary_image_tags"] = auxiliary
    for key in ("current_outfit", "scenario_summary"):
        if llm_patch.get(key):
            merged[key] = llm_patch[key]
    return merged
