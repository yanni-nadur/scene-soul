"""Confirmed visual tag sync from roleplay_block assistant action spans."""

from __future__ import annotations

import re

from backend.chat_roleplay import _action_spans_for_outfit_sync
from backend.models import ScenarioContext
from backend.tag_normalize import normalize_stored_viewer_position_tags

_POSTURE_CONFLICTS: dict[str, tuple[str, ...]] = {
    "sitting": ("standing", "kneeling", "lying down", "reclining"),
    "seated": ("standing", "kneeling", "lying down", "reclining"),
    "in chair": ("standing", "kneeling", "lying down", "reclining"),
    "standing": ("sitting", "seated", "in chair", "kneeling", "lying down", "reclining"),
    "kneeling": ("standing", "sitting", "seated", "in chair", "lying down", "reclining"),
    "lying down": ("standing", "sitting", "seated", "in chair", "kneeling"),
    "reclining": ("standing", "sitting", "seated", "in chair", "kneeling"),
}

_SHOE_VISIBLE_CONFLICTS = ("shoes visible", "wearing shoes", "dress shoes visible")


def _dedupe_tags(tags: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for tag in tags:
        item = tag.strip()
        key = item.lower()
        if not item or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _span_describes_character(span: str) -> bool:
    low = span.lower()
    if re.search(r"\b(?:she|her|he|his)\b", low):
        return True
    if re.search(r"\byou\b", low) and not re.search(r"\b(?:she|her|he|his)\b", low):
        return False
    return True


def _span_describes_viewer(span: str) -> bool:
    return bool(re.search(r"\b(?:you|your|viewer)\b", span, re.I))


def _extract_character_position_tags(span: str) -> list[str]:
    if not _span_describes_character(span):
        return []
    low = span.lower()
    tags: list[str] = []

    if re.search(
        r"\b(?:sits?(?: down)?|sat down|settles?(?: into)?(?: the)? chair|seated|in (?:the )?chair)\b",
        low,
    ):
        tags.extend(["sitting", "seated"])
        if "chair" in low or "settles" in low:
            tags.append("in chair")
    if re.search(r"\b(?:stands?(?: up)?|stood up|rises?|rose|gets up)\b", low):
        tags.append("standing")
    if re.search(r"\b(?:she|he)\s+kneels?\b|\bkneeling\b", low) and not re.search(
        r"\byou kneel", low
    ):
        tags.append("kneeling")
    if re.search(r"\b(?:lies down|lying down|reclines?|reclining)\b", low):
        tags.extend(["lying down", "reclining"])
    if re.search(r"\bleans back\b|\bleaning back\b", low):
        tags.append("leaning back")
    if re.search(r"\bleans forward\b|\bleaning forward\b", low):
        tags.append("leaning forward")

    if re.search(
        r"\b(?:feet|both feet).{0,40}on (?:the )?table\b|"
        r"\bsoles?(?: flat)?(?: onto| on| against)? (?:the )?(?:polished surface of the )?table\b|"
        r"\bplacing (?:each |her |his |both )?soles? flat (?:against|onto|on).{0,50}table\b|"
        r"\b(?:her|his|both) soles? flat against.{0,50}table\b|"
        r"\bsoles? (?:pressed|resting|flat) against.{0,50}table\b|"
        r"\bboth (?:feet|soles?).{0,50}(?:on|onto|against).{0,50}table\b",
        low,
    ):
        tags.append("feet on table")
    if re.search(
        r"\b(?:feet|both feet).{0,40}on (?:the )?desk\b|"
        r"\bsoles?(?: flat)? (?:onto| on| against) (?:the )?desk\b|"
        r"\bboth (?:feet|soles?).{0,50}(?:on|onto|against).{0,50}desk\b",
        low,
    ):
        tags.append("feet on desk")
    if re.search(r"\b(?:bare sole|bare soles)\b", low):
        tags.extend(["bare soles", "soles visible"])
    elif re.search(r"\b(?:sole|soles)\b", low) and re.search(
        r"\b(?:table|desk|flat onto|flat against|on the|against the)\b", low
    ):
        tags.append("soles visible")
    if re.search(
        r"\b(?:ankles crossed|crosses?(?: her| his)? ankles|cross with measured precision)\b",
        low,
    ):
        tags.append("crossed ankles")
    if re.search(r"\b(?:legs crossed|crosses?(?: her| his)? legs)\b", low):
        tags.append("crossed legs")
    if re.search(
        r"\b(?:lifts?|raises?|lifting|raising) (?:both )?(?:(?:her|his) )?feet\b|"
        r"\b(?:places?|puts?) (?:both )?(?:(?:her|his) )?feet\b",
        low,
    ):
        tags.append("feet raised")
    if re.search(r"\b(?:lifts?|raises?) (?:her|his) foot\b|\bfoot raised\b", low):
        tags.append("foot raised")
    if re.search(r"\bfeet visible\b", low) or (
        re.search(r"\bshoes?\b", low) and re.search(r"\b(?:removed|bare|soles visible)\b", low)
    ):
        tags.append("feet visible")

    return _dedupe_tags(tags)


def _extract_viewer_position_tags(span: str) -> list[str]:
    if not _span_describes_viewer(span):
        return []
    low = span.lower()
    tags: list[str] = []
    if re.search(
        r"\b(?:you kneel|viewer kneeling|kneel(?:ing)? at (?:her|his) feet|"
        r"waiting at (?:her|his) feet)\b",
        low,
    ):
        tags.extend(["kneeling", "at character feet"])
    if re.search(r"\byou stand\b|\bviewer standing\b", low):
        tags.append("standing")
    if re.search(r"\byou bow\b|\bviewer bowing\b", low):
        tags.append("bowing")
    return _dedupe_tags(tags)


def _extract_scene_tags(span: str) -> list[str]:
    if not _span_describes_character(span):
        return []
    low = span.lower()
    tags: list[str] = []

    item_pattern = (
        r"(?:cup(?:\s+of\s+tea)?|tea|shoes?|glass|book|paper|phone|item|"
        r"cup|mug|plate|bowl|bag|jacket|coat|gloves?)"
    )
    location_patterns = (
        (r"on (?:the )?table", "on table"),
        (r"on (?:the )?desk", "on desk"),
        (r"on (?:the )?floor", "on floor"),
        (r"beside (?:her|him|the chair)", "beside chair"),
    )
    for loc_re, loc_label in location_patterns:
        pat = rf"\b(?:places?|sets?|puts?|setting|laying|lays?)\s+(?:the |a |her |his )?({item_pattern}).{{0,35}}{loc_re}"
        for match in re.finditer(pat, low):
            item = match.group(1).strip()
            if item in ("cup", "tea") or "tea" in item:
                tags.append(f"cup of tea {loc_label}")
                tags.append(f"tea {loc_label}")
            tags.append(f"{item} {loc_label}")

    if re.search(r"\b(?:cup(?: of tea)?|tea)\b", low) and re.search(r"on (?:the )?table", low):
        tags.extend(["cup on table", "tea on table", "cup of tea on table"])
    if re.search(r"\bshoes?\b", low) and re.search(r"beside (?:her|him|the chair)", low):
        tags.append("shoes beside chair")

    return _dedupe_tags(tags)


def _remove_conflicting_tags(
    current: list[str], new_tags: list[str], removed_log: list[str]
) -> list[str]:
    to_remove: set[str] = set()
    new_low = {t.lower() for t in new_tags}
    for tag in new_tags:
        for conflict in _POSTURE_CONFLICTS.get(tag.lower(), ()):
            to_remove.add(conflict.lower())
    if any(t in new_low for t in ("bare soles", "soles visible", "feet visible", "feet on table")):
        to_remove.update(_SHOE_VISIBLE_CONFLICTS)

    kept: list[str] = []
    for tag in current:
        if tag.lower() in to_remove:
            removed_log.append(tag)
        else:
            kept.append(tag)
    return kept


def _append_new_tags(current: list[str], additions: list[str]) -> list[str]:
    existing = {t.lower() for t in current}
    merged = list(current)
    for tag in additions:
        if tag.lower() not in existing:
            merged.append(tag)
            existing.add(tag.lower())
    return _dedupe_tags(merged)


def sync_visual_tags_from_confirmed_roleplay_text(
    scenario: ScenarioContext,
    assistant_text: str,
) -> tuple[ScenarioContext, dict]:
    """Update scenario visual tags from confirmed assistant action spans."""
    locked = {f.strip() for f in scenario.user_locked_fields}
    scenario_before = scenario.model_dump()
    trace: dict = {
        "detected_action_spans": [],
        "added_character_position_tags": [],
        "added_viewer_position_tags": [],
        "added_scene_tags": [],
        "removed_conflicting_tags": [],
        "scenario_before": scenario_before,
        "scenario_after": scenario_before,
    }

    spans = _action_spans_for_outfit_sync(assistant_text)
    trace["detected_action_spans"] = [s[:180] for s in spans]
    if not spans:
        return scenario, trace

    char_add: list[str] = []
    viewer_add: list[str] = []
    scene_add: list[str] = []
    for span in spans:
        char_add.extend(_extract_character_position_tags(span))
        viewer_add.extend(_extract_viewer_position_tags(span))
        scene_add.extend(_extract_scene_tags(span))

    char_add = _dedupe_tags(char_add)
    viewer_add = _dedupe_tags(viewer_add)
    scene_add = _dedupe_tags(scene_add)

    if not char_add and not viewer_add and not scene_add:
        return scenario, trace

    removed: list[str] = []

    if char_add and "current_position" not in locked:
        pos = _remove_conflicting_tags(list(scenario.current_position), char_add, removed)
        scenario.current_position = _append_new_tags(pos, char_add)

    if viewer_add and "viewer_position" not in locked:
        scenario.viewer_position = normalize_stored_viewer_position_tags(
            _append_new_tags(list(scenario.viewer_position), viewer_add)
        )

    if scene_add and "auxiliary_image_tags" not in locked:
        scenario.auxiliary_image_tags = _append_new_tags(
            list(scenario.auxiliary_image_tags), scene_add
        )

    if char_add or scene_add:
        if "scenario_summary" not in locked:
            snippet = ", ".join(_dedupe_tags(char_add + scene_add)[:5])
            summary = (scenario.scenario_summary or "").strip()
            if snippet and snippet.lower() not in summary.lower():
                scenario.scenario_summary = f"{summary} {snippet}".strip() if summary else snippet

    trace["added_character_position_tags"] = char_add
    trace["added_viewer_position_tags"] = viewer_add
    trace["added_scene_tags"] = scene_add
    trace["removed_conflicting_tags"] = _dedupe_tags(removed)
    trace["scenario_after"] = scenario.model_dump()
    return scenario, trace
