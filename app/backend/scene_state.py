"""Generic scene state extraction, reduction, and scenario/image sync."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.data_store import _split_tags
from backend.models import (
    Character,
    SceneAction,
    SceneEntityState,
    SceneObjectState,
    SceneState,
    ScenarioContext,
)
from backend.tag_normalize import (
    normalize_stored_character_position_tags,
    normalize_stored_viewer_position_tags,
    strip_character_prefix,
    strip_viewer_prefix,
)

_ACTION_SPAN_RE = re.compile(r"\*([^*]+)\*")

_TARGET_ALIASES: dict[str, tuple[str, ...]] = {
    "shoe": ("shoe", "shoes", "heel", "heels", "boot", "boots", "footwear", "loafer", "dress shoe"),
    "jacket": ("jacket", "blazer", "coat"),
    "tie": ("tie", "necktie"),
    "shirt": ("shirt", "blouse", "dress shirt"),
    "pants": ("pants", "trousers", "trouser"),
    "glove": ("glove", "gloves"),
    "sock": ("sock", "socks"),
    "stocking": ("stocking", "stockings"),
    "foot": ("foot", "feet", "sole", "soles"),
    "ankle": ("ankle", "ankles"),
    "chair": ("chair", "seat"),
    "table": ("table", "desk", "surface"),
    "cup": ("cup", "tea", "mug"),
}

_REMOVE_VERBS = re.compile(
    r"\b(?:removes?|removed|removing|take[sd]? off|took off|taking off|"
    r"slips? off|slipped off|kicks? off|kicked off|pulls? off|pulled off|"
    r"peels? off|shrug(?:s|ged|ging) off|step(?:s|ped|ping) out of|"
    r"unbuckles?|unbuckled|unfastens?|unfastened|loosens? and (?:removes?|lets?)|"
    r"unbuttons? and removes?)\b",
    re.I,
)
_WEAR_VERBS = re.compile(
    r"\b(?:wear(?:s|ing)?|put(?:s|ting)? on|slips? into|fastens?|buckles?|ties?)\b",
    re.I,
)
_PLACEMENT_VERBS = re.compile(
    r"\b(?:plac(?:es|ed|ing)|sets?|puts?|lay(?:s|ing)|drapes?|drops?|leaves?)\b",
    re.I,
)
_NEGATION_RE = re.compile(
    r"\b(?:does not|doesn't|will not|won't|refuses?|refused|almost|"
    r"starts? to .{0,30} but stops|considers .{0,30} but|without removing|"
    r"keeping them on|keep them on)\b",
    re.I,
)
_TOUCH_ONLY_RE = re.compile(
    r"\b(?:traces?|taps?|touches?|touching|fingers trace|gleaming under)\b",
    re.I,
)

_POSTURE_CONFLICTS: dict[str, tuple[str, ...]] = {
    "sitting": ("standing", "kneeling", "lying down"),
    "standing": ("sitting", "kneeling", "lying down"),
    "kneeling": ("standing", "sitting", "lying down"),
    "lying down": ("standing", "sitting", "kneeling"),
}


@dataclass
class AppliedChanges:
    removed_worn: list[str] = field(default_factory=list)
    added_worn: list[str] = field(default_factory=list)
    added_pose_tags: list[str] = field(default_factory=list)
    added_contact_tags: list[str] = field(default_factory=list)
    position_updates: list[str] = field(default_factory=list)
    object_updates: list[str] = field(default_factory=list)
    cleared_pending: list[str] = field(default_factory=list)


def _normalize_target(text: str) -> str:
    low = re.sub(r"\s+", " ", (text or "").lower()).strip()
    for canonical, aliases in _TARGET_ALIASES.items():
        for alias in sorted(aliases, key=len, reverse=True):
            if alias in low:
                return canonical
    return low[:80] if low else ""


def _categories_in_text(text_low: str) -> set[str]:
    found: set[str] = set()
    for cat, aliases in _TARGET_ALIASES.items():
        if cat in ("foot", "ankle", "chair", "table", "cup"):
            continue
        for alias in sorted(aliases, key=len, reverse=True):
            if alias in text_low:
                if cat == "shirt" and "dress shoe" in text_low:
                    continue
                found.add(cat)
                break
    return found


def _tag_matches_category(tag_low: str, category: str) -> bool:
    aliases = _TARGET_ALIASES.get(category, (category,))
    return any(alias in tag_low for alias in aliases)


def _action_spans(text: str, *, only_action_spans: bool) -> list[str]:
    spans = [m.group(1).strip() for m in _ACTION_SPAN_RE.finditer(text or "") if m.group(1).strip()]
    if spans or only_action_spans:
        return spans
    t = (text or "").strip()
    if re.search(r"\b(?:she|her|he|his)\b", t, re.I):
        return [t]
    return []


def _is_user_direct_request(text: str) -> bool:
    low = text.lower().strip()
    return bool(
        re.match(r"^(?:please\s+)?(?:remove|take off|put on|wear|sit|stand|kneel|come|hold|touch|cross|put|place)", low)
        or re.search(r"\b(?:could|would|will) you\s+(?:remove|take off|sit|stand|kneel)", low)
    )


def _infer_span_actor(span: str, speaker: str) -> str:
    """User-authored narration can describe either the viewer or the character."""
    low = (span or "").lower()
    character_ref = bool(re.search(r"\b(?:she|her|hers|he|him|his|they|them|their|the character)\b", low))
    viewer_ref = bool(
        re.search(r"\b(?:i|i'm|i am|me|my|mine|you|you're|you are|your|viewer)\b", low)
    )
    default_actor = "character" if speaker == "assistant" else "user"
    if viewer_ref and not character_ref:
        return "user"
    if character_ref and not viewer_ref:
        return "character"
    if character_ref and viewer_ref:
        if re.search(r"\b(?:you|you're|you are|i|i'm|i am)\s+(?:kneel|kneels|kneeling|sit|sits|sitting|stand|stands|standing|bow|bows|bowing|crawl|crawls|crawling)\b", low):
            return "user"
        # Possessive/body-part mentions are stronger than incidental "you" in POV phrasing.
        if re.search(r"\b(?:she|he|they)(?:'s|\s+is|\s+are|\s+sits?|\s+stands?|\s+kneels?|\s+lies?)\b", low):
            return "character"
        if re.search(r"\b(?:her|his|their)\s+(?:legs|ankles|feet|hands|arms|body|pose|position)\b", low):
            return "character"
    return default_actor


def _infer_verb(region: str) -> str:
    low = region.lower()
    if _NEGATION_RE.search(region):
        return "unknown"
    if _REMOVE_VERBS.search(region) and not (_TOUCH_ONLY_RE.search(region) and not _PLACEMENT_VERBS.search(region)):
        return "remove"
    if _WEAR_VERBS.search(region):
        return "wear"
    if re.search(r"\b(?:sits?|sitting|sat|settles?|seated)\b", low):
        return "sit"
    if re.search(r"\b(?:stands?|stood|rises?|rose)\b", low):
        return "stand"
    if re.search(r"\b(?:kneels?|kneeling)\b", low):
        return "kneel"
    if re.search(r"\b(?:lies?|lying|reclines?)\b", low):
        return "lie"
    if re.search(
        r"\b(?:crosses?|crossed|cross)\s+(?:her|his|their)?\s*ankles\b|"
        r"\bankles\s+cross(?:ed|es)?\b",
        low,
    ):
        return "cross"
    if _FEET_SOLES_ON_SURFACE_RE.search(low):
        return "place"
    if re.search(
        r"\b(?:slide|sliding|slides|slid)\w*\b.{0,60}?\b(?:soles?|feet)\b.{0,60}?\b(?:onto|against|on)\b",
        low,
    ):
        return "place"
    if re.search(r"\b(?:lifts?|raises?|placing).{0,40}(?:feet|foot|sole)\b", low):
        return "lift"
    if re.search(
        r"\b(?:places?|puts?|rests?|resting).{0,60}?\b(?:soles?|feet)\b.{0,60}?\b(?:on|onto)\b",
        low,
    ) or re.search(r"\b(?:places?|puts?).{0,40}(?:on (?:the )?table|on (?:the )?desk)\b", low):
        return "place"
    if re.search(r"\bhold(?:s|ing)?\s+(?:your|my|her|his)\s+hand\b", low):
        return "hold"
    if re.search(r"\b(?:leans? back|leaning back)\b", low):
        return "lean"
    if _PLACEMENT_VERBS.search(region):
        return "place"
    if re.search(r"\btouch(?:es|ing)?\b", low):
        return "touch"
    return "unknown"


_TABLE_SURFACE = r"(?:the\s+)?(?:polished\s+)?(?:surface\s+of\s+the\s+)?table"
_DESK_SURFACE = r"(?:the\s+)?(?:polished\s+)?(?:surface\s+of\s+the\s+)?desk"
_SURFACE = rf"(?:{_TABLE_SURFACE}|{_DESK_SURFACE})"
_SURFACE_PREP = r"(?:against|onto|on|upon|pressed|pressing|resting|flat)"
_CONTACT = rf"{_SURFACE_PREP}\s+{_SURFACE}"

_FEET_SOLES_ON_SURFACE_RE = re.compile(
    rf"(?:"
    rf"(?:slide|sliding|slides|slid)\w*\s+(?:both\s+)?(?:her|his|their\s+)?(?:soles?|feet)\s+{_CONTACT}|"
    rf"(?:place|places|placing|rest|rests|resting|lift|lifts|lifting)\w*\s+"
    rf"(?:both\s+)?(?:her|his|their\s+)?(?:soles?|feet)\s+(?:flat\s+)?{_CONTACT}|"
    rf"(?:both\s+)?(?:soles?|feet)\s+(?:flat\s+)?{_CONTACT}|"
    rf"(?:her|his|their\s+)?soles?\s+flat\s+{_CONTACT}|"
    rf"soles?\s+(?:flat\s+)?{_CONTACT}|"
    rf"(?:feet|both\s+feet|both\s+soles?|soles?).{{0,120}}?{_CONTACT}|"
    rf"(?:feet|both\s+feet).{{0,50}}on\s+(?:the\s+)?table\b|"
    rf"(?:feet|both\s+feet).{{0,50}}on\s+(?:the\s+)?desk\b|"
    rf"soles?\s+onto\s+{_SURFACE}"
    rf")",
    re.I,
)


def _feet_soles_surface_tags(low: str) -> list[str]:
    """Return feet-on-table/desk + soles visible when soles/feet contact a surface."""
    if not _FEET_SOLES_ON_SURFACE_RE.search(low):
        return []
    if re.search(rf"\b{_SURFACE_PREP}\s+{_DESK_SURFACE}\b", low) or re.search(
        rf"\bon\s+{_DESK_SURFACE}\b", low
    ):
        return ["feet on desk", "soles visible"]
    return ["feet on table", "soles visible"]


def _extract_pose_tags(region: str) -> list[str]:
    low = region.lower()
    tags: list[str] = []
    tags.extend(_feet_soles_surface_tags(low))
    if re.search(
        r"\b(?:ankles\s+cross(?:ed|es)?|crosses?\s+(?:her|his|their)\s+ankles|crossed\s+ankles)\b",
        low,
    ):
        tags.append("crossed ankles")
    if re.search(r"\b(?:legs\s+crossed|crosses?\s+(?:her|his|their)\s+legs)\b", low):
        tags.append("crossed legs")
    if re.search(r"\bleans? back\b", low):
        tags.append("leaning back")
    if re.search(r"\bleans? forward\b", low):
        tags.append("leaning forward")
    if re.search(r"\bhold(?:s|ing)? (?:your|my) hand\b", low):
        tags.append("holding hands")
    if re.search(r"\b(?:you kneel|kneeling at (?:her|his) feet)\b", low):
        tags.extend(["kneeling", "at character feet"])
    return tags


def extract_scene_actions(
    text: str,
    speaker: str,
    *,
    only_action_spans: bool = False,
) -> list[SceneAction]:
    """Extract scene actions from user or assistant text."""
    actions: list[SceneAction] = []
    src: str = "assistant" if speaker == "assistant" else "user"
    actor: str = "character" if speaker == "assistant" else "user"

    if speaker == "user" and _is_user_direct_request(text):
        actions.append(
            SceneAction(
                actor="character",
                verb="unknown",
                target=_normalize_target(text),
                certainty="requested",
                source="user",
            )
        )

    spans = _action_spans(text, only_action_spans=only_action_spans or speaker == "assistant")
    for span in spans:
        actor = _infer_span_actor(span, speaker)
        if _NEGATION_RE.search(span):
            actions.append(
                SceneAction(
                    actor=actor,
                    verb=_infer_verb(span) or "unknown",
                    target=_normalize_target(span),
                    certainty="negated",
                    source=src,
                )
            )
            continue
        verb = _infer_verb(span)
        span_low = span.lower()
        cats = _categories_in_text(span_low)
        if verb in ("remove", "take_off") and _PLACEMENT_VERBS.search(span):
            verb = "remove"
        certainty = "confirmed" if verb != "unknown" else "unknown"
        if _TOUCH_ONLY_RE.search(span) and verb == "remove" and not _PLACEMENT_VERBS.search(span):
            certainty = "unknown"
        dest = None
        target_text = span if verb == "remove" and cats else (_normalize_target(span) or span[:60])
        if re.search(r"\b(?:beside|next to) (?:the )?chair\b", span, re.I):
            dest = "beside chair"
        elif re.search(r"\bon (?:the )?table\b", span, re.I):
            dest = "on table"
        elif re.search(r"\bon (?:the )?desk\b", span, re.I):
            dest = "on desk"
        elif re.search(r"\bon the floor\b", span, re.I):
            dest = "on floor"
        actions.append(
            SceneAction(
                actor=actor,
                verb=verb,
                target=target_text,
                destination=dest,
                certainty=certainty,
                source=src,
            )
        )
        for tag in _extract_pose_tags(span):
            actions.append(
                SceneAction(
                    actor=actor,
                    verb="unknown",
                    target=tag,
                    certainty="confirmed",
                    source=src,
                )
            )
    return actions


def init_scene_state_from_scenario(
    character: Character,
    scenario: ScenarioContext,
) -> SceneState:
    outfit = list(scenario.current_outfit) or _split_tags(character.initial_outfit)
    pos = scenario.current_position[0] if scenario.current_position else "unknown"
    pos = strip_character_prefix(strip_viewer_prefix(pos)) if pos != "unknown" else pos
    viewer = scenario.viewer_position[0] if scenario.viewer_position else "unknown"
    if isinstance(viewer, str):
        viewer = strip_viewer_prefix(viewer) or "unknown"
    char_pose: list[str] = []
    for t in scenario.current_position:
        stripped = strip_character_prefix(strip_viewer_prefix(t))
        if stripped and stripped != pos:
            char_pose.append(stripped)
    return SceneState(
        character=SceneEntityState(
            position=pos,
            worn_items=outfit,
            body_pose_tags=char_pose,
        ),
        user=SceneEntityState(position=viewer),
    )


def ensure_scene_state(session, character: Character) -> SceneState:
    if session.scene_state is None:
        session.scene_state = init_scene_state_from_scenario(character, session.scenario)
    return session.scene_state


def _remove_conflicting_pose(tags: list[str], new_tag: str) -> list[str]:
    conflicts = {c.lower() for c in _POSTURE_CONFLICTS.get(new_tag.lower(), ())}
    return [t for t in tags if t.lower() not in conflicts]


def _fuzzy_remove_worn(worn: list[str], target: str, categories: set[str]) -> tuple[list[str], list[str]]:
    removed: list[str] = []
    kept: list[str] = []
    for tag in worn:
        tag_low = tag.lower()
        if target and target in tag_low:
            removed.append(tag)
            continue
        if categories and any(_tag_matches_category(tag_low, cat) for cat in categories):
            removed.append(tag)
        else:
            kept.append(tag)
    return kept, removed


def apply_scene_actions(
    scene_state: SceneState,
    actions: list[SceneAction],
) -> tuple[SceneState, AppliedChanges]:
    state = scene_state.model_copy(deep=True)
    changes = AppliedChanges()

    for action in actions:
        if action.certainty == "negated":
            continue
        actor_ent = state.character if action.actor in ("character", "unknown") else state.user
        if action.certainty == "requested" and action.source == "user":
            state.pending_actions.append(action)
            state.pending_turns = 0
            continue

        if action.certainty == "refused":
            state.pending_actions = [
                p for p in state.pending_actions if p.target != action.target
            ]
            changes.cleared_pending.append(action.target)
            continue

        if action.certainty != "confirmed" and action.certainty != "requested":
            continue

        if action.target.startswith("__remove_pose__:"):
            tag = action.target.split(":", 2)[-1].strip()
            if tag:
                actor_ent.body_pose_tags = [
                    t for t in actor_ent.body_pose_tags if t.lower() != tag.lower()
                ]
            continue

        verb = action.verb
        target = action.target
        cats = _categories_in_text(target) if target else set()

        if verb in ("remove", "take_off") and action.actor != "user":
            if not cats:
                cats = _categories_in_text(target)
            actor_ent.worn_items, removed = _fuzzy_remove_worn(
                actor_ent.worn_items, _normalize_target(target), cats
            )
            changes.removed_worn.extend(removed)
            if removed and action.destination:
                label = f"{removed[0]} {action.destination}"
                actor_ent.nearby_items.append(label)
                state.objects.append(
                    SceneObjectState(name=removed[0], location=action.destination)
                )
            summary = f"removed {', '.join(removed)}" if removed else f"removed {target}"
            if summary.strip() != "removed":
                _append_recent(state, summary)

        elif verb == "wear" and action.actor != "user":
            if target and target not in {t.lower() for t in actor_ent.worn_items}:
                actor_ent.worn_items.append(target)
                changes.added_worn.append(target)

        elif verb == "sit":
            actor_ent.position = "sitting"
            changes.position_updates.append("sitting")
            _append_recent(state, "sat down")

        elif verb == "stand":
            actor_ent.position = "standing"
            changes.position_updates.append("standing")

        elif verb == "kneel":
            actor_ent.position = "kneeling"
            changes.position_updates.append("kneeling")

        elif verb == "lie":
            actor_ent.position = "lying down"
            changes.position_updates.append("lying down")

        elif verb == "cross":
            if "crossed ankles" not in actor_ent.body_pose_tags:
                actor_ent.body_pose_tags.append("crossed ankles")
                changes.added_pose_tags.append("crossed ankles")

        elif verb in ("lift", "place") or target in (
            "feet on table",
            "soles visible",
            "feet on desk",
            "crossed ankles",
            "crossed legs",
            "leaning back",
            "holding hands",
            "kneeling",
            "at character feet",
        ):
            tag = target if target in (
                "feet on table",
                "soles visible",
                "feet on desk",
                "crossed ankles",
                "crossed legs",
                "leaning back",
                "leaning forward",
                "holding hands",
                "kneeling",
                "at character feet",
            ) else ""
            if not tag:
                for t in _extract_pose_tags(target):
                    tag = t
                    break
            if tag:
                if tag.startswith("viewer"):
                    state.user.body_pose_tags = _dedupe(
                        _remove_conflicting_pose(state.user.body_pose_tags, tag) + [tag]
                    )
                else:
                    actor_ent.body_pose_tags = _dedupe(
                        _remove_conflicting_pose(actor_ent.body_pose_tags, tag) + [tag]
                    )
                changes.added_pose_tags.append(tag)
                _append_recent(state, tag)
            elif verb == "place":
                obj_name = target or "item"
                loc = action.destination or "unknown"
                state.objects.append(SceneObjectState(name=obj_name, location=loc))
                changes.object_updates.append(f"{obj_name} {loc}")

        elif verb == "hold" and "hand" in target:
            actor_ent.contact_tags.append("holding hands")
            changes.added_contact_tags.append("holding hands")

        if action.certainty == "confirmed" and action.source == "assistant":
            state.pending_actions = [
                p
                for p in state.pending_actions
                if not (p.certainty == "requested" and p.target and p.target in action.target)
            ]

    state.pending_turns = min(state.pending_turns + 1, 3)
    if state.pending_turns >= 2:
        state.pending_actions = state.pending_actions[-1:]
        state.pending_turns = 0

    return state, changes


def _append_recent(state: SceneState, summary: str) -> None:
    if summary and summary not in state.recent_confirmed_actions:
        state.recent_confirmed_actions.append(summary)
    state.recent_confirmed_actions = state.recent_confirmed_actions[-8:]


def _dedupe(tags: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for t in tags:
        k = t.lower()
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


_AUX_OBJECT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(.+?) on table$", re.I), "on table"),
    (re.compile(r"^(.+?) on desk$", re.I), "on desk"),
    (re.compile(r"^(.+?) beside chair$", re.I), "beside chair"),
    (re.compile(r"^(.+?) on floor$", re.I), "on floor"),
    (re.compile(r"^(.+?) on the floor$", re.I), "on floor"),
]


def _objects_from_auxiliary_tags(tags: list[str]) -> list[SceneObjectState]:
    """Map location-style auxiliary tags (e.g. 'shirt on table') into scene objects."""
    objects: list[SceneObjectState] = []
    for tag in tags:
        t = tag.strip()
        if not t:
            continue
        for pattern, location in _AUX_OBJECT_PATTERNS:
            match = pattern.match(t)
            if match:
                objects.append(SceneObjectState(name=match.group(1).strip(), location=location))
                break
    return objects


def sync_scene_state_from_scenario(
    scene_state: SceneState,
    scenario: ScenarioContext,
) -> SceneState:
    """Push sidebar/API scenario tag edits into SceneState for image generation."""
    state = scene_state.model_copy(deep=True)
    state.character.worn_items = list(scenario.current_outfit)
    pos = scenario.current_position[0] if scenario.current_position else "unknown"
    char_pose = [t for t in scenario.current_position if t != pos]
    state.character.position = pos
    state.character.body_pose_tags = char_pose
    viewer = scenario.viewer_position[0] if scenario.viewer_position else "unknown"
    if isinstance(viewer, str):
        viewer = strip_viewer_prefix(viewer) or "unknown"
    state.user.position = viewer
    extra_viewer = [strip_viewer_prefix(t) for t in scenario.viewer_position[1:]]
    state.user.body_pose_tags = _dedupe([t for t in extra_viewer if t])
    state.objects = _objects_from_auxiliary_tags(scenario.auxiliary_image_tags)
    return state


def apply_scenario_to_scene_state(session, character: Character) -> None:
    """Keep SceneState aligned with scenario tags edited in the sidebar."""
    if session.scene_state is None:
        session.scene_state = init_scene_state_from_scenario(character, session.scenario)
        return
    session.scene_state = sync_scene_state_from_scenario(session.scene_state, session.scenario)


def sync_scenario_from_scene_state(
    scenario: ScenarioContext,
    scene_state: SceneState,
) -> ScenarioContext:
    """Mirror SceneState into ScenarioContext for UI and legacy paths."""
    scenario = scenario.model_copy(deep=True)
    scenario.current_outfit = list(scene_state.character.worn_items)
    pos_tags = [
        strip_character_prefix(strip_viewer_prefix(t))
        for t in list(scene_state.character.body_pose_tags)
        if strip_character_prefix(strip_viewer_prefix(t))
    ]
    if scene_state.character.position and scene_state.character.position != "unknown":
        pos = strip_character_prefix(strip_viewer_prefix(scene_state.character.position))
        pos_tags = [pos] + [t for t in pos_tags if t != pos]
    scenario.current_position = normalize_stored_character_position_tags(
        _ordered_pose_tags(pos_tags)
    )
    viewer = [
        strip_viewer_prefix(t)
        for t in list(scene_state.user.body_pose_tags)
        if strip_viewer_prefix(t)
    ]
    if scene_state.user.position and scene_state.user.position != "unknown":
        pos = strip_viewer_prefix(scene_state.user.position)
        viewer = [pos] + [t for t in viewer if t != pos]
    scenario.viewer_position = normalize_stored_viewer_position_tags(_dedupe(viewer))
    obj_tags = [f"{o.name} {o.location}" for o in scene_state.objects if o.name]
    scenario.auxiliary_image_tags = _dedupe(
        [t for t in scenario.auxiliary_image_tags if t not in obj_tags] + obj_tags
    )
    return scenario


def build_scene_state_prompt_block(scene_state: SceneState | None) -> str:
    if scene_state is None:
        return ""
    c = scene_state.character
    u = scene_state.user
    removed_hints: list[str] = []
    for item in scene_state.recent_confirmed_actions:
        low = item.lower().strip()
        if low.startswith("removed "):
            removed_hints.extend(
                [part.strip() for part in item[8:].split(",") if part.strip()]
            )
    for nearby in c.nearby_items:
        if nearby and nearby not in removed_hints:
            removed_hints.append(nearby)
    removed_hints = _dedupe(removed_hints)
    lines = [
        "Scene state:",
        f"- Character position: {c.position}",
        f"- Character worn items: {', '.join(c.worn_items) or '(none)'}",
        f"- Character is NOT wearing: {', '.join(removed_hints) or '(unknown)'}",
        f"- Character pose tags: {', '.join(c.body_pose_tags) or '(none)'}",
        f"- Character held items: {', '.join(c.held_items) or '(none)'}",
        f"- User position: {u.position}",
        f"- User pose tags: {', '.join(u.body_pose_tags) or '(none)'}",
        f"- Objects: {', '.join(f'{o.name} ({o.location})' for o in scene_state.objects) or '(none)'}",
        f"- Recent confirmed actions: {', '.join(scene_state.recent_confirmed_actions) or '(none)'}",
    ]
    if scene_state.pending_actions:
        pending = scene_state.pending_actions[-1]
        lines.append(
            f"- Pending user request: {pending.target or pending.verb} (answer directly)"
        )
    lines.append(
        "Maintain physical continuity. Do not describe worn items that have been removed. "
        "If pose tags list feet on table or crossed ankles, keep that pose until changed. "
        "If a user request is pending, answer it directly. Do not contradict confirmed scene state."
    )
    return "\n".join(lines)


def build_image_tags_from_scene_state(scene_state: SceneState) -> dict[str, list[str]]:
    c = scene_state.character
    u = scene_state.user
    outfit = list(c.worn_items)
    position = _dedupe(
        ([c.position] if c.position != "unknown" else [])
        + c.body_pose_tags
        + c.contact_tags
    )
    viewer = _dedupe(
        ([u.position] if u.position != "unknown" else [])
        + u.body_pose_tags
    )
    viewer = normalize_stored_viewer_position_tags(viewer)
    position = normalize_stored_character_position_tags(position)
    objects = [f"{o.name} {o.location}" for o in scene_state.objects]
    return {
        "outfit_tags": outfit,
        "position_tags": position,
        "viewer_tags": viewer,
        "object_tags": objects,
    }


def clamp_scenario_outfit_to_scene_state(session) -> None:
    """Prevent LLM context_sync from re-adding removed worn items."""
    if session.scene_state is None:
        return
    session.scenario.current_outfit = list(session.scene_state.character.worn_items)


_POSE_TAG_PRIORITY = (
    "sitting",
    "seated",
    "in chair",
    "standing",
    "kneeling",
    "lying down",
    "reclining",
    "feet on table",
    "feet on desk",
    "soles visible",
    "feet raised",
    "foot raised",
    "crossed ankles",
    "crossed legs",
    "leaning back",
    "leaning forward",
    "holding hands",
)


def _ordered_pose_tags(tags: list[str]) -> list[str]:
    order = {t: i for i, t in enumerate(_POSE_TAG_PRIORITY)}
    return sorted(_dedupe(tags), key=lambda t: order.get(t.lower(), len(_POSE_TAG_PRIORITY)))


def clamp_scenario_position_to_scene_state(session) -> tuple[list[str], dict]:
    """Mirror scene_state body_pose_tags into scenario.current_position after context_sync."""
    trace: dict = {
        "body_pose_tags": [],
        "scenario_current_position_before": [],
        "scenario_current_position_after": [],
        "dropped_position_tags": [],
    }
    if session.scene_state is None:
        return [], trace
    c = session.scene_state.character
    trace["body_pose_tags"] = list(c.body_pose_tags)
    trace["scenario_current_position_before"] = list(session.scenario.current_position)
    pos_tags = list(c.body_pose_tags)
    if c.position and c.position != "unknown":
        pos_tags = [c.position] + [t for t in pos_tags if t != c.position]
    merged = _ordered_pose_tags(pos_tags)
    before_set = {t.lower() for t in trace["scenario_current_position_before"]}
    after_set = {t.lower() for t in merged}
    trace["dropped_position_tags"] = [
        t for t in trace["scenario_current_position_before"] if t.lower() not in after_set
    ]
    session.scenario.current_position = merged
    trace["scenario_current_position_after"] = list(merged)
    return trace["dropped_position_tags"], trace


def apply_roleplay_scene_update(
    session,
    character: Character,
    assistant_text: str,
    user_message: str = "",
    *,
    ollama=None,
) -> tuple[SceneState, AppliedChanges, dict]:
    """Canonical scene sync (deterministic fast path + optional LLM state-diff)."""
    import asyncio

    from backend.scene_state_diff import sync_scene_state_from_turn

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            sync_scene_state_from_turn(
                session,
                character,
                user_message=user_message,
                assistant_text=assistant_text,
                ollama=ollama,
            )
        )
    raise RuntimeError(
        "apply_roleplay_scene_update called inside async context; "
        "await sync_scene_state_from_turn instead"
    )
