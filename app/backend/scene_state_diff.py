"""Hybrid scene sync: deterministic first, optional LLM state-diff."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from backend.config import CONFIG
from backend.models import Character, SceneAction, SceneState
from backend.ollama_client import OllamaClient
from backend.scene_state import (
    AppliedChanges,
    apply_scene_actions,
    ensure_scene_state,
    extract_scene_actions,
    sync_scenario_from_scene_state,
)
from backend.think_filter import strip_think_blocks

SceneDiffActor = Literal["character", "user", "environment"]
SceneDiffOperation = Literal[
    "remove_worn_item",
    "add_worn_item",
    "set_position",
    "add_pose_tag",
    "remove_pose_tag",
    "hold_item",
    "release_item",
    "place_object",
    "add_visible_state",
    "clear_pending_action",
]

ALLOWED_OPERATIONS: frozenset[str] = frozenset(
    [
        "remove_worn_item",
        "add_worn_item",
        "set_position",
        "add_pose_tag",
        "remove_pose_tag",
        "hold_item",
        "release_item",
        "place_object",
        "add_visible_state",
        "clear_pending_action",
    ]
)
ALLOWED_ACTORS: frozenset[str] = frozenset(["character", "user", "environment"])
MIN_CONFIDENCE_DEFAULT = 0.65

_USER_ONLY_OPS: frozenset[str] = frozenset(
    {"remove_worn_item", "add_worn_item", "set_position", "add_pose_tag", "remove_pose_tag"}
)


class SceneDiffOperationModel(BaseModel):
    actor: SceneDiffActor
    operation: SceneDiffOperation
    target: str = ""
    location: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)


class SceneStateDiff(BaseModel):
    confirmed_actions: list[SceneDiffOperationModel] = Field(default_factory=list)
    refused_actions: list[SceneDiffOperationModel] = Field(default_factory=list)
    ignored_requests: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _diff_cfg() -> dict:
    return CONFIG.get("scene_state_diff") or {}


def min_confidence() -> float:
    return float(_diff_cfg().get("min_confidence", MIN_CONFIDENCE_DEFAULT))


def llm_extractor_enabled() -> bool:
    return bool(_diff_cfg().get("enabled", True))


def llm_background_enabled() -> bool:
    return bool(_diff_cfg().get("background", True))


def block_chat_response_for_llm_diff() -> bool:
    return bool(_diff_cfg().get("block_chat_response", False))


def deterministic_first_enabled() -> bool:
    return bool(_diff_cfg().get("deterministic_first", True))


def _extract_json_object(text: str) -> dict | None:
    cleaned = strip_think_blocks(text or "").strip()
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        try:
            parsed = json.loads(fence.group(1))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def validate_scene_diff_payload(raw: dict | None) -> tuple[SceneStateDiff | None, list[str]]:
    """Validate LLM JSON; reject malformed, unknown ops, low confidence."""
    errors: list[str] = []
    if not raw or not isinstance(raw, dict):
        return None, ["malformed_json"]

    try:
        diff = SceneStateDiff.model_validate(raw)
    except ValidationError as exc:
        return None, [f"schema_error:{exc.errors()[0].get('type', 'invalid')}"]

    min_conf = min_confidence()
    for section, label in (
        (diff.confirmed_actions, "confirmed"),
        (diff.refused_actions, "refused"),
    ):
        for i, op in enumerate(section):
            if op.operation not in ALLOWED_OPERATIONS:
                errors.append(f"{label}[{i}]:operation_not_allowed:{op.operation}")
            if op.actor not in ALLOWED_ACTORS:
                errors.append(f"{label}[{i}]:actor_not_allowed:{op.actor}")
            if op.confidence < min_conf:
                errors.append(f"{label}[{i}]:low_confidence:{op.confidence}")

    if errors:
        return None, errors

    return diff, []


def diff_operation_to_scene_action(op: SceneDiffOperationModel, *, certainty: str) -> SceneAction | None:
    """Map schema operation to reducer SceneAction."""
    actor: str = "character" if op.actor == "character" else ("user" if op.actor == "user" else "unknown")
    target = (op.target or "").strip()
    loc = (op.location or "").strip() or None
    dest = loc
    if dest and not dest.startswith("on "):
        if dest in ("table", "desk", "floor"):
            dest = f"on {dest}"
        elif dest == "beside chair":
            dest = "beside chair"

    if op.operation == "remove_worn_item":
        return SceneAction(
            actor=actor, verb="remove", target=target, destination=dest, certainty=certainty, source="assistant"
        )
    if op.operation == "add_worn_item":
        return SceneAction(
            actor=actor, verb="wear", target=target, destination=dest, certainty=certainty, source="assistant"
        )
    if op.operation == "set_position":
        low = target.lower()
        verb = "unknown"
        for v, keys in (
            ("sit", ("sit", "sitting", "seated")),
            ("stand", ("stand", "standing")),
            ("kneel", ("kneel", "kneeling")),
            ("lie", ("lie", "lying")),
        ):
            if any(k in low for k in keys):
                verb = v
                break
        return SceneAction(
            actor=actor, verb=verb, target=target, destination=dest, certainty=certainty, source="assistant"
        )
    if op.operation == "add_pose_tag":
        return SceneAction(
            actor=actor, verb="place", target=target, destination=dest, certainty=certainty, source="assistant"
        )
    if op.operation == "remove_pose_tag":
        return SceneAction(
            actor=actor,
            verb="unknown",
            target=f"__remove_pose__:{target}",
            destination=dest,
            certainty=certainty,
            source="assistant",
        )
    if op.operation == "hold_item":
        return SceneAction(
            actor=actor, verb="hold", target=target or "hand", destination=dest, certainty=certainty, source="assistant"
        )
    if op.operation == "release_item":
        return SceneAction(
            actor=actor, verb="release", target=target, destination=dest, certainty=certainty, source="assistant"
        )
    if op.operation == "place_object":
        return SceneAction(
            actor=actor, verb="place", target=target or "item", destination=dest or "unknown", certainty=certainty, source="assistant"
        )
    if op.operation == "add_visible_state":
        return SceneAction(
            actor=actor, verb="place", target=target, destination=dest, certainty=certainty, source="assistant"
        )
    if op.operation == "clear_pending_action":
        return SceneAction(
            actor=actor, verb="unknown", target=target, certainty="refused", source="assistant"
        )
    return None


def diff_to_scene_actions(diff: SceneStateDiff) -> list[SceneAction]:
    actions: list[SceneAction] = []
    for op in diff.confirmed_actions:
        if op.actor == "user" and op.operation in _USER_ONLY_OPS:
            continue
        if op.actor != "character" and op.operation in _USER_ONLY_OPS:
            continue
        mapped = diff_operation_to_scene_action(op, certainty="confirmed")
        if mapped:
            actions.append(mapped)
    for op in diff.refused_actions:
        if op.actor == "user":
            continue
        mapped = diff_operation_to_scene_action(op, certainty="refused")
        if mapped:
            actions.append(mapped)
    return actions


def _meaningful_changes(changes: AppliedChanges) -> bool:
    return bool(
        changes.removed_worn
        or changes.added_worn
        or changes.added_pose_tags
        or changes.position_updates
        or changes.object_updates
        or changes.cleared_pending
    )


def _pending_fulfilled(pending_before: list[SceneAction], changes: AppliedChanges) -> bool:
    """True when applied changes actually satisfy the pending user request."""
    if not pending_before:
        return True
    pending_text = " ".join((p.target or p.verb or "") for p in pending_before).lower()
    if any(
        k in pending_text
        for k in ("shoe", "sock", "jacket", "tie", "glove", "remove", "take off", "wear", "put on")
    ):
        return bool(changes.removed_worn or changes.added_worn)
    if any(
        k in pending_text
        for k in ("sole", "feet", "foot", "table", "desk", "ankle", "cross", "sit", "stand", "kneel")
    ):
        return bool(changes.added_pose_tags or changes.position_updates)
    return _meaningful_changes(changes)


def _has_assistant_action_spans(text: str) -> bool:
    return bool(re.search(r"\*[^*]+\*", text or "")) or bool(
        re.search(
            r"\b(?:remov|slip|peel|unbuck|unlace|plac|rest|cross|sit|stand|kneel|hold|refus|won't)\b",
            (text or ""),
            re.I,
        )
    )


def needs_llm_extractor(
    *,
    pending_before: list[SceneAction],
    pending_after: list[SceneAction],
    changes: AppliedChanges,
    assistant_text: str,
    assistant_deterministic_actions: list[SceneAction],
) -> bool:
    """Run LLM when deterministic pass did not resolve pending or apply assistant physical changes."""
    if pending_before:
        if pending_after:
            return True
        if not _pending_fulfilled(pending_before, changes):
            return True

    if not _has_assistant_action_spans(assistant_text):
        return False

    confirmed = [
        a
        for a in assistant_deterministic_actions
        if a.certainty == "confirmed" and a.source == "assistant"
    ]
    if confirmed and not _meaningful_changes(changes):
        return True

    if _has_assistant_action_spans(assistant_text) and not confirmed and not _meaningful_changes(changes):
        return True

    return False


def _scene_state_summary(state: SceneState) -> str:
    c = state.character
    u = state.user
    pending = [f"{p.target or p.verb}" for p in state.pending_actions[-3:]]
    return json.dumps(
        {
            "character": {
                "position": c.position,
                "worn_items": c.worn_items,
                "body_pose_tags": c.body_pose_tags,
                "held_items": c.held_items,
                "nearby_items": c.nearby_items,
            },
            "user": {
                "position": u.position,
                "body_pose_tags": u.body_pose_tags,
            },
            "objects": [{"name": o.name, "location": o.location} for o in state.objects],
            "pending_requests": pending,
        },
        ensure_ascii=False,
    )


def build_llm_state_diff_prompt(
    *,
    scene_state: SceneState,
    user_message: str,
    assistant_text: str,
) -> list[dict]:
    schema = {
        "confirmed_actions": [
            {
                "actor": "character|user|environment",
                "operation": "|".join(sorted(ALLOWED_OPERATIONS)),
                "target": "string",
                "location": "string|null",
                "confidence": 0.0,
            }
        ],
        "refused_actions": [],
        "ignored_requests": [],
        "notes": [],
    }
    system = (
        "You extract physical scene changes from roleplay. Output ONLY one JSON object. "
        "No prose, no markdown outside JSON.\n"
        f"Minimum confidence to include in confirmed_actions: {min_confidence()}.\n"
        "Rules:\n"
        "- confirmed_actions: only changes the assistant clearly performed or refused in the latest reply.\n"
        "- Do NOT confirm clothing removal from user request alone.\n"
        "- Negated/almost/stops/refuses text goes in refused_actions, not confirmed.\n"
        "- Use concrete targets (shoes, socks, jacket, feet on table, crossed ankles, cup, etc.).\n"
        "- environment actor for place_object on furniture.\n"
        f"Allowed operations: {', '.join(sorted(ALLOWED_OPERATIONS))}.\n"
        f"Schema shape: {json.dumps(schema)}"
    )
    user = (
        f"Current scene state:\n{_scene_state_summary(scene_state)}\n\n"
        f"Latest user message:\n{user_message or '(none)'}\n\n"
        f"Latest assistant reply:\n{assistant_text or '(none)'}\n\n"
        "Return JSON only."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


async def extract_llm_scene_diff(
    ollama: OllamaClient,
    *,
    scene_state: SceneState,
    user_message: str,
    assistant_text: str,
    timeout_seconds: float | None = None,
) -> tuple[SceneStateDiff | None, dict]:
    """Call sync model for structured state diff."""
    trace: dict[str, Any] = {"source": "llm", "ok": False}
    timeout = timeout_seconds or float(_diff_cfg().get("timeout_seconds", 45))
    try:
        raw = await ollama.chat_sync(
            build_llm_state_diff_prompt(
                scene_state=scene_state,
                user_message=user_message,
                assistant_text=assistant_text,
            ),
            timeout=timeout,
        )
        trace["raw_excerpt"] = (raw or "")[:400]
        parsed = _extract_json_object(raw)
        diff, errors = validate_scene_diff_payload(parsed)
        if errors:
            trace["validation_errors"] = errors
            return None, trace
        trace["ok"] = True
        trace["confirmed_count"] = len(diff.confirmed_actions)
        trace["refused_count"] = len(diff.refused_actions)
        trace["notes"] = diff.notes
        return diff, trace
    except Exception as exc:
        trace["error"] = str(exc)
        return None, trace


def apply_validated_diff(
    scene_state: SceneState,
    diff: SceneStateDiff,
) -> tuple[SceneState, AppliedChanges]:
    actions = diff_to_scene_actions(diff)
    return apply_scene_actions(scene_state, actions)


def _merge_changes(base: AppliedChanges, extra: AppliedChanges) -> AppliedChanges:
    return AppliedChanges(
        removed_worn=_dedupe_list(base.removed_worn + extra.removed_worn),
        added_worn=_dedupe_list(base.added_worn + extra.added_worn),
        added_pose_tags=_dedupe_list(base.added_pose_tags + extra.added_pose_tags),
        added_contact_tags=_dedupe_list(base.added_contact_tags + extra.added_contact_tags),
        position_updates=_dedupe_list(base.position_updates + extra.position_updates),
        object_updates=_dedupe_list(base.object_updates + extra.object_updates),
        cleared_pending=_dedupe_list(base.cleared_pending + extra.cleared_pending),
    )


def _dedupe_list(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        k = item.lower()
        if k not in seen:
            seen.add(k)
            out.append(item)
    return out


async def sync_scene_state_deterministic(
    session,
    character: Character,
    *,
    user_message: str = "",
    assistant_text: str = "",
) -> tuple[SceneState, AppliedChanges, dict, bool]:
    """
    Canonical hybrid scene sync for automatic reply sync and manual Sync from chat.
    Deterministic extractor first; LLM state-diff when pending/actions were missed.
    """
    state = ensure_scene_state(session, character)
    trace: dict[str, Any] = {
        "path": "scene_state_diff_deterministic",
        "assistant_excerpt": (assistant_text or "")[:240],
        "user_excerpt": (user_message or "")[:120],
        "deterministic": {},
        "llm": None,
        "unhandled": [],
        "timing": {},
    }
    before = state.model_dump()
    body_pose_before = list(state.character.body_pose_tags)
    scenario_pos_before = list(session.scenario.current_position)
    user_actions: list[SceneAction] = []
    if user_message.strip():
        user_actions = extract_scene_actions(user_message, "user", only_action_spans=False)

    asst_actions = extract_scene_actions(
        assistant_text, "assistant", only_action_spans=True
    )
    trace["deterministic"] = {
        "user_actions": [a.model_dump() for a in user_actions],
        "assistant_actions": [a.model_dump() for a in asst_actions],
    }

    changes = AppliedChanges()
    if user_actions:
        state, user_changes = apply_scene_actions(state, user_actions)
        changes = _merge_changes(changes, user_changes)

    pending_before_assistant = list(state.pending_actions)
    pending_before = [p.model_dump() for p in pending_before_assistant]

    state, asst_changes = apply_scene_actions(state, asst_actions)
    changes = _merge_changes(changes, asst_changes)
    pending_after_first = list(state.pending_actions)

    need_llm = needs_llm_extractor(
        pending_before=pending_before_assistant,
        pending_after=pending_after_first,
        changes=changes,
        assistant_text=assistant_text,
        assistant_deterministic_actions=asst_actions,
    )
    trace["deterministic"]["needs_llm"] = need_llm
    trace["deterministic"]["meaningful_changes"] = _meaningful_changes(changes)

    session.scene_state = state
    session.scenario = sync_scenario_from_scene_state(session.scenario, state)

    trace["pending_before"] = pending_before
    trace["pending_after"] = [p.model_dump() for p in state.pending_actions]
    trace["body_pose_tags_before"] = body_pose_before
    trace["body_pose_tags_after"] = list(state.character.body_pose_tags)
    trace["scenario_current_position_before"] = scenario_pos_before
    trace["scenario_current_position_after"] = list(session.scenario.current_position)
    trace["dropped_position_tags"] = [
        t
        for t in scenario_pos_before
        if t.lower()
        not in {p.lower() for p in session.scenario.current_position}
    ]
    trace["scene_state_before"] = before
    trace["scene_state_after"] = state.model_dump()
    trace["applied_changes"] = {
        "removed_worn": changes.removed_worn,
        "added_pose_tags": changes.added_pose_tags,
        "position_updates": changes.position_updates,
        "object_updates": changes.object_updates,
    }
    return state, changes, trace, need_llm


async def sync_scene_state_llm_diff_background(
    session,
    character: Character,
    *,
    user_message: str = "",
    assistant_text: str = "",
    ollama: OllamaClient | None = None,
) -> tuple[bool, AppliedChanges, dict]:
    """Optional stage B: validated LLM diff patch on top of deterministic state."""
    trace: dict[str, Any] = {
        "path": "scene_state_diff_llm_background",
        "llm": None,
        "applied_changes": {},
        "timing": {},
        "unhandled": [],
    }
    state = ensure_scene_state(session, character)
    if not llm_extractor_enabled() or ollama is None:
        trace["unhandled"].append("llm_disabled_or_no_client")
        return False, AppliedChanges(), trace

    diff, llm_trace = await extract_llm_scene_diff(
        ollama,
        scene_state=state,
        user_message=user_message,
        assistant_text=assistant_text,
    )
    trace["llm"] = llm_trace
    if not diff:
        trace["unhandled"].append("llm_extractor_failed_or_invalid")
        return False, AppliedChanges(), trace

    llm_actions = diff_to_scene_actions(diff)
    trace["llm"]["mapped_actions"] = [a.model_dump() for a in llm_actions]
    next_state, llm_changes = apply_scene_actions(state, llm_actions)
    changed = _meaningful_changes(llm_changes)
    if not changed:
        trace["unhandled"].append("llm_no_meaningful_changes")
        return False, llm_changes, trace

    session.scene_state = next_state
    session.scenario = sync_scenario_from_scene_state(session.scenario, next_state)
    trace["applied_changes"] = {
        "removed_worn": llm_changes.removed_worn,
        "added_pose_tags": llm_changes.added_pose_tags,
        "position_updates": llm_changes.position_updates,
        "object_updates": llm_changes.object_updates,
    }
    return True, llm_changes, trace


async def sync_scene_state_from_turn(
    session,
    character: Character,
    *,
    user_message: str = "",
    assistant_text: str = "",
    ollama: OllamaClient | None = None,
) -> tuple[SceneState, AppliedChanges, dict]:
    """
    Canonical helper for callers that need a single API.
    Deterministic stage always runs first; LLM stage can run inline if configured.
    """
    state, changes, trace, need_llm = await sync_scene_state_deterministic(
        session,
        character,
        user_message=user_message,
        assistant_text=assistant_text,
    )
    if (
        need_llm
        and llm_extractor_enabled()
        and ollama is not None
        and block_chat_response_for_llm_diff()
    ):
        changed, llm_changes, llm_trace = await sync_scene_state_llm_diff_background(
            session,
            character,
            user_message=user_message,
            assistant_text=assistant_text,
            ollama=ollama,
        )
        trace["llm"] = llm_trace.get("llm")
        trace["unhandled"] = trace.get("unhandled", []) + llm_trace.get("unhandled", [])
        trace["timing"]["sync_blocked_chat_response"] = True
        if changed:
            changes = _merge_changes(changes, llm_changes)
            state = session.scene_state
    else:
        trace["timing"]["sync_blocked_chat_response"] = False
    trace["path"] = "scene_state_diff"
    return state, changes, trace


def _last_turn_messages(messages) -> tuple[str, str]:
    last_user = ""
    last_assistant = ""
    for msg in messages:
        if msg.role == "user" and msg.content.strip():
            last_user = msg.content.strip()
        elif msg.role == "assistant" and msg.content.strip():
            last_assistant = msg.content.strip()
    return last_user, last_assistant
