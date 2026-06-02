import json
import re

from backend.config import CONFIG
from backend.models import Character, ChatMessage, GeneralTags, ScenarioContext
from backend.ollama_client import OllamaClient
from backend.tag_parse import flatten_tags, normalize_tag_field
from backend.tag_roles import (
    mentions_character_subject,
    mentions_viewer_subject,
    merge_turn_tags,
    route_position_tags,
)
from backend.think_filter import strip_think_blocks

_ALLOWED_KEYS = {
    "current_outfit",
    "current_position",
    "viewer_position",
    "character_expression",
    "scenario_summary",
    "auxiliary_image_tags",
}

# Vocabulary hints for the LLM (not pattern-matching rules).
BASE_CHARACTER_POSITION_TAGS = [
    "standing",
    "sitting",
    "kneeling",
    "crouching",
    "lying on back",
    "on stomach",
    "all fours",
    "spread legs",
    "legs together",
    "bent over",
    "arms up",
    "hands behind head",
    "arms behind back",
    "hands on hips",
    "looking up",
    "looking down",
    "looking at viewer",
    "tongue out",
    "open mouth",
    "pinching nipples",
    "covering breasts",
    "hugging knees",
    "tilting head",
    "narrowing eyes",
]

BASE_VIEWER_POSITION_TAGS = [
    "kneeling",
    "standing",
    "sitting",
    "lying down",
    "on all fours",
    "crawling",
    "bowing",
    "prostrate",
    "in front of character",
    "behind character",
    "beside character",
    "at character's feet",
    "face to face",
    "submissive pose",
    "dominant pose",
]

BASE_OUTFIT_EXAMPLES = [
    "nude",
    "naked",
    "topless",
    "bra",
    "panties",
    "dress",
    "skirt",
    "shirt",
    "coat",
    "hat",
    "boots",
    "uniform",
    "swimsuit",
]

BASE_CAMERA_SCENE_TAGS = [
    "viewer pov",
    "pov",
    "view from below",
    "view from above",
    "close-up",
    "wide shot",
    "formal setting",
    "indoor background",
    "outdoor",
    "beach background",
]

BASE_EXPRESSION_TAGS = [
    "smiling",
    "frowning",
    "neutral expression",
    "blush",
    "open mouth",
    "closed mouth",
    "tongue out",
    "narrowed eyes",
    "wide eyes",
    "red eyes",
    "blue eyes",
    "green eyes",
    "golden eyes",
    "looking at viewer",
    "looking away",
    "surprised",
    "angry",
    "sad",
    "happy",
    "crying",
    "winking",
    "detailed eyes",
]

_QUALITY_TAG_BAN = {
    "masterpiece",
    "best quality",
    "highres",
    "high res",
    "4k",
    "8k",
    "anime style",
    "cinematic lighting",
    "dramatic lighting",
    "volumetric lighting",
    "detailed face",
}

_EXTRACT_SYSTEM = (
    "You convert roleplay actions into Stable Diffusion tag lists. "
    "Output only one JSON object with keys: current_outfit, current_position, viewer_position, reason. "
    "Each tag field MUST be a JSON array of strings — one tag per array element, never comma-separated inside one string. "
    "Use short literal tags suitable for image generation. "
    "NEVER put the viewer's pose into current_position, and NEVER put the character's pose into viewer_position. "
    "When the user describes the character in third person (she/he), those poses belong in current_position. "
    "Store plain pose tags without role prefixes (prefixes are added at image generation time)."
)

_NARRATIVE_SYSTEM = (
    "You update roleplay scenario metadata from a transcript. "
    "Output only one JSON object with keys: scenario_summary, auxiliary_image_tags, reason."
)

_EXPRESSION_SYSTEM = (
    "You extract the character's CURRENT facial expression for face refinement (ADetailer). "
    "Output only one JSON object with keys: character_expression, reason. "
    "character_expression MUST be a JSON array with one tag per element (never comma-separated in one string). "
    "Use short Stable Diffusion tags for face/emotion/eyes only (e.g. smiling, red eyes, blush). "
    "Do NOT include body pose, outfit, camera, or background tags."
)


def _sync_cfg() -> dict:
    return CONFIG.get("context_sync") or {}


def _focused_turns() -> int:
    return max(2, int(_sync_cfg().get("focused_turns", 6)))


def _extract_retries() -> int:
    return max(0, int(_sync_cfg().get("extract_retries", 1)))


def _messages_to_text(messages: list[ChatMessage]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = "User (viewer)" if msg.role == "user" else "Character"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


def _latest_turn(messages: list[ChatMessage]) -> tuple[str, str]:
    """Last user message + all assistant bubbles in that turn (burst-aware)."""
    if not messages:
        return "", ""
    i = len(messages) - 1
    assistant_parts: list[str] = []
    while i >= 0 and messages[i].role == "assistant":
        if messages[i].content.strip():
            assistant_parts.insert(0, messages[i].content.strip())
        i -= 1
    last_user = ""
    if i >= 0 and messages[i].role == "user":
        last_user = messages[i].content.strip()
    last_assistant = " || ".join(assistant_parts) if assistant_parts else ""
    return last_user, last_assistant


_POSE_SIGNAL_WORDS = (
    "kneel",
    "kneeling",
    "bow",
    "bowing",
    "stand",
    "standing",
    "sit",
    "sitting",
    "crouch",
    "lying",
    "on all fours",
    "at your feet",
    "at character's feet",
    "behind you",
    "in front of you",
)


def _has_action_line(text: str) -> bool:
    low = (text or "").lower()
    if "*" in low:
        return True
    return any(w in low for w in _POSE_SIGNAL_WORDS)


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


def _tag_list(value) -> list[str]:
    return flatten_tags(value)


def _sanitize_patch(raw: dict, general_tags: GeneralTags, *, keys: set[str]) -> dict:
    global_set = {t.strip().lower() for t in general_tags.tags}
    clean: dict = {}
    for key, value in raw.items():
        if key not in keys and key != "reason":
            continue
        if key in {"current_outfit", "current_position", "viewer_position", "auxiliary_image_tags", "character_expression"}:
            tags = normalize_tag_field(_tag_list(value), field=key)
            if key == "auxiliary_image_tags":
                tags = [
                    t
                    for t in tags
                    if t.lower() not in _QUALITY_TAG_BAN and t.lower() not in global_set
                ]
            clean[key] = tags
        elif key == "scenario_summary":
            clean[key] = str(value or "").strip()
        elif key == "reason":
            clean[key] = str(value or "").strip()
    if "current_position" in clean or "viewer_position" in clean:
        current = clean.get("current_position") or []
        viewer = clean.get("viewer_position") or []
        c2, v2 = route_position_tags(current, viewer)
        clean["current_position"] = c2
        clean["viewer_position"] = v2
    return clean


def _build_extract_prompt(
    character: Character,
    scenario: ScenarioContext,
    recent: list[ChatMessage],
    *,
    strict_action: str = "",
    strict_source: str = "character",
) -> str:
    last_user, last_assistant = _latest_turn(recent)
    char_tags = ", ".join(BASE_CHARACTER_POSITION_TAGS)
    viewer_tags = ", ".join(BASE_VIEWER_POSITION_TAGS)
    outfit_tags = ", ".join(BASE_OUTFIT_EXAMPLES)

    if strict_action:
        target = "viewer_position" if strict_source == "viewer" else "current_position"
        other = "current_position" if strict_source == "viewer" else "viewer_position"
        return (
            f"Convert this {'viewer' if strict_source == 'viewer' else 'character'} action into SD tags.\n"
            f"Output JSON: current_outfit, {target}, {other}, viewer_position, reason.\n"
            f"Only fill {target} from the action below; keep {other} from stored state unless the action clearly changes it.\n"
            f"Action line:\n{strict_action}\n\n"
            f"Character position hints: {char_tags}\n"
            f"Viewer position hints: {viewer_tags}\n"
            f"Outfit hints: {outfit_tags}\n"
            f"Character initial outfit: {character.initial_outfit or '(none)'}\n"
            f"Stored character outfit: {', '.join(scenario.current_outfit) or '(none)'}\n"
            f"Stored character position: {', '.join(scenario.current_position) or '(none)'}\n"
            f"Stored viewer position: {', '.join(scenario.viewer_position) or '(none)'}\n"
            "Rules: viewer/user actions go in viewer_position only; character *actions* go in current_position only."
        )

    return (
        "Extract clothing and poses for the CHARACTER and the VIEWER (user) separately.\n"
        "Output only JSON: current_outfit, current_position, viewer_position, reason.\n\n"
        "FIELD RULES (critical):\n"
        "- current_outfit: COMPLETE list of what the CHARACTER wears RIGHT NOW only.\n"
        "- When clothing is removed in chat, DELETE those tags (e.g. shoes removed -> remove shoe/boot tags, add barefoot/bare feet).\n"
        "- Never keep removed items in current_outfit.\n"
        "- current_position: CHARACTER body pose/gesture only (from Character lines and *actions*).\n"
        "- viewer_position: VIEWER/user body pose/location only (from User lines and *actions*).\n"
        "- If the user kneels (I/you), that is viewer_position, NOT current_position.\n"
        "- If the user describes the character sitting (she/he), that is current_position, NOT viewer_position.\n"
        "- If the character sits, that is current_position, NOT viewer_position.\n"
        "- Character gaze (looking at viewer) belongs in current_position, not viewer_position.\n\n"
        f"Character position hints (invent new tags when needed): {char_tags}\n\n"
        f"Viewer position hints (invent new tags when needed): {viewer_tags}\n\n"
        f"Outfit hints: {outfit_tags}\n\n"
        f"Character: {character.name}\n"
        f"Initial outfit default: {character.initial_outfit or '(none)'}\n"
        f"Stored character outfit: {', '.join(scenario.current_outfit) or '(none)'}\n"
        f"Stored character position: {', '.join(scenario.current_position) or '(none)'}\n"
        f"Stored viewer position: {', '.join(scenario.viewer_position) or '(none)'}\n\n"
        "PRIORITY (latest turn overrides stored state for that role only):\n"
        f"Latest user (viewer) message:\n{last_user or '(none)'}\n\n"
        f"Latest character action/line:\n{last_assistant or '(none)'}\n\n"
        "Recent context:\n"
        f"{_messages_to_text(recent)}\n\n"
        "Rules:\n"
        "- Translate *asterisk* actions into concrete visual SD tags for the correct role.\n"
        "- Include every distinct pose detail from the latest character action in current_position.\n"
        "- Include every distinct viewer pose from the latest user message in viewer_position.\n"
        "- Replace outdated poses per role; do not mix viewer and character poses.\n"
        "- For nude/clothed state, list what the character wears now (nude/naked when fully unclothed).\n"
        "- Store plain pose tags (no 'character:' or 'viewer:' prefixes).\n"
        "- Output each tag as its own JSON array element (never 'sitting, crossed legs' in one string).\n"
    )


def _build_narrative_prompt(
    character: Character,
    scenario: ScenarioContext,
    general_tags: GeneralTags,
    messages: list[ChatMessage],
) -> str:
    camera_hints = ", ".join(BASE_CAMERA_SCENE_TAGS)
    return (
        "Update scenario_summary and auxiliary_image_tags from the full transcript.\n"
        "Output only JSON: scenario_summary, auxiliary_image_tags, reason.\n\n"
        "Rules:\n"
        "- scenario_summary: long-term facts + emphasize recent events; state who is doing what (character vs viewer).\n"
        "- auxiliary_image_tags: camera angle, POV, lighting, background, setting ONLY.\n"
        "- NEVER put character or viewer body poses in auxiliary_image_tags (those belong in current_position / viewer_position).\n"
        "- Do NOT copy global quality/style tags into auxiliary_image_tags.\n"
        "- Scan all messages; latest developments matter most.\n\n"
        f"Camera/scene tag examples: {camera_hints}\n\n"
        f"Character: {character.name}\n"
        f"Appearance: {character.appearance}\n\n"
        "Current scenario:\n"
        f"{json.dumps(scenario.model_dump(), ensure_ascii=False)}\n\n"
        "Global tags (do not duplicate):\n"
        f"{json.dumps(general_tags.model_dump(), ensure_ascii=False)}\n\n"
        "Conversation:\n"
        f"{_messages_to_text(messages)}"
    )


async def _llm_json_patch(
    ollama: OllamaClient,
    *,
    system: str,
    user: str,
    allowed_keys: set[str],
    general_tags: GeneralTags,
    timeout_seconds: float,
) -> tuple[dict, str]:
    raw = await ollama.chat_sync(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        timeout=timeout_seconds,
    )
    cleaned = strip_think_blocks(raw)
    parsed = _extract_json_object(cleaned)
    if not parsed:
        return {}, cleaned
    return _sanitize_patch(parsed, general_tags, keys=allowed_keys), cleaned


def _needs_extract_retry(patch: dict, last_user: str, last_assistant: str) -> bool:
    user_has_action = _has_action_line(last_user)
    user_describes_character = user_has_action and mentions_character_subject(last_user)
    user_describes_viewer = user_has_action and mentions_viewer_subject(last_user)
    char_has_action = _has_action_line(last_assistant)
    missing_char = not patch.get("current_position") and (char_has_action or user_describes_character)
    missing_viewer = not patch.get("viewer_position") and user_describes_viewer
    missing_outfit = not patch.get("current_outfit") and bool(last_assistant)
    return missing_char or missing_viewer or missing_outfit


def _reconcile_existing_role_tags(
    patch: dict,
    scenario: ScenarioContext,
    *,
    user_text: str,
    assistant_text: str,
) -> dict:
    """Let the final role router correct stale viewer tags from the latest turn."""
    if not (mentions_character_subject(user_text) or mentions_character_subject(assistant_text)):
        return patch

    current = flatten_tags(scenario.current_position) + flatten_tags(patch.get("current_position"))
    viewer = flatten_tags(scenario.viewer_position) + flatten_tags(patch.get("viewer_position"))
    if not current and not viewer:
        return patch

    routed_current, routed_viewer = route_position_tags(
        current,
        viewer,
        user_text=user_text,
        assistant_text=assistant_text,
    )
    out = dict(patch)
    if routed_current:
        out["current_position"] = routed_current
    if routed_viewer != normalize_tag_field(scenario.viewer_position, field="viewer_position") or patch.get("viewer_position") is not None:
        out["viewer_position"] = routed_viewer
    return out


async def extract_pose_and_outfit(
    *,
    ollama: OllamaClient,
    character: Character,
    scenario: ScenarioContext,
    general_tags: GeneralTags,
    messages: list[ChatMessage],
    timeout_seconds: float,
) -> tuple[dict, str]:
    """Focused LLM pass: character outfit/position and viewer position."""
    recent = messages[-_focused_turns() :] if messages else []
    if not recent:
        return {}, ""

    per_call = max(20.0, timeout_seconds * 0.45)
    keys = {"current_outfit", "current_position", "viewer_position"}
    prompt = _build_extract_prompt(character, scenario, recent)
    patch, raw = await _llm_json_patch(
        ollama,
        system=_EXTRACT_SYSTEM,
        user=prompt,
        allowed_keys=keys,
        general_tags=general_tags,
        timeout_seconds=per_call,
    )

    last_user, last_assistant = _latest_turn(recent)
    retries = _extract_retries()
    attempt = 0
    while _needs_extract_retry(patch, last_user, last_assistant) and attempt < retries:
        attempt += 1
        if (
            not patch.get("viewer_position")
            and _has_action_line(last_user)
            and mentions_viewer_subject(last_user)
        ):
            retry_prompt = _build_extract_prompt(
                character,
                scenario,
                recent,
                strict_action=last_user,
                strict_source="viewer",
            )
            retry_patch, retry_raw = await _llm_json_patch(
                ollama,
                system=_EXTRACT_SYSTEM,
                user=retry_prompt,
                allowed_keys=keys,
                general_tags=general_tags,
                timeout_seconds=per_call,
            )
            raw = f"{raw}\n--- viewer retry ---\n{retry_raw}"
            for key in keys:
                if retry_patch.get(key):
                    patch[key] = retry_patch[key]

        if (
            not patch.get("current_position")
            and _has_action_line(last_user)
            and mentions_character_subject(last_user)
        ):
            retry_prompt = _build_extract_prompt(
                character,
                scenario,
                recent,
                strict_action=last_user,
                strict_source="character",
            )
            retry_patch, retry_raw = await _llm_json_patch(
                ollama,
                system=_EXTRACT_SYSTEM,
                user=retry_prompt,
                allowed_keys=keys,
                general_tags=general_tags,
                timeout_seconds=per_call,
            )
            raw = f"{raw}\n--- user-described character retry ---\n{retry_raw}"
            for key in keys:
                if retry_patch.get(key):
                    patch[key] = retry_patch[key]

        if not patch.get("current_position") and _has_action_line(last_assistant):
            retry_prompt = _build_extract_prompt(
                character,
                scenario,
                recent,
                strict_action=last_assistant,
                strict_source="character",
            )
            retry_patch, retry_raw = await _llm_json_patch(
                ollama,
                system=_EXTRACT_SYSTEM,
                user=retry_prompt,
                allowed_keys=keys,
                general_tags=general_tags,
                timeout_seconds=per_call,
            )
            raw = f"{raw}\n--- character retry ---\n{retry_raw}"
            for key in keys:
                if retry_patch.get(key):
                    patch[key] = retry_patch[key]

    return patch, raw


def _build_expression_prompt(
    character: Character,
    scenario: ScenarioContext,
    recent: list[ChatMessage],
) -> str:
    last_user, last_assistant = _latest_turn(recent)
    hints = ", ".join(BASE_EXPRESSION_TAGS)
    return (
        "Extract the character's current facial expression tags from the latest chat turn.\n"
        "Output only JSON: character_expression, reason.\n\n"
        "Rules:\n"
        "- character_expression: COMPLETE list of face/emotion/eye tags for the character RIGHT NOW.\n"
        "- Include eye color or gaze when mentioned (e.g. red eyes, blue eyes, looking at viewer).\n"
        "- Replace outdated expressions when the latest turn clearly changes mood or face details.\n"
        "- Do NOT include outfit, body pose, viewer actions, or camera/background tags.\n"
        "- Use short literal SD tags.\n"
        "- Output each tag as its own JSON array element (never comma-separated in one string).\n\n"
        f"Expression hints: {hints}\n\n"
        f"Character: {character.name}\n"
        f"Stored character expression: {', '.join(scenario.character_expression) or '(none)'}\n\n"
        f"Latest user message:\n{last_user or '(none)'}\n\n"
        f"Latest character line/action:\n{last_assistant or '(none)'}\n\n"
        "Recent context:\n"
        f"{_messages_to_text(recent)}\n"
    )


async def extract_character_expression(
    *,
    ollama: OllamaClient,
    character: Character,
    scenario: ScenarioContext,
    general_tags: GeneralTags,
    messages: list[ChatMessage],
    timeout_seconds: float,
) -> tuple[dict, str]:
    recent = messages[-_focused_turns() :] if messages else []
    if not recent:
        return {}, ""
    per_call = max(20.0, timeout_seconds * 0.45)
    keys = {"character_expression"}
    prompt = _build_expression_prompt(character, scenario, recent)
    return await _llm_json_patch(
        ollama,
        system=_EXPRESSION_SYSTEM,
        user=prompt,
        allowed_keys=keys,
        general_tags=general_tags,
        timeout_seconds=per_call,
    )


async def sync_character_expression_from_chat(
    *,
    ollama: OllamaClient,
    character: Character,
    scenario: ScenarioContext,
    messages: list[ChatMessage],
    general_tags: GeneralTags,
    timeout_seconds: float,
) -> tuple[ScenarioContext, str]:
    patch, raw = await extract_character_expression(
        ollama=ollama,
        character=character,
        scenario=scenario,
        general_tags=general_tags,
        messages=messages,
        timeout_seconds=timeout_seconds,
    )
    if patch.get("character_expression"):
        from backend.data_store import apply_scenario_patch

        scenario = apply_scenario_patch(scenario, patch)
    return scenario, raw


async def sync_narrative_fields(
    *,
    ollama: OllamaClient,
    character: Character,
    scenario: ScenarioContext,
    general_tags: GeneralTags,
    messages: list[ChatMessage],
    timeout_seconds: float,
) -> tuple[dict, str]:
    """Full-history LLM pass for summary and scene/camera aux tags."""
    if not messages:
        return {}, ""

    per_call = max(20.0, timeout_seconds * 0.45)
    keys = {"scenario_summary", "auxiliary_image_tags"}
    prompt = _build_narrative_prompt(character, scenario, general_tags, messages)
    return await _llm_json_patch(
        ollama,
        system=_NARRATIVE_SYSTEM,
        user=prompt,
        allowed_keys=keys,
        general_tags=general_tags,
        timeout_seconds=per_call,
    )


_SHOE_REMOVAL_PHRASES = (
    "remove her shoes",
    "remove shoes",
    "removed her shoes",
    "removing her shoes",
    "take off her shoes",
    "took off her shoes",
    "shoes off",
    "without shoes",
    "no shoes",
    "revealing her bare feet",
    "revealing her bare foot",
    "bare feet",
    "bare foot",
    "barefoot",
)

_SHOE_OUTFIT_KEYWORDS = ("shoe", "boot", "heel", "footwear", "loafer", "sandal", "slipper")

_BAREFOOT_TAGS = ("barefoot", "bare feet")


def _apply_outfit_removals(
    patch: dict,
    messages: list[ChatMessage],
    scenario: ScenarioContext,
) -> dict:
    """Drop outfit tags contradicted by recent chat (e.g. shoes still listed after removal)."""
    recent = messages[-_focused_turns() :] if messages else []
    recent_text = " ".join(m.content for m in recent).lower()
    summary = (patch.get("scenario_summary") or scenario.scenario_summary or "").lower()
    position_text = " ".join(
        patch.get("current_position") or scenario.current_position or []
    ).lower()
    combined = f"{recent_text} {summary} {position_text}"

    shoes_removed = any(p in recent_text for p in _SHOE_REMOVAL_PHRASES) or any(
        k in combined for k in ("bare feet", "bare foot", "barefoot", "bare toes", "no shoes")
    )
    if not shoes_removed:
        return patch

    base_outfit = patch.get("current_outfit") or scenario.current_outfit or []
    outfit = [
        t
        for t in base_outfit
        if not any(kw in t.lower() for kw in _SHOE_OUTFIT_KEYWORDS)
    ]
    existing_lower = {t.lower() for t in outfit}
    for tag in _BAREFOOT_TAGS:
        if tag not in existing_lower:
            outfit.append(tag)
    patch["current_outfit"] = outfit
    return patch


def _last_resort_outfit(
    patch: dict,
    recent: list[ChatMessage],
    character: Character,
    scenario: ScenarioContext,
) -> dict:
    """Only when LLM extraction failed: obvious nude keywords or initial outfit seed."""
    if patch.get("current_outfit"):
        return patch

    recent_text = " ".join(m.content for m in recent).lower()
    if any(
        phrase in recent_text
        for phrase in (
            "fully naked",
            "fully nude",
            "remove all her clothes",
            "remove all clothes",
            "getting her fully naked",
        )
    ):
        patch["current_outfit"] = ["nude", "naked"]
        return patch

    if not scenario.current_outfit and character.initial_outfit:
        from backend.data_store import _split_tags

        patch["current_outfit"] = _split_tags(character.initial_outfit)

    return patch


async def sync_scenario_context(
    *,
    ollama: OllamaClient,
    character: Character,
    scenario: ScenarioContext,
    general_tags: GeneralTags,
    messages: list[ChatMessage],
    timeout_seconds: float,
) -> tuple[dict, str]:
    max_scan = int(_sync_cfg().get("max_messages_for_scan", 0))
    scan_messages = messages
    if max_scan > 0 and len(messages) > max_scan:
        scan_messages = messages[-max_scan:]

    extract_patch, raw_extract = await extract_pose_and_outfit(
        ollama=ollama,
        character=character,
        scenario=scenario,
        general_tags=general_tags,
        messages=scan_messages,
        timeout_seconds=timeout_seconds,
    )

    narrative_patch, raw_narrative = await sync_narrative_fields(
        ollama=ollama,
        character=character,
        scenario=scenario,
        general_tags=general_tags,
        messages=scan_messages,
        timeout_seconds=timeout_seconds,
    )

    expression_patch, raw_expression = await extract_character_expression(
        ollama=ollama,
        character=character,
        scenario=scenario,
        general_tags=general_tags,
        messages=scan_messages,
        timeout_seconds=timeout_seconds,
    )

    merged: dict = {}
    merged.update(narrative_patch)
    for key in ("current_outfit", "current_position", "viewer_position"):
        if extract_patch.get(key):
            merged[key] = extract_patch[key]
    if expression_patch.get("character_expression"):
        merged["character_expression"] = expression_patch["character_expression"]

    recent = scan_messages[-_focused_turns() :] if scan_messages else []
    merged = _last_resort_outfit(merged, recent, character, scenario)
    merged = _apply_outfit_removals(merged, scan_messages, scenario)

    last_user, last_assistant = _latest_turn(scan_messages)
    merged = merge_turn_tags(merged, last_user, last_assistant)
    merged = _reconcile_existing_role_tags(
        merged,
        scenario,
        user_text=last_user,
        assistant_text=last_assistant,
    )

    raw = f"[extract]\n{raw_extract}\n\n[narrative]\n{raw_narrative}\n\n[expression]\n{raw_expression}"
    return merged, raw
