import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

from backend.characters_store import get_legacy_scenario
from backend.config import CONFIG, ROOT
from backend.chat_burst import parse_burst_messages
from backend.adetailer import default_adetailer_face_enabled
from backend.models import Character, ChatMessage, GeneralTags, ScenarioContext, SessionData, SessionImage
from backend.tag_parse import flatten_tags, normalize_tag_field


def _data_root() -> Path:
    rel = CONFIG.get("data_dir", "data")
    return (ROOT / rel).resolve()


def _sessions_dir() -> Path:
    return _data_root() / "sessions"


def _images_dir() -> Path:
    return _data_root() / "images"


def _general_tags_path() -> Path:
    return _data_root() / "general_tags.json"


def _session_path(character_id: str) -> Path:
    return _sessions_dir() / f"{character_id}.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _split_tags(raw: str) -> list[str]:
    return [p.strip() for p in (raw or "").split(",") if p.strip()]


def _dedupe_tags(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        item = value.strip()
        key = item.lower()
        if not item or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    tmp.replace(path)


def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _default_chat_mode() -> str:
    response_mode = str((CONFIG.get("chat") or {}).get("response_mode", "roleplay_block")).strip().lower()
    return "roleplay" if response_mode == "roleplay_block" else "normal"


def default_required_general_tags() -> list[str]:
    quality = CONFIG.get("stable_diffusion", {}).get("quality_prefix", "")
    return _dedupe_tags(_split_tags(quality))


def merge_required_general_tags(tags: list[str]) -> list[str]:
    """Quality/style tags from config always remain in general tags."""
    required = default_required_general_tags()
    req_lower = {t.lower() for t in required}
    extras = [t for t in tags if t.strip() and t.strip().lower() not in req_lower]
    return _dedupe_tags([*required, *extras])


def ensure_data_layout() -> None:
    _sessions_dir().mkdir(parents=True, exist_ok=True)
    _images_dir().mkdir(parents=True, exist_ok=True)
    if not _general_tags_path().exists():
        save_general_tags(GeneralTags(tags=default_required_general_tags()))


def load_general_tags() -> GeneralTags:
    ensure_data_layout()
    path = _general_tags_path()
    if not path.exists():
        return GeneralTags(tags=default_required_general_tags())
    raw = _read_json(path)
    tags = _dedupe_tags([str(t).strip() for t in raw.get("tags", []) if str(t).strip()])
    return GeneralTags(tags=merge_required_general_tags(tags))


def save_general_tags(data: GeneralTags) -> GeneralTags:
    _data_root().mkdir(parents=True, exist_ok=True)
    clean = GeneralTags(tags=merge_required_general_tags(data.tags))
    _write_json_atomic(_general_tags_path(), clean.model_dump())
    return clean


def _default_session(character: Character) -> SessionData:
    return SessionData(
        character_id=character.id,
        messages=[],
        scenario=ScenarioContext(
            initial_scenario=get_legacy_scenario(character.id),
            current_outfit=_split_tags(character.initial_outfit),
            adetailer_face_enabled=default_adetailer_face_enabled(),
            adetailer_hands_enabled=False,
        ),
        chat_mode=_default_chat_mode(),
        images=[],
        updated_at=_utc_now(),
    )


def load_session(character: Character) -> SessionData:
    ensure_data_layout()
    path = _session_path(character.id)
    if not path.exists():
        session = _default_session(character)
        save_session(session)
        return session
    try:
        data = SessionData(**_read_json(path))
        return data
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Invalid session data for '{character.id}': {exc}") from exc


def save_session(session: SessionData) -> SessionData:
    ensure_data_layout()
    session.updated_at = _utc_now()
    _write_json_atomic(_session_path(session.character_id), session.model_dump())
    return session


def _seed_messages_from_first_message(character: Character) -> list[ChatMessage]:
    raw = (character.first_message or "").strip()
    if not raw:
        return []
    parts = parse_burst_messages(raw, max_items=10)
    if not parts:
        return [ChatMessage(role="assistant", content=raw)]
    return [ChatMessage(role="assistant", content=part) for part in parts]


def reset_session(character: Character) -> SessionData:
    session = _default_session(character)
    session.messages = _seed_messages_from_first_message(character)
    return save_session(session)


def apply_scenario_update(base: ScenarioContext, incoming: ScenarioContext) -> ScenarioContext:
    return ScenarioContext(
        initial_scenario=incoming.initial_scenario,
        current_outfit=_dedupe_tags(flatten_tags(incoming.current_outfit)),
        current_position=normalize_tag_field(incoming.current_position, field="current_position"),
        viewer_position=normalize_tag_field(incoming.viewer_position, field="viewer_position"),
        scenario_summary=incoming.scenario_summary,
        auxiliary_image_tags=_dedupe_tags(flatten_tags(incoming.auxiliary_image_tags)),
        negative_image_tags=_dedupe_tags(flatten_tags(incoming.negative_image_tags)),
        character_expression=normalize_tag_field(
            incoming.character_expression, field="character_expression"
        ),
        adetailer_face_enabled=incoming.adetailer_face_enabled,
        adetailer_hands_enabled=incoming.adetailer_hands_enabled,
        user_locked_fields=_dedupe_tags(incoming.user_locked_fields),
    )


def apply_scenario_patch(base: ScenarioContext, patch: dict) -> ScenarioContext:
    locked = {f.strip() for f in base.user_locked_fields}
    next_payload = base.model_dump()
    for key, value in patch.items():
        if key not in next_payload or key in {"user_locked_fields"}:
            continue
        if key in locked:
            continue
        if isinstance(next_payload[key], list):
            tags = normalize_tag_field(
                [str(v).strip() for v in (value or []) if str(v).strip()],
                field=key if key in {"current_position", "viewer_position", "character_expression"} else "generic",
            )
            if key not in {"current_position", "viewer_position", "character_expression"}:
                tags = _dedupe_tags(flatten_tags(tags))
            next_payload[key] = tags
        elif isinstance(next_payload[key], bool):
            next_payload[key] = bool(value)
        else:
            next_payload[key] = str(value or "").strip()
    return ScenarioContext(**next_payload)


def save_image(
    character_id: str,
    base64_image: str,
    prompt: str,
    scene_tags: str,
    after_message_index: int,
    *,
    appearance_tags: str = "",
) -> SessionImage:
    ensure_data_layout()
    image_id = uuid4().hex
    char_dir = _images_dir() / character_id
    char_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{image_id}.png"
    file_path = char_dir / filename
    file_path.write_bytes(base64.b64decode(base64_image))
    rel = f"images/{character_id}/{filename}"
    return SessionImage(
        id=image_id,
        path=rel,
        prompt=prompt,
        scene_tags=scene_tags,
        appearance_tags=appearance_tags,
        created_at=_utc_now(),
        after_message_index=after_message_index,
    )


def image_data_url(image: SessionImage) -> str:
    abs_path = _data_root() / image.path
    if not abs_path.exists():
        return ""
    raw = abs_path.read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{encoded}"
