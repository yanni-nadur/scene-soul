import json
from pathlib import Path

from fastapi import HTTPException

from backend.config import CONFIG, ROOT
from backend.models import Character, CharacterCreate


def _characters_dir() -> Path:
    rel = CONFIG.get("characters_dir", "backend/characters")
    return (ROOT / rel).resolve()


def _normalize_character_dict(data: dict) -> dict:
    out = dict(data)
    appearance = (out.get("appearance") or "").strip()
    if not appearance:
        appearance = (out.get("base_appearance") or "").strip()
    if not appearance:
        appearance = (out.get("appearance_prompt") or "").strip()
    style = (out.get("style_prompt") or "").strip()
    if style:
        appearance = ", ".join([p for p in [appearance, style] if p])

    initial_outfit = (out.get("initial_outfit") or "").strip()
    if not initial_outfit:
        initial_outfit = (out.get("default_outfit") or "").strip()

    out["appearance"] = appearance
    out["initial_outfit"] = initial_outfit
    legacy_mode = str(out.get("example_dialogue_mode") or "duo").strip().lower()
    if legacy_mode not in {"solo", "duo"}:
        legacy_mode = "duo"
    rows: list[dict] = []
    for item in out.get("example_dialogues") or []:
        if not isinstance(item, dict):
            continue
        row_mode = str(item.get("mode") or legacy_mode).strip().lower()
        if row_mode not in {"solo", "duo"}:
            row_mode = "duo"
        user_text = str(item.get("user") or "").strip()
        char_text = str(item.get("character") or "").strip()
        if row_mode == "solo":
            user_text = ""
        if not user_text and not char_text:
            continue
        rows.append({"mode": row_mode, "user": user_text, "character": char_text})
    out.pop("example_dialogue_mode", None)
    out["example_dialogues"] = rows

    if not out.get("name", "").strip():
        raise HTTPException(status_code=400, detail="Character name cannot be empty")
    if not out.get("personality", "").strip():
        raise HTTPException(status_code=400, detail="Character personality cannot be empty")
    if not out.get("first_message", "").strip():
        raise HTTPException(status_code=400, detail="Character first_message cannot be empty")
    return out


def list_characters() -> list[Character]:
    directory = _characters_dir()
    characters: list[Character] = []
    for path in sorted(directory.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = _normalize_character_dict(json.load(f))
        characters.append(Character(**data))
    return characters


def get_character(character_id: str) -> Character:
    path = _characters_dir() / f"{character_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Character '{character_id}' not found")
    with open(path, encoding="utf-8") as f:
        return Character(**_normalize_character_dict(json.load(f)))


def save_character(data: CharacterCreate) -> Character:
    directory = _characters_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{data.id}.json"
    if path.exists():
        raise HTTPException(status_code=409, detail=f"Character '{data.id}' already exists")
    payload = data.model_dump()
    character = Character(**_normalize_character_dict(payload))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(character.model_dump(), f, indent=2, ensure_ascii=False)
        f.write("\n")
    return character


def update_character(character_id: str, data: CharacterCreate) -> Character:
    path = _characters_dir() / f"{character_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Character '{character_id}' not found")
    if data.id != character_id:
        raise HTTPException(status_code=400, detail="Character id cannot be changed")
    payload = data.model_dump()
    character = Character(**_normalize_character_dict(payload))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(character.model_dump(), f, indent=2, ensure_ascii=False)
        f.write("\n")
    return character


def get_legacy_scenario(character_id: str) -> str:
    path = _characters_dir() / f"{character_id}.json"
    if not path.exists():
        return ""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return str(data.get("scenario") or "").strip()
    except Exception:
        return ""
