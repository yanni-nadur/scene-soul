"""Shared tag normalization for scenario fields and SD prompts."""


def dedupe_tags(values: list[str]) -> list[str]:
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


def strip_viewer_prefix(tag: str) -> str:
    item = (tag or "").strip()
    low = item.lower()
    if low.startswith("viewer:"):
        return item.split(":", 1)[1].strip()
    if low.startswith("viewer "):
        return item[7:].strip()
    return item


def strip_character_prefix(tag: str) -> str:
    item = (tag or "").strip()
    low = item.lower()
    if low.startswith("character:"):
        return item.split(":", 1)[1].strip()
    if low.startswith("character "):
        return item[10:].strip()
    return item


def strip_sd_role_prefix(tag: str) -> str:
    """Remove character/viewer SD prefixes from a stored tag."""
    return strip_viewer_prefix(strip_character_prefix(tag))


def normalize_stored_viewer_position_tags(values: list[str]) -> list[str]:
    """Plain viewer tags for sidebar/session storage (no SD prefix)."""
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = strip_viewer_prefix(value)
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def normalize_stored_character_position_tags(values: list[str]) -> list[str]:
    """Plain character position tags for sidebar/session storage (no SD prefix)."""
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        raw = (value or "").strip()
        low = raw.lower()
        if low.startswith("viewer:") or low.startswith("viewer "):
            continue
        item = strip_character_prefix(strip_viewer_prefix(raw))
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def prefix_viewer_tags_for_prompt(values: list[str]) -> list[str]:
    """SD prompt tags: viewer: kneeling, viewer: laying down on the floor."""
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = strip_viewer_prefix(value)
        if not item:
            continue
        normalized = f"viewer: {item}"
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(normalized)
    return out


def prefix_character_position_tags_for_prompt(values: list[str]) -> list[str]:
    """SD prompt tags: character: leaning back, character: sitting on face."""
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = strip_character_prefix(strip_viewer_prefix(value))
        if not item:
            continue
        normalized = f"character: {item}"
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(normalized)
    return out


# Backward-compatible alias used by older call sites during migration.
def normalize_viewer_position_tags(values: list[str]) -> list[str]:
    return prefix_viewer_tags_for_prompt(values)
