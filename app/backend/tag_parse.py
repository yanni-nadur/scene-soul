"""Flatten and normalize tag lists from LLM JSON, UI input, and stored data."""

from __future__ import annotations

import json
import re
from typing import Any

from backend.tag_normalize import dedupe_tags, strip_sd_role_prefix

# Commas, semicolons, pipes, newlines — never store compound tag strings.
_TAG_SEP_RE = re.compile(r"[,;|\n]+")


def flatten_tags(value: Any) -> list[str]:
    """Expand nested lists and split compound strings into individual tags."""
    if value is None:
        return []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(flatten_tags(item))
        return dedupe_tags(out)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return flatten_tags(parsed)
            except Exception:
                pass
        parts = [strip_sd_role_prefix(p.strip()) for p in _TAG_SEP_RE.split(text)]
        return dedupe_tags([p for p in parts if p])
    text = str(value).strip()
    return [text] if text else []


def normalize_tag_field(values: Any, *, field: str) -> list[str]:
    """Flatten then apply field-specific storage normalization."""
    from backend.tag_normalize import (
        normalize_stored_character_position_tags,
        normalize_stored_viewer_position_tags,
    )

    flat = flatten_tags(values)
    if field == "current_position":
        return normalize_stored_character_position_tags(flat)
    if field == "viewer_position":
        return normalize_stored_viewer_position_tags(flat)
    return dedupe_tags(flat)
