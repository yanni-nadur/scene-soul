"""Emergency-only deterministic repair (no prose templates)."""

from __future__ import annotations

import re

from backend.chat_burst import (
    _GENERIC_LINES,
    _ACTION_LINE_RE,
    contains_fallback_stock_phrases,
    normalize_burst_messages,
)

_ACTION_PREFIX_RE = re.compile(r"^\*([^*]+)\*\s*", re.MULTILINE)

# Legacy text — used only to detect old session bubbles, never shipped to the UI.
EMERGENCY_FALLBACK_LINE = "I need a beat — say that again, clearly."
CATASTROPHIC_EMPTY_PLACEHOLDER = "..."


def _normalize_dashes(text: str) -> str:
    return (text or "").replace("\u2014", "-").replace("\u2013", "-")


def is_emergency_fallback_content(content: str) -> bool:
    low = _normalize_dashes((content or "").lower())
    key = _normalize_dashes(EMERGENCY_FALLBACK_LINE.lower())
    return key in low


def strip_legacy_emergency_bursts(bursts: list[str]) -> list[str]:
    """Remove legacy emergency-handler bubbles from final_bursts."""
    return [b for b in bursts if b.strip() and not is_emergency_fallback_content(b)]


def _strip_long_action_prefix(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return text.strip()
    if _ACTION_LINE_RE.match(lines[0]) and len(lines) >= 2:
        dialogue = "\n".join(lines[1:]).strip()
        if len(lines[0]) > 40 or len(lines[0].split()) > 8:
            return dialogue
        return dialogue or text
    m = _ACTION_PREFIX_RE.match(text)
    if m and len(m.group(1)) > 30:
        return text[m.end() :].strip()
    return text


def _shorten_or_drop_action_line(line: str) -> str | None:
    s = line.strip()
    if not (_ACTION_LINE_RE.match(s) or (s.startswith("*") and s.endswith("*"))):
        return None
    inner = s.strip("*").strip()
    if len(inner.split()) <= 6 and len(inner) <= 40:
        return f"*{inner}*"
    return None


def repair_rigid_burst(
    messages: list[str],
    last_user_message: str,
    *,
    max_bubbles: int = 3,
) -> list[str]:
    """Strip rigid/generic junk from model output; never invents new dialogue."""
    del last_user_message
    repaired: list[str] = []
    gesture_kept = False

    for msg in messages:
        text = _strip_long_action_prefix(msg or "")
        if not text:
            continue
        low = text.lower()
        if contains_fallback_stock_phrases(low):
            continue
        if any(g in low for g in _GENERIC_LINES) and len(text.split()) < 12:
            continue
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) == 1 and _ACTION_LINE_RE.match(lines[0]):
            short = _shorten_or_drop_action_line(lines[0])
            if short and not gesture_kept:
                repaired.append(short)
                gesture_kept = True
            continue
        if lines and _ACTION_LINE_RE.match(lines[0]) and len(lines) >= 2:
            dialogue = " ".join(lines[1:])
            if dialogue:
                repaired.append(dialogue)
            continue
        repaired.append(text)

    if not repaired:
        return []

    final: list[str] = []
    gesture_count = 0
    for item in repaired:
        if _ACTION_LINE_RE.match(item.strip()) and len(item.splitlines()) == 1:
            if gesture_count >= 1:
                continue
            gesture_count += 1
        final.append(item)

    return normalize_burst_messages(final[:max_bubbles])


def catastrophic_empty_fallback_burst(
    model_messages: list[str],
    last_user_message: str,
    *,
    max_bubbles: int = 3,
) -> list[str]:
    """Visible placeholder when catastrophic retry produced no usable text."""
    del model_messages, last_user_message, max_bubbles
    return [CATASTROPHIC_EMPTY_PLACEHOLDER]


def emergency_repair_burst(
    model_messages: list[str],
    last_user_message: str,
    *,
    max_bubbles: int = 3,
) -> list[str]:
    """Backward-compatible alias for catastrophic_empty_fallback_burst."""
    return catastrophic_empty_fallback_burst(
        model_messages, last_user_message, max_bubbles=max_bubbles
    )
