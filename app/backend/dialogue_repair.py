"""Repair broken dialogue formatting in roleplay output."""

from __future__ import annotations

import re

_STANDALONE_PERIOD_RE = re.compile(r"^\.$")
_ORPHAN_OR_LINE_RE = re.compile(r"^\.\s*(Or\b.*)$", re.I)


def repair_dialogue_paragraph(block: str) -> str:
    """Merge single line breaks inside dialogue and fix orphan punctuation."""
    lines = [ln.strip() for ln in (block or "").splitlines() if ln.strip()]
    lines = [ln for ln in lines if not _STANDALONE_PERIOD_RE.match(ln)]
    if not lines:
        return ""

    merged: list[str] = []
    for line in lines:
        orphan = _ORPHAN_OR_LINE_RE.match(line)
        if orphan and merged:
            merged[-1] = f"{merged[-1].rstrip()}. {orphan.group(1).strip()}"
            continue
        if line.startswith(". ") and merged:
            merged[-1] = f"{merged[-1].rstrip('.')}. {line[2:].strip()}"
            continue
        merged.append(line)

    text = " ".join(merged)
    text = re.sub(r"\s+\.", ".", text)
    text = re.sub(r"\.\s+\.", ".", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def repair_roleplay_message(text: str) -> str:
    """Repair dialogue paragraphs in a formatted roleplay block (preserve *actions*)."""
    text = (text or "").replace("\r\n", "\n").strip()
    if not text:
        return ""

    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    repaired: list[str] = []
    for block in blocks:
        if block.startswith("*") and block.endswith("*") and block.count("*") == 2:
            repaired.append(block)
        else:
            fixed = repair_dialogue_paragraph(block)
            if fixed:
                repaired.append(fixed)
    return "\n\n".join(repaired)
