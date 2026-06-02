"""Rewrite think_filter.py as UTF-8 (fixes UTF-16 corruption on Windows)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "app" / "backend"
TARGET = ROOT / "think_filter.py"

CODE = '''"""Strip Qwen-style reasoning blocks from model output."""
from __future__ import annotations

import re

_T = "think"
_OPEN = chr(60) + _T + chr(62)
_CLOSE = chr(60) + "/" + _T + chr(62)

_REASONING_BLOCKS = re.compile(
    "(?:"
    + re.escape(_OPEN)
    + r".*?"
    + re.escape(_CLOSE)
    + r"|<think\\b[^>]*>.*?</think\\s*>"
    + r")",
    re.DOTALL | re.IGNORECASE,
)
_LEADING_JUNK = re.compile(
    r"^\\s*(?:"
    + re.escape(_OPEN)
    + r"|"
    + re.escape(_CLOSE)
    + r"|<\\/?think\\b[^>]*>"
    + r"|\\s)+",
    re.IGNORECASE,
)


def strip_think_blocks(text: str) -> str:
    if not text:
        return ""
    cleaned = _REASONING_BLOCKS.sub("", text)
    cleaned = _LEADING_JUNK.sub("", cleaned)
    return cleaned.strip()


class ThinkStreamFilter:
    """Emit only new characters from cleaned text (safe for chunked streams)."""

    def __init__(self) -> None:
        self._raw = ""
        self._emitted = 0

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._raw += chunk
        cleaned = strip_think_blocks(self._raw)
        if len(cleaned) <= self._emitted:
            return ""
        out = cleaned[self._emitted :]
        self._emitted = len(cleaned)
        return out

    def finish(self) -> str:
        cleaned = strip_think_blocks(self._raw)
        if len(cleaned) <= self._emitted:
            return ""
        out = cleaned[self._emitted :]
        self._emitted = len(cleaned)
        return out
'''

TARGET.write_text(CODE, encoding="utf-8")
print(f"Wrote {TARGET}")
