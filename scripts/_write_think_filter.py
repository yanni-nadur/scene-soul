from pathlib import Path

TARGET = Path(r"d:\Personal\Programas\character-chat-suite\app\backend\think_filter.py")
OPEN = chr(60) + "think" + chr(62)
CLOSE = chr(60) + "/" + "think" + chr(62)
CLOSE_LONG = chr(60) + "/" + "redacted_thinking" + chr(62)
CLOSE_SHORT = chr(60) + "/" + "think" + chr(62)

CODE = f'''"""Strip Qwen-style reasoning blocks from model output."""
from __future__ import annotations

import re

_OPEN = {OPEN!r}
_CLOSE = {CLOSE!r}
_REDACTED_CLOSES = ({CLOSE_LONG!r}, {CLOSE_SHORT!r})

_REASONING_BLOCKS = re.compile(
    "(?:"
    + re.escape(_OPEN)
    + r".*?"
    + re.escape(_CLOSE)
    + r"|<think\\b[^>]*>.*?</think\\s*>"
    + r")",
    re.DOTALL | re.IGNORECASE,
)
_PREFIX_TO_REDACTED = re.compile(
    r"^[\\s\\S]*?(?:"
    + "|".join(re.escape(t) for t in _REDACTED_CLOSES)
    + r")\\s*",
    re.IGNORECASE,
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
    cleaned = _PREFIX_TO_REDACTED.sub("", cleaned, count=1)
    cleaned = _LEADING_JUNK.sub("", cleaned)
    return cleaned.strip()


class ThinkStreamFilter:
    """Buffer stream; emit cleaned reply when the model finishes."""

    def __init__(self) -> None:
        self._raw = ""

    def feed(self, chunk: str) -> str:
        if chunk:
            self._raw += chunk
        return ""

    def finish(self) -> str:
        return strip_think_blocks(self._raw)
'''
TARGET.write_text(CODE, encoding="utf-8")
print("ok")