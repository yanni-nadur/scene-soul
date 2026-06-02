"""Strip Qwen-style reasoning blocks from model output."""
from __future__ import annotations

import re

_T = "think"
_OPEN = chr(60) + _T + chr(62)
_CLOSE = chr(60) + "/" + _T + chr(62)

# Complete reasoning wrappers only (no partial-tag streaming parser)
_REASONING_BLOCKS = re.compile(
    "(?:"
    + re.escape(_OPEN)
    + r".*?"
    + re.escape(_CLOSE)
    + r"|<think\b[^>]*>.*?</think\s*>"
    + r"|<redacted_thinking\b[^>]*>.*?</redacted_thinking\s*>"
    + r")",
    re.DOTALL | re.IGNORECASE,
)
_ORPHAN_REASONING_TAGS = re.compile(
    r"</?\s*(?:think|redacted_thinking)\b[^>]*>",
    re.IGNORECASE,
)
_META_LEAK = re.compile(
    r"(?i)^\s*,?\s*the user has been given a response.*?(?=\n\n|\Z)",
    re.DOTALL,
)
# Qwen3 CLI-style thinking preamble (even when /no_think and think:false)
_THINKING_DONE_BLOCK = re.compile(
    r"Thinking\.\.\.\s*.*?done thinking\.?",
    re.DOTALL | re.IGNORECASE,
)
# Unclosed <think> through closing tag or end of string
_UNCLOSED_REDACTED_BLOCK = re.compile(
    r"<redacted_thinking\b[^>]*>.*?(?:</redacted_thinking\s*>|$)",
    re.DOTALL | re.IGNORECASE,
)
# Leading junk through a dangling </think> (no opening tag)
_LEADING_THROUGH_DANGLING_CLOSE = re.compile(
    r"^[\s\S]*?</redacted_thinking\s*>",
    re.IGNORECASE,
)
_DANGLING_REDACTED_CLOSE = re.compile(r"</redacted_thinking\s*>", re.IGNORECASE)
_LEADING_JUNK = re.compile(
    r"^\s*(?:"
    + re.escape(_OPEN)
    + r"|"
    + re.escape(_CLOSE)
    + r"|<\/?think\b[^>]*>"
    + r"|<\/?redacted_thinking\b[^>]*>"
    + r"|\s)+",
    re.IGNORECASE,
)


def strip_think_blocks(text: str) -> str:
    """Remove Qwen/Ollama reasoning leaks from model output."""
    if not text:
        return ""
    cleaned = _REASONING_BLOCKS.sub("", text)
    cleaned = _THINKING_DONE_BLOCK.sub("", cleaned)
    cleaned = _UNCLOSED_REDACTED_BLOCK.sub("", cleaned)
    cleaned = _LEADING_THROUGH_DANGLING_CLOSE.sub("", cleaned)
    cleaned = _DANGLING_REDACTED_CLOSE.sub("", cleaned)
    cleaned = _ORPHAN_REASONING_TAGS.sub("", cleaned)
    cleaned = _META_LEAK.sub("", cleaned)
    cleaned = _LEADING_JUNK.sub("", cleaned)
    return cleaned.strip()


def clean_model_output_for_chat(text: str) -> str:
    """Defensive cleanup applied before burst parsing (same rules as strip_think_blocks)."""
    return strip_think_blocks(text)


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
