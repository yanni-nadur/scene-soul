"""Multi-message chat bursts: parse, validate, and timing helpers."""

from __future__ import annotations

import difflib
import random
import re
from dataclasses import dataclass, field
from typing import Any

from backend.config import CONFIG
from backend.models import ChatMessage
from backend.action_spans import is_action_span, is_standalone_action_line, strip_non_action_asterisks
from backend.turn_state import (
    analyze_turn_state,
    build_turn_requirement,
    check_turn_state_failure,
    contains_stalling_challenge_phrase,
    detect_stalling_challenge_repetition,
    evaluate_contextual_stalling,
    stalling_marker_hits,
)

CATASTROPHIC_STALLING_MIN_TURNS = 3

_REFUSAL_MARKERS = (
    "as an ai",
    "as a language model",
    "i cannot",
    "i can't",
    "i am not able",
    "i'm not able",
    "against my guidelines",
    "against my programming",
    "i must decline",
    "inappropriate request",
)

_GENERIC_LINES = (
    "you asked for this",
    "is that what you want",
    "let's see how much you can take",
    "you are mine",
    "don't test me",
    "try me",
    "as you wish",
    "pathetic",
    "good boy",
    "good girl",
)

FALLBACK_STOCK_PHRASES = (
    "good question",
    "let me answer properly",
    "i want to answer that properly",
    "you caught me at a weird moment",
    "give me a second",
    "i hear you",
    "i heard you",
)

def contains_fallback_stock_phrases(text: str) -> bool:
    low = (text or "").lower()
    return any(phrase in low for phrase in FALLBACK_STOCK_PHRASES)


def _burst_cfg() -> dict[str, Any]:
    chat = CONFIG.get("chat") or {}
    burst = chat.get("burst") or {}
    return {
        "min_messages": int(burst.get("min_messages", 1)),
        "max_messages": int(burst.get("max_messages", 5)),
        "stagger_ms_min": int(burst.get("stagger_ms_min", 400)),
        "stagger_ms_max": int(burst.get("stagger_ms_max", 1400)),
        "post_image_delay_ms_min": int(burst.get("post_image_delay_ms_min", 800)),
        "post_image_delay_ms_max": int(burst.get("post_image_delay_ms_max", 2500)),
    }


def _quality_cfg() -> dict[str, Any]:
    chat = CONFIG.get("chat") or {}
    return {
        "quality_mode": str(chat.get("quality_mode", "fast")).strip().lower() or "fast",
        "generic_floor_words": int(chat.get("generic_floor_words", 12)),
        "generic_line_ratio": float(chat.get("generic_line_ratio", 0.55)),
        "generic_retry_max": int(chat.get("generic_retry_max", 0)),
        "max_llm_retries_fast": int(chat.get("max_llm_retries_fast", 1)),
        "max_llm_retries_heavy": int(chat.get("max_llm_retries_heavy", 2)),
        "deterministic_repair_enabled": bool(chat.get("deterministic_repair_enabled", True)),
        "style_filter_history": bool(chat.get("style_filter_history", True)),
        "style_filter_keep_recent_assistant": int(
            chat.get("style_filter_keep_recent_assistant", 6)
        ),
        "max_bubbles_fail": int(chat.get("max_bubbles_fail", 4)),
    }


def max_llm_retries() -> int:
    cfg = _quality_cfg()
    if cfg["quality_mode"] == "heavy":
        return max(0, cfg["max_llm_retries_heavy"])
    return max(0, cfg["max_llm_retries_fast"])


_ACTION_LINE_RE = re.compile(r"^\*[^*]+\*$")


def _is_action_line(line: str) -> bool:
    return is_standalone_action_line(line)


def normalize_bubble_text(text: str) -> str:
    """Join accidental mid-sentence line breaks; keep standalone *gesture* lines."""
    raw = strip_non_action_asterisks((text or "").strip())
    if not raw:
        return ""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return raw

    chunks: list[str] = []
    dialogue_buf: list[str] = []

    def flush_dialogue() -> None:
        if dialogue_buf:
            chunks.append(" ".join(dialogue_buf))
            dialogue_buf.clear()

    for line in lines:
        if _is_action_line(line):
            flush_dialogue()
            chunks.append(line)
        else:
            dialogue_buf.append(line)
    flush_dialogue()
    return "\n".join(chunks)


def normalize_burst_messages(messages: list[str]) -> list[str]:
    return [normalize_bubble_text(m) for m in messages if (m or "").strip()]


def is_single_bubble_rigid(msg: str) -> bool:
    lines = [ln.strip() for ln in (msg or "").splitlines() if ln.strip()]
    if len(lines) >= 2 and _is_action_line(lines[0]):
        return True
    if len(lines) == 1:
        m = re.match(r"^\*([^*]+)\*\s*(.+)$", lines[0], re.DOTALL)
        if m and _is_action_line(f"*{m.group(1)}*") and len(m.group(1)) >= 12:
            return True
    return False


def is_rigid_action_dialogue_turn(messages: list[str]) -> bool:
    """True when most bubbles are the same *gesture* line then dialogue block."""
    if len(messages) == 1:
        return is_single_bubble_rigid(messages[0])
    if len(messages) < 2:
        return False
    rigid = 0
    for msg in messages:
        if is_single_bubble_rigid(msg):
            rigid += 1
        else:
            lines = [ln.strip() for ln in msg.splitlines() if ln.strip()]
            if len(lines) >= 2 and _is_action_line(lines[0]):
                rigid += 1
    return rigid >= 2 and (rigid / len(messages)) >= 0.67


def has_dialogue_in_asterisks(text: str) -> bool:
    """Spoken lines or emphasis wrongly wrapped in asterisks."""
    for match in re.finditer(r"\*([^*]+)\*", text or ""):
        inner = match.group(1).strip()
        if not inner:
            continue
        if not is_action_span(inner):
            return True
        if len(inner) >= 24 and (
            inner.endswith((".", "!", "?", '"', "'")) or inner.count(" ") >= 5
        ):
            return True
    return False


def parse_burst_messages(text: str, max_items: int | None = None) -> list[str]:
    """Split LLM output into separate chat bubbles (|| separator, then blank lines)."""
    cfg = _burst_cfg()
    limit = max_items if max_items is not None else cfg["max_messages"]
    raw = (text or "").strip()
    if not raw:
        return []

    parts = [p.strip(" -\t\r\n") for p in raw.split("||")]
    items = [p for p in parts if p]
    if len(items) < 2:
        blocks: list[str] = []
        for block in re.split(r"\n\s*\n+", raw):
            block = block.strip()
            if block:
                blocks.append(block)
        if len(blocks) >= 2:
            items = blocks
        elif not items and raw:
            items = [raw]

    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        item = normalize_bubble_text(item)
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
        if len(out) >= limit:
            break
    return out


def pick_stagger_ms() -> int:
    cfg = _burst_cfg()
    lo = cfg["stagger_ms_min"]
    hi = max(lo, cfg["stagger_ms_max"])
    return random.randint(lo, hi)


def pick_post_image_delay_ms() -> int:
    cfg = _burst_cfg()
    lo = cfg["post_image_delay_ms_min"]
    hi = max(lo, cfg["post_image_delay_ms_max"])
    return random.randint(lo, hi)


def stagger_config_payload() -> dict[str, int]:
    cfg = _burst_cfg()
    return {
        "stagger_ms_min": cfg["stagger_ms_min"],
        "stagger_ms_max": cfg["stagger_ms_max"],
    }


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", text.lower())).strip()


def _recent_assistant_phrases(messages: list[ChatMessage], limit: int = 5) -> list[str]:
    phrases: list[str] = []
    for msg in reversed(messages):
        if msg.role != "assistant":
            continue
        for line in msg.content.splitlines():
            line = line.strip()
            if len(line) >= 12:
                phrases.append(line[:120])
            if len(phrases) >= limit:
                return phrases
    return phrases


def _assistant_turn_has_gesture(content: str) -> bool:
    if not content.strip():
        return False
    for part in re.split(r"\s*\|\|\s*", content):
        chunk = part.strip()
        if not chunk:
            continue
        for ln in chunk.splitlines():
            s = ln.strip()
            if s and _is_action_line(s):
                return True
        inline = re.search(r"\*([^*]+)\*", chunk)
        if inline and is_action_span(inline.group(1)):
            return True
    return False


def build_burst_turn_instruction(
    messages: list[ChatMessage],
    *,
    style_from_examples: bool = False,
) -> str:
    """Extra user-turn instruction (not stored in session history)."""
    cfg = _burst_cfg()
    banned = _recent_assistant_phrases(messages)
    lines = [
        "Start with plain dialogue that directly responds to the user's last message.",
        "Reply as separate chat messages separated by ' || ' (1 to "
        f"{cfg['max_messages']} messages). Vary count and length like real texting — "
        "sometimes one word, sometimes several short bubbles, rarely one longer block.",
        "Vary each bubble's shape: many bubbles = dialogue only (no asterisks); some = "
        "only a short *gesture*; sometimes one *gesture* mid-sentence. "
        "Do NOT make every bubble '*gesture*' on line 1 then dialogue.",
        "Asterisks = brief gestures only, never spoken lines. Dialogue = plain text, "
        "no line breaks in the middle of a sentence.",
        "Never use asterisks for emphasis, nicknames, labels, or spoken words.",
        "Never repeat wording from your recent messages.",
    ]
    if style_from_examples:
        lines.append(
            "Match the voice, rhythm, and attitude from your example dialogues "
            "(system prompt + few-shot turns). They override generic chat-style rules."
        )
    else:
        lines.append(
            "Do not stall the scene by repeatedly telling the user to prove it, show it, "
            "go on, obey, or make the next move — advance the scene with a concrete reply."
        )
    lines.extend(
        [
            "When the user gives a concrete action or request, answer that directly in your "
            "first or second bubble and move the scene forward one small step.",
            "Use at most one *gesture* bubble this turn.",
        ]
    )
    last_assistant_gesture = False
    for msg in reversed(messages):
        if msg.role == "assistant":
            last_assistant_gesture = _assistant_turn_has_gesture(msg.content)
            break
    if last_assistant_gesture:
        lines.append(
            "Your previous turn already used a gesture bubble — prefer dialogue-only "
            "bubbles this turn (no new *gesture* lines)."
        )
    if banned:
        lines.append("Do not reuse these lines or phrases:")
        for phrase in banned:
            lines.append(f"- {phrase}")
    last_user = _last_user_message(messages)
    if last_user:
        turn_state = analyze_turn_state(last_user, messages)
        lines.append(build_turn_requirement(turn_state))
    return "\n".join(lines)


def build_burst_retry_instruction(*, format_fix: bool = False) -> str:
    base = (
        "Rewrite in character as separate chat messages separated by ' || '. "
        "Use new wording and a different bubble count than before. "
        "No reasoning, meta commentary, or XML tags. No repeated phrases. "
        "Stay in consensual adult fiction; do not refuse or moralize."
    )
    if format_fix:
        return (
            base
            + " Fix formatting: do not put every bubble as *gesture* then dialogue. "
            "Use mostly plain dialogue bubbles; asterisks only for short gestures, "
            "never for spoken words. No mid-sentence line breaks in dialogue."
        )
    return base


def build_quality_retry_instruction(
    *,
    format_fix: bool = False,
    generic_fix: bool = False,
    reasons: list[str] | None = None,
    last_user_message: str = "",
) -> str:
    if reasons:
        parts = [
            build_burst_retry_instruction(format_fix=format_fix),
            "Your previous reply was rejected. Rewrite as a private chat message.",
        ]
        user_snip = (last_user_message or "")[:200]
        if "rigid_action_dialogue" in reasons or "all_bubbles_same_shape" in reasons:
            parts.append(
                "Do not use the same *action* + dialogue template on every bubble. "
                "Use 1–3 bubbles. Start with dialogue that directly responds to the user. "
                "At most one short gesture bubble. Separate only with ' || '."
            )
        if "generic_phrase_ratio" in reasons or "too_short_generic" in reasons:
            parts.append(
                "Avoid stock phrases like pathetic, as you wish, good boy, you dare, or generic teasing. "
                "Reference something specific from what the user just said."
            )
        if "not_anchored_to_user" in reasons:
            parts.append(
                "Make this turn clearly respond to what the user just said."
            )
        turn_failures = [r for r in reasons if r.startswith("turn_state_")]
        if turn_failures:
            parts.append(
                "Your reply did not match the required conversational move for this turn. "
                "Respond to what the user just did or asked in your first two bubbles."
            )
        if "stalling_challenge" in reasons:
            parts.append(
                "Stop repeating challenge/stall moves (prove it, show me, go on, obey, "
                "next move). Give a fresh, specific reply that moves the scene forward."
            )
        if "too_many_bubbles" in reasons:
            parts.append("Use 1–2 natural chat bubbles.")
        if user_snip:
            parts.append(f'User said: "{user_snip}"')
        return " ".join(parts)

    msg = build_burst_retry_instruction(format_fix=format_fix)
    if generic_fix:
        msg += (
            " Make this turn specific to the latest user message and current scene details. "
            "Avoid generic dom/tease stock lines. Use concrete details from the situation."
        )
    return msg


def is_refusal_text(text: str) -> bool:
    lower = (text or "").lower()
    return any(marker in lower for marker in _REFUSAL_MARKERS)


def _word_count(text: str) -> int:
    return len([w for w in _normalize_text(text).split(" ") if w])


def is_generic_burst_messages(
    messages: list[str],
    last_user_message: str = "",
) -> bool:
    if not messages:
        return True
    cfg = _quality_cfg()
    combined = " ".join(messages)
    low = combined.lower()

    if contains_fallback_stock_phrases(low):
        return True
    if any(marker in low for marker in _GENERIC_LINES):
        return True

    words = _word_count(combined)
    floor = max(1, cfg["generic_floor_words"])

    # Concise but anchored replies (e.g. "Yes. || We can slow down.")
    if last_user_message and words >= 5 and len(messages) <= 3:
        if not check_not_anchored_to_user(messages, last_user_message):
            return False

    if words < 5:
        return True

    short_lines = sum(1 for msg in messages if len(_normalize_text(msg)) < 12)
    ratio = short_lines / max(1, len(messages))
    if ratio >= max(0.0, min(1.0, cfg["generic_line_ratio"])) and words < floor:
        return True
    return False


def is_heavy_quality_mode() -> bool:
    return _quality_cfg()["quality_mode"] == "heavy"


def max_generic_retries() -> int:
    return max(0, _quality_cfg()["generic_retry_max"])


def validate_burst_messages(
    messages: list[str],
    history: list[ChatMessage],
    *,
    similarity_threshold: float = 0.75,
) -> bool:
    if not messages:
        return False

    combined = " ".join(messages)
    normalized = _normalize_text(combined)
    if len(normalized) < 8 and len(messages) == 1:
        return len(messages[0].strip()) >= 2

    recent_assistant = [m.content for m in history if m.role == "assistant"][-5:]
    for old in recent_assistant:
        ratio = difflib.SequenceMatcher(None, normalized, _normalize_text(old)).ratio()
        if ratio >= similarity_threshold:
            return False

    for msg in messages:
        n = _normalize_text(msg)
        if len(n) < 8:
            continue
        for old in recent_assistant:
            if n in _normalize_text(old) or _normalize_text(old) in n:
                return False
    return True


@dataclass
class ValidationIssue:
    code: str
    severity: str  # "hard" | "warning"


@dataclass
class BurstValidation:
    ok: bool
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def hard_codes(self) -> list[str]:
        return [i.code for i in self.issues if i.severity == "hard"]

    @property
    def warning_codes(self) -> list[str]:
        return [i.code for i in self.issues if i.severity == "warning"]

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "hard": self.hard_codes,
            "warning": self.warning_codes,
        }


@dataclass
class BurstReplyResult:
    """Runtime chat generation outcome (used by API and probe)."""

    messages: list[str]
    final_source: str
    runtime_validation: BurstValidation
    raw_output: str = ""
    text_origin: str = "model"  # model | deterministic_repair
    model_raw_output: str = ""
    model_messages: list[str] = field(default_factory=list)
    emergency_fallback_used: bool = False
    fallback_suppressed_repeat: bool = False
    catastrophic_hard_codes: list[str] = field(default_factory=list)

    @property
    def runtime_validation_ok(self) -> bool:
        return self.runtime_validation.ok


def _last_user_message(history: list[ChatMessage]) -> str:
    for msg in reversed(history):
        if msg.role == "user" and msg.content.strip():
            return msg.content.strip()
    return ""


def _user_words(text: str) -> set[str]:
    return {w for w in _normalize_text(text).split() if len(w) > 3}


def check_not_anchored_to_user(messages: list[str], last_user: str) -> bool:
    """True if reply likely fails to anchor (warning heuristic)."""
    if not last_user.strip() or not messages:
        return True
    combined = _normalize_text(" ".join(messages))
    user_low = last_user.lower().strip()
    user_w = _user_words(last_user)

    if user_low in ("hey", "hi", "hello"):
        if any(g in combined for g in ("hey", "hi", "hello")):
            return False
        return True

    if "?" in last_user:
        if any(w in combined for w in user_w):
            return False
        if any(
            p in combined
            for p in ("yes", "no", "because", "i'm", "im ", "not ", "maybe", "well")
        ):
            return False
        return True

    stems = (
        ("missed", ("miss", "missed")),
        ("mad", ("mad", "angry")),
        ("rude", ("rude", "sorry")),
        ("slow down", ("slow", "ease", "stop")),
        ("stop", ("stop", "wait", "hold")),
        ("ignore", ("ignore", "heard", "listen")),
    )
    for needle, reply_hints in stems:
        if needle in user_low:
            if any(h in combined for h in reply_hints):
                return False
            return True

    if user_w and user_w & set(combined.split()):
        return False
    return len(combined) < 16


def _standalone_action_count(messages: list[str]) -> int:
    n = 0
    for msg in messages:
        lines = [ln.strip() for ln in msg.splitlines() if ln.strip()]
        if len(lines) == 1 and _is_action_line(lines[0]):
            n += 1
    return n


def _action_dialogue_token_ratio(messages: list[str]) -> float:
    action = 0
    dialogue = 0
    for msg in messages:
        for ln in msg.splitlines():
            s = ln.strip()
            if not s:
                continue
            if _is_action_line(s):
                action += len(s.split())
            elif s.startswith("*") and "*" in s[1:]:
                inner = re.search(r"\*([^*]+)\*", s)
                if inner and is_action_span(inner.group(1)):
                    action += len(s.split())
                else:
                    dialogue += len(s.split())
            else:
                dialogue += len(s.split())
    total = action + dialogue
    if total == 0:
        return 0.0
    return action / total


def _validate_burst_turn_impl(
    messages: list[str],
    raw: str,
    history: list[ChatMessage],
    last_user_message: str = "",
    *,
    reasoning_leak: bool = False,
    too_many_action_lines: bool = False,
    repetition_as_hard: bool = True,
    runtime_severe_only: bool = False,
) -> BurstValidation:
    issues: list[ValidationIssue] = []
    last_user = last_user_message or _last_user_message(history)
    cfg = _quality_cfg()

    def hard(code: str) -> None:
        issues.append(ValidationIssue(code, "hard"))

    def warn(code: str) -> None:
        issues.append(ValidationIssue(code, "warning"))

    def quality(code: str) -> None:
        if runtime_severe_only:
            warn(code)
        else:
            hard(code)

    if not messages:
        hard("empty_output")
    if reasoning_leak:
        hard("reasoning_leak")
    if raw and is_refusal_text(raw):
        hard("refusal_marker")
    if messages and is_rigid_action_dialogue_turn(messages):
        hard("rigid_action_dialogue")
    if too_many_action_lines:
        hard("too_many_action_lines")
    if has_dialogue_in_asterisks(raw or " ".join(messages)):
        hard("dialogue_inside_asterisks")
    if messages and is_generic_burst_messages(messages, last_user):
        quality("generic_phrase_ratio")
    if messages:
        words = _word_count(" ".join(messages))
        if words < 5:
            quality("too_short_generic")
        elif words < max(1, cfg["generic_floor_words"]) and is_generic_burst_messages(
            messages, last_user
        ):
            quality("too_short_generic")
    if messages and not validate_burst_messages(messages, history):
        issues.append(
            ValidationIssue(
                "repeated_recent_phrase",
                "hard"
                if repetition_as_hard and not runtime_severe_only
                else "warning",
            )
        )
    if len(messages) > cfg["max_bubbles_fail"]:
        hard("too_many_bubbles")
    if len(messages) >= 3:
        shapes = []
        for m in messages:
            if is_single_bubble_rigid(m):
                shapes.append("rigid")
            elif _ACTION_LINE_RE.match(m.strip().splitlines()[0] if m.strip() else ""):
                shapes.append("action")
            else:
                shapes.append("dialogue")
        if len(set(shapes)) == 1 and shapes[0] == "rigid":
            hard("all_bubbles_same_shape")

    if _standalone_action_count(messages) > 1:
        hard("too_many_action_lines")
    if _action_dialogue_token_ratio(messages) > 0.5 and len(messages) >= 2:
        if not any(i.code == "too_many_action_lines" for i in issues):
            hard("too_many_action_lines")

    if messages and check_not_anchored_to_user(messages, last_user):
        warn("not_anchored_to_user")

    turn_state = analyze_turn_state(last_user, history)
    if messages:
        if runtime_severe_only:
            ts_fail = check_turn_state_failure_runtime(messages, turn_state)
        else:
            ts_fail = check_turn_state_failure(messages, turn_state)
        if ts_fail:
            hard(ts_fail)
        elif not runtime_severe_only:
            soft_ts = check_turn_state_failure(messages, turn_state)
            if soft_ts:
                warn(soft_ts)
        stall_hard, stall_warn = evaluate_contextual_stalling(
            messages, history, turn_state
        )
        if stall_hard:
            hard("stalling_challenge")
        elif stall_warn:
            warn("stalling_challenge")

    hard = [i for i in issues if i.severity == "hard"]
    return BurstValidation(ok=len(hard) == 0, issues=issues)


def is_unparseable_output(raw: str, messages: list[str]) -> bool:
    """True when model output cannot be used as chat bubbles."""
    raw_s = (raw or "").strip()
    if not raw_s and not messages:
        return True
    if raw_s and not messages and len(raw_s) > 8:
        return True
    if messages and not any((m or "").strip() for m in messages):
        return True
    return False


def validate_burst_turn_catastrophic(
    messages: list[str],
    raw: str,
    history: list[ChatMessage],
    last_user_message: str = "",
    *,
    reasoning_leak: bool = False,
    too_many_action_lines: bool = False,
) -> BurstValidation:
    """Generation gate: only catastrophic issues block shipping model text."""
    issues: list[ValidationIssue] = []
    last_user = last_user_message or _last_user_message(history)
    cfg = _quality_cfg()

    def hard(code: str) -> None:
        issues.append(ValidationIssue(code, "hard"))

    def warn(code: str) -> None:
        issues.append(ValidationIssue(code, "warning"))

    if is_unparseable_output(raw, messages):
        hard("unparseable_output")
    if not messages and not (raw or "").strip():
        hard("empty_output")
    if reasoning_leak:
        hard("reasoning_leak")
    if raw and is_refusal_text(raw):
        hard("refusal_marker")
    if messages and is_rigid_action_dialogue_turn(messages):
        hard("rigid_action_dialogue")
    if too_many_action_lines:
        hard("too_many_action_lines")
    if has_dialogue_in_asterisks(raw or " ".join(messages)):
        hard("dialogue_inside_asterisks")
    if len(messages) > cfg["max_bubbles_fail"]:
        hard("too_many_bubbles")
    if len(messages) >= 3:
        shapes = []
        for m in messages:
            if is_single_bubble_rigid(m):
                shapes.append("rigid")
            elif _ACTION_LINE_RE.match(m.strip().splitlines()[0] if m.strip() else ""):
                shapes.append("action")
            else:
                shapes.append("dialogue")
        if len(set(shapes)) == 1 and shapes[0] == "rigid":
            hard("all_bubbles_same_shape")
    if _standalone_action_count(messages) > 1:
        hard("too_many_action_lines")
    if _action_dialogue_token_ratio(messages) > 0.5 and len(messages) >= 2:
        if not any(i.code == "too_many_action_lines" for i in issues):
            hard("too_many_action_lines")

    if messages:
        if is_generic_burst_messages(messages, last_user):
            warn("generic_phrase_ratio")
        words = _word_count(" ".join(messages))
        if words < 5:
            warn("too_short_generic")
        elif words < max(1, cfg["generic_floor_words"]) and is_generic_burst_messages(
            messages, last_user
        ):
            warn("too_short_generic")
        if not validate_burst_messages(messages, history):
            warn("repeated_recent_phrase")
        if check_not_anchored_to_user(messages, last_user):
            warn("not_anchored_to_user")
        turn_state = analyze_turn_state(last_user, history)
        ts_fail = check_turn_state_failure(messages, turn_state)
        if ts_fail:
            warn(ts_fail)
        if detect_stalling_challenge_repetition(
            messages, history, min_turns=CATASTROPHIC_STALLING_MIN_TURNS
        ):
            hard("stalling_challenge")
        elif contains_stalling_challenge_phrase(_normalize_text(" ".join(messages[:2]))):
            warn("stalling_challenge")

    hard_codes = [i for i in issues if i.severity == "hard"]
    return BurstValidation(ok=len(hard_codes) == 0, issues=issues)


def merge_catastrophic_and_audit_validation(
    catastrophic: BurstValidation,
    audit: BurstValidation,
) -> BurstValidation:
    """Runtime report: catastrophic ok + quality/turn-state as warnings."""
    issues = list(catastrophic.issues)
    cat_hard = set(catastrophic.hard_codes)
    for issue in audit.issues:
        if issue.code in cat_hard:
            continue
        issues.append(ValidationIssue(issue.code, "warning"))
    return BurstValidation(ok=catastrophic.ok, issues=issues)


def validate_burst_turn_runtime(
    messages: list[str],
    raw: str,
    history: list[ChatMessage],
    last_user_message: str = "",
    **kwargs,
) -> BurstValidation:
    """Alias for generation gate (catastrophic only)."""
    return validate_burst_turn_catastrophic(
        messages,
        raw,
        history,
        last_user_message,
        **kwargs,
    )


def validate_burst_turn(
    messages: list[str],
    raw: str,
    history: list[ChatMessage],
    last_user_message: str = "",
    *,
    reasoning_leak: bool = False,
    too_many_action_lines: bool = False,
    repetition_as_hard: bool = True,
) -> BurstValidation:
    """Full audit (probe/metrics): all quality checks including soft issues."""
    return _validate_burst_turn_impl(
        messages,
        raw,
        history,
        last_user_message,
        reasoning_leak=reasoning_leak,
        too_many_action_lines=too_many_action_lines,
        repetition_as_hard=repetition_as_hard,
        runtime_severe_only=False,
    )


def validate_burst_turn_posthoc(
    messages: list[str],
    raw: str,
    history: list[ChatMessage],
    last_user_message: str = "",
    **kwargs,
) -> BurstValidation:
    """Probe/audit metrics: repetition vs prior turns is warning-only (noisy)."""
    return validate_burst_turn(
        messages,
        raw,
        history,
        last_user_message,
        repetition_as_hard=False,
        **kwargs,
    )


def _message_is_contaminated_assistant(content: str) -> bool:
    if is_single_bubble_rigid(content):
        return True
    if is_rigid_action_dialogue_turn([content]):
        return True
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if len(lines) == 1 and _ACTION_LINE_RE.match(lines[0]) and len(lines[0]) > 50:
        return True
    return False


def filter_history_for_prompt(
    messages: list[ChatMessage],
    *,
    max_messages: int,
    keep_recent_assistant: int | None = None,
) -> list[ChatMessage]:
    """Drop old contaminated assistant messages from prompt view only (not disk)."""
    cfg = _quality_cfg()
    if not cfg.get("style_filter_history", True):
        if max_messages > 0 and len(messages) > max_messages:
            return messages[-max_messages:]
        return list(messages)

    keep = keep_recent_assistant if keep_recent_assistant is not None else int(
        cfg.get("style_filter_keep_recent_assistant", 6)
    )
    truncated = messages[-max_messages:] if max_messages > 0 else list(messages)

    assistant_indices = [
        i for i, m in enumerate(truncated) if m.role == "assistant"
    ]
    if len(assistant_indices) <= keep:
        return truncated

    drop_indices = set(assistant_indices[: len(assistant_indices) - keep])
    out: list[ChatMessage] = []
    for i, msg in enumerate(truncated):
        if i in drop_indices and _message_is_contaminated_assistant(msg.content):
            continue
        out.append(msg)
    return out
