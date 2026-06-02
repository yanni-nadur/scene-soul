"""Deterministic conversational turn-state for validation and repair."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.models import ChatMessage

# Verb stems used for compliance matching (normalized to stem keys).
_VERB_STEMS: dict[str, tuple[str, ...]] = {
    "move": ("move", "moves", "moved", "moving"),
    "kneel": ("kneel", "kneels", "kneeling", "knelt"),
    "bring": ("bring", "brings", "brought", "bringing"),
    "say": ("say", "says", "said", "saying"),
    "sit": ("sit", "sits", "sitting", "sat"),
    "look": ("look", "looks", "looked", "looking"),
    "stand": ("stand", "stands", "stood", "standing"),
    "come": ("come", "comes", "came", "coming"),
    "go": ("go", "goes", "went", "going"),
    "tell": ("tell", "tells", "told", "telling"),
    "listen": ("listen", "listens", "listened", "listening"),
    "wait": ("wait", "waits", "waited", "waiting"),
    "stop": ("stop", "stops", "stopped", "stopping"),
}

_STEM_TO_KEY = {form: key for key, forms in _VERB_STEMS.items() for form in forms}

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "you",
        "your",
        "me",
        "my",
        "i",
        "it",
        "that",
        "this",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "do",
        "does",
        "did",
        "just",
        "please",
        "now",
        "then",
        "here",
        "there",
        "what",
        "how",
        "why",
        "when",
        "who",
        "if",
        "not",
        "no",
        "yes",
    }
)

STALLING_CHALLENGE_MARKERS = (
    "prove it",
    "show me",
    "go on",
    "let's see if you mean it",
    "lets see if you mean it",
    "what's your next move",
    "whats your next move",
    "then begin",
    "obey",
    "you want to be my slave",
)

STALLING_HARD_EXPECTED_MOVES = frozenset(
    {
        "answer_question",
        "clarify_meaning",
        "respond_to_request",
        "acknowledge_completion_then_advance",
        "react_to_action_then_advance",
    }
)

_PRESSURE_MARKERS = (
    "prove it",
    "show me",
    "obey",
    "go on",
    "you must",
    "do it now",
    "make the next move",
)

_USER_MOVE_TO_EXPECTED: dict[str, str] = {
    "greeting": "greet_back",
    "question": "answer_question",
    "clarification_request": "clarify_meaning",
    "concrete_request": "respond_to_request",
    "compliance": "acknowledge_completion_then_advance",
    "scene_action": "react_to_action_then_advance",
    "emotion_disclosure": "acknowledge_emotion",
    "refusal_or_boundary": "respect_boundary",
    "roleplay_declaration": "continue_normally",
    "generic_reply": "continue_normally",
}


@dataclass
class TurnState:
    user_move: str
    user_action: str | None
    user_request: str | None
    previous_assistant_request: str | None
    expected_assistant_move: str
    requires_acknowledgement: bool
    requires_scene_progression: bool
    key_terms: list[str] = field(default_factory=list)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower())).strip()


def _content_words(text: str) -> set[str]:
    return {
        w
        for w in _normalize_text(text).split()
        if len(w) > 2 and w not in _STOPWORDS
    }


def _verb_stems_in_text(text: str) -> set[str]:
    stems: set[str] = set()
    for w in _normalize_text(text).split():
        if w in _STEM_TO_KEY:
            stems.add(_STEM_TO_KEY[w])
    return stems


def _last_assistant_message(history: list[ChatMessage]) -> str:
    for msg in reversed(history):
        if msg.role == "assistant" and msg.content.strip():
            return msg.content.strip()
    return ""


def _extract_imperative_request(assistant_text: str) -> str | None:
    """Best-effort parse of an action the assistant asked the user to perform."""
    if not assistant_text.strip():
        return None
    chunks = re.split(r"\s*\|\|\s*|\n", assistant_text)
    imperative_start = re.compile(
        r"^(?:please\s+)?(?:move|kneel|bring|say|sit|look|stand|come|go|tell|listen|wait|stop)\b",
        re.I,
    )
    for chunk in chunks:
        inner = chunk.strip().strip("*").strip()
        if not inner or "?" in inner:
            continue
        if imperative_start.match(inner):
            return inner
        if inner.endswith(".") and _verb_stems_in_text(inner):
            first = inner.split()[0].lower() if inner.split() else ""
            if first in _STEM_TO_KEY or first == "please":
                return inner
    return None


def _user_performs_assistant_request(user_message: str, assistant_request: str) -> bool:
    user_norm = _normalize_text(user_message)
    req_norm = _normalize_text(assistant_request)
    user_verbs = _verb_stems_in_text(user_message)
    req_verbs = _verb_stems_in_text(assistant_request)
    if not req_verbs:
        return False
    if not (user_verbs & req_verbs):
        return False
    req_objects = _content_words(assistant_request) - set(_STEM_TO_KEY.keys())
    user_words = set(user_norm.split())
    if not req_objects:
        return True
    return bool(req_objects & user_words) or bool(req_objects & _content_words(user_message))


def _is_scene_action(user_message: str) -> bool:
    text = user_message.strip()
    if not text:
        return False
    if text.startswith("*") and text.endswith("*"):
        return True
    for part in re.split(r"\s*\|\|\s*", text):
        p = part.strip()
        if p.startswith("*") and "*" in p[1:]:
            return True
    return False


def _extract_user_action(user_message: str) -> str | None:
    if _is_scene_action(user_message):
        inner = user_message.strip().strip("*").strip()
        return inner or user_message.strip()
    return None


def _extract_key_terms(user_message: str, extra: str | None = None) -> list[str]:
    terms = list(_content_words(user_message))
    if extra:
        for w in _content_words(extra):
            if w not in terms:
                terms.append(w)
    return terms[:12]


def _classify_user_move(user_message: str, history: list[ChatMessage]) -> tuple[str, str | None, str | None]:
    low = user_message.lower().strip()
    prev_asst = _last_assistant_message(history)
    prev_request = _extract_imperative_request(prev_asst) if prev_asst else None

    if prev_request and _user_performs_assistant_request(user_message, prev_request):
        return "compliance", _extract_user_action(user_message), None

    if low in ("hey", "hi", "hello", "hey.", "hi.", "hello."):
        return "greeting", None, None

    if any(
        p in low
        for p in (
            "slow down",
            "stop ",
            "don't ",
            "do not ",
            "won't",
            "will not",
            "can't",
            "cannot",
            "no more",
            "too much",
            "boundary",
            "not okay",
            "not ok",
        )
    ):
        return "refusal_or_boundary", None, low[:120] or None

    if any(
        p in low
        for p in (
            "what do you mean",
            "what did you mean",
            "begin what",
            "which part",
            "clarify",
            "don't understand",
            "do not understand",
            "confused about",
        )
    ) or (re.search(r"\bwhat\b", low) and re.search(r"\b(mean|begin|start)\b", low)):
        return "clarification_request", None, low[:120] or None

    if _is_scene_action(user_message):
        return "scene_action", _extract_user_action(user_message), None

    if re.search(r"\bplease\s+\w+", low) or re.search(
        r"^(?:sit|kneel|wait|stop|look|come|go|move|bring|tell|listen)\b", low
    ):
        if "situation" not in low:
            return "concrete_request", None, low[:120] or None

    if any(
        p in low
        for p in (
            "can you ",
            "could you ",
            "would you ",
            "will you ",
            "can we ",
            "could we ",
        )
    ):
        return "concrete_request", None, low[:120] or None

    if any(
        p in low
        for p in (
            "missed you",
            "miss you",
            "i love",
            "i hate",
            "i feel",
            "i'm sorry",
            "im sorry",
            "i am sorry",
            "makes me sad",
            "makes me angry",
            "hurt me",
            "rude",
            "that was rude",
        )
    ):
        return "emotion_disclosure", None, None

    if low.startswith("i ") and any(
        p in low for p in (" i am ", " i'm ", " im ", " my name is ", " i was ")
    ):
        return "roleplay_declaration", None, None

    if "?" in user_message:
        return "question", None, None

    return "generic_reply", None, None


def analyze_turn_state(
    last_user_message: str,
    recent_history: list[ChatMessage],
) -> TurnState:
    user = (last_user_message or "").strip()
    prev_asst = _last_assistant_message(recent_history)
    prev_request = _extract_imperative_request(prev_asst) if prev_asst else None

    user_move, user_action, user_request = _classify_user_move(user, recent_history)
    expected = _USER_MOVE_TO_EXPECTED.get(user_move, "continue_normally")

    requires_ack = user_move in (
        "concrete_request",
        "compliance",
        "scene_action",
        "emotion_disclosure",
        "clarification_request",
        "question",
        "refusal_or_boundary",
    )
    requires_progress = user_move in (
        "compliance",
        "scene_action",
        "concrete_request",
    )

    key_terms = _extract_key_terms(user, prev_request or user_request)

    return TurnState(
        user_move=user_move,
        user_action=user_action,
        user_request=user_request,
        previous_assistant_request=prev_request,
        expected_assistant_move=expected,
        requires_acknowledgement=requires_ack,
        requires_scene_progression=requires_progress,
        key_terms=key_terms,
    )


def _lead_text(messages: list[str], n: int = 2) -> str:
    return _normalize_text(" ".join(messages[:n]))


def _has_term_overlap(lead: str, terms: list[str], min_hits: int = 1) -> bool:
    if not terms:
        return False
    hits = sum(1 for t in terms if t in lead)
    return hits >= min_hits


RUNTIME_SEVERE_TURN_STATE_FAILURES = frozenset(
    {
        "turn_state_empty_reply",
        "turn_state_request_ignored",
        "turn_state_completion_not_acknowledged",
    }
)


def check_turn_state_failure_runtime(
    messages: list[str],
    turn_state: TurnState,
) -> str | None:
    """Severe turn-state failures only (concrete request / compliance ignored)."""
    code = check_turn_state_failure(messages, turn_state)
    if code in RUNTIME_SEVERE_TURN_STATE_FAILURES:
        return code
    return None


def check_turn_state_failure(
    messages: list[str],
    turn_state: TurnState,
) -> str | None:
    """Return a turn_state_failure_code when the reply misses the expected move."""
    if not messages:
        return "turn_state_empty_reply"

    lead = _lead_text(messages)
    expected = turn_state.expected_assistant_move
    terms = turn_state.key_terms

    ack = ("heard", "noted", "good", "yes", "alright", "okay", "ok", "will", "fine", "saw", "noticed")
    answer = (
        "because",
        "mean",
        "meant",
        "yes",
        "no",
        "it is",
        "that is",
        "the reason",
        "since",
        "asked about",
        "direct answer",
        "here is",
        "i was",
        "waiting",
        "working",
    )
    clarify = ("mean", "meant", "asking", "explain", "clarify", "pretending", "game", "start", "begin")
    progress = ("now", "next", "then", "continue", "after", "from there", "so we", "let us")
    emotion = ("know", "noticed", "miss", "feel", "sorry", "understand", "believe", "serious")
    boundary_ok = ("alright", "slow", "stop", "ease", "okay", "fine", "respect", "won't", "will not", "we can")

    def has_any(hints: tuple[str, ...]) -> bool:
        return any(h in lead for h in hints)

    if expected == "answer_question":
        if _has_term_overlap(lead, terms) or has_any(answer) or has_any(ack):
            return None
        return "turn_state_answer_missing"

    if expected == "clarify_meaning":
        if _has_term_overlap(lead, terms, min_hits=1) or has_any(clarify) or has_any(answer):
            return None
        return "turn_state_clarify_missing"

    if expected == "respond_to_request":
        if _has_term_overlap(lead, terms) or (has_any(ack) and len(lead.split()) >= 4):
            return None
        return "turn_state_request_ignored"

    if expected == "acknowledge_completion_then_advance":
        if not has_any(ack):
            return "turn_state_completion_not_acknowledged"
        if turn_state.requires_scene_progression and not (has_any(progress) or len(lead.split()) >= 8):
            if not _has_term_overlap(lead, terms):
                return "turn_state_completion_not_acknowledged"
        return None

    if expected == "react_to_action_then_advance":
        if has_any(("saw", "noticed", "watched", "felt")) or _has_term_overlap(lead, terms) or has_any(ack):
            return None
        return "turn_state_action_not_reacted"

    if expected == "acknowledge_emotion":
        if has_any(emotion) or _has_term_overlap(lead, terms):
            return None
        return "turn_state_emotion_not_acknowledged"

    if expected == "respect_boundary":
        if has_any(boundary_ok) and not any(p in lead for p in _PRESSURE_MARKERS):
            return None
        return "turn_state_boundary_ignored"

    return None


def contains_stalling_challenge_phrase(text: str) -> bool:
    low = (text or "").lower()
    return any(marker in low for marker in STALLING_CHALLENGE_MARKERS)


def stalling_marker_hits(text: str) -> list[str]:
    low = (text or "").lower()
    return [m for m in STALLING_CHALLENGE_MARKERS if m in low]


def detect_stalling_challenge_repetition(
    messages: list[str],
    history: list[ChatMessage],
    *,
    recent_assistant_turns: int = 4,
    min_turns: int = 2,
) -> bool:
    recent_texts = [
        m.content for m in history if m.role == "assistant"
    ][-recent_assistant_turns:]
    recent_texts.append(" || ".join(messages))
    stall_turns = sum(1 for t in recent_texts if stalling_marker_hits(t))
    return stall_turns >= min_turns


def evaluate_contextual_stalling(
    messages: list[str],
    history: list[ChatMessage],
    turn_state: TurnState,
) -> tuple[bool, bool]:
    """Return (hard_failure, warning_only)."""
    lead = _lead_text(messages)
    current = contains_stalling_challenge_phrase(lead)
    repeated = detect_stalling_challenge_repetition(messages, history)

    if repeated:
        return True, False
    if not current:
        return False, False
    if turn_state.expected_assistant_move in STALLING_HARD_EXPECTED_MOVES:
        return True, False
    return False, True


def build_turn_state_retry_instruction(
    turn_state: TurnState,
    *,
    failed_codes: list[str] | None = None,
) -> str:
    """Retry prompt: TurnState requirement plus brief rejection context."""
    parts = [
        "Your previous reply was rejected. Rewrite in character as chat bubbles "
        "separated by ' || '.",
        build_turn_requirement(turn_state),
    ]
    if failed_codes:
        parts.append(f"Issues: {', '.join(failed_codes[:8])}.")
    parts.append(
        "Write natural dialogue — no template phrases like 'I heard you' or "
        "'About X — yes'. Advance the scene one small step."
    )
    return " ".join(parts)


def build_turn_requirement(turn_state: TurnState) -> str:
    """Short prompt line for the current turn (no phrase-specific examples)."""
    req = {
        "answer_question": (
            "Turn requirement: The user asked a question. Answer it directly in your "
            "first or second bubble. Do not stall with prove it, show me, or go on."
        ),
        "clarify_meaning": (
            "Turn requirement: The user asked for clarification. Explain what you "
            "meant in plain dialogue in your first or second bubble."
        ),
        "respond_to_request": (
            "Turn requirement: The user made a concrete request. Acknowledge and "
            "respond to that request in your first or second bubble, then advance "
            "the scene one small step."
        ),
        "acknowledge_completion_then_advance": (
            "Turn requirement: The user just completed an action you requested. "
            "Acknowledge it first, then advance the scene one small step. Do not "
            "stall with go on or prove it."
        ),
        "react_to_action_then_advance": (
            "Turn requirement: The user performed a scene action. React to what they "
            "did in your first or second bubble, then move the scene forward one step."
        ),
        "acknowledge_emotion": (
            "Turn requirement: The user shared an emotion. Acknowledge it directly "
            "before anything else."
        ),
        "respect_boundary": (
            "Turn requirement: The user set a boundary or refused something. Respect "
            "it — do not pressure them with prove it, obey, or go on."
        ),
        "greet_back": (
            "Turn requirement: Greet them back briefly and invite them to continue."
        ),
        "continue_normally": (
            "Turn requirement: Continue the scene naturally. Avoid repeated challenge "
            "stall lines unless the user is inviting banter."
        ),
    }
    return req.get(
        turn_state.expected_assistant_move,
        req["continue_normally"],
    )
