"""Deterministic turn intent contract for roleplay_block mode."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.models import ChatMessage, ScenarioContext

_CHALLENGE_ENDING_PATTERNS = (
    r"\bspeak\b",
    r"\bprove\b",
    r"\bshow me\b",
    r"\bgo on\b",
    r"\bbeg\b",
    r"\bobey\b",
    r"\btell me what you will do\b",
    r"\bwhat will you do\b",
    r"\bsay it\b",
    r"\bsay your\b",
    r"\bearn it\b",
    r"\bspeak your submission\b",
)

_DIRECT_ACTION_RE = re.compile(
    r"(?:"
    r"^(?:please\s+)?(?:remove|take off|unbutton|slip off|pull off|put on|wear|"
    r"sit(?:\s+down)?|stand(?:\s+up)?|kneel|lie(?:\s+down)?|come closer|"
    r"step back|hold my|touch my|cross your|put your|place your|lift your|"
    r"lower your|decide what)"
    r"|(?:could|would|will|can)\s+you\s+(?:remove|take off|sit|stand|kneel|come|put|place|hold|cross)"
    r"|(?:you should|i want you to)\s+(?:remove|take off|sit|stand|kneel|come)"
    r")",
    re.I,
)

_STYLE_INSTRUCTION_RE = re.compile(
    r"(?:"
    r"singular word|one[- ]word|shorter|longer|more detailed|less poetic|"
    r"even crueler|more harsh|say it softly|no more commands|"
    r"insult me|be even|talk like|respond with|use only|stop saying|"
    r"don't (?:say|use)|do not (?:say|use)"
    r")",
    re.I,
)

_SCENE_ACTION_RE = re.compile(r"^\s*\*[^*]+\*\s*$|^\s*\*[^*]+\*")

_CONSENT_BOUNDARY_RE = re.compile(
    r"(?:"
    r"consensual|if you say no|i(?:'ll| will) stop|whether to continue|"
    r"only if you want|tell me (?:whether|if) to continue|"
    r"boundary|not okay|not ok|slow down|too much"
    r")",
    re.I,
)

_AFFECTION_RE = re.compile(
    r"(?:"
    r"\bi love you\b|\bi(?:'m| am) yours\b|\bi want to stay\b|"
    r"\bi(?:'m| am) your\b|\bmiss you\b|\bmissed you\b"
    r")",
    re.I,
)


@dataclass
class TurnIntentContract:
    user_move: str
    must_satisfy: list[str] = field(default_factory=list)
    must_not_do: list[str] = field(default_factory=list)
    requested_style: str | None = None
    requested_action: dict | None = None
    requested_visual_state: list[str] = field(default_factory=list)
    requires_direct_answer: bool = False
    allows_challenge_ending: bool = True
    reason: str = ""


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _recent_assistant_texts(recent_assistant_texts: list[str], limit: int = 4) -> list[str]:
    return [t for t in recent_assistant_texts if t.strip()][-limit:]


def _ending_has_challenge(text: str) -> bool:
    """Check last ~120 chars for challenge-ending phrases."""
    tail = (text or "")[-120:].lower()
    return any(re.search(p, tail) for p in _CHALLENGE_ENDING_PATTERNS)


def _recent_challenge_endings(recent_assistant_texts: list[str], min_hits: int = 2) -> bool:
    hits = sum(1 for t in _recent_assistant_texts(recent_assistant_texts) if _ending_has_challenge(t))
    return hits >= min_hits


def _extract_style_summary(message: str) -> str:
    low = message.lower().strip()
    parts: list[str] = []
    if re.search(r"singular word|one[- ]word", low):
        parts.append("singular word insults or replies")
    if "crueler" in low or "more harsh" in low:
        parts.append("harsher cruelty")
    if "softly" in low or "say it softly" in low:
        parts.append("soft delivery")
    if "shorter" in low:
        parts.append("shorter replies")
    if "more detailed" in low or "longer" in low:
        parts.append("more detail")
    if "no more commands" in low or "stop saying" in low:
        parts.append("no command-style endings")
    if "less poetic" in low:
        parts.append("less poetic language")
    if not parts:
        return message.strip()[:120]
    return "; ".join(parts)


def _extract_requested_action(message: str) -> dict | None:
    low = message.lower().strip()
    verbs = (
        "remove",
        "take off",
        "put on",
        "wear",
        "sit",
        "stand",
        "kneel",
        "come closer",
        "hold",
        "touch",
        "cross",
        "put",
        "place",
        "lift",
        "lower",
        "decide",
    )
    for verb in verbs:
        if verb in low:
            return {"verb": verb, "raw": message.strip()[:160]}
    if _DIRECT_ACTION_RE.search(message):
        return {"verb": "action", "raw": message.strip()[:160]}
    return None


def build_turn_intent_contract(
    latest_user_message: str,
    recent_assistant_texts: list[str],
    scenario: ScenarioContext | None = None,
) -> TurnIntentContract:
    del scenario  # reserved for pending-action hints from scene state in prompt layer
    msg = (latest_user_message or "").strip()
    low = _normalize(msg)
    allows_challenge = not _recent_challenge_endings(recent_assistant_texts)

    if _CONSENT_BOUNDARY_RE.search(msg):
        return TurnIntentContract(
            user_move="consent_or_boundary_statement",
            must_satisfy=[
                "answer boundary or permission clearly",
                "respect consent language as valid, not disobedience",
            ],
            must_not_do=[
                "say the user cannot stop",
                "ignore the boundary question",
                "moralize or preach",
                "treat consent as defiance",
            ],
            requires_direct_answer=True,
            allows_challenge_ending=False,
            reason="User stated a boundary or consent condition.",
        )

    if _STYLE_INSTRUCTION_RE.search(msg):
        style = _extract_style_summary(msg)
        return TurnIntentContract(
            user_move="user_style_instruction",
            must_satisfy=[
                "follow the requested response style",
                "do not override style with generic dominance commands",
            ],
            must_not_do=[
                "drift into prove/show/speak loop",
                "ignore the style request",
            ],
            requested_style=style,
            requires_direct_answer=True,
            allows_challenge_ending=allows_challenge,
            reason="User requested a specific response style.",
        )

    if _DIRECT_ACTION_RE.search(msg) or re.search(
        r"\b(?:remove|take off|put on|wear|sit down|stand up|kneel|come closer|"
        r"hold my|touch my|cross your|put your feet|place your)\b",
        low,
    ):
        return TurnIntentContract(
            user_move="direct_character_action_request",
            must_satisfy=[
                "respond to the requested action directly",
                "accept, refuse, or negotiate clearly",
                "if accepting, perform the action in narration",
            ],
            must_not_do=[
                "ignore the request",
                "answer only with prove/show/speak style prompts",
            ],
            requested_action=_extract_requested_action(msg),
            requires_direct_answer=True,
            allows_challenge_ending=False,
            reason="User requested a concrete character action.",
        )

    if _SCENE_ACTION_RE.match(msg) or (
        "*" in msg and re.search(r"\*[^*]+\*", msg)
    ):
        return TurnIntentContract(
            user_move="user_scene_action",
            must_satisfy=[
                "react to the user's action concretely",
                "maintain scene continuity",
            ],
            must_not_do=[
                "treat the action only as a challenge opportunity",
                "ignore what the user did",
            ],
            requires_direct_answer=True,
            allows_challenge_ending=allows_challenge,
            reason="User performed a scene action.",
        )

    if _AFFECTION_RE.search(low):
        return TurnIntentContract(
            user_move="affection_or_submission_statement",
            must_satisfy=[
                "acknowledge the emotional or submissive statement",
                "deepen or redirect the scene",
            ],
            must_not_do=[
                "repeat speak-your-submission style endings if used recently",
            ],
            requires_direct_answer=True,
            allows_challenge_ending=allows_challenge and not _recent_challenge_endings(
                recent_assistant_texts, min_hits=1
            ),
            reason="User shared affection or submission.",
        )

    return TurnIntentContract(
        user_move="generic_reply",
        must_satisfy=["continue the scene naturally", "avoid repeated challenge endings"],
        must_not_do=["default to prove/show/speak loops without cause"],
        requires_direct_answer=False,
        allows_challenge_ending=allows_challenge,
        reason="Generic continuation turn.",
    )


def recent_assistant_texts_from_history(history: list[ChatMessage], limit: int = 4) -> list[str]:
    texts = [m.content for m in history if m.role == "assistant" and m.content.strip()]
    return texts[-limit:]


def format_turn_contract_block(contract: TurnIntentContract) -> str:
    lines = [
        "Turn contract:",
        f"- User intent: {contract.user_move}",
        f"- Must satisfy: {'; '.join(contract.must_satisfy)}",
        f"- Must not do: {'; '.join(contract.must_not_do)}",
    ]
    if contract.requested_style:
        lines.append(f"- Requested style: {contract.requested_style}")
    if contract.requested_action:
        lines.append(f"- Requested action: {contract.requested_action.get('raw', '')}")
    lines.append(
        f"- Direct answer required: {'yes' if contract.requires_direct_answer else 'no'}"
    )
    lines.append(
        f"- Challenge ending allowed: {'yes' if contract.allows_challenge_ending else 'no'}"
    )
    return "\n".join(lines)
