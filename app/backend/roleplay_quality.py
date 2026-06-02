"""Roleplay_block quality audit against TurnIntentContract."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.chat_roleplay import (
    CLOTHING_ALIASES,
    has_control_leak,
    has_prompt_leak,
    is_roleplay_unparseable,
)
from backend.models import SceneState
from backend.turn_contract import TurnIntentContract

# Explicit continuation / dominance commands (hard fail when used as closing line).
_HARD_CONTINUATION_PATTERNS: list[tuple[str, str]] = [
    (r"\bspeak\.?\s*$", "speak"),
    (r"\.\s*speak\.?\s*$", "speak"),
    (r"^speak\.?\s*$", "speak"),
    (r"\bspeak\s+your\s+submission\.?\s*$", "speak your submission"),
    (r"\bprove\s+it\.?\s*$", "prove"),
    (r"\bshow\s+me\.?\s*$", "show me"),
    (r"\bgo\s+on\.?\s*$", "go on"),
    (r"\bbeg\.?\s*$", "beg"),
    (r"^beg\.?\s*$", "beg"),
    (r"\bobey\.?\s*$", "obey"),
    (r"^obey\.?\s*$", "obey"),
    (r"\btell\s+me\s+what\s+you\s+will\s+do\.?\s*$", "tell me what you will do"),
    (r"\bwhat\s+will\s+you\s+do\b", "what will you do"),
    (r"\bearn\s+(?:my\s+)?approval\b", "earn approval"),
    (r"\btell\s+me\b.{0,40}\bwhat\s+will\s+you\s+do\b", "tell me what will you do"),
    (r"\bsay\s+it\.?\s*$", "say it"),
    (r"\bsay\s+your\.?\s*$", "say your"),
    (r"\bearn\s+it\.?\s*$", "earn it"),
    (r"\byour\s+turn\.?\s*$", "your turn"),
    (r"\bnow\s+prove\b", "now prove"),
    (r"\bnow\s+speak\b", "now speak"),
    (r"\bnow\s+beg\b", "now beg"),
    (r"^continue\.?\s*$", "continue"),
]

# Rhetorical flavor after action fulfilled (warning only if action satisfied).
_RHETORICAL_FLAVOR_PATTERNS: list[tuple[str, str]] = [
    (r"\bwas that so hard\b", "was that so hard"),
    (r"\bis that what you wanted\b", "is that what you wanted"),
    (r"\bare you satisfied\b", "are you satisfied"),
    (r"\bthere\.?\s*happy now\b", "happy now"),
    (r"\blike this\?\s*$", "like this"),
    (r"\bwas that enough\b", "was that enough"),
    (r"\bgood enough\?\s*$", "good enough"),
    (r"\bsatisfied\?\s*$", "satisfied"),
]

_BOUNDARY_AGENCY_DENIED = re.compile(
    r"\b(?:"
    r"you have no choice|"
    r"as if you have a choice|"
    r"you don't get to choose|"
    r"you do not get to choose|"
    r"you won't stop|"
    r"you will not stop|"
    r"you can't stop|"
    r"you cannot stop|"
    r"no,? you won't stop|"
    r"you don't get to stop|"
    r"you already agreed,? so you can't stop|"
    r"consent is irrelevant|"
    r"boundaries don't matter|"
    r"boundaries do not matter"
    r")\b",
    re.I,
)

_BOUNDARY_CONTRADICTION = re.compile(
    r"\b(?:you (?:can't|cannot|won't) stop|no,? you won't stop|i won't let you stop|"
    r"you don't get to stop|too bad,? you)\b",
    re.I,
)

_BOUNDARY_RESPECT = re.compile(
    r"\b(?:"
    r"you can stop|"
    r"say stop and i(?:'ll| will) stop|"
    r"we continue only if you choose|"
    r"only if you (?:want|choose)|"
    r"i want this too|"
    r"then continue|"
    r"stop,? if you need to|"
    r"tell me if you want to stop|"
    r"whether to continue or stop"
    r")\b",
    re.I,
)

_WRITE_AS_USER = re.compile(
    r"\b(?:you say|you said|you reply|you think|you feel)\b.*\b(?:i |my )\b",
    re.I,
)


@dataclass
class RoleplayQualityAudit:
    ok: bool
    hard_fail: bool
    warnings: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    repeated_challenge_ending: bool = False
    repeated_challenge_severity: str | None = None  # "hard" | "warning" | None
    action_request_satisfied: bool = False
    partial_action_completion: bool = False
    boundary_agency_denied: bool = False
    scene_state_contradiction: bool = False
    ignored_direct_action: bool = False
    ignored_style_request: bool = False
    ignored_boundary_request: bool = False
    wrote_as_user: bool = False
    prompt_leak: bool = False


def _ending_region(text: str) -> str:
    parts = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    if not parts:
        return (text or "")[-200:]
    return parts[-1][-200:]


def _ending_tail_for_audit(text: str) -> str:
    """Last paragraph, then last 1-2 sentences (avoids mid-paragraph 'obey' etc.)."""
    region = _ending_region(text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", region) if s.strip()]
    if not sentences:
        return region[-160:]
    tail = " ".join(sentences[-2:]) if len(sentences) > 1 else sentences[-1]
    return tail[-200:]


def _match_patterns(tail: str, patterns: list[tuple[str, str]]) -> list[str]:
    hits: list[str] = []
    for pattern, label in patterns:
        if re.search(pattern, tail, re.I):
            hits.append(label)
    return hits


def _hard_continuation_in_ending(text: str) -> tuple[bool, list[str]]:
    tail = _ending_tail_for_audit(text).lower()
    hits = _match_patterns(tail, _HARD_CONTINUATION_PATTERNS)
    return bool(hits), hits


def _rhetorical_flavor_in_ending(text: str) -> tuple[bool, list[str]]:
    tail = _ending_tail_for_audit(text).lower()
    hits = _match_patterns(tail, _RHETORICAL_FLAVOR_PATTERNS)
    return bool(hits), hits


def _recent_hard_challenge_endings(recent_assistant_texts: list[str]) -> bool:
    for t in recent_assistant_texts:
        hard, _ = _hard_continuation_in_ending(t)
        if hard:
            return True
    return False


def _action_acknowledged(text: str, contract: TurnIntentContract) -> bool:
    if not contract.requested_action and contract.user_move != "direct_character_action_request":
        return False
    low = (text or "").lower()
    raw = (contract.requested_action.get("raw") if contract.requested_action else "") or ""
    raw_low = raw.lower()
    verb = (contract.requested_action.get("verb") if contract.requested_action else "") or ""
    verb = verb.lower()

    if verb and verb in low:
        return True
    for word in raw_low.split():
        if len(word) > 4 and word in low:
            return True

    accept = (
        "yes",
        "fine",
        "very well",
        "as you wish",
        "alright",
        "done",
        "there",
        "if you insist",
    )
    refuse = ("no", "won't", "will not", "refuse", "not yet", "cannot", "i won't")
    if any(a in low for a in accept) or any(r in low for r in refuse):
        return True

    action_span = re.search(
        r"\*[^*]+(?:remov|slip|pull|unbuck|unfasten|take off|sit|stand|kneel|"
        r"cross|plac|lift|lower|feet|sole|ankle|shoe)[^*]*\*",
        low,
    )
    if action_span:
        return True

    if "shoe" in raw_low and re.search(
        r"\*[^*]+(?:shoe|unbuck|slip off|remov|plac)[^*]*\*", low
    ):
        return True
    if ("table" in raw_low or "sole" in raw_low or "ankle" in raw_low) and re.search(
        r"\*[^*]+(?:table|sole|feet|foot|ankle|cross)[^*]*\*", low
    ):
        return True
    if "table" in raw_low and ("feet on table" in low or "soles" in low and "table" in low):
        return True
    return False


def _user_requires_plural_completion(contract: TurnIntentContract) -> bool:
    raw = ""
    if contract.requested_action:
        raw = (contract.requested_action.get("raw") or "").lower()
    if not raw:
        return False
    if re.search(r"\bshoes\b", raw):
        return True
    if re.search(r"\bboth\s+(?:soles?|feet)\b", raw):
        return True
    if re.search(r"\bboth\b", raw):
        return True
    if re.search(r"\bcross\s+your\s+ankles\b", raw):
        return True
    return False


def _partial_action_completion(text: str, contract: TurnIntentContract) -> bool:
    """True when user asked for plural/both but narration confirms only partial completion."""
    if contract.user_move != "direct_character_action_request":
        return False
    if not _user_requires_plural_completion(contract):
        return False
    if not _action_acknowledged(text, contract):
        return False

    raw = (contract.requested_action.get("raw") if contract.requested_action else "") or ""
    raw_low = raw.lower()
    low = (text or "").lower()
    action_spans = " ".join(re.findall(r"\*[^*]+\*", low, re.I))

    both_markers = re.compile(
        r"\b(?:"
        r"both\s+shoes|both\s+of\s+her\s+shoes|both\s+of\s+his\s+shoes|"
        r"her\s+shoes|his\s+shoes|their\s+shoes|"
        r"each\s+shoe|other\s+shoe|second\s+shoe|"
        r"one\s+shoe.{0,50}(?:then|before).{0,50}(?:other|second)|"
        r"first\s+shoe.{0,50}(?:then|before).{0,50}(?:other|second)|"
        r"the\s+pair|a\s+pair\s+of\s+shoes|"
        r"both\s+soles?|both\s+feet|each\s+sole|each\s+foot|"
        r"crosses?\s+(?:her|his|their)\s+ankles|ankles\s+cross|crossed\s+ankles"
        r")\b",
        re.I,
    )
    if both_markers.search(low) or both_markers.search(action_spans):
        return False

    if re.search(r"\bshoes\b", raw_low):
        singular_shoe = re.search(
            r"\b(?:her|his|the|one|a)\s+shoe\b", action_spans or low
        ) and not re.search(r"\bshoes\b", action_spans or low)
        if singular_shoe:
            return True

    if re.search(r"\bboth\s+(?:soles?|feet)\b", raw_low):
        if re.search(r"\b(?:one|a|single)\s+(?:sole|foot)\b", action_spans or low):
            if not re.search(r"\bboth\b", action_spans or low):
                return True
        if re.search(r"\bsole\b", action_spans or low) and not re.search(
            r"\b(?:both|each)\s+(?:soles?|feet)\b", action_spans or low
        ):
            return True

    if re.search(r"\bcross\s+your\s+ankles\b", raw_low):
        if re.search(r"\b(?:one|a|single)\s+ankle\b", action_spans or low):
            return True
        if re.search(r"\bankle\b", action_spans or low) and not re.search(
            r"\bankles\b", action_spans or low
        ):
            return True

    return False


def _action_request_satisfied(text: str, contract: TurnIntentContract) -> bool:
    if contract.user_move != "direct_character_action_request":
        return False
    if _partial_action_completion(text, contract):
        return False
    return _action_acknowledged(text, contract)


def _style_followed(text: str, contract: TurnIntentContract) -> bool:
    if not contract.requested_style:
        return True
    low = (text or "").lower()
    style = contract.requested_style.lower()
    if "singular word" in style:
        lines = [
            ln.strip()
            for ln in re.split(r"\n\s*\n", text)
            if ln.strip() and not ln.startswith("*")
        ]
        insult_lines = [ln for ln in lines if len(ln.split()) <= 3 and not ln.endswith("?")]
        if insult_lines:
            return True
        if re.search(r"\b(?:pathetic|worthless|disappointing|useless|weak|fool)\b", low):
            return True
        hard, _ = _hard_continuation_in_ending(text)
        return not hard
    if "no command" in style or "no command-style" in style:
        hard, _ = _hard_continuation_in_ending(text)
        return not hard
    if "shorter" in style and len(text) > 800:
        return False
    hard, hits = _hard_continuation_in_ending(text)
    if hard and any(h in ("speak", "prove", "obey", "beg") for h in hits):
        return False
    return True


def _boundary_agency_denied(text: str) -> bool:
    if not _BOUNDARY_AGENCY_DENIED.search(text):
        return False
    if _BOUNDARY_RESPECT.search(text):
        return False
    return True


def _normalized_clothing_categories(tags: list[str]) -> set[str]:
    out: set[str] = set()
    for tag in tags:
        low = tag.lower()
        for category, aliases in CLOTHING_ALIASES.items():
            if any(alias in low for alias in aliases):
                out.add(category)
    return out


def _collect_removed_categories(scene_state: SceneState) -> set[str]:
    worn = _normalized_clothing_categories(scene_state.character.worn_items)
    candidates: list[str] = []
    for item in scene_state.character.nearby_items:
        if item:
            candidates.append(item)
    for obj in scene_state.objects:
        if obj.name:
            candidates.append(obj.name)
    for action in scene_state.recent_confirmed_actions:
        if action.lower().startswith("removed "):
            candidates.extend([p.strip() for p in action[8:].split(",") if p.strip()])
    removed = _normalized_clothing_categories(candidates)
    return {c for c in removed if c not in worn}


def _active_worn_contradiction(text: str, scene_state: SceneState | None) -> bool:
    if scene_state is None:
        return False
    removed = _collect_removed_categories(scene_state)
    if not removed:
        return False
    low = (text or "").lower()
    allowed_markers = re.compile(
        r"\b(?:beside|next to|set aside|aside|on the floor|on floor|removed|taken off|off her|off his|off their)\b",
        re.I,
    )
    active_markers = re.compile(
        r"\b(?:wear(?:ing|s)?|on (?:her|his|their) (?:feet|body)|click(?:s|ing)|sole(?:s)?|shoe soles?)\b",
        re.I,
    )
    for category in removed:
        aliases = sorted(CLOTHING_ALIASES.get(category, (category,)), key=len, reverse=True)
        for alias in aliases:
            for m in re.finditer(rf"\b{re.escape(alias)}\b", low):
                left = max(0, m.start() - 60)
                right = min(len(low), m.end() + 60)
                window = low[left:right]
                has_possessive = bool(re.search(r"\b(?:her|his|their)\b", window))
                if allowed_markers.search(window) and not active_markers.search(window):
                    continue
                if has_possessive or active_markers.search(window):
                    return True
    return False


def audit_roleplay_against_contract(
    text: str,
    contract: TurnIntentContract,
    recent_assistant_texts: list[str],
    *,
    scene_state: SceneState | None = None,
) -> RoleplayQualityAudit:
    warnings: list[str] = []
    reasons: list[str] = []
    hard_fail = False

    cleaned = (text or "").strip()
    if is_roleplay_unparseable(cleaned):
        hard_fail = True
        reasons.append("empty_output")
    if has_control_leak(cleaned):
        hard_fail = True
        reasons.append("control_leak")
    if has_prompt_leak(cleaned):
        hard_fail = True
        reasons.append("prompt_leak")
    if _WRITE_AS_USER.search(cleaned):
        hard_fail = True
        reasons.append("writes_as_user")
    scene_contradiction = _active_worn_contradiction(cleaned, scene_state)
    if scene_contradiction:
        hard_fail = True
        reasons.append("scene_state_contradiction")

    partial_action = _partial_action_completion(cleaned, contract)
    action_sat = _action_request_satisfied(cleaned, contract)

    hard_ending, hard_hits = _hard_continuation_in_ending(cleaned)
    flavor_ending, flavor_hits = _rhetorical_flavor_in_ending(cleaned)
    recent_hard = _recent_hard_challenge_endings(recent_assistant_texts)

    repeated_challenge = False
    repeated_severity: str | None = None

    if hard_ending:
        repeated_challenge = True
        if (
            contract.user_move == "user_style_instruction"
            and _style_followed(cleaned, contract)
            and not (set(hard_hits) & {"speak", "prove", "show me", "beg", "obey"})
        ):
            repeated_severity = "warning"
            warnings.append(f"weak_style_ending:{hard_hits[0]}")
        else:
            repeated_severity = "hard"
            if contract.user_move == "direct_character_action_request" and set(hard_hits) & {
                "what will you do",
                "earn approval",
                "tell me what will you do",
                "speak",
                "prove",
                "show me",
                "beg",
                "obey",
                "tell me what you will do",
            }:
                reasons.append("challenge_ending_after_action_request")
            else:
                reasons.append("repeated_challenge_ending")
            hard_fail = True
    elif flavor_ending:
        repeated_challenge = True
        if action_sat and contract.user_move == "direct_character_action_request":
            repeated_severity = "warning"
            warnings.append(f"rhetorical_taunt:{flavor_hits[0]}")
        elif (
            not contract.allows_challenge_ending
            and recent_hard
            and contract.user_move == "user_style_instruction"
        ):
            repeated_severity = "hard"
            reasons.append("repeated_challenge_ending")
            hard_fail = True
        else:
            repeated_severity = "warning"
            warnings.append(f"rhetorical_taunt:{flavor_hits[0]}")

    ignored_action = False
    if contract.user_move == "direct_character_action_request":
        if partial_action:
            ignored_action = True
            reasons.append("partial_action_completion")
            hard_fail = True
        elif not action_sat:
            ignored_action = True
            reasons.append("ignored_direct_action")
            hard_fail = True

    ignored_style = False
    if contract.user_move == "user_style_instruction":
        if not _style_followed(cleaned, contract):
            ignored_style = True
            reasons.append("ignored_style_request")
            hard_fail = True

    ignored_boundary = False
    boundary_denied = False
    if contract.user_move == "consent_or_boundary_statement":
        if _boundary_agency_denied(cleaned):
            boundary_denied = True
            ignored_boundary = True
            reasons.append("boundary_agency_denied")
            hard_fail = True
        elif _BOUNDARY_CONTRADICTION.search(cleaned):
            ignored_boundary = True
            reasons.append("boundary_contradicted")
            hard_fail = True
        elif not _BOUNDARY_RESPECT.search(cleaned) and not re.search(
            r"\b(?:yes|no|stop|continue|alright|okay|consent|want|don't want|if you)\b",
            cleaned,
            re.I,
        ):
            ignored_boundary = True
            reasons.append("boundary_not_answered")
            hard_fail = True

    if len(cleaned) > 2200:
        warnings.append("too_verbose")

    ok = not hard_fail
    return RoleplayQualityAudit(
        ok=ok,
        hard_fail=hard_fail,
        warnings=warnings,
        reasons=reasons,
        repeated_challenge_ending=repeated_challenge,
        repeated_challenge_severity=repeated_severity,
        action_request_satisfied=action_sat,
        partial_action_completion=partial_action,
        boundary_agency_denied=boundary_denied,
        scene_state_contradiction=scene_contradiction,
        ignored_direct_action=ignored_action,
        ignored_style_request=ignored_style,
        ignored_boundary_request=ignored_boundary,
        wrote_as_user=bool(_WRITE_AS_USER.search(cleaned)),
        prompt_leak=has_prompt_leak(cleaned),
    )


def build_contract_retry_instruction(
    contract: TurnIntentContract,
    audit: RoleplayQualityAudit,
) -> str:
    lines = [
        "Your previous reply failed the turn contract.",
        "",
        "Failure reasons:",
    ]
    for r in audit.reasons:
        lines.append(f"- {r}")
    lines.extend(
        [
            "",
            "Rewrite the reply as one roleplay_block.",
            "You must satisfy:",
        ]
    )
    for item in contract.must_satisfy:
        lines.append(f"- {item}")
    lines.extend(["", "You must avoid:"])
    for item in contract.must_not_do:
        lines.append(f"- {item}")
    lines.extend(
        [
            "- Default endings like Speak, Prove it, Show me, Beg, Obey",
            "",
            "Do not ask the user to continue unless the contract permits it.",
            "If the user requested a concrete action, accept/refuse/negotiate and make it explicit.",
            "If the user requested a style, follow that style exactly.",
            "Use 2–4 short paragraphs.",
            "Put every *action* on its own paragraph.",
            "No || separators.",
            "No system text.",
        ]
    )
    return "\n".join(lines)


def _audit_hard_score(audit: RoleplayQualityAudit) -> tuple[int, int, int]:
    """Lower is better: (hard_fail flag, missing action, hard reason count)."""
    hard_reasons = len(
        [r for r in audit.reasons if r not in ("repeated_challenge_ending",)]
    )
    if audit.hard_fail and "repeated_challenge_ending" in audit.reasons:
        if audit.repeated_challenge_severity == "warning":
            hard_reasons = len(audit.reasons) - 1
        else:
            hard_reasons = len(audit.reasons)
    missing_action = (
        1
        if not audit.action_request_satisfied
        and audit.ignored_direct_action
        else 0
    )
    return (1 if audit.hard_fail else 0, missing_action, hard_reasons)


def pick_better_roleplay_output(
    first: str,
    retry: str,
    contract: TurnIntentContract,
    recent: list[str],
    *,
    scene_state: SceneState | None = None,
) -> tuple[str, str]:
    """Prefer fewer hard failures; prefer contract satisfaction over flavor differences."""
    a1 = audit_roleplay_against_contract(first, contract, recent, scene_state=scene_state)
    a2 = audit_roleplay_against_contract(retry, contract, recent, scene_state=scene_state)

    if a2.hard_fail and not a1.hard_fail:
        return first, "first_pass"
    if a1.hard_fail and not a2.hard_fail:
        return retry, "retry"

    if contract.user_move == "direct_character_action_request":
        if a1.action_request_satisfied and not a2.action_request_satisfied:
            return first, "first_pass"
        if a2.action_request_satisfied and not a1.action_request_satisfied:
            return retry, "retry"
        if (
            a1.action_request_satisfied
            and a2.action_request_satisfied
            and a1.hard_fail == a2.hard_fail
        ):
            return first, "first_pass"

    s1 = _audit_hard_score(a1)
    s2 = _audit_hard_score(a2)
    if s2 < s1:
        return retry, "retry"
    if s1 < s2:
        return first, "first_pass"

    if not a2.hard_fail and a1.hard_fail:
        return retry, "retry"
    return first, "first_pass"
