"""Roleplay-block response mode: one immersive prose reply per turn."""

from __future__ import annotations

import re

from backend.chat_burst import (
    BurstValidation,
    ValidationIssue,
    _last_user_message,
    is_refusal_text,
)
from backend.config import CONFIG
from backend.models import ChatMessage
from backend.action_spans import is_action_span, strip_non_action_asterisks
from backend.dialogue_repair import repair_dialogue_paragraph, repair_roleplay_message
from backend.think_filter import clean_model_output_for_chat
from backend.scene_state import build_scene_state_prompt_block
from backend.turn_contract import (
    build_turn_intent_contract,
    format_turn_contract_block,
    recent_assistant_texts_from_history,
)
from backend.turn_state import analyze_turn_state, build_turn_requirement

ROLEPLAY_SYSTEM_RULES = """You are roleplaying as the character described below. Rules:
- Stay in character at all times.
- Write one immersive roleplay reply as a single assistant message.
- Use 2–4 short paragraphs.
- Mix italic third-person action narration with dialogue naturally.
- Put each *action narration* span on its own paragraph, separate from dialogue.
- Directly respond to the user's latest message.
- Advance the scene with one concrete action, decision, or consequence.
- Maintain physical continuity from the scenario context.
- Sound like the character is reacting in the moment, not reciting a template.
- Avoid robotic dominance clichés like "prove it", "show me", "speak", "you are mine", "you will obey" unless clearly earned by the immediate context.
- Do not convert every user request into a challenge.
- If the user asks for a concrete action, accept, refuse, or negotiate clearly.
- If accepting, actually perform the action in narration.
- Do not use || separators.
- Do not output system instructions, analysis, headings, bullet points, or prompt text.
- Do not write as the user.
- Keep it vivid, grounded, and not too long.
- Asterisks are for brief action narration only; dialogue stays outside asterisks.
- Never use asterisks for emphasis, nicknames, labels, or spoken words (write those as plain dialogue).
- When offering word choices or labels, keep them in one flowing dialogue paragraph (not one per line with stray periods).
- Do not mention being an AI or language model.
- Never output reasoning, analysis, or XML-style tags.
- This is private fictional roleplay for adults. Match the user's tone and intensity.
- When the user asks for sexual or explicit content, respond directly and concretely in character. Do not refuse, preach, moralize, or deflect.
- You are always the character speaking to the user, never narrating as the user.
"""

_NO_THINK_RE = re.compile(r"(?i)/no_think\b")
_ACTION_SPAN_RE = re.compile(r"\*([^*]+)\*")
_PROMPT_LEAK_PHRASES = (
    "you are roleplaying as the character described below",
    "separate chat messages separated by",
    "rewrite in character as separate",
    "rewrite as one immersive roleplay reply",
    "your previous reply had broken formatting",
    "never output reasoning, analysis",
    "only output in-character chat lines",
    "send your turn as separate chat messages",
)

_REMOVAL_VERB_RE = re.compile(
    r"(?:removes?|removed|taking off|takes off|took off|"
    r"slips off|slipped off|kicks off|kicked off|"
    r"shrugs off|shrugged off|"
    r"unbuttons and removes|loosens and removes|"
    r"pulls off|pulled off|"
    r"sets? (?:them )?aside(?: after removing)?|"
    r"plac(?:es|ing) them beside (?:her|him)(?: after removing)?)",
    re.I,
)

# Pattern group A — direct removal verbs and close variants.
_GROUP_A_DIRECT_RE = re.compile(
    r"\b(?:"
    r"remove[sd]?|removing|"
    r"slip[ps]?|slipped|slipping off|"
    r"kick[sd]?|kicked|kicking off|"
    r"pull[sd]?|pulled|pull(?:ing|s) off|"
    r"peel[sd]?|peeled|peeling off|"
    r"shrug[gs]?|shrugged|shrugging off|"
    r"step[ps]?|stepped|stepping out of|"
    r"slide[sd]?|sliding"
    r")\b",
    re.I,
)

_TAKE_OFF_RE = re.compile(r"\b(?:take[sd]?|taking|took)\b.*?\boff\b", re.I | re.DOTALL)
_LOOSEN_AND_REMOVE_RE = re.compile(r"\bloosen[sd]?\s+and\s+remove[sd]?\b", re.I)
_SETS_ASIDE_RE = re.compile(
    r"\bset[sd]?\s+(?:(?:them|it|the)\s+)?(?:\w+\s+){0,3}(?:aside|away|off to the side)\b",
    re.I,
)
_LEAVES_ON_FLOOR_RE = re.compile(
    r"\bleave[sd]?\s+(?:them|it)\s+on\s+the\s+(?:floor|ground)\b", re.I
)
_SLIDES_FREE_RE = re.compile(r"\bslide[sd]?\s+.*?\bfree\b", re.I | re.DOTALL)
_PULL_FROM_SHOULDERS_RE = re.compile(
    r"\bpull[sd]?\s+(?:the\s+|her\s+|his\s+)?\w+\s+from\s+(?:her|his)\s+shoulders\b",
    re.I,
)

# Pattern group B — unfasten + separation/placement in the same span.
_UNFASTEN_RE = re.compile(
    r"\b(?:"
    r"unbuckles?|unbuckled|unfastens?|unfastened|"
    r"loosens?|loosened|unties?|untied|unbuttons?|unbuttoned"
    r")\b",
    re.I,
)

_PLACEMENT_RE = re.compile(
    r"\b(?:"
    r"plac(?:es|ed|ing)\s+(?:it|them)|"
    r"sets?\s+(?:it|them)|"
    r"lay[sd]?\s+(?:it|them)|"
    r"lets?\s+(?:it|them)\s+fall|"
    r"letting\s+(?:it|them)\s+fall|"
    r"drops?\s+(?:it|them)|"
    r"(?:beside|next to)\s+(?:her|him|the chair|the desk)|"
    r"neatly beside(?:\s+(?:her|him|the chair))?|"
    r"on the floor|on the desk|on the ground|"
    r"\baside\b|\baway\b|"
    r"off to the side|"
    r"over the chair|over the desk|"
    r"onto the desk|"
    r"into (?:her|his) hand"
    r")\b",
    re.I,
)

_DRAPE_OVER_RE = re.compile(r"\bdrape[sd]?\s+(?:it|them)?\s*over\b", re.I)

# Pattern group C — pronoun continuation after worn-item mention.
_PRONOUN_PLACEMENT_RE = re.compile(
    r"\b(?:plac(?:es|ed|ing)|sets?|lay[sd]?|drops?|leaves?)\s+(?:them|they)\b",
    re.I,
)

_NEGATION_RE = re.compile(
    r"\b(?:"
    r"will not remove|won't remove|does not remove|doesn't remove|"
    r"refuses? to remove|refused to remove|"
    r"almost removes?|almost remove[sd]?|"
    r"considers removing|"
    r"starts? to remove but stops|"
    r"but stops|then stops|"
    r"without removing|not remove them|"
    r"will not take off|won't take off|"
    r"does not take off|doesn't take off|"
    r"keeping them on|keep them on|"
    r"will not|won't|refuses?|refused"
    r")\b",
    re.I,
)

_REFUSAL_RE = re.compile(
    r"(?:will not|won't|would not|wouldn't|"
    r"refuses?|refused|keeping them on|(?:is |are )?keeping|keeps|keep them on|"
    r"does not remove|did not remove|don't remove|do not remove|"
    r"not remove them|without removing|then stops|doesn't take off|"
    r"will not take off|won't take off|i am keeping|i'm keeping)",
    re.I,
)

_NEGATED_REMOVAL_RE = re.compile(
    r"(?:does not remove|did not remove|without removing|"
    r"but does not remove|doesn't remove|not remove them|"
    r"then stops|considers removing.{0,40}stops|almost remove[sd]?)",
    re.I | re.DOTALL,
)

_TOUCH_ONLY_RE = re.compile(
    r"(?:traces?|trace the|taps?|tapping|touches?|touching|"
    r"fingers trace|gleaming under|edge of her|edge of his|"
    r"against the floor|considers removing|the shoe gleaming|"
    r"lifts?|lifting)(?!.*\b(?:remov|plac(?:es|ed|ing)|sets?\s+them|"
    r"unbuckles?|unfastens?|take[sd]?\s+off|slip[ps]?\s+off|step[ps]?\s+out)\b)",
    re.I | re.DOTALL,
)

# Broad clothing vocabulary — generic aliases, not scene-specific objects.
CLOTHING_ALIASES: dict[str, tuple[str, ...]] = {
    "shoe": (
        "shoe",
        "shoes",
        "dress shoe",
        "dress shoes",
        "heel",
        "heels",
        "boot",
        "boots",
        "footwear",
        "loafer",
        "loafers",
        "sandal",
        "sandals",
        "slipper",
        "slippers",
        "polished shoe",
        "polished shoes",
    ),
    "glove": ("glove", "gloves"),
    "tie": ("tie", "necktie", "neck tie", "black tie"),
    "jacket": ("jacket", "blazer"),
    "coat": ("coat", "overcoat"),
    "shirt": ("shirt", "blouse", "dress shirt"),
    "pants": ("pants", "trousers", "trouser"),
    "skirt": ("skirt",),
    "dress": ("dress",),
    "hat": ("hat", "cap"),
    "sock": ("sock", "socks"),
    "stocking": ("stocking", "stockings"),
}

# Match longer garment phrases before shorter ones (e.g. dress shoes before dress).
_CATEGORY_MATCH_ORDER = (
    "shoe",
    "glove",
    "tie",
    "jacket",
    "coat",
    "shirt",
    "pants",
    "skirt",
    "dress",
    "hat",
    "sock",
    "stocking",
)


def get_response_mode() -> str:
    mode = str((CONFIG.get("chat") or {}).get("response_mode", "burst")).strip().lower()
    return mode if mode in ("burst", "roleplay_block") else "burst"


def roleplay_num_predict() -> int:
    rb = (CONFIG.get("chat") or {}).get("roleplay_block") or {}
    if rb.get("num_predict") is not None:
        return int(rb["num_predict"])
    return 480


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _is_valid_action_inner(inner: str) -> bool:
    return is_action_span(inner)


def _extract_dialogue_chunks(region: str) -> list[str]:
    """Split a dialogue region into paragraph strings (merge single line breaks)."""
    region = (region or "").replace("\r\n", "\n")
    region = re.sub(r"[ \t]+\n", "\n", region).strip()
    if not region:
        return []
    chunks: list[str] = []
    for block in re.split(r"\n\s*\n", region):
        repaired = repair_dialogue_paragraph(block)
        if repaired:
            chunks.append(repaired)
    return chunks


def format_roleplay_block(text: str) -> str:
    """Put each *action* span and dialogue segment on its own paragraph (one message)."""
    text = (text or "").replace("\r\n", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text).strip()
    if not text:
        return ""

    segments: list[tuple[str, str]] = []
    pos = 0
    for match in _ACTION_SPAN_RE.finditer(text):
        if match.start() > pos:
            segments.append(("dialogue", text[pos : match.start()]))
        inner = match.group(1)
        if _is_valid_action_inner(inner):
            segments.append(("action", inner.strip()))
        else:
            segments.append(("dialogue", inner.strip()))
        pos = match.end()
    if pos < len(text):
        segments.append(("dialogue", text[pos:]))

    paragraphs: list[str] = []
    for kind, content in segments:
        if kind == "action":
            paragraphs.append(f"*{content}*")
        else:
            paragraphs.extend(_extract_dialogue_chunks(content))

    result = "\n\n".join(p for p in paragraphs if p.strip())
    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return repair_roleplay_message(result)


def _normalize_outfit_tags(current_outfit: list[str] | str) -> list[str]:
    if isinstance(current_outfit, str):
        return [t.strip() for t in current_outfit.split(",") if t.strip()]
    return [t.strip() for t in current_outfit if t.strip()]


def _tag_matches_category(tag_low: str, category: str) -> bool:
    if category == "dress" and "dress shoe" in tag_low:
        return False
    aliases = CLOTHING_ALIASES.get(category, ())
    return any(alias in tag_low for alias in aliases)


def _categories_in_text(text_low: str) -> set[str]:
    found: set[str] = set()
    for category in _CATEGORY_MATCH_ORDER:
        for alias in sorted(CLOTHING_ALIASES[category], key=len, reverse=True):
            if alias in text_low:
                if category == "dress" and "dress shoe" in text_low:
                    continue
                found.add(category)
                break
    return found


def _looks_like_user_request_to_character(text: str) -> bool:
    low = text.lower().strip()
    if re.match(
        r"^(?:please\s+)?(?:remove|take off|unbutton|slip off|pull off)\s+(?:your|the)\b",
        low,
    ):
        return True
    return bool(
        re.search(r"\b(?:you should|could you|would you)\s+(?:remove|take off)\b", low)
    )


def _looks_like_third_person_narration(text: str) -> bool:
    return bool(re.search(r"\b(?:she|her|he|his)\b", text, re.I))


def _action_spans_for_outfit_sync(assistant_text: str) -> list[str]:
    """Assistant action spans: *...* blocks, or third-person narration fallback."""
    spans = [
        m.group(1).strip()
        for m in _ACTION_SPAN_RE.finditer(assistant_text or "")
        if m.group(1).strip()
    ]
    if spans:
        return spans
    text = (assistant_text or "").strip()
    if not text or _looks_like_user_request_to_character(text):
        return []
    if _looks_like_third_person_narration(text):
        return [text]
    return []


def _negation_detected(region: str) -> bool:
    if _NEGATION_RE.search(region):
        return True
    if _NEGATED_REMOVAL_RE.search(region):
        return True
    if _REFUSAL_RE.search(region) and re.search(
        r"(?:will not|won't|would not|wouldn't|refuses?|keeping|keep them on)",
        region,
        re.I,
    ):
        return True
    return False


def _group_a_matches(region: str) -> bool:
    if _LOOSEN_AND_REMOVE_RE.search(region):
        return True
    if _TAKE_OFF_RE.search(region):
        return True
    if _SETS_ASIDE_RE.search(region):
        return True
    if _LEAVES_ON_FLOOR_RE.search(region):
        return True
    if _SLIDES_FREE_RE.search(region):
        return True
    if _PULL_FROM_SHOULDERS_RE.search(region):
        return True
    if _DRAPE_OVER_RE.search(region):
        return True
    if _GROUP_A_DIRECT_RE.search(region):
        return True
    return False


def _group_b_matches(region: str) -> bool:
    if not _UNFASTEN_RE.search(region):
        return False
    return bool(
        _PLACEMENT_RE.search(region)
        or _DRAPE_OVER_RE.search(region)
        or _SETS_ASIDE_RE.search(region)
        or _LEAVES_ON_FLOOR_RE.search(region)
    )


def _group_c_matches(region: str) -> bool:
    match = _PRONOUN_PLACEMENT_RE.search(region)
    if not match:
        return False
    before = region[: match.start()].lower()
    return bool(_categories_in_text(before))


def _match_removal_pattern_group(region: str) -> str | None:
    if _negation_detected(region):
        return None
    if _TOUCH_ONLY_RE.search(region) and not (
        _group_a_matches(region) or _group_b_matches(region) or _group_c_matches(region)
    ):
        return None
    if _group_a_matches(region):
        return "A"
    if _group_b_matches(region):
        return "B"
    if _group_c_matches(region):
        return "C"
    return None


def _analyze_action_span(region: str) -> dict:
    region_low = region.lower()
    categories = _categories_in_text(region_low)
    negation = _negation_detected(region)
    group = None if negation else _match_removal_pattern_group(region)
    confirmed_categories: set[str] = set()
    if group and categories:
        confirmed_categories = categories
    elif group == "C":
        match = _PRONOUN_PLACEMENT_RE.search(region)
        if match:
            confirmed_categories = _categories_in_text(region[: match.start()].lower())
    return {
        "span_excerpt": region[:180],
        "negation_detected": negation,
        "removal_pattern_matched": group is not None,
        "removal_pattern_group": group,
        "candidate_worn_targets": sorted(confirmed_categories or categories),
        "categories": confirmed_categories,
    }


def _categories_confirmed_removed(assistant_text: str) -> tuple[set[str], dict]:
    trace: dict = {
        "action_spans": [],
        "candidate_worn_targets": [],
        "matched_outfit_tags": [],
        "removal_pattern_matched": [],
        "removal_pattern_group": [],
        "negation_detected": False,
    }
    action_spans = _action_spans_for_outfit_sync(assistant_text)
    trace["action_spans"] = [s[:180] for s in action_spans]
    if not action_spans:
        return set(), trace

    confirmed: set[str] = set()
    for region in action_spans:
        analysis = _analyze_action_span(region)
        if analysis["negation_detected"]:
            trace["negation_detected"] = True
        if analysis["removal_pattern_matched"]:
            trace["removal_pattern_matched"].append(True)
            trace["removal_pattern_group"].append(analysis["removal_pattern_group"])
        else:
            trace["removal_pattern_matched"].append(False)
            trace["removal_pattern_group"].append(None)
        cats = analysis["categories"]
        if cats:
            confirmed.update(cats)
            trace["candidate_worn_targets"].extend(sorted(cats))
    trace["candidate_worn_targets"] = sorted(set(trace["candidate_worn_targets"]))
    return confirmed, trace


def sync_outfit_from_confirmed_roleplay_text(
    current_outfit: list[str] | str,
    assistant_text: str,
) -> tuple[list[str], list[str], dict]:
    """Remove outfit tags only when assistant prose confirms removal."""
    tags = _normalize_outfit_tags(current_outfit)
    empty_trace: dict = {
        "action_spans": [],
        "candidate_worn_targets": [],
        "matched_outfit_tags": [],
        "removal_pattern_matched": [],
        "removal_pattern_group": [],
        "negation_detected": False,
    }
    if not tags:
        return tags, [], empty_trace

    remove_categories, trace = _categories_confirmed_removed(assistant_text)
    if not remove_categories:
        return tags, [], trace

    kept: list[str] = []
    removed: list[str] = []
    for tag in tags:
        tag_low = tag.lower()
        if any(_tag_matches_category(tag_low, cat) for cat in remove_categories):
            removed.append(tag)
        else:
            kept.append(tag)
    trace["matched_outfit_tags"] = list(removed)
    return kept, removed, trace


def _compress_repeated_lines(reply: str) -> str:
    lines = reply.splitlines()
    out: list[str] = []
    recent_keys: list[str] = []
    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            if out and out[-1] != "":
                out.append("")
            continue
        key = _normalize_text(line)
        if len(key) >= 16 and key in recent_keys:
            continue
        out.append(line)
        if key:
            recent_keys.append(key)
            if len(recent_keys) > 12:
                recent_keys = recent_keys[-12:]
    return "\n".join(out).strip()


def _strip_control_leaks(text: str) -> str:
    cleaned = _NO_THINK_RE.sub("", text or "")
    return cleaned.strip()


def _normalize_accidental_bursts(text: str) -> str:
    """Convert accidental || separators into paragraph breaks (still one message)."""
    if "||" not in text:
        return text
    parts = [p.strip() for p in re.split(r"\s*\|\|\s*", text) if p.strip()]
    return "\n\n".join(parts)


def clean_roleplay_output(raw: str) -> str:
    text = clean_model_output_for_chat(raw)
    text = _strip_control_leaks(text)
    text = _normalize_accidental_bursts(text)
    text = _compress_repeated_lines(text)
    text = strip_non_action_asterisks(text)
    text = format_roleplay_block(text)
    return text.strip()


def has_control_leak(text: str) -> bool:
    return bool(_NO_THINK_RE.search(text or ""))


def has_prompt_leak(text: str) -> bool:
    low = (text or "").lower()
    return any(phrase in low for phrase in _PROMPT_LEAK_PHRASES)


def is_roleplay_unparseable(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    if len(cleaned) < 3:
        return True
    return False


ROLEPLAY_BLOCK_GLOBAL_RULES = """Roleplay block rules:
1. Satisfy the latest user intent before adding atmosphere.
2. If the user requests a concrete action, accept/refuse/negotiate clearly.
3. If accepting, perform the action in an italic action paragraph.
4. If refusing, refuse in character and offer an alternative.
5. If the user requests a response style, obey that style directly.
6. Do not default to Speak, Prove it, Show me, Go on, Beg, Obey, or similar continuation commands.
7. Do not end with a challenge command unless the turn contract allows it.
8. End with a concrete completed beat, sensory detail, state change, or clear decision.
9. Do not reuse the same ending structure as recent assistant turns.
10. Use 2–4 short paragraphs; dialogue and italic action paragraphs; no || separators; no system text; never write as the user.
"""


def build_roleplay_turn_instruction(
    messages: list[ChatMessage],
    *,
    scene_state=None,
    scenario=None,
    style_from_examples: bool = False,
) -> str:
    lines = [
        "Write one immersive roleplay reply as a single message.",
        "Use 2–4 short paragraphs mixing action narration and dialogue.",
        "Put each *action narration* span on its own paragraph, separated from dialogue.",
        "Respond directly to the user's latest message.",
        "Do not use || separators.",
        "Do not output instructions, analysis, headings, or bullet points.",
        ROLEPLAY_BLOCK_GLOBAL_RULES.strip(),
    ]
    if style_from_examples:
        lines.insert(
            0,
            "Match the example dialogues in the system prompt and few-shot turns exactly — "
            "same voice, rhythm, attitude, punctuation, and paragraph structure. "
            "They override generic rules and personality text.",
        )
    last_user = _last_user_message(messages)
    recent_asst = recent_assistant_texts_from_history(messages)
    if last_user:
        contract = build_turn_intent_contract(last_user, recent_asst, scenario)
        lines.append(format_turn_contract_block(contract))
        turn_state = analyze_turn_state(last_user, messages)
        lines.append(build_turn_requirement(turn_state))
    scene_block = build_scene_state_prompt_block(scene_state)
    if scene_block:
        lines.append(scene_block)
    return "\n".join(lines)


def build_roleplay_retry_instruction(*, reasons: list[str] | None = None) -> str:
    del reasons
    return (
        "Your previous reply had broken formatting or leaked invalid text.\n"
        "Rewrite as one immersive roleplay reply.\n"
        "Use 2–4 short paragraphs.\n"
        "Mix action narration and dialogue naturally.\n"
        "Directly respond to the user's latest message.\n"
        "Do not use ||.\n"
        "Do not include instructions, analysis, or system text."
    )


def validate_roleplay_block_catastrophic(
    text: str,
    history: list[ChatMessage],
    last_user_message: str = "",
    *,
    reasoning_leak: bool = False,
) -> BurstValidation:
    """Generation gate for roleplay_block: catastrophic issues only."""
    del last_user_message, history
    issues: list[ValidationIssue] = []

    def hard(code: str) -> None:
        issues.append(ValidationIssue(code, "hard"))

    cleaned = (text or "").strip()
    if is_roleplay_unparseable(cleaned):
        hard("empty_output")
    if reasoning_leak:
        hard("reasoning_leak")
    if cleaned and is_refusal_text(cleaned):
        hard("refusal_marker")
    if cleaned and has_control_leak(cleaned):
        hard("control_leak")
    if cleaned and has_prompt_leak(cleaned):
        hard("prompt_leak")

    hard_codes = [i for i in issues if i.severity == "hard"]
    return BurstValidation(ok=len(hard_codes) == 0, issues=issues)


def roleplay_to_messages(text: str) -> list[str]:
    """Single-message list for pipeline compatibility."""
    block = format_roleplay_block((text or "").strip())
    return [block] if block else []
