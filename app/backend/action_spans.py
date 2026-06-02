"""Detect whether *...* spans are physical actions vs dialogue emphasis."""

from __future__ import annotations

import re

_ACTION_VERB_RE = re.compile(
    r"\b(?:"
    r"lean|leans|leaning|leaned|step|steps|stepping|stepped|"
    r"glance|glances|glancing|glanced|shift|shifts|shifting|shifted|"
    r"smirk|smirks|smirking|smirked|exhale|exhales|exhaling|exhaled|"
    r"trace|traces|tracing|traced|look|looks|looking|looked|"
    r"turn|turns|turning|turned|watch|watches|watching|watched|"
    r"reach|reaches|reaching|reached|move|moves|moving|moved|"
    r"slide|slides|sliding|slid|drop|drops|dropping|dropped|"
    r"raise|raises|raising|raised|lower|lowers|lowering|lowered|"
    r"pull|pulls|pulling|pulled|push|pushes|pushing|pushed|"
    r"hold|holds|holding|held|cross|crosses|crossing|crossed|"
    r"chuckle|chuckles|chuckling|chuckled|laugh|laughs|laughing|laughed|"
    r"sigh|sighs|sighing|sighed|nod|nods|nodding|nodded|"
    r"pause|pauses|pausing|paused|shrug|shrugs|shrugging|shrugged|"
    r"whisper|whispers|whispering|whispered|mutter|mutters|muttering|"
    r"grin|grins|grinning|grinned|bite|bites|biting|"
    r"lick|licks|licking|licked|kiss|kisses|kissing|kissed|"
    r"sit|sits|sitting|sat|stand|stands|standing|stood|"
    r"walk|walks|walking|walked|run|runs|running|ran|"
    r"touch|touches|touching|touched|brush|brushes|brushing|brushed|"
    r"grip|grips|gripping|gripped|grab|grabs|grabbing|grabbed|"
    r"tilt|tilts|tilting|tilted|lift|lifts|lifting|lifted|"
    r"place|places|placing|placed|set|sets|setting|"
    r"remove|removes|removing|removed|unbutton|unbuttons|"
    r"finger|fingers|voice|breath|gaze|"
    r")\b",
    re.I,
)

_GERUND_RE = re.compile(r"\b\w+ing\b", re.I)
_THIRD_PERSON_RE = re.compile(
    r"\b(?:she|her|he|his|him|they|them|their|the\s+\w+'s)\b",
    re.I,
)
_PREP_RE = re.compile(
    r"\b(?:"
    r"with|into|from|toward|towards|over|under|through|across|"
    r"beside|against|onto|upon|between|as|while|before|after"
    r")\b",
    re.I,
)


def is_action_span(inner: str) -> bool:
    """True when *inner* looks like narration of a physical action or gesture."""
    s = (inner or "").strip()
    if not s or not re.search(r"[a-zA-Z]", s):
        return False

    words = s.split()
    word_count = len(words)
    has_verb = bool(_ACTION_VERB_RE.search(s))
    has_gerund = bool(_GERUND_RE.search(s))
    has_third = bool(_THIRD_PERSON_RE.search(s))
    has_prep = bool(_PREP_RE.search(s))

    if word_count >= 5 or (
        len(s) >= 24 and s.rstrip().endswith((".", "!", "?", '"', "'"))
    ):
        if not (has_verb or has_gerund or has_third):
            return False

    if word_count <= 2:
        return has_verb or has_gerund or has_third

    if has_third or has_gerund or has_verb:
        return True
    if has_prep and word_count >= 3:
        return True
    return False


def strip_non_action_asterisks(text: str) -> str:
    """Rewrite *emphasis* spans as plain dialogue text."""

    def repl(match: re.Match[str]) -> str:
        inner = match.group(1)
        if is_action_span(inner):
            return match.group(0)
        return inner.strip()

    return re.sub(r"\*([^*]+)\*", repl, text or "")


def is_standalone_action_line(line: str) -> bool:
    line = (line or "").strip()
    match = re.match(r"^\*([^*]+)\*$", line)
    if not match:
        return False
    return is_action_span(match.group(1))
