"""Metrics for chat quality probe and session audit."""

from __future__ import annotations

import re
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.chat_burst import (  # noqa: E402
    _ACTION_LINE_RE,
    BurstReplyResult,
    check_not_anchored_to_user,
    is_generic_burst_messages,
    is_rigid_action_dialogue_turn,
    is_single_bubble_rigid,
    parse_burst_messages,
    validate_burst_turn_posthoc,
)
from backend.turn_state import (  # noqa: E402
    analyze_turn_state,
    check_turn_state_failure,
    evaluate_contextual_stalling,
)
from backend.models import ChatMessage  # noqa: E402

_ACTION_DIALOGUE_RE = re.compile(r"^\*[^*]+\*.*", re.DOTALL)


def bubble_is_rigid(text: str) -> bool:
    if is_single_bubble_rigid(text):
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2 and _ACTION_LINE_RE.match(lines[0]):
        return True
    return bool(_ACTION_DIALOGUE_RE.match(text.strip()))


def compute_turn_metrics(
    *,
    user_message: str,
    reply: BurstReplyResult,
    history_before_turn: list[ChatMessage],
    latency_ms: float = 0,
    ollama_calls: int = 1,
) -> dict:
    """Split runtime validation (generation) vs post-hoc quality metrics."""
    bursts = reply.messages
    raw_output = reply.raw_output or " || ".join(bursts)
    n = len(bursts)
    rigid = sum(1 for b in bursts if bubble_is_rigid(b))
    standalone_action = sum(
        1
        for b in bursts
        if len([ln for ln in b.splitlines() if ln.strip()]) == 1
        and _ACTION_LINE_RE.match(b.strip())
    )
    words = [len(b.split()) for b in bursts] if bursts else [0]

    runtime_val = reply.runtime_validation
    posthoc_val = validate_burst_turn_posthoc(
        bursts,
        raw_output,
        history_before_turn,
        user_message,
    )
    anchored_warning = check_not_anchored_to_user(bursts, user_message)
    turn_state = analyze_turn_state(user_message, history_before_turn)
    ts_fail = check_turn_state_failure(bursts, turn_state) if bursts else None
    stall_hard, stall_warn = (
        evaluate_contextual_stalling(bursts, history_before_turn, turn_state)
        if bursts
        else (False, False)
    )

    runtime_ok = runtime_val.ok
    final_source = reply.final_source
    inconsistent = final_source == "first_pass" and not runtime_ok

    return {
        "user": user_message,
        "bubble_count": n,
        "rigid_ratio": (rigid / n) if n else 0.0,
        "standalone_action_count": standalone_action,
        "avg_words_per_bubble": sum(words) / len(words) if words else 0,
        "used_pipe_separator": "||" in (raw_output or ""),
        "anchored_to_user": not anchored_warning,
        "anchored_warning": anchored_warning,
        "user_move": turn_state.user_move,
        "expected_assistant_move": turn_state.expected_assistant_move,
        "turn_state_failure_code": ts_fail,
        "stalling_contextual_failure": stall_hard
        or ("stalling_challenge" in runtime_val.hard_codes),
        "runtime_validation_used_for_generation": {
            "ok": runtime_ok,
            "hard": runtime_val.hard_codes,
            "warning": runtime_val.warning_codes,
        },
        "posthoc_quality_metrics": {
            "ok": posthoc_val.ok,
            "hard": posthoc_val.hard_codes,
            "warning": posthoc_val.warning_codes,
        },
        # Legacy fields (explicit semantics)
        "validators_passed": runtime_ok,
        "validation_hard": runtime_val.hard_codes,
        "validation_warning": runtime_val.warning_codes,
        "posthoc_validators_passed": posthoc_val.ok,
        "posthoc_validation_hard": posthoc_val.hard_codes,
        "posthoc_validation_warning": posthoc_val.warning_codes,
        "generic": is_generic_burst_messages(bursts, user_message) if bursts else True,
        "rigid_turn": is_rigid_action_dialogue_turn(bursts) if bursts else False,
        "latency_ms": latency_ms,
        "ollama_calls": ollama_calls,
        "final_source": final_source,
        "reply_text_origin": reply.text_origin,
        "model_bursts": reply.model_messages or bursts,
        "model_raw_output": reply.model_raw_output or raw_output,
        "final_bursts": bursts,
        "report_inconsistent": inconsistent,
    }


def summarize_run(turns: list[dict]) -> dict:
    if not turns:
        return {}
    n = len(turns)
    rigid_turns = sum(1 for t in turns if t.get("rigid_ratio", 0) > 0.4 or t.get("rigid_turn"))
    anchored = sum(1 for t in turns if t.get("anchored_to_user"))
    fallbacks = sum(1 for t in turns if t.get("final_source") == "fallback")
    runtime_pass = sum(
        1 for t in turns if t.get("runtime_validation_used_for_generation", {}).get("ok")
    )
    inconsistent = sum(1 for t in turns if t.get("report_inconsistent"))
    latencies = [t["latency_ms"] for t in turns if t.get("latency_ms")]
    latencies.sort()

    def median(xs: list[float]) -> float:
        if not xs:
            return 0.0
        m = len(xs) // 2
        return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2

    return {
        "turn_count": n,
        "rigid_turn_pct": round(100 * rigid_turns / n, 1),
        "anchored_turn_pct": round(100 * anchored / n, 1),
        "fallback_turn_pct": round(100 * fallbacks / n, 1),
        "runtime_validation_pass_pct": round(100 * runtime_pass / n, 1),
        "report_inconsistent_turns": inconsistent,
        "median_latency_ms": median(latencies),
        "style_acceptance_pass": (
            fallbacks / n <= 0.10
            and rigid_turns / n <= 0.40
            and anchored / n >= 0.70
            and inconsistent == 0
            and runtime_pass / n >= 0.5
        ),
    }
