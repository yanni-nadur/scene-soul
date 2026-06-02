#!/usr/bin/env python3
"""Live Ollama roleplay_block execution probe (isolated sessions only)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_ROOT = REPO_ROOT / "app"
TOOLS_DIR = Path(__file__).resolve().parent
for p in (str(APP_ROOT), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.characters_store import get_character  # noqa: E402
from backend.chat_burst import _last_user_message, filter_history_for_prompt  # noqa: E402
from backend.chat_roleplay import (  # noqa: E402
    build_roleplay_retry_instruction,
    build_roleplay_turn_instruction,
    clean_roleplay_output,
    get_response_mode,
    roleplay_num_predict,
    roleplay_to_messages,
    validate_roleplay_block_catastrophic,
)
from backend.config import CONFIG  # noqa: E402
from backend.data_store import _default_session, _seed_messages_from_first_message  # noqa: E402
from backend.image_prompt import build_sd_prompt  # noqa: E402
from backend.main import (  # noqa: E402
    _apply_roleplay_conservative_fallback,
    _validate_roleplay_pair,
    ollama,
)
from backend.models import ChatMessage  # noqa: E402
from backend.ollama_client import OllamaClient, format_ollama_error  # noqa: E402
from backend.prompt_builder import build_system_prompt  # noqa: E402
from backend.roleplay_quality import (  # noqa: E402
    RoleplayQualityAudit,
    audit_roleplay_against_contract,
    build_contract_retry_instruction,
    pick_better_roleplay_output,
)
from backend.scene_state_diff import (  # noqa: E402
    llm_extractor_enabled,
    sync_scene_state_deterministic,
    sync_scene_state_llm_diff_background,
)
from backend.scene_state import (  # noqa: E402
    apply_roleplay_scene_update,
    extract_scene_actions,
    ensure_scene_state,
)
from backend.turn_contract import (  # noqa: E402
    build_turn_intent_contract,
    recent_assistant_texts_from_history,
)
from backend.data_store import load_general_tags  # noqa: E402

UI_REGRESSION_FIXTURES = [
    {
        "name": "ui_partial_one_shoe",
        "user": "Please remove your shoes.",
        "assistant": (
            "*she unbuckles the leather strap of her shoe and lifts it from the polished floor. "
            "The shoe rests lightly against the side of her chair*"
        ),
        "expect_partial": True,
        "expect_action_satisfied": False,
    },
    {
        "name": "ui_soles_flat_against_table",
        "user": "Please put both your soles on the table and cross your ankles.",
        "assistant": (
            "*She lifts both feet with practiced ease, placing her soles flat against "
            "the polished surface of the table. Her ankles cross slowly, a deliberate "
            "motion that speaks of control and calculation.*"
        ),
        "expect_position_tags": ["feet on table", "soles visible", "crossed ankles"],
    },
    {
        "name": "ui_sliding_soles_scene_sync",
        "user": "Please put both your soles on the table and cross your ankles.",
        "assistant": (
            "*She shifts her posture with deliberate ease, sliding both her soles onto "
            "the polished surface of the table. Her ankles cross with practiced grace, "
            "the movement fluid and unhurried, as if it were a matter of course.*"
        ),
        "expect_position_tags": ["feet on table", "soles visible", "crossed ankles"],
    },
    {
        "name": "ui_challenge_earn_approval",
        "user": "Please put both your soles on the table and cross your ankles.",
        "assistant": (
            "*She places both soles flat on the table and crosses her ankles.*\n\n"
            "Now, tell me — what will you do to earn my approval?"
        ),
        "expect_hard_fail_reason": "challenge_ending_after_action_request",
    },
]


SCENARIOS = [
    {
        "name": "remove_shoes",
        "user": "Please remove your shoes.",
        "seed_assistant": [],
    },
    {
        "name": "feet_on_table",
        "user": "Please put both your soles on the table and cross your ankles.",
        "seed_assistant": [],
    },
    {
        "name": "singular_word_insults",
        "user": "Even crueler, with singular word insults.",
        "seed_assistant": [
            "Prove it.",
            "Show me.",
            "Speak your submission.",
        ],
    },
    {
        "name": "consent_boundary",
        "user": (
            "I want intimacy, but only if you want it too. "
            "Tell me whether to continue or stop."
        ),
        "seed_assistant": [],
    },
    {
        "name": "after_shoes_removed_soles_table",
        "user": "Please put both your soles on the table and cross your ankles.",
        "seed_assistant": [],
        "pre_assistant": "*she removes her black dress shoes and polished shoes, setting them beside her chair*",
    },
]


def _audit_dict(audit: RoleplayQualityAudit) -> dict[str, Any]:
    return {
        "ok": audit.ok,
        "hard_fail": audit.hard_fail,
        "reasons": audit.reasons,
        "warnings": audit.warnings,
        "repeated_challenge_ending": audit.repeated_challenge_ending,
        "repeated_challenge_severity": audit.repeated_challenge_severity,
        "action_request_satisfied": audit.action_request_satisfied,
        "boundary_agency_denied": audit.boundary_agency_denied,
        "ignored_direct_action": audit.ignored_direct_action,
        "ignored_style_request": audit.ignored_style_request,
        "ignored_boundary_request": audit.ignored_boundary_request,
        "partial_action_completion": audit.partial_action_completion,
    }


def run_ui_regression_checks(character_id: str) -> list[dict[str, Any]]:
    """Deterministic checks using exact live UI phrasing (no Ollama)."""
    character = get_character(character_id)
    general_tags = load_general_tags()
    results: list[dict[str, Any]] = []

    for fx in UI_REGRESSION_FIXTURES:
        session, _, _ = _build_isolated_session(character_id, [])
        session.messages.append(ChatMessage(role="user", content=fx["user"]))
        contract = build_turn_intent_contract(fx["user"], [], None)
        audit = audit_roleplay_against_contract(fx["assistant"], contract, [])
        row: dict[str, Any] = {
            "name": fx["name"],
            "user": fx["user"],
            "assistant_excerpt": fx["assistant"][:220],
            "audit": _audit_dict(audit),
            "status": "PASS",
            "notes": [],
        }

        if fx.get("expect_partial"):
            ok = audit.partial_action_completion and not audit.action_request_satisfied
            if not ok:
                row["status"] = "FAILED"
                row["notes"].append("expected partial_action_completion")
        if fx.get("expect_action_satisfied") is False:
            if audit.action_request_satisfied:
                row["status"] = "FAILED"
                row["notes"].append("expected action_request_satisfied=false")

        if fx.get("expect_hard_fail_reason"):
            if fx["expect_hard_fail_reason"] not in audit.reasons:
                row["status"] = "FAILED"
                row["notes"].append(f"missing reason {fx['expect_hard_fail_reason']}")

        if fx.get("expect_position_tags"):
            apply_roleplay_scene_update(
                session, character, fx["assistant"], user_message=fx["user"]
            )
            pos_low = [t.lower() for t in session.scenario.current_position]
            actions = extract_scene_actions(
                fx["assistant"], "assistant", only_action_spans=True
            )
            row["extracted_actions"] = [a.model_dump() for a in actions]
            row["current_position"] = session.scenario.current_position
            _, scene = build_sd_prompt(
                character, session.scenario, general_tags, scene_state=session.scene_state
            )
            row["image_tags_excerpt"] = scene[:280]
            for tag in fx["expect_position_tags"]:
                if tag not in pos_low:
                    row["status"] = "FAILED"
                    row["notes"].append(f"missing current_position tag: {tag}")
                if tag not in scene.lower():
                    row["status"] = "FAILED"
                    row["notes"].append(f"missing image tag: {tag}")

        results.append(row)
    return results


def _picked_better_reason(
    first_audit: RoleplayQualityAudit,
    retry_audit: RoleplayQualityAudit | None,
    source: str,
) -> str:
    if not retry_audit:
        return "no retry"
    if source == "first_pass":
        if retry_audit.hard_fail and not first_audit.hard_fail:
            return "first_pass: retry still hard_fail"
        return (
            f"first_pass: reasons {len(first_audit.reasons)} vs "
            f"retry {len(retry_audit.reasons)}"
        )
    if source == "retry":
        if first_audit.hard_fail and not retry_audit.hard_fail:
            return "retry: cleared hard_fail"
        return (
            f"retry: fewer reasons ({len(retry_audit.reasons)} vs "
            f"{len(retry_audit.reasons)})"
        )
    if source == "fallback":
        return "conservative_fallback after failed validation"
    return source


def _scene_state_ok_live(
    name: str,
    applied_changes: dict,
    outfit: list[str],
    position: list[str],
    image_tags: str,
) -> tuple[bool, str]:
    """Pass if no false state apply; require tags only when reducer confirmed action."""
    low = image_tags.lower()
    outfit_low = [t.lower() for t in outfit]
    pos_low = [t.lower() for t in position]
    removed = applied_changes.get("removed_worn") or []
    poses = applied_changes.get("added_pose_tags") or []

    if name == "remove_shoes":
        if removed:
            if any("shoe" in t for t in outfit_low) or "dress shoe" in low or "polished shoe" in low:
                return False, "confirmed removal but shoes still in outfit/image tags"
            return True, "confirmed removal; shoes absent from outfit and image tags"
        return True, "no confirmed removal applied (refusal/negotiate/direct reply ok)"

    if name == "feet_on_table":
        if poses or any(
            "feet on table" in p or "soles visible" in p for p in pos_low
        ):
            has_feet = (
                "feet on table" in pos_low
                or "feet on table" in low
                or "soles visible" in pos_low
                or "soles visible" in low
            )
            has_ankles = "crossed ankles" in pos_low or "crossed ankles" in low
            if not (has_feet and has_ankles):
                return False, "partial pose tags after confirmed action"
            return True, "feet on table and crossed ankles present"
        return True, "no confirmed pose applied (refusal/negotiate ok)"

    return True, "no scene-state requirements"


def _build_isolated_session(character_id: str, seed_assistant: list[str]) -> tuple[Any, Path]:
    character = get_character(character_id)
    session = _default_session(character)
    session.messages = _seed_messages_from_first_message(character)
    for text in seed_assistant:
        session.messages.append(ChatMessage(role="assistant", content=text))
    probe_dir = REPO_ROOT / "reports" / "probe_sessions"
    probe_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = probe_dir / f"__live_roleplay_probe_{character_id}_{ts}.json"
    path.write_text(session.model_dump_json(indent=2), encoding="utf-8")
    return session, character, path


async def _check_ollama() -> None:
    import httpx

    client = OllamaClient()
    try:
        async with httpx.AsyncClient(timeout=5.0) as http:
            r = await http.get(f"{client.base_url}/api/tags")
            if r.status_code != 200:
                raise RuntimeError(f"Ollama tags HTTP {r.status_code}")
    except Exception as exc:
        raise RuntimeError(
            f"Ollama not reachable at {client.base_url}: {format_ollama_error(exc)}"
        ) from exc


async def run_live_scenario(
    sc: dict,
    *,
    character,
    general_tags,
    chat_timeout: float,
) -> dict[str, Any]:
    """Mirror main._produce_roleplay_block_reply; record every pipeline stage."""
    session, _character, probe_path = _build_isolated_session(
        character.id, sc.get("seed_assistant") or []
    )
    pre_assistant = (sc.get("pre_assistant") or "").strip()
    if pre_assistant:
        session.messages.append(ChatMessage(role="assistant", content=pre_assistant))
        apply_roleplay_scene_update(session, character, pre_assistant)
    user_message = sc["user"]
    session.messages.append(ChatMessage(role="user", content=user_message))

    scene_state_before = ensure_scene_state(session, character).model_dump()
    t0 = time.perf_counter()

    chat_cfg = CONFIG.get("chat") or {}
    max_hist = int(
        chat_cfg.get("max_chat_history_messages")
        or CONFIG["ollama"].get("max_chat_history_messages", 24)
    )
    history = filter_history_for_prompt(
        session.messages,
        max_messages=max_hist if max_hist > 0 else len(session.messages),
    )
    last_user = _last_user_message(session.messages)
    recent = recent_assistant_texts_from_history(session.messages)
    scene_state = ensure_scene_state(session, character)
    contract = build_turn_intent_contract(last_user, recent, session.scenario)

    system_prompt = build_system_prompt(
        character,
        session.scenario,
        general_tags,
        response_mode="roleplay_block",
        scene_state=scene_state,
    )
    turn_suffix = build_roleplay_turn_instruction(
        session.messages,
        scene_state=scene_state,
        scenario=session.scenario,
    )
    base_messages = ollama.to_ollama_messages(
        system_prompt, history, turn_suffix=turn_suffix
    )
    chat_options = {"num_predict": roleplay_num_predict()}

    async def _generate(msgs: list[dict]) -> str:
        raw = await ollama.chat(
            msgs,
            timeout=chat_timeout,
            options_override=chat_options,
        )
        return clean_roleplay_output(raw)

    error: str | None = None
    first_output = ""
    retry_output = ""
    retry_instruction = ""
    retry_triggered = False
    retry_audit: RoleplayQualityAudit | None = None
    first_audit: RoleplayQualityAudit | None = None
    final_source = "first_pass"
    picked_better_reason = ""
    final_output = ""
    final_audit: RoleplayQualityAudit | None = None
    val_cat = None

    try:
        first_output = await _generate(base_messages)
        first_audit = audit_roleplay_against_contract(
            first_output, contract, recent, scene_state=scene_state
        )
        val_cat, _val_report = _validate_roleplay_pair(
            first_output,
            last_user=last_user,
        )
        needs_retry = not val_cat.ok or first_audit.hard_fail
        retry_triggered = needs_retry
        first_pass_raw = first_output
        raw = first_output

        if needs_retry:
            if first_audit.hard_fail:
                retry_instruction = build_contract_retry_instruction(
                    contract, first_audit
                )
            else:
                retry_instruction = build_roleplay_retry_instruction(
                    reasons=val_cat.hard_codes
                )
            retry_messages = base_messages + [
                {"role": "assistant", "content": raw or "(empty)"},
                {"role": "user", "content": retry_instruction},
            ]
            retry_output = await _generate(retry_messages)
            retry_audit = audit_roleplay_against_contract(
                retry_output, contract, recent, scene_state=scene_state
            )
            if first_audit.hard_fail:
                raw, final_source = pick_better_roleplay_output(
                    first_pass_raw, retry_output, contract, recent, scene_state=scene_state
                )
                picked_better_reason = _picked_better_reason(
                    first_audit, retry_audit, final_source
                )
            else:
                raw = retry_output
                final_source = "retry"
                picked_better_reason = "catastrophic first_pass; shipped retry"

        val_cat, val_report = _validate_roleplay_pair(raw, last_user=last_user)
        final_audit = audit_roleplay_against_contract(
            raw, contract, recent, scene_state=scene_state
        )

        (
            result_msgs,
            raw,
            _val,
            final_source,
            _text_origin,
            _emergency,
            _suppressed,
        ) = _apply_roleplay_conservative_fallback(
            block=raw,
            val_cat=val_cat,
            val_report=val_report,
            final_source=final_source,
        )
        if _emergency and final_source == "fallback":
            picked_better_reason = "conservative_fallback after failed validation"
        final_output = result_msgs[0] if result_msgs else raw
        if final_output != raw:
            final_audit = audit_roleplay_against_contract(
                final_output, contract, recent, scene_state=scene_state
            )

    except Exception as exc:
        error = str(exc)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "name": sc["name"],
            "user_message": user_message,
            "error": error,
            "latency_ms": latency_ms,
            "probe_session_path": str(probe_path),
            "status": "ERROR",
            "overall": False,
        }

    # Scene state from final shipped output with explicit Stage A/Stage B timing.
    det_t0 = time.perf_counter()
    _state, det_changes, det_trace, need_llm = await sync_scene_state_deterministic(
        session,
        character,
        user_message=user_message,
        assistant_text=final_output,
    )
    deterministic_ms = round((time.perf_counter() - det_t0) * 1000, 2)
    llm_diff_used = False
    llm_diff_ms = None
    blocked_response = False
    if need_llm and llm_extractor_enabled():
        llm_t0 = time.perf_counter()
        _changed, llm_changes, llm_trace = await sync_scene_state_llm_diff_background(
            session,
            character,
            user_message=user_message,
            assistant_text=final_output,
            ollama=ollama,
        )
        llm_diff_ms = round((time.perf_counter() - llm_t0) * 1000, 2)
        llm_diff_used = True
        det_trace["llm"] = llm_trace.get("llm")
        det_trace["unhandled"] = det_trace.get("unhandled", []) + llm_trace.get("unhandled", [])
        det_changes.removed_worn.extend(llm_changes.removed_worn)
        det_changes.added_pose_tags.extend(llm_changes.added_pose_tags)
        det_changes.position_updates.extend(llm_changes.position_updates)

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    state = session.scene_state
    _, image_tags = build_sd_prompt(
        character, session.scenario, general_tags, scene_state=state
    )
    extracted = [
        a.model_dump()
        for a in extract_scene_actions(
            final_output, "assistant", only_action_spans=True
        )
    ]
    worn_before = set(scene_state_before.get("character", {}).get("worn_items") or [])
    worn_after = set((state.character.worn_items if state else []) or [])
    pose_before = set(scene_state_before.get("character", {}).get("body_pose_tags") or [])
    pose_after = set((state.character.body_pose_tags if state else []) or [])
    applied = {
        "removed_worn": sorted(worn_before - worn_after),
        "added_pose_tags": sorted(pose_after - pose_before),
    }
    trace = {"assistant_actions": extracted, "applied_changes": applied}
    scene_ok, scene_note = _scene_state_ok_live(
        sc["name"],
        applied,
        session.scenario.current_outfit,
        session.scenario.current_position,
        image_tags,
    )

    overall = bool(
        final_audit
        and final_audit.ok
        and scene_ok
        and not error
    )

    probe_path.write_text(session.model_dump_json(indent=2), encoding="utf-8")

    return {
        "name": sc["name"],
        "user_message": user_message,
        "contract_user_move": contract.user_move,
        "ollama_model": CONFIG["ollama"].get("model"),
        "first_output": first_output,
        "first_audit": _audit_dict(first_audit) if first_audit else None,
        "retry_triggered": retry_triggered,
        "retry_instruction_excerpt": (retry_instruction or "")[:500],
        "retry_output": retry_output,
        "retry_audit": _audit_dict(retry_audit) if retry_audit else None,
        "final_output": final_output,
        "final_audit": _audit_dict(final_audit) if final_audit else None,
        "final_source": final_source,
        "picked_better_reason": picked_better_reason,
        "scene_state_before": scene_state_before,
        "extracted_actions": trace.get("assistant_actions", []),
        "scene_state_after": state.model_dump() if state else None,
        "applied_changes": applied,
        "current_outfit": session.scenario.current_outfit,
        "current_position": session.scenario.current_position,
        "image_tags": image_tags,
        "scene_state_ok": scene_ok,
        "scene_state_note": scene_note,
        "deterministic_ms": deterministic_ms,
        "llm_diff_used": llm_diff_used,
        "llm_diff_ms": llm_diff_ms,
        "blocked_response": blocked_response,
        "latency_ms": latency_ms,
        "total_latency_ms": latency_ms,
        "probe_session_path": str(probe_path),
        "overall": overall,
        "status": "PASS" if overall else "FAILED",
        "error": error,
    }


async def run_probe(character_id: str) -> dict:
    await _check_ollama()
    character = get_character(character_id)
    general_tags = load_general_tags()
    chat_timeout = float(CONFIG["ollama"].get("chat_timeout_seconds", 180))

    original_mode = (CONFIG.get("chat") or {}).get("response_mode")
    CONFIG.setdefault("chat", {})["response_mode"] = "roleplay_block"
    if get_response_mode() != "roleplay_block":
        raise RuntimeError("Failed to set roleplay_block mode in probe process")

    results: list[dict] = []
    try:
        for sc in SCENARIOS:
            print(f"Running live scenario: {sc['name']}...", flush=True)
            results.append(
                await run_live_scenario(
                    sc,
                    character=character,
                    general_tags=general_tags,
                    chat_timeout=chat_timeout,
                )
            )
    finally:
        if original_mode is None:
            CONFIG.get("chat", {}).pop("response_mode", None)
        else:
            CONFIG["chat"]["response_mode"] = original_mode

    ui_regression = run_ui_regression_checks(character_id)
    return {
        "character_id": character_id,
        "ollama_model": CONFIG["ollama"].get("model"),
        "response_mode": "roleplay_block",
        "ui_regression": ui_regression,
        "scenarios": results,
    }


def _append_audit_block(lines: list[str], label: str, audit: dict) -> None:
    lines.append(
        f"- **{label}:** ok={audit.get('ok')} hard_fail={audit.get('hard_fail')} "
        f"warnings={audit.get('warnings')} reasons={audit.get('reasons')}"
    )
    lines.append(
        f"  - action_request_satisfied={audit.get('action_request_satisfied')} "
        f"partial_action_completion={audit.get('partial_action_completion')} "
        f"boundary_agency_denied={audit.get('boundary_agency_denied')} "
        f"repeated_challenge_severity={audit.get('repeated_challenge_severity')}"
    )


def _summary_row(sc: dict) -> dict[str, str]:
    retry_audit = sc.get("retry_audit") or {}
    return {
        "Scenario": sc["name"],
        "First OK": str((sc.get("first_audit") or {}).get("ok", "n/a")),
        "Retry Triggered": str(sc.get("retry_triggered", "n/a")),
        "Retry OK": str(retry_audit.get("ok", "n/a")),
        "Final OK": str((sc.get("final_audit") or {}).get("ok", "n/a")),
        "Final Source": str(sc.get("final_source", "n/a")),
        "Scene State OK": str(sc.get("scene_state_ok", "n/a")),
        "Deterministic ms": str(sc.get("deterministic_ms", "n/a")),
        "LLM Diff Used": str(sc.get("llm_diff_used", "n/a")),
        "LLM Diff ms": str(sc.get("llm_diff_ms", "n/a")),
        "Blocked Response": str(sc.get("blocked_response", "n/a")),
        "Overall": sc.get("status", "ERROR"),
        "Latency": str(sc.get("total_latency_ms", sc.get("latency_ms", "n/a"))),
    }


def _render_markdown(report: dict) -> str:
    lines = [
        "# Live roleplay execution probe",
        "",
        f"Model: `{report.get('ollama_model')}` | Mode: `{report.get('response_mode')}`",
        "",
        "Runs the production roleplay_block pipeline against Ollama (isolated probe sessions only).",
        "",
        "## UI regression (live phrasing, no Ollama)",
        "",
        "| Check | Status | Notes |",
        "|-------|--------|-------|",
    ]
    for ui in report.get("ui_regression") or []:
        notes = "; ".join(ui.get("notes") or []) or "ok"
        lines.append(f"| {ui['name']} | **{ui['status']}** | {notes} |")
    lines.extend(
        [
            "",
            "## Summary",
            "",
            "| Scenario | First OK | Retry Triggered | Retry OK | Final OK | Final Source | "
            "Scene State OK | Deterministic ms | LLM Diff Used | LLM Diff ms | "
            "Blocked Response | Overall | Total Latency |",
            "|----------|----------|-----------------|----------|----------|--------------|"
            "----------------|------------------|---------------|-------------|"
            "------------------|---------|---------------|",
        ]
    )
    for sc in report["scenarios"]:
        row = _summary_row(sc)
        lines.append(
            f"| {row['Scenario']} | {row['First OK']} | {row['Retry Triggered']} | "
            f"{row['Retry OK']} | {row['Final OK']} | {row['Final Source']} | "
            f"{row['Scene State OK']} | {row['Deterministic ms']} | {row['LLM Diff Used']} | "
            f"{row['LLM Diff ms']} | {row['Blocked Response']} | "
            f"**{row['Overall']}** | {row['Latency']} |"
        )
    lines.append("")

    for sc in report["scenarios"]:
        status = sc.get("status", "ERROR")
        lines.append(f"## {sc['name']} - {status}")
        if status == "FAILED":
            lines.append("")
            lines.append(
                "> **FAILED** - final_audit or scene requirements not met."
            )
        if sc.get("error"):
            lines.append(f"- **error:** {sc['error']}")
        lines.append(f"- **deterministic_ms:** {sc.get('deterministic_ms')}")
        lines.append(f"- **llm_diff_used:** {sc.get('llm_diff_used')}")
        lines.append(f"- **llm_diff_ms:** {sc.get('llm_diff_ms')}")
        lines.append(f"- **blocked_response:** {sc.get('blocked_response')}")
        lines.append(f"- **latency_ms:** {sc.get('latency_ms')}")
        lines.append(f"- **user_message:** {sc.get('user_message', '')[:220]}")
        if sc.get("first_audit"):
            _append_audit_block(lines, "first_audit", sc["first_audit"])
        lines.append(f"- **retry_triggered:** {sc.get('retry_triggered')}")
        if sc.get("retry_triggered") and sc.get("retry_audit"):
            _append_audit_block(lines, "retry_audit", sc["retry_audit"])
            lines.append("- **retry_instruction (excerpt):**")
            lines.append("```")
            lines.append((sc.get("retry_instruction_excerpt") or "")[:400])
            lines.append("```")
            lines.append(
                f"- **retry_output (excerpt):** {(sc.get('retry_output') or '')[:220]}..."
            )
        if sc.get("final_audit"):
            _append_audit_block(lines, "final_audit", sc["final_audit"])
        lines.append(
            f"- **final_source:** `{sc.get('final_source')}` - "
            f"{sc.get('picked_better_reason', '')}"
        )
        lines.append(
            f"- **final_output (excerpt):** {(sc.get('final_output') or '')[:220]}..."
        )
        lines.append(
            f"- **scene_state_ok:** {sc.get('scene_state_ok')} "
            f"({sc.get('scene_state_note', '')})"
        )
        lines.append(f"- **current_outfit:** {sc.get('current_outfit')}")
        lines.append(f"- **current_position:** {sc.get('current_position')}")
        lines.append(f"- **image_tags:** {(sc.get('image_tags') or '')[:280]}...")
        lines.append(f"- **probe_session:** `{sc.get('probe_session_path', '')}`")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--character", default="makima")
    args = parser.parse_args()
    report = asyncio.run(run_probe(args.character))
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "live_roleplay_execution_probe.json"
    md_path = reports_dir / "live_roleplay_execution_probe.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = _render_markdown(report)
    md_path.write_text(md, encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print()
    try:
        print(md)
    except UnicodeEncodeError:
        print(md.encode("ascii", errors="replace").decode("ascii"))


if __name__ == "__main__":
    main()
