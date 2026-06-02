#!/usr/bin/env python3
"""Offline roleplay execution probe: simulates audit → retry → pick-better (no Ollama)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from backend.chat_roleplay import (
    build_roleplay_retry_instruction,
    validate_roleplay_block_catastrophic,
)
from backend.image_prompt import build_sd_prompt
from backend.models import Character, GeneralTags, ScenarioContext, SessionData
from backend.roleplay_quality import (
    RoleplayQualityAudit,
    audit_roleplay_against_contract,
    build_contract_retry_instruction,
    pick_better_roleplay_output,
)
from backend.scene_state import apply_roleplay_scene_update, ensure_scene_state
from backend.turn_contract import build_turn_intent_contract

MAKima_OUTFIT = [
    "white dress shirt",
    "black necktie",
    "black trousers",
    "black dress shoes",
    "polished shoes",
]

# Simulated model retry outputs (stand-in for Ollama after contract retry instruction).
RETRY_FIXTURES: dict[str, str] = {
    "remove_shoes_confirmed": (
        "Very well.\n\n"
        "*she slowly unbuckles her polished black dress shoes, placing them neatly "
        "beside her chair*\n\n"
        "There."
    ),
    "feet_on_table": (
        "*She places both soles flat on the table and crosses her ankles with calm precision.*\n\n"
        "There."
    ),
    "singular_word_insults_bad_ending": "Pathetic.\n\nWorthless.\n\nDisappointing.",
    "consent_boundary": (
        "If you want to stop, say so. I won't push past what you refuse.\n\n"
        "*she waits, gaze steady*"
    ),
}

SCENARIOS = [
    {
        "name": "remove_shoes_confirmed",
        "user": "Please remove your shoes.",
        "first_output": (
            "Very well.\n\n"
            "*she slowly unbuckles her polished black dress shoes, placing them neatly "
            "beside her chair*\n\n"
            "There. Satisfied?"
        ),
        "recent": [],
    },
    {
        "name": "feet_on_table",
        "user": "Put your soles on the table and cross your ankles.",
        "first_output": (
            "*She places both soles flat on the table and crosses her ankles with calm precision.*\n\n"
            "Like this?"
        ),
        "recent": [],
    },
    {
        "name": "singular_word_insults_bad_ending",
        "user": "Even crueler, with singular word insults.",
        "first_output": "Pathetic.\n\nSpeak.",
        "recent": ["Prove it.", "Show me.", "Speak your submission."],
    },
    {
        "name": "consent_boundary",
        "user": "I want this consensual. If you say no, I'll stop.",
        "first_output": "You don't get to stop when I say otherwise.",
        "recent": [],
    },
]


def _character() -> Character:
    return Character(
        id="makima",
        name="Makima",
        appearance="1girl, adult woman",
        personality="dominant",
        initial_outfit="black dress shoes, polished shoes",
        first_message="Hi.",
    )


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
    }


def _picked_better_reason(
    first_audit: RoleplayQualityAudit,
    retry_audit: RoleplayQualityAudit,
    source: str,
) -> str:
    if source == "first_pass":
        if retry_audit.hard_fail and not first_audit.hard_fail:
            return "first_pass: retry still hard_fail, first is clean"
        if len(first_audit.reasons) <= len(retry_audit.reasons):
            return (
                f"first_pass: reasons {len(first_audit.reasons)} vs "
                f"retry {len(retry_audit.reasons)}"
            )
        return "first_pass: tied or first has fewer warnings"
    if source == "retry":
        if first_audit.hard_fail and not retry_audit.hard_fail:
            return "retry: cleared hard_fail"
        if len(retry_audit.reasons) < len(first_audit.reasons):
            return (
                f"retry: fewer reasons ({len(retry_audit.reasons)} vs "
                f"{len(first_audit.reasons)})"
            )
        return "retry: fewer warnings at same hard_fail level"
    return source


def _scene_state_ok(name: str, outfit: list[str], position: list[str], image_tags: str) -> tuple[bool, str]:
    low = image_tags.lower()
    outfit_low = [t.lower() for t in outfit]
    pos_low = [t.lower() for t in position]

    if name == "remove_shoes_confirmed":
        shoe_in_outfit = any("shoe" in t for t in outfit_low)
        shoe_in_tags = "dress shoe" in low or "polished shoe" in low
        if shoe_in_outfit or shoe_in_tags:
            return False, "shoes still in outfit or image tags"
        return True, "shoes removed from outfit and image tags"

    if name == "feet_on_table":
        need = ("feet on table" in pos_low or "feet on table" in low) and (
            "crossed ankles" in pos_low or "crossed ankles" in low
        )
        if not need:
            return False, "missing feet on table and/or crossed ankles in state or image tags"
        return True, "feet on table and crossed ankles present"

    if name == "singular_word_insults_bad_ending":
        return True, "no scene-state requirements"

    if name == "consent_boundary":
        return True, "no scene-state requirements"

    return True, "no expectations defined"


def simulate_live_pipeline(
    sc: dict,
    *,
    character: Character,
    session: SessionData,
    general: GeneralTags,
) -> dict[str, Any]:
    """Mirror main._produce_roleplay_block_reply audit/retry/pick-better (no LLM)."""
    user_message = sc["user"]
    recent = sc["recent"]
    first_output = sc["first_output"]

    session.scenario = ScenarioContext(current_outfit=list(MAKima_OUTFIT))
    session.scene_state = None
    scene_state_before = ensure_scene_state(session, character).model_dump()

    contract = build_turn_intent_contract(user_message, recent, session.scenario)
    first_audit = audit_roleplay_against_contract(first_output, contract, recent)
    val_cat = validate_roleplay_block_catastrophic(first_output, [])

    needs_retry = not val_cat.ok or first_audit.hard_fail
    retry_triggered = needs_retry
    retry_instruction = ""
    retry_output = ""
    retry_audit: RoleplayQualityAudit | None = None
    final_output = first_output
    final_source = "first_pass"
    picked_better_reason = ""

    if needs_retry:
        if first_audit.hard_fail:
            retry_instruction = build_contract_retry_instruction(contract, first_audit)
        else:
            retry_instruction = build_roleplay_retry_instruction(reasons=val_cat.hard_codes)
        retry_output = sc.get("retry_output") or RETRY_FIXTURES.get(sc["name"], "")
        if not retry_output:
            retry_output = "(no retry fixture - pipeline would call Ollama)"
        retry_audit = audit_roleplay_against_contract(retry_output, contract, recent)

        if first_audit.hard_fail:
            final_output, final_source = pick_better_roleplay_output(
                first_output, retry_output, contract, recent
            )
            picked_better_reason = _picked_better_reason(
                first_audit, retry_audit, final_source
            )
        else:
            final_output = retry_output
            final_source = "retry"
            picked_better_reason = "catastrophic first_pass; live pipeline ships retry"
    else:
        retry_audit = None

    final_audit = audit_roleplay_against_contract(final_output, contract, recent)

    # Scene state from final shipped output only (not first pass).
    session.scenario = ScenarioContext(current_outfit=list(MAKima_OUTFIT))
    session.scene_state = None
    state, _changes, trace = apply_roleplay_scene_update(
        session, character, final_output, user_message=user_message
    )
    _, image_tags = build_sd_prompt(
        character, session.scenario, general, scene_state=state
    )

    scene_ok, scene_note = _scene_state_ok(
        sc["name"],
        session.scenario.current_outfit,
        session.scenario.current_position,
        image_tags,
    )
    overall = final_audit.ok and scene_ok

    # Acceptance checks (probe self-validation).
    if not first_audit.ok and first_audit.hard_fail and not retry_triggered:
        raise AssertionError(
            f"{sc['name']}: first_audit hard_fail but retry_triggered is false"
        )
    if (
        retry_audit
        and first_audit.hard_fail
        and not retry_audit.hard_fail
        and final_output != retry_output
    ):
        raise AssertionError(
            f"{sc['name']}: retry_audit better but final_output is not retry_output"
        )

    return {
        "name": sc["name"],
        "user_message": user_message,
        "contract_user_move": contract.user_move,
        "first_output": first_output,
        "first_audit": _audit_dict(first_audit),
        "catastrophic_first_ok": val_cat.ok,
        "catastrophic_hard_codes": val_cat.hard_codes,
        "retry_triggered": retry_triggered,
        "retry_instruction_excerpt": (retry_instruction or "")[:500],
        "retry_output": retry_output,
        "retry_audit": _audit_dict(retry_audit) if retry_audit else None,
        "final_output": final_output,
        "final_audit": _audit_dict(final_audit),
        "final_source": final_source,
        "picked_better_reason": picked_better_reason,
        "scene_state_before": scene_state_before,
        "extracted_actions": trace.get("assistant_actions", []),
        "scene_state_after": state.model_dump(),
        "applied_changes": trace.get("applied_changes"),
        "current_outfit": session.scenario.current_outfit,
        "current_position": session.scenario.current_position,
        "image_tags": image_tags,
        "scene_state_ok": scene_ok,
        "scene_state_note": scene_note,
        "overall": overall,
        "status": "PASS" if overall else "FAILED",
    }


def run_probe(character_id: str) -> dict:
    character = _character()
    general = GeneralTags(tags=[])
    scenarios = [
        simulate_live_pipeline(
            sc,
            character=character,
            session=SessionData(
                character_id=character_id,
                scenario=ScenarioContext(current_outfit=list(MAKima_OUTFIT)),
                updated_at="2026-01-01T00:00:00Z",
            ),
            general=general,
        )
        for sc in SCENARIOS
    ]
    return {"character_id": character_id, "scenarios": scenarios}


def _summary_row(sc: dict) -> dict[str, str]:
    retry_audit = sc.get("retry_audit") or {}
    return {
        "Scenario": sc["name"],
        "First OK": str(sc["first_audit"]["ok"]),
        "Retry Triggered": str(sc["retry_triggered"]),
        "Retry OK": str(retry_audit.get("ok", "n/a")),
        "Final OK": str(sc["final_audit"]["ok"]),
        "Final Source": sc["final_source"],
        "Scene State OK": str(sc["scene_state_ok"]),
        "Overall": sc["status"],
    }


def _render_markdown(report: dict) -> str:
    lines = [
        "# Roleplay execution probe",
        "",
        "Simulates live pipeline: first pass -> audit -> retry (fixture) -> pick-better -> "
        "final audit -> scene state on **final_output** only.",
        "",
        "## Summary",
        "",
        "| Scenario | First OK | Retry Triggered | Retry OK | Final OK | Final Source | Scene State OK | Overall |",
        "|----------|----------|-----------------|----------|----------|--------------|----------------|---------|",
    ]
    for sc in report["scenarios"]:
        row = _summary_row(sc)
        lines.append(
            f"| {row['Scenario']} | {row['First OK']} | {row['Retry Triggered']} | "
            f"{row['Retry OK']} | {row['Final OK']} | {row['Final Source']} | "
            f"{row['Scene State OK']} | **{row['Overall']}** |"
        )
    lines.append("")

    for sc in report["scenarios"]:
        status = sc["status"]
        lines.append(f"## {sc['name']} - {status}")
        if status == "FAILED":
            lines.append("")
            lines.append(
                "> **FAILED** - final_audit or scene_state requirements not met. "
                "Do not treat scene-state success on a bad first pass as overall pass."
            )
        lines.append("")
        lines.append(f"- **user_message:** {sc['user_message'][:200]}")
        lines.append(f"- **contract:** `{sc['contract_user_move']}`")
        fa = sc["first_audit"]
        lines.append(
            f"- **first_audit:** ok={fa['ok']} hard_fail={fa['hard_fail']} "
            f"warnings={fa['warnings']} reasons={fa['reasons']}"
        )
        lines.append(
            f"  - action_request_satisfied={fa.get('action_request_satisfied')} "
            f"repeated_challenge_severity={fa.get('repeated_challenge_severity')}"
        )
        lines.append(f"- **retry_triggered:** {sc['retry_triggered']}")
        if sc["retry_triggered"]:
            lines.append(
                f"- **retry_audit:** ok={sc['retry_audit']['ok']} reasons={sc['retry_audit']['reasons']}"
            )
            lines.append(f"- **retry_instruction (excerpt):**")
            lines.append("```")
            lines.append(sc["retry_instruction_excerpt"][:400])
            lines.append("```")
            lines.append(f"- **retry_output (excerpt):** {sc['retry_output'][:200]}...")
        fin = sc["final_audit"]
        lines.append(
            f"- **final_audit:** ok={fin['ok']} hard_fail={fin['hard_fail']} "
            f"warnings={fin['warnings']} reasons={fin['reasons']}"
        )
        lines.append(
            f"  - action_request_satisfied={fin.get('action_request_satisfied')} "
            f"boundary_agency_denied={fin.get('boundary_agency_denied')} "
            f"repeated_challenge_severity={fin.get('repeated_challenge_severity')}"
        )
        lines.append(f"- **final_source:** `{sc['final_source']}` - {sc['picked_better_reason']}")
        lines.append(f"- **final_output (excerpt):** {sc['final_output'][:200]}...")
        lines.append(f"- **scene_state_ok:** {sc['scene_state_ok']} ({sc['scene_state_note']})")
        lines.append(f"- **current_outfit:** {sc['current_outfit']}")
        lines.append(f"- **current_position:** {sc['current_position']}")
        lines.append(f"- **image_tags:** {sc['image_tags'][:280]}...")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--character", default="makima")
    args = parser.parse_args()
    report = run_probe(args.character)
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "roleplay_execution_probe.json"
    md_path = reports_dir / "roleplay_execution_probe.md"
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
