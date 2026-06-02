import asyncio
import difflib
import json
import logging
import re
import time
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.adetailer import (
    build_adetailer_alwayson_scripts,
    extract_adetailer_from_info,
    summarize_adetailer_request,
)
from backend.characters_store import get_character, list_characters, save_character, update_character
from backend.chat_burst import (
    BurstReplyResult,
    BurstValidation,
    _last_user_message,
    _quality_cfg,
    build_burst_turn_instruction,
    build_quality_retry_instruction,
    filter_history_for_prompt,
    max_llm_retries,
    normalize_burst_messages,
    parse_burst_messages,
    pick_post_image_delay_ms,
    stagger_config_payload,
    merge_catastrophic_and_audit_validation,
    validate_burst_turn,
    validate_burst_turn_catastrophic,
)
from backend.chat_repair import (
    CATASTROPHIC_EMPTY_PLACEHOLDER,
    catastrophic_empty_fallback_burst,
    is_emergency_fallback_content,
    strip_legacy_emergency_bursts,
)
from backend.chat_roleplay import (
    build_roleplay_retry_instruction,
    build_roleplay_turn_instruction,
    clean_roleplay_output,
    format_roleplay_block,
    get_response_mode,
    roleplay_num_predict,
    roleplay_to_messages,
    sync_outfit_from_confirmed_roleplay_text,
    validate_roleplay_block_catastrophic,
)
from backend.chat_trace import async_latency_span, chat_trace, finish_turn, start_turn
from backend.config import CONFIG, ROOT
from backend.context_sync import sync_character_expression_from_chat, sync_scenario_context
from backend.data_store import (
    apply_scenario_patch,
    apply_scenario_update,
    default_required_general_tags,
    image_data_url,
    load_general_tags,
    load_session,
    reset_session,
    save_general_tags,
    save_image,
    save_session,
)
from backend.image_prompt import build_negative_prompt, build_sd_prompt, image_prompt_meta
from backend.models import (
    CharacterCreate,
    ChatMessage,
    ChatRequest,
    GenerateImageRequest,
    GeneralTags,
    GeneralTagsUpdateRequest,
    SessionUpdateRequest,
)
from backend.ollama_client import OllamaClient, format_ollama_error
from backend.prompt_builder import build_example_few_shot_messages, build_system_prompt
from backend.sd_client import StableDiffusionClient
from backend.tag_parse import flatten_tags, normalize_tag_field
from backend.think_filter import clean_model_output_for_chat
from backend.roleplay_quality import (
    audit_roleplay_against_contract,
    build_contract_retry_instruction,
    pick_better_roleplay_output,
)
from backend.scene_state import (
    apply_scenario_to_scene_state,
    clamp_scenario_outfit_to_scene_state,
    clamp_scenario_position_to_scene_state,
    ensure_scene_state,
)
from backend.scene_state_diff import (
    _last_turn_messages,
    llm_background_enabled,
    llm_extractor_enabled,
    sync_scene_state_deterministic,
    sync_scene_state_llm_diff_background,
)
from backend.turn_contract import (
    build_turn_intent_contract,
    recent_assistant_texts_from_history,
)
from backend.visual_tag_sync import sync_visual_tags_from_confirmed_roleplay_text

_warm_task: asyncio.Task | None = None



@asynccontextmanager
async def lifespan(app: FastAPI):
    if CONFIG["ollama"].get("warm_on_startup", True):
        asyncio.create_task(_prepare_ollama_for_chat())
    yield


app = FastAPI(title="Character Chat", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ollama = OllamaClient()
sd = StableDiffusionClient()
image_generation_lock = asyncio.Lock()
_chat_locks: dict[str, asyncio.Lock] = {}
_pending_chat_replies: set[str] = set()
_ollama_unloaded_for_sd = False
_background_scene_diff_tasks: set[asyncio.Task] = set()


def _chat_lock(character_id: str) -> asyncio.Lock:
    if character_id not in _chat_locks:
        _chat_locks[character_id] = asyncio.Lock()
    return _chat_locks[character_id]

FRONTEND_DIR = ROOT / "frontend"


async def _cancel_warm_task() -> None:
    global _warm_task
    task = _warm_task
    if task is None or task.done():
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    _warm_task = None


async def _prepare_ollama_for_chat() -> None:
    """Give Ollama the GPU: cancel background warm, unload SD if chat model is not loaded."""
    global _ollama_unloaded_for_sd
    await _cancel_warm_task()

    if await ollama.is_model_loaded():
        return

    await sd.interrupt()
    await sd.wait_until_idle(timeout=5.0)
    await sd.unload_checkpoint()
    _ollama_unloaded_for_sd = False


def _schedule_warm_ollama() -> None:
    global _warm_task

    async def _run() -> None:
        try:
            await _prepare_ollama_for_chat()
            await ollama.warm_model()
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    _warm_task = asyncio.create_task(_run())


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", text.lower())).strip()


def _is_repetitive_reply(reply: str, history_messages: list) -> bool:
    normalized = _normalize_text(reply)
    if len(normalized) < 24:
        return False

    recent_assistant = [m.content for m in history_messages if m.role == "assistant"][-3:]
    for old in recent_assistant:
        ratio = difflib.SequenceMatcher(None, normalized, _normalize_text(old)).ratio()
        if ratio >= 0.75:
            return True

    long_parts = [p.strip() for p in re.split(r"[.!?\n]+", reply) if len(p.strip()) >= 24]
    if len(long_parts) >= 3:
        seen: dict[str, int] = {}
        for part in long_parts:
            key = _normalize_text(part)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] >= 2:
                return True
    return False


def _has_internal_loops(reply: str) -> bool:
    lines = [ln.strip() for ln in reply.splitlines() if ln.strip()]
    if len(lines) < 4:
        return False
    seen: dict[str, int] = {}
    for line in lines:
        key = _normalize_text(line)
        if len(key) < 16:
            continue
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= 2:
            return True
    return False


def _is_reasoning_leak(reply: str) -> bool:
    lower = reply.lower()
    if "redacted_thinking" in lower or "</think" in lower:
        return True
    if "the user has been given a response" in lower:
        return True
    if reply.strip().startswith(", the user"):
        return True
    return False


def _has_too_many_action_lines(reply: str) -> bool:
    lines = [ln.strip() for ln in reply.splitlines() if ln.strip()]
    if not lines:
        return False
    action_lines = [ln for ln in lines if ln.startswith("*") and ln.endswith("*")]
    return len(action_lines) >= 2 and (len(action_lines) / len(lines)) > 0.4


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


def _session_needs_reply(session) -> bool:
    return bool(session.messages) and session.messages[-1].role == "user"


def _normalize_session_roles(session) -> bool:
    changed = False
    viewer_tags = normalize_tag_field(session.scenario.viewer_position, field="viewer_position")
    if viewer_tags != session.scenario.viewer_position:
        session.scenario.viewer_position = viewer_tags
        changed = True
    char_tags = normalize_tag_field(session.scenario.current_position, field="current_position")
    if char_tags != session.scenario.current_position:
        session.scenario.current_position = char_tags
        changed = True
    expr_tags = normalize_tag_field(
        session.scenario.character_expression, field="character_expression"
    )
    if expr_tags != session.scenario.character_expression:
        session.scenario.character_expression = expr_tags
        changed = True
    aux_tags = flatten_tags(session.scenario.auxiliary_image_tags)
    if aux_tags != session.scenario.auxiliary_image_tags:
        session.scenario.auxiliary_image_tags = aux_tags
        changed = True
    return changed


def _load_session_normalized(character):
    session = load_session(character)
    if _normalize_session_roles(session):
        save_session(session)
    return session


def _should_run_context_sync(session) -> bool:
    sync_cfg = CONFIG.get("context_sync", {})
    if not bool(sync_cfg.get("enabled", True)):
        return False
    if bool(sync_cfg.get("skip_while_image_busy", False)) and image_generation_lock.locked():
        return False
    every_n = int(sync_cfg.get("run_every_n_turns", 1))
    if every_n <= 1:
        return True
    user_turns = sum(1 for m in session.messages if m.role == "user")
    return user_turns % every_n == 0


async def _run_context_sync_after_reply(character, session, general_tags) -> dict | None:
    if not _should_run_context_sync(session):
        return None
    sync_cfg = CONFIG.get("context_sync", {})
    max_scan = int(sync_cfg.get("max_messages_for_scan", 0))
    scan_messages = session.messages
    if max_scan > 0:
        scan_messages = session.messages[-max_scan:]
    timeout = float(sync_cfg.get("timeout_seconds", 90))
    try:
        async with async_latency_span("context_sync"):
            patch, _ = await sync_scenario_context(
                ollama=ollama,
                character=character,
                scenario=session.scenario,
                general_tags=general_tags,
                messages=scan_messages,
                timeout_seconds=timeout,
            )
        session.scenario = apply_scenario_patch(session.scenario, patch)
        clamp_scenario_outfit_to_scene_state(session)
        _dropped, clamp_trace = clamp_scenario_position_to_scene_state(session)
        try:
            chat_trace("scene_position_clamp", **clamp_trace)
        except Exception:
            pass
        save_session(session)
        return session.scenario.model_dump()
    except Exception as exc:
        logger.warning("context_sync failed: %s", exc)
        return None


def _last_assistant_content(session) -> str:
    for msg in reversed(session.messages):
        if msg.role == "assistant" and msg.content.strip():
            return msg.content.strip()
    return ""


def _apply_roleplay_outfit_sync(session, assistant_text: str) -> list[str]:
    """Sync scenario outfit from confirmed assistant roleplay actions."""
    outfit_before = list(session.scenario.current_outfit)
    updated, removed, trace = sync_outfit_from_confirmed_roleplay_text(
        outfit_before, assistant_text
    )
    if not removed:
        return []
    session.scenario.current_outfit = updated
    try:
        excerpt = (assistant_text or "")[:240]
        chat_trace(
            "roleplay_outfit_sync",
            response_mode="roleplay_block",
            outfit_before=outfit_before,
            assistant_text_excerpt=excerpt,
            removed_tags=removed,
            outfit_after=updated,
            action_spans=trace.get("action_spans", []),
            candidate_worn_targets=trace.get("candidate_worn_targets", []),
            matched_outfit_tags=trace.get("matched_outfit_tags", []),
            removal_pattern_matched=trace.get("removal_pattern_matched", []),
            removal_pattern_group=trace.get("removal_pattern_group", []),
            negation_detected=trace.get("negation_detected", False),
        )
    except Exception:
        pass
    return removed


def _apply_roleplay_visual_sync(session, assistant_text: str) -> bool:
    """Sync scenario visual pose/scene tags from confirmed assistant roleplay actions."""
    scenario, trace = sync_visual_tags_from_confirmed_roleplay_text(
        session.scenario, assistant_text
    )
    added = (
        trace.get("added_character_position_tags")
        or trace.get("added_viewer_position_tags")
        or trace.get("added_scene_tags")
    )
    if not added:
        return False
    session.scenario = scenario
    try:
        chat_trace(
            "roleplay_visual_sync",
            response_mode="roleplay_block",
            action_spans=trace.get("detected_action_spans", []),
            added_character_position_tags=trace.get("added_character_position_tags", []),
            added_viewer_position_tags=trace.get("added_viewer_position_tags", []),
            added_scene_tags=trace.get("added_scene_tags", []),
            removed_conflicting_tags=trace.get("removed_conflicting_tags", []),
            scenario_before=trace.get("scenario_before"),
            scenario_after=trace.get("scenario_after"),
        )
    except Exception:
        pass
    return True


async def _apply_roleplay_scenario_sync(
    session,
    character,
    assistant_text: str,
    *,
    user_message: str = "",
) -> bool:
    """Stage A deterministic scene sync + optional stage B background diff."""
    before_outfit = list(session.scenario.current_outfit)
    before_pos = list(session.scenario.current_position)
    t0 = time.perf_counter()
    _, changes, trace, need_llm = await sync_scene_state_deterministic(
        session,
        character,
        user_message=user_message,
        assistant_text=assistant_text,
    )
    deterministic_ms = round((time.perf_counter() - t0) * 1000, 2)
    llm_scheduled = False
    llm_ms = None
    llm_timeout = False
    scenario_updated_event_sent = False

    async def _background_llm() -> None:
        nonlocal llm_ms, llm_timeout, scenario_updated_event_sent
        if not llm_extractor_enabled() or not llm_background_enabled():
            return
        t1 = time.perf_counter()
        try:
            changed, llm_changes, llm_trace = await sync_scene_state_llm_diff_background(
                session,
                character,
                user_message=user_message,
                assistant_text=assistant_text,
                ollama=ollama,
            )
            llm_ms = round((time.perf_counter() - t1) * 1000, 2)
            if changed:
                save_session(session)
                scenario_updated_event_sent = True
            try:
                chat_trace(
                    "scene_state_llm_background",
                    changed=changed,
                    llm_trace=llm_trace,
                    applied_changes={
                        "removed_worn": llm_changes.removed_worn,
                        "added_pose_tags": llm_changes.added_pose_tags,
                        "position_updates": llm_changes.position_updates,
                        "object_updates": llm_changes.object_updates,
                    },
                )
            except Exception:
                pass
        except TimeoutError:
            llm_timeout = True
        except Exception:
            pass

    changed = (
        before_outfit != session.scenario.current_outfit
        or before_pos != session.scenario.current_position
        or bool(changes.removed_worn)
        or bool(changes.added_pose_tags)
        or bool(changes.position_updates)
    )

    if need_llm and llm_extractor_enabled() and llm_background_enabled():
        task = asyncio.create_task(_background_llm())
        _background_scene_diff_tasks.add(task)
        task.add_done_callback(_background_scene_diff_tasks.discard)
        llm_scheduled = True

    try:
        chat_trace(
            "scene_state_apply",
            scene_state_before=trace.get("scene_state_before"),
            scene_state_after=trace.get("scene_state_after"),
            applied_changes=trace.get("applied_changes"),
            user_actions=trace.get("deterministic", {}).get("user_actions"),
            assistant_actions=trace.get("deterministic", {}).get("assistant_actions"),
            body_pose_tags_before=trace.get("body_pose_tags_before"),
            body_pose_tags_after=trace.get("body_pose_tags_after"),
            scenario_current_position_before=trace.get("scenario_current_position_before"),
            scenario_current_position_after=trace.get("scenario_current_position_after"),
            dropped_position_tags=trace.get("dropped_position_tags"),
            scene_sync_path=trace.get("path"),
            scene_sync_unhandled=trace.get("unhandled"),
            scene_sync_llm=trace.get("llm"),
            scene_sync_needs_llm=need_llm,
        )
        chat_trace(
            "scene_state_sync_timing",
            deterministic_ms=deterministic_ms,
            llm_diff_scheduled=llm_scheduled,
            llm_diff_ms=llm_ms,
            llm_diff_timeout=llm_timeout,
            sync_blocked_chat_response=False,
            scenario_updated_event_sent=scenario_updated_event_sent,
        )
    except Exception:
        pass
    return changed


def _validate_generation_pair(
    burst_list: list[str],
    raw_text: str,
    *,
    last_user: str,
    session,
) -> tuple[BurstValidation, BurstValidation, BurstValidation]:
    kw = dict(
        last_user_message=last_user,
        reasoning_leak=_is_reasoning_leak(raw_text),
        too_many_action_lines=_has_too_many_action_lines(raw_text),
    )
    catastrophic = validate_burst_turn_catastrophic(
        burst_list, raw_text, session.messages, **kw
    )
    audit = validate_burst_turn(burst_list, raw_text, session.messages, **kw)
    merged = merge_catastrophic_and_audit_validation(catastrophic, audit)
    return catastrophic, audit, merged


def _apply_conservative_fallback(
    *,
    bursts: list[str],
    raw: str,
    val_cat: BurstValidation,
    val_report: BurstValidation,
    final_source: str,
    last_user: str,
    session,
    model_messages: list[str],
) -> tuple[list[str], str, BurstValidation, str, str, bool, bool]:
    """Ship model text when possible; never expose legacy emergency-handler prose."""
    fallback_suppressed_repeat = False

    def _finish(
        out: list[str],
        out_raw: str,
        val: BurstValidation,
        src: str,
        origin: str,
        *,
        emergency_used: bool = False,
    ) -> tuple[list[str], str, BurstValidation, str, str, bool, bool]:
        stripped = strip_legacy_emergency_bursts(out)
        stripped_raw = (
            out_raw
            if len(stripped) == len(out)
            else " || ".join(stripped)
        )
        return (
            stripped,
            stripped_raw,
            val,
            src,
            origin,
            emergency_used,
            fallback_suppressed_repeat,
        )

    if val_cat.ok:
        return _finish(bursts, raw, val_report, final_source, "model")

    cleaned = strip_legacy_emergency_bursts(
        [b for b in (model_messages or bursts) if b.strip()]
    )
    try:
        chat_trace(
            "catastrophic_after_retry",
            final_source=final_source,
            catastrophic_hard_codes=val_cat.hard_codes,
            cleaned_bubble_count=len(cleaned),
        )
    except Exception:
        pass

    if cleaned:
        use_raw = raw if (raw or "").strip() else " || ".join(cleaned)
        _, _, merged = _validate_generation_pair(
            cleaned, use_raw, last_user=last_user, session=session
        )
        fallback_suppressed_repeat = True
        try:
            chat_trace(
                "fallback_shipped_cleaned_retry",
                shipped_source=final_source or "retry",
                bubble_count=len(cleaned),
            )
        except Exception:
            pass
        ship_source = final_source if final_source != "first_pass" else "retry"
        return _finish(cleaned, use_raw, merged, ship_source, "model")

    placeholder = catastrophic_empty_fallback_burst(model_messages or bursts, last_user)
    placeholder_raw = " || ".join(placeholder)
    _, _, placeholder_report = _validate_generation_pair(
        placeholder, placeholder_raw, last_user=last_user, session=session
    )
    try:
        chat_trace(
            "emergency_fallback_used",
            catastrophic_ok=False,
            visible_placeholder=CATASTROPHIC_EMPTY_PLACEHOLDER,
        )
    except Exception:
        pass
    return _finish(
        placeholder,
        placeholder_raw,
        placeholder_report,
        "fallback",
        "deterministic_repair",
        emergency_used=True,
    )


def _validate_roleplay_pair(
    block: str,
    *,
    last_user: str,
) -> tuple[BurstValidation, BurstValidation]:
    del last_user
    kw = dict(reasoning_leak=_is_reasoning_leak(block))
    catastrophic = validate_roleplay_block_catastrophic(block, [], **kw)
    return catastrophic, catastrophic


def _apply_roleplay_conservative_fallback(
    *,
    block: str,
    val_cat: BurstValidation,
    val_report: BurstValidation,
    final_source: str,
) -> tuple[list[str], str, BurstValidation, str, str, bool, bool]:
    """Ship roleplay block when possible; never expose legacy emergency-handler prose."""
    fallback_suppressed_repeat = False
    stripped_list = strip_legacy_emergency_bursts(roleplay_to_messages(block))
    block = stripped_list[0] if stripped_list else ""

    def _finish(
        out_block: str,
        val: BurstValidation,
        src: str,
        origin: str,
        *,
        emergency_used: bool = False,
    ) -> tuple[list[str], str, BurstValidation, str, str, bool, bool]:
        text = format_roleplay_block((out_block or "").strip())
        messages = [text] if text else []
        return (
            messages,
            text,
            val,
            src,
            origin,
            emergency_used,
            fallback_suppressed_repeat,
        )

    if val_cat.ok and block.strip():
        return _finish(block, val_report, final_source, "model")

    if block.strip() and not is_emergency_fallback_content(block):
        try:
            chat_trace(
                "roleplay_catastrophic_after_retry",
                final_source=final_source,
                catastrophic_hard_codes=val_cat.hard_codes,
                cleaned_chars=len(block),
            )
        except Exception:
            pass
        fallback_suppressed_repeat = True
        try:
            chat_trace(
                "roleplay_fallback_shipped_cleaned_retry",
                shipped_source=final_source or "retry",
            )
        except Exception:
            pass
        ship_source = final_source if final_source != "first_pass" else "retry"
        return _finish(block, val_report, ship_source, "model")

    try:
        chat_trace(
            "roleplay_catastrophic_after_retry",
            final_source=final_source,
            catastrophic_hard_codes=val_cat.hard_codes,
            cleaned_chars=len(block),
        )
    except Exception:
        pass

    placeholder = catastrophic_empty_fallback_burst([], "")
    try:
        chat_trace(
            "roleplay_emergency_fallback_used",
            catastrophic_ok=False,
            visible_placeholder=CATASTROPHIC_EMPTY_PLACEHOLDER,
        )
    except Exception:
        pass
    return _finish(
        placeholder[0],
        val_report,
        "fallback",
        "deterministic_repair",
        emergency_used=True,
    )


async def _produce_roleplay_block_reply(
    character,
    session,
    general_tags,
    *,
    chat_timeout: float,
) -> BurstReplyResult:
    qcfg = _quality_cfg()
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
    scene_state = ensure_scene_state(session, character)
    contract = build_turn_intent_contract(
        last_user,
        recent_assistant_texts_from_history(session.messages),
        session.scenario,
    )
    try:
        chat_trace(
            "roleplay_turn_contract",
            latest_user_message=last_user,
            contract_user_move=contract.user_move,
            allows_challenge_ending=contract.allows_challenge_ending,
        )
    except Exception:
        pass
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
        style_from_examples=bool(character.example_dialogues),
    )
    style_prefix = build_example_few_shot_messages(
        character, response_mode="roleplay_block"
    )
    base_messages = ollama.to_ollama_messages(
        system_prompt,
        history,
        turn_suffix=turn_suffix,
        prefix_messages=style_prefix,
    )
    chat_options = {"num_predict": roleplay_num_predict()}

    try:
        chat_trace(
            "roleplay_start",
            history_count_sent=len(history),
            system_prompt_chars=len(system_prompt),
            quality_mode=qcfg.get("quality_mode"),
            num_predict=chat_options["num_predict"],
        )
    except Exception:
        pass

    final_source = "first_pass"
    text_origin = "model"

    async def _generate(msgs: list[dict]) -> str:
        raw = await ollama.chat(
            msgs,
            timeout=chat_timeout,
            options_override=chat_options,
        )
        return clean_roleplay_output(raw)

    raw = await _generate(base_messages)
    model_raw_output = raw
    model_block = raw
    try:
        chat_trace(
            "roleplay_first_pass",
            raw_first_output=raw,
            final_source="first_pass",
        )
    except Exception:
        pass

    val_cat, val_report = _validate_roleplay_pair(raw, last_user=last_user)
    quality_audit = audit_roleplay_against_contract(
        raw,
        contract,
        recent_assistant_texts_from_history(session.messages),
        scene_state=scene_state,
    )
    try:
        chat_trace(
            "roleplay_quality_audit",
            ok=quality_audit.ok,
            hard_fail=quality_audit.hard_fail,
            reasons=quality_audit.reasons,
            warnings=quality_audit.warnings,
        )
    except Exception:
        pass
    validation_failures = val_report.hard_codes + val_report.warning_codes + quality_audit.reasons

    first_pass_raw = raw
    needs_retry = not val_cat.ok or quality_audit.hard_fail
    if needs_retry:
        retry_content = (
            build_contract_retry_instruction(contract, quality_audit)
            if quality_audit.hard_fail
            else build_roleplay_retry_instruction(reasons=val_cat.hard_codes)
        )
        retry_messages = base_messages + [
            {"role": "assistant", "content": raw or "(empty)"},
            {"role": "user", "content": retry_content},
        ]
        try:
            chat_trace(
                "roleplay_retry",
                retry_types="contract" if quality_audit.hard_fail else "catastrophic",
                failed_codes=val_cat.hard_codes + quality_audit.reasons,
            )
        except Exception:
            pass
        retry_raw = await _generate(retry_messages)
        model_raw_output = retry_raw
        model_block = retry_raw
        if quality_audit.hard_fail:
            raw, pick_src = pick_better_roleplay_output(
                first_pass_raw,
                retry_raw,
                contract,
                recent_assistant_texts_from_history(session.messages),
                scene_state=scene_state,
            )
            final_source = pick_src
        else:
            raw = retry_raw
            final_source = "retry"
        val_cat, val_report = _validate_roleplay_pair(raw, last_user=last_user)
        quality_audit = audit_roleplay_against_contract(
            raw,
            contract,
            recent_assistant_texts_from_history(session.messages),
            scene_state=scene_state,
        )
        validation_failures = val_report.hard_codes + val_report.warning_codes + quality_audit.reasons
        try:
            chat_trace(
                "roleplay_retry_result",
                final_source=final_source,
                catastrophic_ok=val_cat.ok,
                quality_ok=quality_audit.ok,
                catastrophic_hard=val_cat.hard_codes,
                quality_reasons=quality_audit.reasons,
            )
        except Exception:
            pass

    (
        result,
        raw,
        val,
        final_source,
        text_origin,
        emergency_fallback_used,
        fallback_suppressed_repeat,
    ) = _apply_roleplay_conservative_fallback(
        block=raw,
        val_cat=val_cat,
        val_report=val_report,
        final_source=final_source,
    )
    validation_failures = val.hard_codes + val.warning_codes
    try:
        finish_turn(
            final_source=final_source,
            text_origin=text_origin,
            validation_failures=validation_failures,
            final_bursts=result,
            model_bursts=roleplay_to_messages(model_block),
            model_raw_output=model_raw_output,
            parsed_bursts=result,
            runtime_validation_ok=val.ok,
            emergency_fallback_used=emergency_fallback_used,
            fallback_suppressed_repeat=fallback_suppressed_repeat,
            catastrophic_hard_codes=val_cat.hard_codes,
            response_mode="roleplay_block",
        )
    except Exception:
        pass
    return BurstReplyResult(
        messages=result,
        final_source=final_source,
        runtime_validation=val,
        raw_output=raw,
        text_origin=text_origin,
        model_raw_output=model_raw_output,
        model_messages=roleplay_to_messages(model_block),
        emergency_fallback_used=emergency_fallback_used,
        fallback_suppressed_repeat=fallback_suppressed_repeat,
        catastrophic_hard_codes=val_cat.hard_codes,
    )


async def _produce_chat_reply(
    character,
    session,
    general_tags,
    *,
    chat_timeout: float,
) -> BurstReplyResult:
    return await _produce_roleplay_block_reply(
        character, session, general_tags, chat_timeout=chat_timeout
    )


async def _produce_burst_reply(
    character,
    session,
    general_tags,
    *,
    chat_timeout: float,
) -> BurstReplyResult:
    qcfg = _quality_cfg()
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
    system_prompt = build_system_prompt(
        character, session.scenario, general_tags, response_mode="burst"
    )
    turn_suffix = build_burst_turn_instruction(
        session.messages,
        style_from_examples=bool(character.example_dialogues),
    )
    style_prefix = build_example_few_shot_messages(character, response_mode="burst")
    base_messages = ollama.to_ollama_messages(
        system_prompt,
        history,
        turn_suffix=turn_suffix,
        prefix_messages=style_prefix,
    )

    try:
        chat_trace(
            "burst_start",
            history_count_sent=len(history),
            system_prompt_chars=len(system_prompt),
            quality_mode=qcfg.get("quality_mode"),
        )
    except Exception:
        pass

    final_source = "first_pass"
    text_origin = "model"
    validation_failures: list[str] = []

    async def _generate(msgs: list[dict]) -> tuple[str, list[str]]:
        r = clean_model_output_for_chat(
            (await ollama.chat(msgs, timeout=chat_timeout)).strip()
        )
        r = _compress_repeated_lines(r)
        b = normalize_burst_messages(parse_burst_messages(r))
        return r, b

    raw, bursts = await _generate(base_messages)
    model_raw_output = raw
    model_messages = list(bursts)
    try:
        chat_trace(
            "burst_first_pass",
            raw_first_output=raw,
            parsed_bursts=bursts,
            final_source="first_pass",
        )
    except Exception:
        pass

    val_cat, val_audit, val_report = _validate_generation_pair(
        bursts, raw, last_user=last_user, session=session
    )
    validation_failures = val_report.hard_codes + val_report.warning_codes

    if not val_cat.ok:
        retry_messages = base_messages + [
            {"role": "assistant", "content": raw or "(empty)"},
            {
                "role": "user",
                "content": build_quality_retry_instruction(
                    format_fix="rigid_action_dialogue" in val_cat.hard_codes
                    or "dialogue_inside_asterisks" in val_cat.hard_codes,
                    generic_fix=False,
                    reasons=val_cat.hard_codes,
                    last_user_message=last_user,
                ),
            },
        ]
        try:
            chat_trace(
                "burst_retry",
                retry_types="catastrophic",
                failed_codes=val_cat.hard_codes,
            )
        except Exception:
            pass
        retry_raw, retry_bursts = await _generate(retry_messages)
        model_raw_output = retry_raw
        model_messages = list(retry_bursts)
        raw, bursts = retry_raw, retry_bursts
        final_source = "retry"
        val_cat, val_audit, val_report = _validate_generation_pair(
            bursts, raw, last_user=last_user, session=session
        )
        validation_failures = val_report.hard_codes + val_report.warning_codes
        try:
            chat_trace(
                "burst_retry_result",
                final_source="retry",
                catastrophic_ok=val_cat.ok,
                catastrophic_hard=val_cat.hard_codes,
            )
        except Exception:
            pass

    if not bursts and raw:
        bursts = normalize_burst_messages([raw.strip()])
        model_messages = list(bursts)

    result = [b for b in bursts if b.strip()]
    (
        result,
        raw,
        val,
        final_source,
        text_origin,
        emergency_fallback_used,
        fallback_suppressed_repeat,
    ) = _apply_conservative_fallback(
        bursts=result,
        raw=raw,
        val_cat=val_cat,
        val_report=val_report,
        final_source=final_source,
        last_user=last_user,
        session=session,
        model_messages=model_messages,
    )
    validation_failures = val.hard_codes + val.warning_codes
    try:
        finish_turn(
            final_source=final_source,
            text_origin=text_origin,
            validation_failures=validation_failures,
            final_bursts=result,
            model_bursts=model_messages,
            model_raw_output=model_raw_output,
            parsed_bursts=result,
            runtime_validation_ok=val.ok,
            emergency_fallback_used=emergency_fallback_used,
            fallback_suppressed_repeat=fallback_suppressed_repeat,
            catastrophic_hard_codes=val_cat.hard_codes,
        )
    except Exception:
        pass
    return BurstReplyResult(
        messages=result,
        final_source=final_source,
        runtime_validation=val,
        raw_output=raw,
        text_origin=text_origin,
        model_raw_output=model_raw_output,
        model_messages=model_messages,
        emergency_fallback_used=emergency_fallback_used,
        fallback_suppressed_repeat=fallback_suppressed_repeat,
        catastrophic_hard_codes=val_cat.hard_codes,
    )


async def _drain_pending_chat(character_id: str) -> tuple[BurstReplyResult | None, str]:
    """Reply to user messages queued while an image was generating."""
    was_pending = character_id in _pending_chat_replies
    _pending_chat_replies.discard(character_id)

    character = get_character(character_id)
    session = _load_session_normalized(character)
    response_mode = "roleplay_block"
    if not was_pending and not _session_needs_reply(session):
        return None, response_mode

    lock = _chat_lock(character_id)
    if lock.locked():
        return None, response_mode

    async with lock:
        await _prepare_ollama_for_chat()
        await asyncio.sleep(pick_post_image_delay_ms() / 1000.0)

        general_tags = load_general_tags()
        chat_timeout = float(CONFIG["ollama"].get("chat_timeout_seconds", 180))
        try:
            reply = await _produce_chat_reply(
                character,
                session,
                general_tags,
                chat_timeout=chat_timeout,
            )
        except Exception:
            return None, response_mode

        if not reply.messages:
            return None, response_mode

        content = format_roleplay_block(reply.messages[0])
        reply.messages = [content]
        last_user = _last_user_message(session.messages)
        session.messages.append(ChatMessage(role="assistant", content=content))
        await _apply_roleplay_scenario_sync(
            session, character, content, user_message=last_user
        )
        save_session(session)
        return reply, response_mode


def _session_timeline(session) -> list[dict]:
    by_index: dict[int, list] = {}
    for image in session.images:
        by_index.setdefault(image.after_message_index, []).append(image)
    timeline: list[dict] = []
    for idx, msg in enumerate(session.messages):
        timeline.append({"role": msg.role, "content": msg.content})
        for image in by_index.get(idx + 1, []):
            meta = image_prompt_meta(
                prompt=image.prompt,
                scene_tags=image.scene_tags,
                appearance_tags=getattr(image, "appearance_tags", "") or "",
            )
            timeline.append(
                {
                    "_image": image_data_url(image),
                    "_prompt": meta["scene_tags"] or meta["prompt"],
                    "_appearance_tags": meta["appearance_tags"],
                    "_full_prompt": meta["prompt"],
                }
            )
    for image in by_index.get(0, []):
        meta = image_prompt_meta(
            prompt=image.prompt,
            scene_tags=image.scene_tags,
            appearance_tags=getattr(image, "appearance_tags", "") or "",
        )
        timeline.insert(
            0,
            {
                "_image": image_data_url(image),
                "_prompt": meta["scene_tags"] or meta["prompt"],
                "_appearance_tags": meta["appearance_tags"],
                "_full_prompt": meta["prompt"],
            },
        )
    return timeline


def _extract_user_message(request: ChatRequest) -> str:
    direct = (request.user_message or "").strip()
    if direct:
        return direct
    for msg in reversed(request.messages):
        if msg.role == "user" and msg.content.strip():
            return msg.content.strip()
    return ""


@app.get("/api/health")
async def health():
    ollama_ok = False
    sd_ok = False
    try:
        import httpx

        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{ollama.base_url}/api/tags")
            ollama_ok = r.status_code == 200
    except Exception:
        pass
    try:
        import httpx

        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{sd.base_url}/sdapi/v1/samplers")
            sd_ok = r.status_code == 200
    except Exception:
        pass
    auto_cfg = CONFIG.get("auto_image", {})
    sd_cfg = CONFIG.get("stable_diffusion", {})
    chat_cfg = CONFIG.get("chat") or {}
    burst_cfg = chat_cfg.get("burst") or {}
    return {
        "status": "ok",
        "ollama": ollama_ok,
        "stable_diffusion": sd_ok,
        "model": ollama.model,
        "chat_model": ollama.model,
        "sync_model": ollama.sync_model if ollama.sync_model != ollama.model else ollama.model,
        "model_strategy": "NSFW-first abliterated Qwen3",
        "auto_image": {
            "enabled": auto_cfg.get("enabled", True),
            "message_threshold": auto_cfg.get("message_threshold", 5),
            "default_preset": auto_cfg.get("default_preset", "portrait_fast"),
        },
        "chat_burst": {
            "stagger_ms_min": burst_cfg.get("stagger_ms_min", 400),
            "stagger_ms_max": burst_cfg.get("stagger_ms_max", 1400),
        },
        "chat_quality": {
            "mode": chat_cfg.get("quality_mode", "fast"),
            "response_mode": "roleplay_block",
            "num_predict": roleplay_num_predict(),
        },
        "default_preset": sd_cfg.get("default_preset", "portrait"),
        "image_presets": sd.list_presets(),
        "adetailer": {
            "default_enabled": bool((sd_cfg.get("adetailer") or {}).get("default_face", True)),
            "available": await sd.adetailer_available() if sd_ok else False,
        },
        "debug": {
            "chat_trace_enabled": bool((CONFIG.get("debug") or {}).get("chat_trace_enabled")),
            "latency_trace_enabled": bool(
                (CONFIG.get("debug") or {}).get("latency_trace_enabled")
            ),
        },
        "ollama_model_loaded": await ollama.is_model_loaded() if ollama_ok else False,
    }


@app.get("/api/characters")
async def api_list_characters():
    return list_characters()


@app.get("/api/characters/{character_id}")
async def api_get_character(character_id: str):
    return get_character(character_id)


@app.post("/api/characters")
async def api_create_character(data: CharacterCreate):
    return save_character(data)


@app.put("/api/characters/{character_id}")
async def api_update_character(character_id: str, data: CharacterCreate):
    return update_character(character_id, data)


@app.get("/api/general-tags")
async def api_get_general_tags():
    return load_general_tags()


@app.put("/api/general-tags")
async def api_put_general_tags(data: GeneralTagsUpdateRequest):
    return save_general_tags(GeneralTags(tags=data.tags))


@app.get("/api/sessions/{character_id}")
async def api_get_session(character_id: str):
    character = get_character(character_id)
    session = _load_session_normalized(character)
    return {
        "session": session.model_dump(),
        "timeline": _session_timeline(session),
    }


@app.put("/api/sessions/{character_id}")
async def api_put_session(character_id: str, data: SessionUpdateRequest):
    character = get_character(character_id)
    session = _load_session_normalized(character)
    session.scenario = apply_scenario_update(session.scenario, data.scenario)
    ensure_scene_state(session, character)
    apply_scenario_to_scene_state(session, character)
    save_session(session)
    return {
        "session": session.model_dump(),
        "timeline": _session_timeline(session),
    }


@app.post("/api/sessions/{character_id}/reset")
async def api_reset_session(character_id: str):
    character = get_character(character_id)
    session = reset_session(character)
    return {
        "session": session.model_dump(),
        "timeline": _session_timeline(session),
    }


@app.post("/api/sessions/{character_id}/sync-scenario")
async def api_sync_scenario(character_id: str):
    """Re-run canonical scene state-diff sync from latest chat turn."""
    character = get_character(character_id)
    session = _load_session_normalized(character)
    last_user, last_assistant = _last_turn_messages(session.messages)
    if not last_assistant:
        raise HTTPException(status_code=400, detail="No assistant message to sync from")
    try:
        _, _changes, trace, need_llm = await sync_scene_state_deterministic(
            session,
            character,
            user_message=last_user,
            assistant_text=last_assistant,
        )
        if need_llm and llm_extractor_enabled():
            changed, llm_changes, llm_trace = await sync_scene_state_llm_diff_background(
                session,
                character,
                user_message=last_user,
                assistant_text=last_assistant,
                ollama=ollama,
            )
            trace["llm"] = llm_trace.get("llm")
            trace["unhandled"] = trace.get("unhandled", []) + llm_trace.get("unhandled", [])
            if changed:
                trace["applied_changes"]["removed_worn"] = list(
                    set(trace["applied_changes"]["removed_worn"] + llm_changes.removed_worn)
                )
        clamp_scenario_outfit_to_scene_state(session)
        clamp_scenario_position_to_scene_state(session)
        if _should_run_context_sync(session):
            general_tags = load_general_tags()
            sync_cfg = CONFIG.get("context_sync", {})
            timeout = float(sync_cfg.get("timeout_seconds", 90))
            max_scan = int(sync_cfg.get("max_messages_for_scan", 0))
            scan_messages = session.messages
            if max_scan > 0:
                scan_messages = session.messages[-max_scan:]
            session.scenario, _expr_raw = await sync_character_expression_from_chat(
                ollama=ollama,
                character=character,
                scenario=session.scenario,
                messages=scan_messages,
                general_tags=general_tags,
                timeout_seconds=timeout,
            )
        save_session(session)
    except Exception as e:
        raise HTTPException(status_code=502, detail=format_ollama_error(e)) from e
    return {
        "session": session.model_dump(),
        "patch": trace.get("applied_changes"),
        "scene_sync_trace": trace,
    }


@app.get("/api/bootstrap")
async def api_bootstrap(character_id: str | None = None):
    chars = list_characters()
    selected = character_id or (chars[0].id if chars else None)
    session_payload = None
    timeline: list[dict] = []
    if selected:
        selected_char = get_character(selected)
        session = _load_session_normalized(selected_char)
        session_payload = session.model_dump()
        timeline = _session_timeline(session)
    return {
        "characters": [c.model_dump() for c in chars],
        "selected_character_id": selected,
        "session": session_payload,
        "timeline": timeline,
        "general_tags": load_general_tags().model_dump(),
        "required_general_tags": default_required_general_tags(),
    }


@app.post("/api/chat")
async def api_chat(request: ChatRequest):
    async def busy_stream(message: str):
        yield f"data: {json.dumps({'error': message})}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    character = get_character(request.character_id)
    session = _load_session_normalized(character)
    user_message = _extract_user_message(request)
    if not user_message:
        raise HTTPException(status_code=400, detail="Missing user message")
    session.messages.append(ChatMessage(role="user", content=user_message))
    save_session(session)

    if image_generation_lock.locked():
        _pending_chat_replies.add(request.character_id)

        async def queued_stream():
            yield (
                "data: "
                + json.dumps(
                    {
                        "queued": True,
                        "status": "waiting_for_image",
                        "message": "Seen — replying after image…",
                    }
                )
                + "\n\n"
            )
            yield f"data: {json.dumps({'done': True})}\n\n"

        return StreamingResponse(
            queued_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    lock = _chat_lock(request.character_id)
    if lock.locked():
        return StreamingResponse(
            busy_stream("A reply is already in progress for this character. Please wait."),
            media_type="text/event-stream",
        )

    general_tags = load_general_tags()
    chat_timeout = float(CONFIG["ollama"].get("chat_timeout_seconds", 180))

    async def event_stream():
        reply_messages: list[str] = []
        roleplay_content = ""
        scenario_snapshot: dict | None = None
        request_id = start_turn(
            character_id=request.character_id,
            session_id=request.character_id,
        )
        try:
            await _prepare_ollama_for_chat()
            try:
                model_cold = not await ollama.is_model_loaded()
                chat_trace(
                    "chat_request",
                    request_id=request_id,
                    character_id=request.character_id,
                    model_name=ollama.model,
                    model_cold=model_cold,
                    image_busy=image_generation_lock.locked(),
                    response_mode="roleplay_block",
                )
            except Exception:
                pass
            async with lock:
                task = asyncio.create_task(
                    _produce_chat_reply(
                        character,
                        session,
                        general_tags,
                        chat_timeout=chat_timeout,
                    )
                )
                freeing_gpu = not await ollama.is_model_loaded()
                yield f"data: {json.dumps({'status': 'loading', 'seconds': 0, 'freeing_gpu': freeing_gpu})}\n\n"
                seconds = 0
                while not task.done():
                    await asyncio.sleep(2)
                    seconds += 2
                    yield f"data: {json.dumps({'status': 'loading', 'seconds': seconds, 'freeing_gpu': freeing_gpu})}\n\n"

                try:
                    reply = task.result()
                    reply_messages = reply.messages
                    try:
                        chat_trace(
                            "api_chat_result",
                            request_id=request_id,
                            final_source=reply.final_source,
                            reply_text_origin=reply.text_origin,
                            final_bursts=reply_messages,
                            emergency_fallback_used=reply.emergency_fallback_used,
                            fallback_suppressed_repeat=reply.fallback_suppressed_repeat,
                            catastrophic_hard_codes=reply.catastrophic_hard_codes,
                            response_mode="roleplay_block",
                        )
                    except Exception:
                        pass
                except Exception as e:
                    yield f"data: {json.dumps({'error': format_ollama_error(e)})}\n\n"
                    yield f"data: {json.dumps({'done': True})}\n\n"
                    return

                if reply_messages:
                    roleplay_content = format_roleplay_block(reply_messages[0])
                    reply_messages = [roleplay_content]
                    session.messages.append(
                        ChatMessage(role="assistant", content=roleplay_content)
                    )
                    await _apply_roleplay_scenario_sync(
                        session,
                        character,
                        roleplay_content,
                        user_message=user_message,
                    )
                    scenario_snapshot = session.scenario.model_dump()
                    save_session(session)

            has_reply = bool(roleplay_content or reply_messages)
            if has_reply:
                payload = {
                    "content": roleplay_content,
                    "response_mode": "roleplay_block",
                    "scenario": scenario_snapshot or session.scenario.model_dump(),
                }
                yield f"data: {json.dumps(payload)}\n\n"
                yield f"data: {json.dumps({'done': True})}\n\n"
                scenario_dump = await _run_context_sync_after_reply(
                    character, session, general_tags
                )
                if scenario_dump is None:
                    scenario_dump = scenario_snapshot
                if scenario_dump is not None:
                    yield (
                        "data: "
                        + json.dumps(
                            {
                                "context_update": True,
                                "scenario": scenario_dump,
                            }
                        )
                        + "\n\n"
                    )
            else:
                yield (
                    "data: "
                    + json.dumps(
                        {
                            "error": (
                                "Model returned an empty reply. Try sending again, or start a new chat."
                            )
                        }
                    )
                    + "\n\n"
                )
                yield f"data: {json.dumps({'done': True})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': format_ollama_error(e)})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/companion-burst")
async def api_companion_burst(request: ChatRequest):
    """Deprecated: use queued chat during image gen + deferred_reply instead."""
    raise HTTPException(
        status_code=410,
        detail="companion-burst removed; character replies after image via normal chat.",
    )


@app.get("/api/sd-progress")
async def api_sd_progress():
    try:
        return await sd.get_progress()
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@app.post("/api/warm-ollama")
async def api_warm_ollama():
    """Background Ollama reload after an image (cancelled automatically if user chats)."""
    _schedule_warm_ollama()
    return {"status": "started"}


async def _run_generate_image(request: GenerateImageRequest) -> dict:
    global _ollama_unloaded_for_sd
    character = get_character(request.character_id)
    session = _load_session_normalized(character)
    general_tags = load_general_tags()
    ensure_scene_state(session, character)
    apply_scenario_to_scene_state(session, character)
    scene_state = session.scene_state
    prompt, scene_tags, appearance_tags = build_sd_prompt(
        character, session.scenario, general_tags, scene_state=scene_state
    )
    try:
        from backend.scene_state import build_image_tags_from_scene_state

        tag_map = build_image_tags_from_scene_state(scene_state)
        chat_trace(
            "image_scene_tags",
            outfit_tags=tag_map["outfit_tags"],
            position_tags=tag_map["position_tags"],
            viewer_tags=tag_map["viewer_tags"],
            object_tags=tag_map["object_tags"],
            final_prompt_excerpt=prompt[:400],
        )
    except Exception:
        pass
    base_negative = CONFIG.get("stable_diffusion", {}).get("negative_prompt", "")
    negative = build_negative_prompt(base_negative, session.scenario, character)

    if CONFIG["ollama"].get("unload_before_image", True):
        try:
            chat_trace("ollama_unload_before_image", character_id=character.id)
        except Exception:
            pass
        await ollama.unload_model()
        _ollama_unloaded_for_sd = True
        await asyncio.sleep(0.5)

    preset = request.preset or CONFIG["stable_diffusion"].get("default_preset", "portrait")
    adetailer_enabled = (
        request.adetailer_face
        if request.adetailer_face is not None
        else session.scenario.adetailer_face_enabled
    )
    alwayson_scripts = build_adetailer_alwayson_scripts(
        enabled=adetailer_enabled,
        expression_tags=session.scenario.character_expression,
    )
    adetailer_request = summarize_adetailer_request(
        enabled=adetailer_enabled,
        alwayson_scripts=alwayson_scripts,
    )
    try:
        chat_trace(
            "image_adetailer_request",
            character_id=character.id,
            **adetailer_request,
            payload=alwayson_scripts,
        )
    except Exception:
        pass

    await sd.ensure_ready(timeout=15.0)
    await sd.wait_until_idle(timeout=5.0)
    image_b64, generation_info = await sd.txt2img(
        prompt,
        preset=preset,
        negative_prompt=negative,
        alwayson_scripts=alwayson_scripts,
    )
    adetailer_applied = extract_adetailer_from_info(generation_info)
    if adetailer_request["requested"] and not adetailer_applied:
        try:
            chat_trace(
                "image_adetailer_missing_in_response",
                character_id=character.id,
                **adetailer_request,
            )
        except Exception:
            pass
    image_item = save_image(
        character_id=character.id,
        base64_image=image_b64,
        prompt=prompt,
        scene_tags=scene_tags,
        appearance_tags=appearance_tags,
        after_message_index=len(session.messages),
    )
    session.images.append(image_item)
    save_session(session)

    await sd.wait_until_idle(timeout=10.0)

    return {
        "prompt": prompt,
        "scene_tags": scene_tags,
        "appearance_tags": appearance_tags,
        "preset": preset,
        "adetailer_enabled": adetailer_enabled,
        "adetailer_request": adetailer_request,
        "adetailer_applied": adetailer_applied,
        "image": sd.to_data_url(image_b64),
        "used_context": True,
        "negative_prompt": negative,
    }


@app.post("/api/generate-image")
async def api_generate_image(request: GenerateImageRequest):
    async with image_generation_lock:
        result: dict | None = None
        deferred: BurstReplyResult | None = None
        deferred_mode: str = "roleplay_block"
        try:
            result = await asyncio.wait_for(_run_generate_image(request), timeout=200.0)
        except asyncio.TimeoutError as e:
            await sd.interrupt()
            raise HTTPException(
                status_code=504,
                detail="Image generation timed out. Check the A1111 window.",
            ) from e
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except httpx.HTTPError as e:
            await sd.interrupt()
            raise HTTPException(
                status_code=502,
                detail=f"Stable Diffusion API error: {e}",
            ) from e
        except Exception as e:
            await sd.interrupt()
            raise HTTPException(
                status_code=502,
                detail=f"Image generation failed: {e}",
            ) from e
        finally:
            try:
                deferred, deferred_mode = await _drain_pending_chat(request.character_id)
            except Exception:
                deferred = None

        if result is not None and deferred and deferred.messages:
            result["deferred_reply"] = {
                "content": deferred.messages[0],
                "response_mode": "roleplay_block",
            }
        return result


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


def run():
    import uvicorn

    host = CONFIG["server"]["host"]
    port = CONFIG["server"]["port"]
    uvicorn.run("backend.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run()
