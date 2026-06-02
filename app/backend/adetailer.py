"""Build ADetailer alwayson_scripts payload for A1111 txt2img API."""

import json
from typing import Any

from backend.config import CONFIG


def _adetailer_cfg() -> dict:
    sd = CONFIG.get("stable_diffusion") or {}
    return sd.get("adetailer") or {}


def _tab_config(
    *,
    model: str,
    prompt: str,
    negative_prompt: str,
) -> dict:
    cfg = _adetailer_cfg()
    return {
        "ad_model": model,
        "ad_tab_enable": True,
        "ad_prompt": prompt,
        "ad_negative_prompt": negative_prompt,
        "ad_confidence": float(cfg.get("confidence", 0.3)),
        "ad_mask_filter_method": cfg.get("mask_filter_method", "Area"),
        "ad_mask_k": int(cfg.get("mask_k", 0)),
        "ad_mask_min_ratio": float(cfg.get("mask_min_ratio", 0.0)),
        "ad_mask_max_ratio": float(cfg.get("mask_max_ratio", 1.0)),
        "ad_dilate_erode": int(cfg.get("dilate_erode", 4)),
        "ad_denoising_strength": float(cfg.get("denoising_strength", 0.4)),
        "ad_controlnet_model": cfg.get("controlnet_model", "None"),
        "ad_controlnet_weight": float(cfg.get("controlnet_weight", 1.0)),
        "ad_controlnet_guidance_start": float(cfg.get("controlnet_guidance_start", 0.0)),
        "ad_controlnet_guidance_end": float(cfg.get("controlnet_guidance_end", 1.0)),
    }


def _join_prompt_parts(*parts: str) -> str:
    items: list[str] = []
    seen: set[str] = set()
    for part in parts:
        for piece in (part or "").split(","):
            tag = piece.strip()
            key = tag.lower()
            if not tag or key in seen:
                continue
            seen.add(key)
            items.append(tag)
    return ", ".join(items)


def build_adetailer_alwayson_scripts(
    *,
    enabled: bool,
    expression_tags: list[str] | None = None,
) -> dict | None:
    """Return alwayson_scripts fragment for ADetailer face pass, or None when disabled."""
    if not enabled:
        return None

    cfg = _adetailer_cfg()
    face_prompt = _join_prompt_parts(
        cfg.get("face_prompt", "detailed eyes"),
        ", ".join(expression_tags or []),
    )
    tab = _tab_config(
        model=str(cfg.get("face_model", "face_yolov8s.pt")),
        prompt=face_prompt,
        negative_prompt=str(cfg.get("face_negative_prompt", "easynegative")),
    )
    return {"ADetailer": {"args": [True, False, tab]}}


def default_adetailer_enabled() -> bool:
    return bool(_adetailer_cfg().get("default_face", True))


def default_adetailer_face_enabled() -> bool:
    return default_adetailer_enabled()


def parse_sd_generation_info(raw_info: Any) -> dict:
    if not raw_info:
        return {}
    if isinstance(raw_info, dict):
        return raw_info
    if isinstance(raw_info, str):
        try:
            parsed = json.loads(raw_info)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def extract_adetailer_from_info(info: dict) -> dict | None:
    """Return ADetailer params from A1111 txt2img info, if present."""
    extra = info.get("extra_generation_params") or {}
    if not isinstance(extra, dict):
        return None
    model = extra.get("ADetailer model")
    if not model:
        return None
    return {
        "model": model,
        "prompt": extra.get("ADetailer prompt"),
        "negative_prompt": extra.get("ADetailer negative prompt"),
        "version": extra.get("ADetailer version"),
    }


def summarize_adetailer_request(
    *,
    enabled: bool,
    alwayson_scripts: dict | None,
) -> dict:
    cfg = _adetailer_cfg()
    models: list[str] = [str(cfg.get("face_model", "face_yolov8s.pt"))] if enabled else []
    return {
        "requested": bool(alwayson_scripts),
        "enabled": enabled,
        "models": models,
    }
