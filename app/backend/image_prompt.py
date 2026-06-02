import re

from backend.config import CONFIG
from backend.data_store import _split_tags
from backend.models import Character, GeneralTags, SceneState, ScenarioContext
from backend.tag_normalize import (
    normalize_stored_character_position_tags,
    normalize_stored_viewer_position_tags,
    prefix_character_position_tags_for_prompt,
    prefix_viewer_tags_for_prompt,
)

# Appearance should describe face/body/style only; these hint clothing that belongs in outfit tags.
_CLOTHING_HINTS = (
    "shirt",
    "blouse",
    "tie",
    "necktie",
    "trouser",
    "pants",
    "jeans",
    "skirt",
    "dress",
    "coat",
    "jacket",
    "hat",
    "shoe",
    "boot",
    "heel",
    "sock",
    "stocking",
    "bra",
    "panties",
    "underwear",
    "bikini",
    "swimsuit",
    "uniform",
    "attire",
    "outfit",
    "suit",
    "armor",
    "glove",
    "scarf",
    "belt",
    "collar",
    "necklace",
    "jewelry",
)


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        item = value.strip()
        key = item.lower()
        if not item or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _tag_overlaps_outfit(tag: str, outfit_tags: set[str]) -> bool:
    low = tag.lower()
    if low in outfit_tags:
        return True
    for outfit in outfit_tags:
        if len(outfit) < 4:
            continue
        if outfit in low or low in outfit:
            return True
    return any(hint in low for hint in _CLOTHING_HINTS)


def _appearance_tags_for_image(character: Character) -> list[str]:
    """Appearance tags for the image prompt (excludes clothing overlapping initial outfit)."""
    app_tags = _split_tags(character.appearance)
    initial_outfit = {t.lower() for t in _split_tags(character.initial_outfit)}
    return [t for t in app_tags if not _tag_overlaps_outfit(t, initial_outfit)]


def _appearance_for_image(character: Character) -> str:
    return ", ".join(_appearance_tags_for_image(character))


def _removed_initial_outfit_tags(character: Character, scenario: ScenarioContext) -> list[str]:
    """Initial outfit items no longer in current_outfit — push to negative prompt."""
    initial = _split_tags(character.initial_outfit)
    if not initial:
        return []
    current_lower = {t.lower() for t in scenario.current_outfit}
    removed: list[str] = []
    for tag in initial:
        low = tag.lower()
        if low in current_lower:
            continue
        if any(low in c or c in low for c in current_lower if len(c) > 3):
            continue
        removed.append(tag)
    return removed


def build_sd_prompt(
    character: Character,
    scenario: ScenarioContext,
    general_tags: GeneralTags,
    *,
    scene_state: SceneState | None = None,
) -> tuple[str, str, str]:
    sd_cfg = CONFIG.get("stable_diffusion", {})
    quality_prefix = (
        sd_cfg.get("quality_prefix")
        or "masterpiece, best quality, anime style, highres, dramatic lighting, volumetric lighting, 4k"
    )
    appearance_tags = _appearance_tags_for_image(character)
    if scene_state is not None:
        from backend.scene_state import build_image_tags_from_scene_state

        tag_map = build_image_tags_from_scene_state(scene_state)
        # Scenario tags (sidebar) are authoritative; scene_state fills gaps after chat sync.
        outfit_tags = scenario.current_outfit or tag_map["outfit_tags"]
        position_source = scenario.current_position or tag_map["position_tags"]
        viewer_source = (
            scenario.viewer_position
            if scenario.viewer_position
            else tag_map["viewer_tags"]
        )
        position_tags = prefix_character_position_tags_for_prompt(
            normalize_stored_character_position_tags(position_source)
        )
        viewer_tags = prefix_viewer_tags_for_prompt(
            normalize_stored_viewer_position_tags(viewer_source)
        )
        aux_tags = list(scenario.auxiliary_image_tags) or tag_map["object_tags"]
        scene_tags = _dedupe(
            [
                *outfit_tags,
                *position_tags,
                *viewer_tags,
                *aux_tags,
                *general_tags.tags,
            ]
        )
    else:
        position_tags = prefix_character_position_tags_for_prompt(
            normalize_stored_character_position_tags(scenario.current_position)
        )
        viewer_tags = prefix_viewer_tags_for_prompt(
            normalize_stored_viewer_position_tags(scenario.viewer_position)
        )
        scene_tags = _dedupe(
            [
                *scenario.current_outfit,
                *position_tags,
                *viewer_tags,
                *scenario.auxiliary_image_tags,
                *general_tags.tags,
            ]
        )
    scene = ", ".join(scene_tags)
    appearance = ", ".join(appearance_tags)
    if appearance:
        prompt = f"{quality_prefix}, BREAK, (({appearance})), BREAK, {scene}"
    else:
        prompt = f"{quality_prefix}, BREAK, {scene}"
    return prompt, scene, appearance


def extract_appearance_from_stored_prompt(prompt: str) -> str:
    """Parse appearance block from a saved full SD prompt (legacy images)."""
    match = re.search(r"BREAK,\s*\(\(([^)]+)\)\),\s*BREAK", prompt or "", re.I)
    return match.group(1).strip() if match else ""


def image_prompt_meta(
    *,
    prompt: str,
    scene_tags: str,
    appearance_tags: str = "",
) -> dict[str, str]:
    appearance = appearance_tags or extract_appearance_from_stored_prompt(prompt)
    return {
        "prompt": prompt,
        "scene_tags": scene_tags,
        "appearance_tags": appearance,
    }


def build_negative_prompt(
    base_negative: str,
    scenario: ScenarioContext,
    character: Character | None = None,
    weight: float = 1.6,
) -> str:
    parts = [p.strip() for p in (base_negative or "").split(",") if p.strip()]
    parts.extend(f"({tag}:{weight})" for tag in scenario.negative_image_tags if tag.strip())
    if character is not None:
        for tag in _removed_initial_outfit_tags(character, scenario):
            parts.append(f"({tag}:{weight})")
    return ", ".join(_dedupe(parts))
