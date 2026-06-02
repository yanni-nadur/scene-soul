import asyncio
import base64
import json
from typing import Callable

import httpx

from backend.config import CONFIG


def _preset_generation_fields(preset: dict) -> dict:
    """Strip UI-only keys before sending to A1111."""
    return {k: v for k, v in preset.items() if k != "label"}


class StableDiffusionClient:
    def __init__(self) -> None:
        cfg = CONFIG["stable_diffusion"]
        self.base_url = cfg["base_url"].rstrip("/")
        self.presets = cfg.get("presets", {})
        self.default_preset = cfg.get("default_preset", "portrait")
        self.negative_prompt = cfg.get(
            "negative_prompt",
            "low quality, blurry, bad anatomy, bad hands, extra fingers, deformed",
        )

    def _resolve_preset(self, preset: str | None) -> dict:
        name = preset or self.default_preset
        if name not in self.presets:
            raise ValueError(f"Unknown SD preset: {name}")
        return _preset_generation_fields(self.presets[name])

    def list_presets(self) -> list[dict]:
        seen: dict[tuple[int, int], dict] = {}
        order: list[tuple[int, int]] = []
        for preset_id, raw in self.presets.items():
            p = _preset_generation_fields(raw)
            width = p.get("width")
            height = p.get("height")
            if not width or not height:
                continue
            key = (int(width), int(height))
            entry = {
                "id": preset_id,
                "label": f"{width}×{height}",
                "width": width,
                "height": height,
                "enable_hr": bool(p.get("enable_hr")),
            }
            if key not in seen:
                seen[key] = entry
                order.append(key)
                continue
            existing = seen[key]
            if existing["enable_hr"] and not entry["enable_hr"]:
                seen[key] = entry
            elif existing["enable_hr"] == entry["enable_hr"] and str(preset_id).endswith("_fast"):
                seen[key] = entry
        return [seen[k] for k in order]

    def _build_payload(
        self,
        prompt: str,
        preset: str | None,
        negative_prompt: str | None,
        *,
        disable_hr: bool = False,
        step_scale: float = 1.0,
        alwayson_scripts: dict | None = None,
    ) -> dict:
        p = self._resolve_preset(preset)
        scaled_steps = max(12, int(p["steps"] * step_scale))
        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt or self.negative_prompt,
            "width": p["width"],
            "height": p["height"],
            "steps": scaled_steps,
            "cfg_scale": p["cfg_scale"],
            "sampler_name": p["sampler_name"],
            "scheduler": p.get("scheduler", "Automatic"),
            "seed": -1,
            "batch_size": 1,
            "n_iter": 1,
        }
        if p.get("enable_hr") and not disable_hr:
            payload["enable_hr"] = True
            payload["hr_scale"] = p.get("hr_scale", 1.1)
            payload["hr_upscaler"] = p.get("hr_upscaler", "R-ESRGAN 4x+ Anime6B")
            payload["hr_second_pass_steps"] = max(8, int(p.get("hr_second_pass_steps", 30) * step_scale))
            payload["denoising_strength"] = p.get("denoising_strength", 0.55)
        if alwayson_scripts:
            payload["alwayson_scripts"] = alwayson_scripts
        return payload

    async def txt2img(
        self,
        prompt: str,
        preset: str | None = None,
        negative_prompt: str | None = None,
        *,
        alwayson_scripts: dict | None = None,
    ) -> tuple[str, dict]:
        payload = self._build_payload(
            prompt,
            preset,
            negative_prompt,
            alwayson_scripts=alwayson_scripts,
        )

        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                f"{self.base_url}/sdapi/v1/txt2img",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        images = data.get("images") or []
        if not images:
            raise RuntimeError("Stable Diffusion returned no images")
        info: dict = {}
        raw_info = data.get("info")
        if raw_info:
            if isinstance(raw_info, str):
                try:
                    parsed = json.loads(raw_info)
                    if isinstance(parsed, dict):
                        info = parsed
                except json.JSONDecodeError:
                    info = {}
            elif isinstance(raw_info, dict):
                info = raw_info
        return images[0], info

    async def adetailer_available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                response = await client.get(f"{self.base_url}/adetailer/v1/version")
                if response.status_code == 200:
                    return True
        except httpx.HTTPError:
            pass
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                response = await client.get(f"{self.base_url}/sdapi/v1/script-info")
                response.raise_for_status()
                for script in response.json():
                    if str(script.get("name", "")).lower() == "adetailer":
                        return True
        except httpx.HTTPError:
            pass
        return False

    async def get_progress(self) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{self.base_url}/sdapi/v1/progress")
            response.raise_for_status()
            return response.json()

    async def interrupt(self) -> None:
        """Best-effort stop for a stuck generation job."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                await client.post(f"{self.base_url}/sdapi/v1/interrupt")
        except httpx.HTTPError:
            pass

    async def interrogate(self, base64_image: str, model: str = "clip") -> str:
        """Caption generated image for verification checks."""
        payload = {
            "image": self.to_data_url(base64_image),
            "model": model,
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/sdapi/v1/interrogate",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        return (data.get("caption") or "").strip()

    async def ensure_ready(self, timeout: float = 20.0, poll_interval: float = 1.0) -> None:
        """Wait until SD API responds before a generation request."""
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            try:
                async with httpx.AsyncClient(timeout=6.0) as client:
                    r = await client.get(f"{self.base_url}/sdapi/v1/samplers")
                    if r.status_code == 200:
                        return
            except Exception:
                pass
            await asyncio.sleep(poll_interval)
        raise TimeoutError("Stable Diffusion API not ready")

    async def wait_until_idle(self, timeout: float = 20.0, poll_interval: float = 0.7) -> None:
        """Wait until A1111 reports no active generation job."""
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            try:
                data = await self.get_progress()
            except Exception:
                return

            progress = float(data.get("progress") or 0.0)
            state = data.get("state") or {}
            job_count = int(state.get("job_count") or 0)
            if progress <= 0.0 and job_count == 0:
                return
            await asyncio.sleep(poll_interval)

    async def unload_checkpoint(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                await client.post(f"{self.base_url}/sdapi/v1/unload-checkpoint")
        except httpx.HTTPError:
            pass

    async def generate_with_progress(
        self,
        prompt: str,
        preset: str | None = None,
        on_progress: Callable[[float, str], None] | None = None,
        poll_interval: float = 1.0,
    ) -> str:
        async def poll() -> None:
            while True:
                try:
                    progress = await self.get_progress()
                    pct = progress.get("progress", 0.0) * 100
                    step = progress.get("state", {}).get("sampling_step", 0)
                    total = progress.get("state", {}).get("sampling_steps", 0)
                    label = f"Step {step}/{total}" if total else "Generating..."
                    if on_progress:
                        on_progress(pct, label)
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(poll_interval)

        poll_task = asyncio.create_task(poll())
        try:
            image_b64, _info = await self.txt2img(prompt, preset=preset)
            return image_b64
        finally:
            poll_task.cancel()
            try:
                await poll_task
            except asyncio.CancelledError:
                pass

    @staticmethod
    def to_data_url(base64_image: str) -> str:
        return f"data:image/png;base64,{base64_image}"

    @staticmethod
    def decode_image(base64_image: str) -> bytes:
        return base64.b64decode(base64_image)
