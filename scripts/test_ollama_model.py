"""Quick smoke test for the configured Ollama model."""
import asyncio
import sys
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent / "app"
config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
model = config["ollama"]["model"]
base = config["ollama"]["base_url"].rstrip("/")


async def main() -> int:
    async with httpx.AsyncClient(timeout=180.0) as client:
        r = await client.post(
            f"{base}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
                "stream": False,
                "think": False,
            },
        )
        r.raise_for_status()
        content = (r.json().get("message") or {}).get("content") or ""
        print(f"model={model}")
        print(f"reply={content[:120]!r}")
        return 0 if content.strip() else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
