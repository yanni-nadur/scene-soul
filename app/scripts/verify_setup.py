#!/usr/bin/env python3
"""Verify Ollama and A1111 connectivity. Run from project root."""
import asyncio
import sys

import httpx

OLLAMA = "http://127.0.0.1:11434"
SD = "http://127.0.0.1:7860"
APP = "http://127.0.0.1:9999"


async def main() -> int:
    ok = True
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            r = await client.get(f"{OLLAMA}/api/tags")
            print(f"Ollama: OK ({r.status_code})")
        except Exception as e:
            print(f"Ollama: FAIL - {e}")
            ok = False

        try:
            r = await client.get(f"{SD}/sdapi/v1/samplers")
            print(f"A1111 API: OK ({r.status_code})")
        except Exception as e:
            print(f"A1111 API: FAIL - {e} (start webui-user.bat with --api)")
            ok = False

        try:
            r = await client.get(f"{APP}/api/health")
            print(f"Character Chat: OK - {r.json()}")
        except Exception as e:
            print(f"Character Chat: FAIL - {e} (run run.bat)")
            ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
