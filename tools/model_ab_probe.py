#!/usr/bin/env python3
"""Model A/B harness wrapper — run chat_quality_probe per model (isolated sessions)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PROBE = REPO / "tools" / "chat_quality_probe.py"
PYTHON = REPO / "app" / ".venv" / "Scripts" / "python.exe"

DEFAULT_MODELS = [
    "richardyoung/qwen3-14b-abliterated:Q4_K_M",
    "richardyoung/qwen3-14b-abliterated:Q5_K_M",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--character", default="makima")
    parser.add_argument("--quality-mode", default="fast")
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    args = parser.parse_args()

    reports = REPO / "reports"
    reports.mkdir(exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d")

    for model in args.models:
        safe = model.replace(":", "_").replace("/", "_")
        out = reports / f"model-ab-{safe}-{ts}.json"
        env_note = REPO / "app" / "config.yaml"
        print(f"Run probe for model={model} -> {out}")
        print(
            "Set ollama.model in config.yaml to this model before running, then:"
        )
        print(
            f"  {PYTHON} {PROBE} --character {args.character} "
            f"--quality-mode {args.quality_mode} --output {out}"
        )


if __name__ == "__main__":
    main()
