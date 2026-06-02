"""Warn if the chat model from config.yaml is not installed in Ollama."""
import json
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent / "app"
config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
model = config["ollama"]["model"]
base = config["ollama"]["base_url"].rstrip("/")


def installed_names() -> set[str]:
    with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as resp:
        data = json.loads(resp.read().decode())
    names: set[str] = set()
    for item in data.get("models", []):
        name = item.get("name", "")
        names.add(name)
        if ":" in name:
            base_name, tag = name.rsplit(":", 1)
            names.add(base_name)
            if tag == "latest":
                names.add(base_name)
    return names


def main() -> int:
    try:
        names = installed_names()
    except Exception as exc:
        print(f"WARNING: Cannot reach Ollama at {base}: {exc}")
        return 0

    wanted = {model, f"{model}:latest"}
    if names.intersection(wanted):
        print(f"Ollama model ready: {model}")
        return 0

    print(f"WARNING: Model not installed: {model}")
    print(f"  Run: ollama pull {model}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
