from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    path = ROOT / "config.yaml"
    raw = path.read_bytes()
    if b"\x00" in raw:
        text = raw.decode("utf-16-le")
    else:
        text = raw.decode("utf-8-sig")
    return yaml.safe_load(text)


CONFIG = load_config()
