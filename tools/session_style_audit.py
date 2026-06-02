#!/usr/bin/env python3
"""Read-only session style contamination audit."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
for p in (str(APP_ROOT), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from chat_metrics import bubble_is_rigid  # noqa: E402

SESSIONS_DIR = APP_ROOT / "data" / "sessions"


def audit_session(data: dict) -> dict:
    char_id = data.get("character_id", "?")
    messages = data.get("messages") or []
    assistant = [m for m in messages if m.get("role") == "assistant"]
    total = len(assistant)
    if total == 0:
        return {
            "character_id": char_id,
            "assistant_messages": 0,
            "rigid_template_pct": 0,
            "contamination_score": 0,
        }

    rigid = sum(1 for m in assistant if bubble_is_rigid(m.get("content", "")))
    generic_hits = 0
    for m in assistant:
        low = (m.get("content") or "").lower()
        if any(
            p in low
            for p in ("pathetic", "as you wish", "good boy", "you dare", "don't test me")
        ):
            generic_hits += 1

    trigrams: Counter[str] = Counter()
    for m in assistant:
        text = re.sub(r"\s+", " ", (m.get("content") or "").lower())
        words = text.split()
        for i in range(len(words) - 2):
            trigrams[" ".join(words[i : i + 3])] += 1

    pct_rigid = 100 * rigid / total
    score = min(100, int(pct_rigid * 0.7 + (generic_hits / total) * 30))

    return {
        "character_id": char_id,
        "assistant_messages": total,
        "rigid_template_pct": round(pct_rigid, 1),
        "generic_line_pct": round(100 * generic_hits / total, 1),
        "contamination_score": score,
        "top_phrases": [p for p, _ in trigrams.most_common(10)],
        "likely_contaminated": score >= 30,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, help="Write JSON report path")
    args = parser.parse_args()

    results = []
    for path in sorted(SESSIONS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        row = audit_session(data)
        row["path"] = str(path)
        results.append(row)
        print(
            f"{path.name}: assistant={row['assistant_messages']} "
            f"rigid={row['rigid_template_pct']}% score={row['contamination_score']}"
        )

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote {args.report}")


if __name__ == "__main__":
    main()
