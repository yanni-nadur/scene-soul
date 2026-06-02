#!/usr/bin/env python3
"""Reset contaminated sessions (dry-run by default)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.characters_store import get_character  # noqa: E402
from backend.data_store import reset_session  # noqa: E402

from session_style_audit import SESSIONS_DIR, audit_session  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=int, default=30)
    parser.add_argument("--apply", action="store_true", help="Apply resets (requires backup)")
    parser.add_argument("--backup-dir", type=Path)
    args = parser.parse_args()

    if args.apply and not args.backup_dir:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        args.backup_dir = Path(__file__).resolve().parent.parent / "reports" / "backups" / f"sessions-{ts}"

    targets = []
    for path in sorted(SESSIONS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        row = audit_session(data)
        if row["contamination_score"] >= args.threshold:
            targets.append((path, row))

    if not targets:
        print("No sessions above threshold.")
        return

    for path, row in targets:
        print(f"{'APPLY' if args.apply else 'DRY'}: {path.name} score={row['contamination_score']}")

    if not args.apply:
        print("Dry-run only. Pass --apply to reset (backup dir auto-created if omitted).")
        return

    args.backup_dir.mkdir(parents=True, exist_ok=True)
    for path, _ in targets:
        shutil.copy2(path, args.backup_dir / path.name)
        char_id = path.stem
        character = get_character(char_id)
        session = reset_session(character)
        path.write_text(session.model_dump_json(indent=2), encoding="utf-8")
        print(f"Reset {path.name} -> backup at {args.backup_dir / path.name}")


if __name__ == "__main__":
    main()
