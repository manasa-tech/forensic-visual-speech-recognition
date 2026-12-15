from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict

REPORTS_DIR = Path("outputs/reports")


def save_forensic_report(payload: Dict[str, Any]) -> str:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_case = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(payload.get("case_id", "CASE")))
    out_path = REPORTS_DIR / f"{safe_case}_{ts}.json"

    record = {
        "schema_version": "1.0.0",
        "generated_at_utc": ts,
        "disclaimer": (
            "Corroborative forensic lead only. Visual speech recognition outputs must be "
            "verified with independent evidence and phonetic/viseme examination."
        ),
        **payload,
    }
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return str(out_path)
