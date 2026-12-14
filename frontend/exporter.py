from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


def save_forensic_report(payload: Dict[str, Any], output_dir: str = "outputs/reports") -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    case_slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in payload.get("case_id", "CASE"))
    file_path = out_path / f"{case_slug}_{ts}_audit.json"

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "system": "Forensic VSR (3D CNN + 2x BiLSTM + CTC)",
        "evidentiary_disclaimer": (
            "Corroborative investigative lead only; not standalone proof of speech."
        ),
        **payload,
    }
    file_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return file_path

