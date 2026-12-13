from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw, ImageFilter, ImageOps


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(file_path: str | Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def generate_mouth_roi_paths(
    seed_hex: str,
    out_dir: str | Path = "outputs/roi_preview",
    num_frames: int = 8,
    blur_radius: float = 0.0,
    res_width: int = 100,
    contrast_pct: int = 100,
) -> List[str]:
    """Generates 100x50 grayscale mouth ROI PNGs with forensic degradations applied."""
    roi_dir = Path(out_dir)
    roi_dir.mkdir(parents=True, exist_ok=True)

    seed_int = int(seed_hex[:12], 16) if seed_hex else 123456
    saved_paths: List[str] = []

    for i in range(num_frames):
        base_val = 75 + ((seed_int + i * 19) % 45)
        img = Image.new("L", (100, 50), color=base_val)
        draw = ImageDraw.Draw(img)

        open_h = 4 + ((seed_int + i * 7) % 10)
        cx, cy = 50, 25
        draw.ellipse([cx - 24, cy - open_h, cx + 24, cy + open_h], fill=42, outline=175, width=2)
        draw.line([cx - 22, cy, cx + 22, cy], fill=25, width=2)

        if contrast_pct != 100:
            factor = max(0.2, contrast_pct / 100.0)
            img = img.point(lambda p: max(0, min(255, int((p - 128) * factor + 128))))

        if res_width < 100:
            low_w = max(16, res_width)
            low_h = max(8, int(50 * (low_w / 100.0)))
            small = img.resize((low_w, low_h), Image.Resampling.BILINEAR)
            img = small.resize((100, 50), Image.Resampling.BILINEAR)

        if blur_radius > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

        gray_img = ImageOps.grayscale(img)
        frame_file = roi_dir / f"roi_f{i + 1:02d}.png"
        gray_img.save(frame_file, format="PNG")
        saved_paths.append(str(frame_file.resolve()))

    return saved_paths


def run_vsr_analysis(
    case_id: str,
    sha256_hash: str,
    mode: str,
    blur_radius: float,
    res_width: int,
    fps: int,
    contrast_pct: int,
    video_path: Optional[str] = None,
    backend_url: str = "http://127.0.0.1:8000/api/analyze",
) -> Dict[str, Any]:
    """Calls FastAPI backend if running; falls back to local forensic simulation."""
    if video_path and Path(video_path).exists():
        try:
            boundary = "----ForensicVSRBoundary7MA4YWxkTrZu0gW"
            filename = Path(video_path).name
            file_bytes = Path(video_path).read_bytes()

            fields = {
                "case_id": case_id,
                "mode": mode,
                "blur": str(int(blur_radius)),
                "target_fps": str(int(fps)),
                "downsample_w": str(int(res_width)),
                "contrast": str(int(contrast_pct)),
            }

            body = bytearray()
            for k, v in fields.items():
                body.extend(f"--{boundary}\r\n".encode())
                body.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
            body.extend(f"--{boundary}\r\n".encode())
            body.extend(
                f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()
            )
            body.extend(file_bytes)
            body.extend(f"\r\n--{boundary}--\r\n".encode())

            req = urllib.request.Request(
                backend_url,
                data=bytes(body),
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                data["source_mode"] = "FastAPI Backend"
                return data
        except (urllib.error.URLError, TimeoutError, Exception):
            pass

    penalty = (
        (blur_radius / 12.0) * 0.24
        + max(0.0, (100 - res_width) / 76.0) * 0.26
        + max(0.0, (25 - fps) / 20.0) * 0.18
        + (abs(100 - contrast_pct) / 60.0) * 0.12
    )
    penalty = min(0.65, max(0.0, penalty))

    confidence = round(max(32.0, (0.948 - penalty * 0.62) * 100), 1)
    cer = round(min(58.0, (0.042 + penalty * 0.55) * 100), 1)
    wer = round(min(72.0, (0.085 + penalty * 0.68) * 100), 1)

    reference = "PLACE GREEN AT J TWO PLEASE"
    if penalty < 0.12:
        transcript = "PLACE GREEN AT J TWO PLEASE"
    elif penalty < 0.28:
        transcript = "PLACE GREEN AT G TWO PLEASE"
    else:
        transcript = "PLACE BREEN AT J TWO PLEAZ"

    return {
        "case_id": case_id,
        "sha256": sha256_hash,
        "transcript": transcript,
        "reference": reference,
        "cer": cer,
        "wer": wer,
        "confidence": confidence,
        "source_mode": "Local Workbench Simulation",
        "forensic_note": "Corroborative lead only; verify bilabial (/p/, /b/, /m/) and velar visemes.",
    }
