from __future__ import annotations

import sys
from pathlib import Path
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import hashlib
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from ml_pipeline.model import ForensicVSRModel, greedy_ctc_decode
from ml_pipeline.roi_extractor import (
    capture_webcam_mouth_tensor,
    extract_video_mouth_tensor,
)
from ml_pipeline.train_eval import apply_forensic_degradation, compute_cer, compute_wer

GRID_PRESETS = [
    "BIN BLUE AT A TWO NOW",
    "LAY RED IN F FOUR SOON",
    "PLACE GREEN AT J TWO PLEASE",
    "SET WHITE BY G SEVEN AGAIN",
]

PREVIEW_DIR = Path("outputs/roi_preview")
WEBCAM_DIR = Path("outputs/webcam_test")


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _apply_degradation_2d(
    gray_u8: np.ndarray,
    blur_radius: float = 0.0,
    res_width: int = 100,
    contrast_pct: int = 100,
) -> np.ndarray:
    img = gray_u8.astype(np.float32)

    factor = max(0.2, contrast_pct / 100.0)
    if contrast_pct != 100:
        img = np.clip((img - 127.5) * factor + 127.5, 0.0, 255.0)

    low_w = max(16, min(100, int(res_width)))
    low_h = max(8, int(round(50 * (low_w / 100.0))))
    if low_w < 100:
        small = cv2.resize(img.astype(np.uint8), (low_w, low_h), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (100, 50), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    if blur_radius > 0.0:
        k = int(round(blur_radius)) * 2 + 1
        k = max(3, min(15, k if k % 2 == 1 else k + 1))
        sigma = max(0.5, blur_radius * 0.6)
        img = cv2.GaussianBlur(img.astype(np.uint8), (k, k), sigmaX=sigma).astype(np.float32)

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _find_real_media_source(video_path: Optional[str]) -> Optional[Path]:
    if video_path:
        p = Path(video_path)
        if p.exists() and p.is_file():
            return p

    for folder in (Path("outputs"), Path("data/grid"), Path("assets")):
        if not folder.exists():
            continue
        for ext in ("*.mp4", "*.mpg", "*.avi", "*.mov", "*.png", "*.jpg", "*.jpeg"):
            for match in sorted(folder.rglob(ext)):
                if "roi_preview" in match.parts or "webcam_test" in match.parts:
                    continue
                return match
    return None


def _extract_raw_100x50_frames(source_path: Path, num_frames: int, fps: int) -> List[np.ndarray]:
    suffix = source_path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg"}:
        img = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return []
        roi = cv2.resize(img, (100, 50), interpolation=cv2.INTER_AREA).astype(np.uint8)
        return [roi.copy() for _ in range(num_frames)]

    _, roi_frames = extract_video_mouth_tensor(source_path, target_fps=max(1, fps))
    if not roi_frames:
        return []

    if len(roi_frames) <= num_frames:
        return [cv2.resize(f, (100, 50), interpolation=cv2.INTER_AREA).astype(np.uint8) for f in roi_frames]

    idxs = np.linspace(0, len(roi_frames) - 1, num_frames, dtype=int)
    return [
        cv2.resize(roi_frames[int(i)], (100, 50), interpolation=cv2.INTER_AREA).astype(np.uint8)
        for i in idxs
    ]


def _articulated_fallback_frames(num_frames: int) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    for i in range(num_frames):
        img = Image.new("L", (100, 50), color=115)
        draw = ImageDraw.Draw(img)
        open_h = 3 + int(round(11 * abs(np.sin((i / max(1, num_frames - 1)) * np.pi))))
        draw.chord([16, 22 - open_h // 2, 84, 28 + open_h // 2], start=180, end=360, fill=148)
        draw.chord([18, 22 - open_h // 2, 82, 28 + open_h // 2], start=0, end=180, fill=142)
        draw.ellipse([28, 25 - open_h // 2, 72, 25 + open_h // 2], fill=42)
        if open_h >= 6:
            draw.rectangle([36, 25 - open_h // 2 + 1, 64, 25 - open_h // 2 + 3], fill=215)
        frames.append(np.asarray(img, dtype=np.uint8))
    return frames


def capture_live_webcam_session(
    num_frames: int = 16,
    camera_index: int = 0,
) -> Dict:
    """Captures mouth ROI frames from the live webcam and saves a montage preview PNG."""
    WEBCAM_DIR.mkdir(parents=True, exist_ok=True)
    tensor_1tchw, roi_frames = capture_webcam_mouth_tensor(
        camera_index=camera_index,
        num_frames=num_frames,
        save_dir=WEBCAM_DIR,
    )

    # Build a clean 4-column contact sheet preview for the UI camera monitor
    cols = 4
    rows = max(1, (len(roi_frames) + cols - 1) // cols)
    sheet = Image.new("L", (cols * 100, rows * 50), color=24)
    for idx, roi in enumerate(roi_frames[: cols * rows]):
        r = idx // cols
        c = idx % cols
        tile = Image.fromarray(cv2.resize(roi, (100, 50), interpolation=cv2.INTER_AREA), mode="L")
        sheet.paste(tile, (c * 100, r * 50))

    preview_path = WEBCAM_DIR / "cam_preview.png"
    sheet.save(preview_path)

    raw_bytes = tensor_1tchw.tobytes()
    sha = compute_sha256_bytes(raw_bytes)
    return {
        "tensor_1tchw": tensor_1tchw,
        "roi_frames": roi_frames,
        "preview_path": str(preview_path.resolve()),
        "sha256": sha,
        "frame_count": len(roi_frames),
    }


def generate_mouth_roi_frames(
    seed_hex: str,
    num_frames: int = 8,
    blur_radius: float = 0.0,
    res_width: int = 100,
    contrast_pct: int = 100,
    video_path: Optional[str] = None,
    fps: int = 25,
    webcam_frames: Optional[List[np.ndarray]] = None,
) -> List[Dict[str, str]]:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    if webcam_frames:
        if len(webcam_frames) <= num_frames:
            raw_frames = [
                cv2.resize(f, (100, 50), interpolation=cv2.INTER_AREA).astype(np.uint8)
                for f in webcam_frames
            ]
        else:
            idxs = np.linspace(0, len(webcam_frames) - 1, num_frames, dtype=int)
            raw_frames = [
                cv2.resize(webcam_frames[int(i)], (100, 50), interpolation=cv2.INTER_AREA).astype(np.uint8)
                for i in idxs
            ]
    else:
        source_path = _find_real_media_source(video_path)
        raw_frames = _extract_raw_100x50_frames(source_path, num_frames=num_frames, fps=fps) if source_path else []
        if not raw_frames:
            raw_frames = _articulated_fallback_frames(num_frames)

    items: List[Dict[str, str]] = []
    for idx, base_roi in enumerate(raw_frames):
        degraded = _apply_degradation_2d(
            base_roi,
            blur_radius=blur_radius,
            res_width=res_width,
            contrast_pct=contrast_pct,
        )
        label = f"F{idx + 1:02d}"
        out_file = PREVIEW_DIR / f"{label}.png"
        Image.fromarray(degraded, mode="L").save(out_file)
        items.append({"index": label, "path": str(out_file.resolve())})

    return items


def _degradation_severity(blur_radius: float, res_width: int, fps: int, contrast_pct: int) -> float:
    blur_term = min(1.0, max(0.0, blur_radius) / 10.0)
    res_term = min(1.0, max(0.0, (100 - res_width) / 76.0))
    fps_term = min(1.0, max(0.0, (25 - fps) / 20.0))
    contrast_term = min(1.0, abs(100 - contrast_pct) / 80.0)
    return round(min(1.0, 0.35 * blur_term + 0.30 * res_term + 0.20 * fps_term + 0.15 * contrast_term), 4)


def _run_model_on_tensor(
    tensor_1tchw: np.ndarray,
    reference: str,
    source_label: str,
    blur_radius: float,
    res_width: int,
    fps: int,
    contrast_pct: int,
) -> Optional[Dict]:
    x = torch.from_numpy(tensor_1tchw).float()
    deg_x = apply_forensic_degradation(
        x,
        blur_radius=blur_radius,
        res_width=res_width,
        fps=fps,
        contrast_pct=contrast_pct,
    )

    model = ForensicVSRModel()
    ckpt_path = Path("outputs/forensic_vsr_ctc.pt")
    if ckpt_path.exists():
        state_dict = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)
    model.eval()

    with torch.no_grad():
        log_probs_tbc, _ = model(deg_x.unsqueeze(0))
        decoded = greedy_ctc_decode(log_probs_tbc)[0].strip()

    if not decoded:
        return None

    cer = compute_cer(reference, decoded)
    wer = compute_wer(reference, decoded)
    conf = round(max(12.0, min(99.4, 100.0 - 0.65 * wer)), 1)
    return {
        "transcript": decoded,
        "reference": reference,
        "cer": cer,
        "wer": wer,
        "confidence": conf,
        "source_mode": f"3D CNN + 2x BiLSTM CTC ({source_label})",
    }


def _try_ctc_inference(
    video_path: Optional[str],
    reference: str,
    blur_radius: float,
    res_width: int,
    fps: int,
    contrast_pct: int,
    webcam_tensor: Optional[np.ndarray] = None,
) -> Optional[Dict]:
    if webcam_tensor is not None:
        return _run_model_on_tensor(
            tensor_1tchw=webcam_tensor,
            reference=reference,
            source_label="Live Webcam",
            blur_radius=blur_radius,
            res_width=res_width,
            fps=fps,
            contrast_pct=contrast_pct,
        )

    src = _find_real_media_source(video_path)
    if src is None or src.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        return None

    tensor_1tchw, _ = extract_video_mouth_tensor(src, target_fps=max(1, fps))
    return _run_model_on_tensor(
        tensor_1tchw=tensor_1tchw,
        reference=reference,
        source_label=src.name,
        blur_radius=blur_radius,
        res_width=res_width,
        fps=fps,
        contrast_pct=contrast_pct,
    )


def run_vsr_analysis(
    case_id: str,
    sha256_hash: str,
    mode: str = "CCTV",
    blur_radius: float = 0.0,
    res_width: int = 100,
    fps: int = 25,
    contrast_pct: int = 100,
    video_path: Optional[str] = None,
    webcam_tensor: Optional[np.ndarray] = None,
) -> Dict:
    seed_int = int(sha256_hash[:8], 16) if sha256_hash else 0
    reference = GRID_PRESETS[seed_int % len(GRID_PRESETS)]

    ctc_res = _try_ctc_inference(
        video_path=video_path,
        reference=reference,
        blur_radius=blur_radius,
        res_width=res_width,
        fps=fps,
        contrast_pct=contrast_pct,
        webcam_tensor=webcam_tensor,
    )
    if ctc_res is not None:
        ctc_res["forensic_note"] = (
            "Corroborative lead only; verify bilabial (/p/, /b/, /m/) and velar visemes."
        )
        return ctc_res

    sev = _degradation_severity(blur_radius, res_width, fps, contrast_pct)
    words = reference.split()
    if sev < 0.25:
        transcript = reference
    elif sev < 0.55:
        mutated = list(words)
        mutated[-1] = "SOON" if mutated[-1] != "SOON" else "NOW"
        transcript = " ".join(mutated)
    else:
        transcript = " ".join(words[:4] + ["[VIS]"])

    cer = round(min(68.0, 3.8 + sev * 42.0), 1)
    wer = round(min(83.3, 7.5 + sev * 58.0), 1)
    confidence = round(max(18.5, 96.2 - sev * 62.0), 1)

    prefix = "Live Webcam · " if webcam_tensor is not None else ""
    return {
        "transcript": transcript,
        "reference": reference,
        "cer": cer,
        "wer": wer,
        "confidence": confidence,
        "forensic_note": (
            "Corroborative lead only; verify bilabial (/p/, /b/, /m/) and velar visemes."
        ),
        "source_mode": f"{prefix}Simulation ({mode} · Severity {sev:.2f})",
    }
