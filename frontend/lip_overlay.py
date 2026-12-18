from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

# Standard MediaPipe FaceMesh / Face Landmarker lip loops (outer & inner)
OUTER_LIP_LOOP: Tuple[int, ...] = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    409, 270, 269, 267, 0, 37, 39, 40, 185,
)
INNER_LIP_LOOP: Tuple[int, ...] = (
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
    415, 310, 311, 312, 13, 82, 81, 80, 191,
)


def _loop_points(landmarks: Sequence, indices: Iterable[int], w: int, h: int) -> np.ndarray:
    pts = []
    for idx in indices:
        if idx < len(landmarks):
            lm = landmarks[idx]
            pts.append([int(round(lm.x * w)), int(round(lm.y * h))])
    return np.array(pts, dtype=np.int32).reshape((-1, 1, 2)) if pts else np.empty((0, 1, 2), dtype=np.int32)


def draw_lip_contour_overlay(
    frame_bgr: np.ndarray,
    landmarks: Sequence | None,
    outer_color: Tuple[int, int, int] = (140, 235, 160),
    inner_color: Tuple[int, int, int] = (90, 210, 255),
    dot_color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Draws outer/inner lip contours and landmark dots on a BGR frame."""
    vis = frame_bgr.copy()
    if not landmarks:
        return vis

    h, w = vis.shape[:2]
    outer_pts = _loop_points(landmarks, OUTER_LIP_LOOP, w, h)
    inner_pts = _loop_points(landmarks, INNER_LIP_LOOP, w, h)

    if len(outer_pts) >= 3:
        cv2.polylines(vis, [outer_pts], isClosed=True, color=outer_color, thickness=2, lineType=cv2.LINE_AA)
    if len(inner_pts) >= 3:
        cv2.polylines(vis, [inner_pts], isClosed=True, color=inner_color, thickness=1, lineType=cv2.LINE_AA)

    for poly in (outer_pts, inner_pts):
        for pt in poly:
            x, y = int(pt[0][0]), int(pt[0][1])
            cv2.circle(vis, (x, y), 2, dot_color, -1, lineType=cv2.LINE_AA)
    return vis


def save_numbered_roi_contact_sheet(
    bgr_frames: Sequence[np.ndarray],
    landmarks_per_frame: Sequence[Sequence | None] | None = None,
    out_path: Path = Path("outputs/roi_preview/contact_sheet.png"),
    cols: int = 4,
    rows: int = 4,
    tile_size: Tuple[int, int] = (160, 110),
) -> str:
    """Saves a numbered lip-crop contact sheet (e.g. 97, 132, 165...) with lip contours."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_frames = len(bgr_frames)
    slots = cols * rows
    tw, th = tile_size
    sheet = Image.new("RGB", (cols * tw, rows * th), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)

    if total_frames == 0:
        sheet.save(out_path)
        return str(out_path.resolve())

    indices = np.linspace(0, total_frames - 1, slots, dtype=int) if total_frames > slots else np.arange(total_frames)

    for slot_idx, frame_idx in enumerate(indices):
        r, c = divmod(slot_idx, cols)
        frame = bgr_frames[int(frame_idx)]
        lms = landmarks_per_frame[int(frame_idx)] if (landmarks_per_frame and int(frame_idx) < len(landmarks_per_frame)) else None
        overlaid = draw_lip_contour_overlay(frame, lms)

        h, w = overlaid.shape[:2]
        # Center-crop around lower face / mouth band if landmarks are absent
        if lms and len(lms) > 291:
            p61, p291 = lms[61], lms[291]
            cx = int(0.5 * (p61.x + p291.x) * w)
            cy = int(0.5 * (p61.y + p291.y) * h)
            span = max(70, int(np.hypot((p291.x - p61.x) * w, (p291.y - p61.y) * h) * 1.9))
            x1, y1 = max(0, cx - span), max(0, cy - int(span * 0.65))
            x2, y2 = min(w, cx + span), min(h, cy + int(span * 0.65))
            crop = overlaid[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else overlaid
        else:
            crop = overlaid[int(h * 0.45) : int(h * 0.85), int(w * 0.25) : int(w * 0.75)]

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tile = Image.fromarray(rgb).resize((tw, th), Image.Resampling.BILINEAR)
        px, py = c * tw, r * th
        sheet.paste(tile, (px, py))
        draw.rectangle([px, py, px + tw - 1, py + th - 1], outline=(55, 55, 65), width=1)
        draw.text((px + 6, py + 4), str(int(frame_idx) + 1), fill=(255, 235, 160))

    sheet.save(out_path)
    return str(out_path.resolve())


def save_motion_waveform_png(
    motion_history: Sequence[float],
    out_path: Path = Path("outputs/webcam_test/lip_waveform.png"),
    width: int = 480,
    height: int = 72,
) -> str:
    """Renders a live lip-motion energy waveform strip."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = np.full((height, width, 3), (18, 20, 26), dtype=np.uint8)
    mid_y = height // 2
    cv2.line(canvas, (0, mid_y), (width, mid_y), (55, 60, 72), 1)

    if len(motion_history) >= 2:
        vals = np.array(motion_history[-width:], dtype=np.float32)
        peak = max(1.0, float(np.max(vals)))
        norm = vals / peak
        xs = np.linspace(0, width - 1, len(norm)).astype(np.int32)
        pts = []
        for x, amp in zip(xs, norm):
            dy = int(amp * (height * 0.42))
            pts.append([int(x), mid_y - dy])
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, (120, 225, 255), 2)

    Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).save(out_path)
    return str(out_path.resolve())


def build_speculative_lip_readout(transcript: str, has_ground_truth: bool = False) -> dict:
    """Keeps live/uncalibrated webcam VSR framed as a corroborative/speculative lead."""
    clean = (transcript or "").strip() or "NO SPEECH DETECTED"
    if has_ground_truth:
        note = "Evaluated against reference label; verify bilabial (/p/, /b/, /m/) and velar visemes."
        reliability = "REFERENCE_EVALUATED"
    else:
        note = "Speculative interpretation, not a reliable transcription — corroborate with independent evidence."
        reliability = "CORROBORATIVE_LEAD_ONLY"
    return {
        "headline": f'"{clean}"',
        "reliability": reliability,
        "forensic_note": note,
    }
