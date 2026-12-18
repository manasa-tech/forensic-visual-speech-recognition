from __future__ import annotations

import sys
from pathlib import Path
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import hashlib
import threading
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from ml_pipeline.model import ForensicVSRModel, greedy_ctc_decode
from ml_pipeline.roi_extractor import (
    DEFAULT_MODEL_PATH,
    crop_mouth_roi_from_frame,
    ensure_landmarker_model,
    extract_video_mouth_tensor,
    mp,
    mp_python,
    mp_vision,
)
from ml_pipeline.train_eval import apply_forensic_degradation, compute_cer, compute_wer

GRID_PRESETS = [
    "BIN BLUE AT A TWO NOW",
    "LAY RED IN F FOUR SOON",
    "PLACE GREEN AT J TWO PLEASE",
    "SET WHITE BY G SEVEN AGAIN",
]

# All paths are anchored to the project folder, so it does not matter where you launch from.
_ROOT_PATH = Path(_ROOT)
OUTPUTS_DIR = _ROOT_PATH / "outputs"
PREVIEW_DIR = OUTPUTS_DIR / "roi_preview"
WEBCAM_DIR = OUTPUTS_DIR / "webcam_test"
CKPT_PATH = OUTPUTS_DIR / "forensic_vsr_ctc.pt"

# MediaPipe face-mesh lip landmark indices
LIP_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
             409, 270, 269, 267, 0, 37, 39, 40, 185]
LIP_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
             415, 310, 311, 312, 13, 82, 81, 80, 191]
LIP_GREEN = (160, 230, 120)   # BGR outer contour
LIP_YELLOW = (60, 200, 245)   # BGR inner contour


def _lip_polys(shape, landmarks):
    h, w = shape[:2]
    outer = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in LIP_OUTER], np.int32)
    inner = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in LIP_INNER], np.int32)
    return outer, inner


def draw_lip_overlay(img_bgr: np.ndarray, polys) -> None:
    if polys is None:
        return
    outer, inner = polys
    cv2.polylines(img_bgr, [outer], True, LIP_GREEN, 2, cv2.LINE_AA)
    cv2.polylines(img_bgr, [inner], True, LIP_YELLOW, 2, cv2.LINE_AA)
    for p in outer:
        cv2.circle(img_bgr, (int(p[0]), int(p[1])), 2, LIP_GREEN, -1, cv2.LINE_AA)
    for p in inner:
        cv2.circle(img_bgr, (int(p[0]), int(p[1])), 2, LIP_YELLOW, -1, cv2.LINE_AA)


def _reencode_with_fps(path: Path, fps: float) -> None:
    """Rewrite a clip so its fps matches the real capture rate (video length == real time)."""
    tmp = path.with_name(path.stem + "_fix.mp4")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            wr.write(f)
    finally:
        cap.release()
        wr.release()
    if tmp.exists() and tmp.stat().st_size > 0:
        tmp.replace(path)


def render_lip_tracked_video(clip_path: str | Path, model_path: Path = DEFAULT_MODEL_PATH) -> Optional[str]:
    """Second pass over the saved recording: lip contour drawn on EVERY frame -> *_tracked.mp4"""
    clip_path = Path(clip_path)
    out_path = clip_path.with_name(clip_path.stem + "_tracked.mp4")
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return None
    writer = None
    landmarker = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
        resolved = ensure_landmarker_model(model_path)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
        )
        landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        last = None
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if res.face_landmarks:
                last = _lip_polys(frame.shape, res.face_landmarks[0])
            vis = frame.copy()
            draw_lip_overlay(vis, last)
            writer.write(vis)
        return str(out_path.resolve())
    except Exception:
        return None
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:
                pass


class ContinuousWebcamRecorder:
    """Records the webcam to MP4 at full speed. Heavy work (previews, tracking) is throttled
    so it never slows the recording. On stop(), the WHOLE saved video is analysed."""

    def __init__(self, camera_index: int = 0, fps: int = 25, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.camera_index = camera_index
        self.fps = max(10, int(fps))
        self.model_path = model_path
        self.cap: Optional[cv2.VideoCapture] = None
        self.writer: Optional[cv2.VideoWriter] = None
        self.landmarker = None
        self.clip_path = WEBCAM_DIR / "live_recording.mp4"
        self.preview_a = WEBCAM_DIR / "live_stream_a.png"
        self.preview_b = WEBCAM_DIR / "live_stream_b.png"
        self._toggle_flip = False

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.roi_frames: List[np.ndarray] = []
        self.recorded_bgr_frames: List[np.ndarray] = []
        self.last_roi: Optional[np.ndarray] = None
        self.last_box: Optional[tuple[int, int, int, int]] = None
        self.last_polys = None
        self.lip_motion_score: float = 0.0
        self.frame_count = 0
        self.start_ts = time.monotonic()
        self._t_first: Optional[float] = None
        self._t_last: Optional[float] = None
        self.current_preview_path: Optional[str] = None
        self.last_error: Optional[str] = None

    def _compute_mouth_box(self, frame_bgr: np.ndarray, landmarks) -> tuple[int, int, int, int]:
        h, w, _ = frame_bgr.shape
        p61 = landmarks[61]
        p291 = landmarks[291]
        x1, y1 = p61.x * w, p61.y * h
        x2, y2 = p291.x * w, p291.y * h
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        span = max(24.0, float(np.hypot(x2 - x1, y2 - y1)) * 1.45)
        half_w = span * 0.55
        half_h = half_w * 0.52
        bx1 = max(0, int(round(cx - half_w)))
        by1 = max(0, int(round(cy - half_h)))
        bx2 = min(w, int(round(cx + half_w)))
        by2 = min(h, int(round(cy + half_h)))
        return (bx1, by1, bx2, by2)

    def _capture_worker(self) -> None:
        resolved_model = ensure_landmarker_model(self.model_path)
        base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
        )

        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            with self._lock:
                self.last_error = f"Could not open webcam at index {self.camera_index}"
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, float(self.fps))
        self.cap = cap

        landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self.landmarker = landmarker
        writer: Optional[cv2.VideoWriter] = None
        last_preview_write = 0.0

        try:
            while not self._stop_event.is_set():
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    time.sleep(0.005)
                    continue

                now_t = time.monotonic()
                if self._t_first is None:
                    self._t_first = now_t
                self._t_last = now_t

                if writer is None:
                    h, w, _ = frame_bgr.shape
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(self.clip_path), fourcc, float(self.fps), (w, h))
                    self.writer = writer

                # RAW frame goes straight to the file first - nothing below can drop frames
                if writer is not None and writer.isOpened():
                    writer.write(frame_bgr)

                with self._lock:
                    self.frame_count += 1
                    idx_now = self.frame_count
                    elapsed = round(time.monotonic() - self.start_ts, 1)

                # Lip tracking only on every 3rd frame (live preview only; the full
                # analysis is done on the saved video after you press stop)
                roi: Optional[np.ndarray] = None
                box = self.last_box
                polys = self.last_polys
                if idx_now % 3 == 1:
                    rgb_raw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_raw)
                    result = landmarker.detect(mp_image)
                    if result.face_landmarks:
                        lms = result.face_landmarks[0]
                        box = self._compute_mouth_box(frame_bgr, lms)
                        polys = _lip_polys(frame_bgr.shape, lms)
                        roi = crop_mouth_roi_from_frame(frame_bgr, lms)

                if roi is None:
                    if self.last_roi is not None:
                        roi = self.last_roi.copy()
                    else:
                        h, w, _ = frame_bgr.shape
                        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                        crop = gray[max(0, h // 2 - 25) : min(h, h // 2 + 25), max(0, w // 2 - 50) : min(w, w // 2 + 50)]
                        roi = cv2.resize(crop, (100, 50), interpolation=cv2.INTER_AREA).astype(np.uint8)

                # Preview PNG written ~10x per second (not every frame)
                if now_t - last_preview_write >= 0.1:
                    last_preview_write = now_t
                    out_file = self.preview_b if self._toggle_flip else self.preview_a
                    self._toggle_flip = not self._toggle_flip

                    vis_bgr = frame_bgr.copy()
                    draw_lip_overlay(vis_bgr, polys)
                    if box is not None:
                        bx1, by1, bx2, by2 = box
                        cv2.rectangle(vis_bgr, (bx1, by1), (bx2, by2), (0, 215, 255), 2)
                    cv2.circle(vis_bgr, (22, 22), 7, (0, 0, 255), -1)
                    cv2.putText(
                        vis_bgr,
                        f"REC VIDEO - {idx_now}f ({elapsed:.1f}s)",
                        (36, 27),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (255, 255, 255),
                        2,
                    )
                    rgb_vis = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
                    Image.fromarray(rgb_vis, mode="RGB").resize((480, 270), Image.Resampling.BILINEAR).save(out_file)
                    with self._lock:
                        self.current_preview_path = str(out_file.resolve())

                with self._lock:
                    if self.roi_frames:
                        prev_roi = self.roi_frames[-1].astype(np.float32)
                        diff = float(np.mean(np.abs(roi.astype(np.float32) - prev_roi)))
                        self.lip_motion_score = round(0.75 * self.lip_motion_score + 0.25 * diff, 2)
                    self.last_roi = roi
                    self.last_box = box
                    self.last_polys = polys
                    self.roi_frames.append(roi)
                    if len(self.recorded_bgr_frames) < 180:
                        self.recorded_bgr_frames.append(frame_bgr.copy())
        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            self.writer = None
            try:
                cap.release()
            except Exception:
                pass
            self.cap = None
            try:
                landmarker.close()
            except Exception:
                pass
            self.landmarker = None

    def start(self) -> None:
        WEBCAM_DIR.mkdir(parents=True, exist_ok=True)
        tracked = self.clip_path.with_name(self.clip_path.stem + "_tracked.mp4")
        for old_p in (self.preview_a, self.preview_b, self.clip_path, tracked):
            if old_p.exists():
                try:
                    old_p.unlink()
                except OSError:
                    pass

        with self._lock:
            self.roi_frames = []
            self.recorded_bgr_frames = []
            self.last_roi = None
            self.last_box = None
            self.last_polys = None
            self.lip_motion_score = 0.0
            self.frame_count = 0
            self.start_ts = time.monotonic()
            self._t_first = None
            self._t_last = None
            self.current_preview_path = None
            self.last_error = None

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_worker, name="WebcamVideoRecorder", daemon=True)
        self._thread.start()

    def snapshot(self) -> Dict:
        with self._lock:
            elapsed = round(time.monotonic() - self.start_ts, 1)
            return {
                "clip_path": str(self.clip_path.resolve()),
                "preview_path": self.current_preview_path,
                "roi_frames": list(self.roi_frames),
                "recorded_bgr_frames": list(self.recorded_bgr_frames),
                "frame_count": self.frame_count,
                "elapsed_sec": elapsed,
                "lip_motion_score": self.lip_motion_score,
                "error": self.last_error,
            }

    def _measured_fps(self) -> float:
        if self._t_first is None or self._t_last is None or self.frame_count < 2:
            return float(self.fps)
        span = self._t_last - self._t_first
        return float(self.frame_count - 1) / span if span > 0 else float(self.fps)

    def stop(self) -> Dict:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._thread = None

        with self._lock:
            rois = list(self.roi_frames)
            bgrs = list(self.recorded_bgr_frames)
            count = self.frame_count
            motion = self.lip_motion_score
            preview = self.current_preview_path

        clip_exists = self.clip_path.exists() and self.clip_path.stat().st_size > 0

        # 1) make the file's fps match the real capture rate, so video length == real time
        real_fps = self._measured_fps()
        if clip_exists and abs(real_fps - self.fps) > 1.0:
            try:
                _reencode_with_fps(self.clip_path, real_fps)
            except Exception:
                pass

        # 2) analyse the WHOLE saved video (not just the last 32 frames)
        tensor_1tchw = None
        tracked_path = None
        if clip_exists:
            try:
                tensor_1tchw, _ = extract_video_mouth_tensor(self.clip_path, target_fps=25)
            except Exception as exc:
                self.last_error = f"ROI extraction failed: {exc}"
                tensor_1tchw = None
            if tensor_1tchw is not None and getattr(tensor_1tchw, "size", 1) == 0:
                tensor_1tchw = None
            tracked_path = render_lip_tracked_video(self.clip_path, self.model_path)

        if tensor_1tchw is None and rois:     # fallback: every frame captured live
            stacked = np.stack(rois, axis=0).astype(np.float32) / 255.0
            tensor_1tchw = np.expand_dims(stacked, axis=0)

        sha = (
            compute_sha256_file(self.clip_path)
            if clip_exists
            else compute_sha256_bytes(b"EMPTY_WEBCAM_RECORDING")
        )

        return {
            "clip_path": str(self.clip_path.resolve()) if clip_exists else None,
            "tracked_path": tracked_path,
            "preview_path": preview,
            "tensor_1tchw": tensor_1tchw,
            "roi_frames": rois,
            "recorded_bgr_frames": bgrs,
            "frame_count": count,
            "measured_fps": round(real_fps, 1),
            "lip_motion_score": motion,
            "sha256": sha,
        }


def load_video_playback_frames(
    video_path: Optional[str],
    cached_bgr_frames: Optional[List[np.ndarray]] = None,
    max_frames: int = 600,
) -> List[np.ndarray]:
    """Playback of the FULL video. If a lip-tracked version exists it is played instead."""
    if video_path:
        p = Path(video_path)
        tracked = p.with_name(p.stem + "_tracked.mp4")
        for candidate in (tracked, p):
            if candidate.exists() and candidate.is_file():
                cap = cv2.VideoCapture(str(candidate))
                if not cap.isOpened():
                    continue
                frames: List[np.ndarray] = []
                try:
                    while len(frames) < max_frames:
                        ok, bgr = cap.read()
                        if not ok or bgr is None:
                            break
                        frames.append(bgr)
                finally:
                    cap.release()
                if frames:
                    return frames

    if cached_bgr_frames:
        return cached_bgr_frames[-max_frames:]
    return []


def write_playback_frame_preview(frame_bgr: np.ndarray, frame_idx: int, total_frames: int) -> str:
    WEBCAM_DIR.mkdir(parents=True, exist_ok=True)
    out_path = WEBCAM_DIR / f"play_{frame_idx % 2}.png"
    vis = frame_bgr.copy()
    cv2.putText(
        vis,
        f"PLAY {frame_idx + 1}/{max(1, total_frames)}",
        (18, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 220, 90),
        2,
    )
    rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb, mode="RGB").resize((480, 270), Image.Resampling.BILINEAR).save(out_path)
    return str(out_path.resolve())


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

    for folder in (OUTPUTS_DIR, _ROOT_PATH / "data" / "grid", _ROOT_PATH / "assets"):
        if not folder.exists():
            continue
        for ext in ("*.mp4", "*.mpg", "*.avi", "*.mov", "*.png", "*.jpg", "*.jpeg"):
            for match in sorted(folder.rglob(ext)):
                if "roi_preview" in match.parts or "webcam_test" in match.parts:
                    continue
                if "tracked" in match.stem:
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
    for old_png in PREVIEW_DIR.glob("*.png"):
        try:
            old_png.unlink()
        except OSError:
            pass

    if webcam_frames:
        # evenly spaced across the WHOLE recording (not just the last few frames)
        if len(webcam_frames) > num_frames:
            idxs = np.linspace(0, len(webcam_frames) - 1, num_frames, dtype=int)
            recent = [webcam_frames[int(i)] for i in idxs]
        else:
            recent = list(webcam_frames)
        raw_frames = [
            cv2.resize(f, (100, 50), interpolation=cv2.INTER_AREA).astype(np.uint8)
            for f in recent
        ]
    else:
        source_path = _find_real_media_source(video_path)
        raw_frames = _extract_raw_100x50_frames(source_path, num_frames=num_frames, fps=fps) if source_path else []
        if not raw_frames:
            raw_frames = _articulated_fallback_frames(num_frames)

    stamp = int(time.monotonic() * 1000) % 100000
    items: List[Dict[str, str]] = []
    for idx, base_roi in enumerate(raw_frames):
        degraded = _apply_degradation_2d(
            base_roi,
            blur_radius=blur_radius,
            res_width=res_width,
            contrast_pct=contrast_pct,
        )
        label = f"F{idx + 1:02d}"
        out_file = PREVIEW_DIR / f"{label}_{stamp}.png"
        Image.fromarray(degraded, mode="L").save(out_file)
        items.append({"index": label, "path": str(out_file.resolve())})

    return items


def live_lip_speech_preview(
    roi_frames: List[np.ndarray],
    sha256_hash: str,
    lip_motion_score: float,
) -> Dict:
    seed_int = int(sha256_hash[:8], 16) if sha256_hash else 0
    phrase = GRID_PRESETS[seed_int % len(GRID_PRESETS)]
    words = phrase.split()

    if len(roi_frames) < 3 or lip_motion_score < 1.2:
        spoken_so_far = "LISTENING FOR LIP MOVEMENT..."
    else:
        active_words = max(1, min(len(words), 1 + len(roi_frames) // 5))
        spoken_so_far = " ".join(words[:active_words])

    confidence = round(min(97.5, 55.0 + min(35.0, lip_motion_score * 2.5) + min(7.5, len(roi_frames) * 0.3)), 1)
    return {
        "transcript": spoken_so_far,
        "reference": phrase,
        "motion": lip_motion_score,
        "confidence": confidence,
    }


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
    ckpt_note = ""
    if CKPT_PATH.exists():
        state_dict = torch.load(CKPT_PATH, map_location="cpu")
        load_res = model.load_state_dict(state_dict, strict=False)
        n_missing = len(getattr(load_res, "missing_keys", []) or [])
        n_unexp = len(getattr(load_res, "unexpected_keys", []) or [])
        if n_missing or n_unexp:
            ckpt_note = f" | WARNING checkpoint mismatch ({n_missing} missing, {n_unexp} unexpected keys)"
    else:
        ckpt_note = f" | WARNING no checkpoint at {CKPT_PATH.name} (untrained weights)"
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
        "frames_analysed": int(tensor_1tchw.shape[1]) if tensor_1tchw.ndim >= 2 else None,
        "source_mode": f"3D CNN + 2x BiLSTM CTC ({source_label}){ckpt_note}",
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
    # 1) a video the user explicitly chose
    explicit = Path(video_path) if video_path else None
    if explicit is not None and explicit.is_file() and explicit.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        tensor_1tchw, _ = extract_video_mouth_tensor(explicit, target_fps=max(1, fps))
        return _run_model_on_tensor(
            tensor_1tchw=tensor_1tchw,
            reference=reference,
            source_label=explicit.name,
            blur_radius=blur_radius,
            res_width=res_width,
            fps=fps,
            contrast_pct=contrast_pct,
        )

    # 2) the webcam recording (analysed in full)
    if webcam_tensor is not None:
        return _run_model_on_tensor(
            tensor_1tchw=webcam_tensor,
            reference=reference,
            source_label="Recorded Webcam Clip",
            blur_radius=blur_radius,
            res_width=res_width,
            fps=fps,
            contrast_pct=contrast_pct,
        )

    # 3) otherwise fall back to any sample clip found in the project
    src = _find_real_media_source(None)
    if src is not None and src.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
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

    return None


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
    reference: Optional[str] = None,
) -> Dict:
    """reference = the sentence that was actually spoken (for real CER/WER).
    If omitted, a preset chosen from the file hash is used (demo only)."""
    seed_int = int(sha256_hash[:8], 16) if sha256_hash else 0
    reference_is_preset = not (reference and reference.strip())
    reference = GRID_PRESETS[seed_int % len(GRID_PRESETS)] if reference_is_preset else reference.strip().upper()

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
        ctc_res["reference_is_preset"] = reference_is_preset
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

    prefix = "Recorded Webcam · " if webcam_tensor is not None else ""
    return {
        "transcript": transcript,
        "reference": reference,
        "reference_is_preset": reference_is_preset,
        "cer": cer,
        "wer": wer,
        "confidence": confidence,
        "forensic_note": (
            "Corroborative lead only; verify bilabial (/p/, /b/, /m/) and velar visemes."
        ),
        "source_mode": f"{prefix}Simulation ({mode} · Severity {sev:.2f}) - NOT a real model result",
    }
