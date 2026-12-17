from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("ml_pipeline/face_landmarker.task")

LEFT_MOUTH_CORNER = 61
RIGHT_MOUTH_CORNER = 291


def ensure_landmarker_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if not model_path.exists():
        urllib.request.urlretrieve(MODEL_URL, model_path)
    return model_path


def crop_mouth_roi_from_frame(
    frame_bgr: np.ndarray,
    landmarks,
    out_w: int = 100,
    out_h: int = 50,
    pad_w_ratio: float = 0.35,
    pad_h_ratio: float = 0.65,
) -> np.ndarray:
    """Extracts a 100x50 grayscale mouth ROI using MediaPipe landmarks 61 and 291."""
    h, w, _ = frame_bgr.shape
    p_left = landmarks[LEFT_MOUTH_CORNER]
    p_right = landmarks[RIGHT_MOUTH_CORNER]

    x1 = p_left.x * w
    y1 = p_left.y * h
    x2 = p_right.x * w
    y2 = p_right.y * h

    mouth_w = max(12.0, float(np.hypot(x2 - x1, y2 - y1)))
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    half_w = mouth_w * (0.5 + pad_w_ratio)
    half_h = mouth_w * pad_h_ratio

    left = max(0, int(round(cx - half_w)))
    right = min(w, int(round(cx + half_w)))
    top = max(0, int(round(cy - half_h)))
    bottom = min(h, int(round(cy + half_h)))

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if right <= left or bottom <= top:
        crop = gray[max(0, h // 2 - 25) : min(h, h // 2 + 25), max(0, w // 2 - 50) : min(w, w // 2 + 50)]
    else:
        crop = gray[top:bottom, left:right]

    if crop.size == 0:
        return np.zeros((out_h, out_w), dtype=np.uint8)

    resized = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return resized.astype(np.uint8)


def extract_video_mouth_tensor(
    video_path: str | Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    target_fps: Optional[int] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Reads a silent video, extracts 100x50 grayscale mouth ROIs across frames,
    and returns:
      - tensor of shape (1, T, 50, 100) normalized to [0.0, 1.0]
      - list of raw uint8 (50, 100) ROI frames for filmstrip/inspection
    """
    resolved_model = ensure_landmarker_model(model_path)
    base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / target_fps))) if target_fps and target_fps > 0 else 1

    roi_frames: List[np.ndarray] = []
    last_roi: Optional[np.ndarray] = None
    frame_idx = 0

    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx % step == 0:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int((frame_idx / src_fps) * 1000)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                if result.face_landmarks:
                    roi = crop_mouth_roi_from_frame(frame_bgr, result.face_landmarks[0])
                    last_roi = roi
                elif last_roi is not None:
                    roi = last_roi.copy()
                else:
                    h, w, _ = frame_bgr.shape
                    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                    crop = gray[max(0, h // 2 - 25) : min(h, h // 2 + 25), max(0, w // 2 - 50) : min(w, w // 2 + 50)]
                    roi = cv2.resize(crop, (100, 50), interpolation=cv2.INTER_AREA).astype(np.uint8)

                roi_frames.append(roi)

            frame_idx += 1

    cap.release()

    if not roi_frames:
        roi_frames.append(np.zeros((50, 100), dtype=np.uint8))

    stacked = np.stack(roi_frames, axis=0).astype(np.float32) / 255.0
    tensor_1tchw = np.expand_dims(stacked, axis=0)  # (1, T, 50, 100)
    return tensor_1tchw, roi_frames

def capture_webcam_mouth_tensor(
    camera_index: int = 0,
    num_frames: int = 24,
    model_path: Path = DEFAULT_MODEL_PATH,
    save_dir: Optional[Path] = Path("outputs/webcam_test"),
):
    """Opens the webcam, captures `num_frames` 100x50 mouth ROIs, and returns (1, T, 50, 100) + ROI list."""
    resolved_model = ensure_landmarker_model(model_path)
    base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
    )

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}")

    roi_frames: List[np.ndarray] = []
    last_roi: Optional[np.ndarray] = None

    try:
        with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
            while len(roi_frames) < num_frames:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect(mp_image)

                if result.face_landmarks:
                    roi = crop_mouth_roi_from_frame(frame_bgr, result.face_landmarks[0])
                    last_roi = roi
                elif last_roi is not None:
                    roi = last_roi.copy()
                else:
                    h, w, _ = frame_bgr.shape
                    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                    crop = gray[max(0, h // 2 - 25) : min(h, h // 2 + 25), max(0, w // 2 - 50) : min(w, w // 2 + 50)]
                    roi = cv2.resize(crop, (100, 50), interpolation=cv2.INTER_AREA).astype(np.uint8)

                roi_frames.append(roi)
    finally:
        cap.release()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for idx, roi in enumerate(roi_frames):
            cv2.imwrite(str(save_dir / f"cam_{idx + 1:02d}.png"), roi)

    stacked = np.stack(roi_frames, axis=0).astype(np.float32) / 255.0
    tensor_1tchw = np.expand_dims(stacked, axis=0)
    return tensor_1tchw, roi_frames
