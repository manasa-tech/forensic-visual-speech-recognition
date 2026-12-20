from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


class WebcamRecorder:
    """Thread-safe OpenCV webcam + MP4/AVI recorder that always finalizes headers."""

    def __init__(
        self,
        output_path: Path = Path("outputs/webcam_test/live_recording.mp4"),
        camera_index: int = 0,
        target_fps: float = 20.0,
    ) -> None:
        self.output_path = Path(output_path)
        self.camera_index = camera_index
        self.target_fps = target_fps

        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._writer_size: Optional[Tuple[int, int]] = None
        self._active_path: Optional[Path] = None
        self._recording = False
        self._frame_count = 0
        self._last_error: Optional[str] = None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._frame_count

    @property
    def active_path(self) -> Optional[Path]:
        with self._lock:
            return self._active_path

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = cv2.VideoCapture(self.camera_index, backend)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return cap
            cap.release()
        return None

    def _open_writer(self, path: Path, width: int, height: int) -> Tuple[Optional[cv2.VideoWriter], Path]:
        path.parent.mkdir(parents=True, exist_ok=True)
        candidates = [
            ("avc1", path),
            ("H264", path),
            ("mp4v", path),
            ("XVID", path.with_suffix(".avi")),
        ]
        for fourcc_str, out_file in candidates:
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            writer = cv2.VideoWriter(str(out_file), fourcc, self.target_fps, (width, height))
            if writer.isOpened():
                return writer, out_file
            writer.release()
        return None, path

    def start(self) -> bool:
        with self._lock:
            self._release_unlocked()
            cap = self._open_camera()
            if cap is None:
                self._last_error = f"Unable to open webcam index {self.camera_index}."
                return False
            self._cap = cap
            self._writer = None
            self._writer_size = None
            self._active_path = self.output_path
            self._frame_count = 0
            self._last_error = None
            self._recording = True
            return True

    def read_and_write_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if not self._recording or self._cap is None:
                return False, None

            ok, frame = self._cap.read()
            if not ok or frame is None or frame.size == 0:
                return False, None

            h, w = frame.shape[:2]
            if self._writer is None:
                writer, out_path = self._open_writer(self.output_path, w, h)
                if writer is None:
                    self._last_error = "Failed to initialize VideoWriter for any codec."
                    return False, frame
                self._writer = writer
                self._writer_size = (w, h)
                self._active_path = out_path

            # Keep frame dimensions strictly matched to VideoWriter init size
            if self._writer_size != (w, h):
                frame_to_write = cv2.resize(frame, self._writer_size, interpolation=cv2.INTER_AREA)
            else:
                frame_to_write = frame

            try:
                self._writer.write(frame_to_write)
                self._frame_count += 1
            except Exception as exc:
                self._last_error = f"Frame write failed: {exc}"
                return False, frame

            return True, frame

    def _release_unlocked(self) -> None:
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._writer_size = None
        self._recording = False

    def stop(self) -> Optional[Path]:
        with self._lock:
            out = self._active_path
            self._release_unlocked()
            # Brief pause lets OS flush file descriptors before playback/inference reads
            time.sleep(0.05)
            return out
