import os
import time
import threading
import cv2

from lip_tracker import make_face_mesh, process_frame, track_video


class WebcamRecorder:
    def __init__(self, out_path="outputs/webcam_test/recording.mp4",
                 source=0, target_fps=25, size=(640, 480)):
        self.out_path = out_path
        self.source = source
        self.target_fps = target_fps
        self.size = size
        self._stop = threading.Event()
        self._thread = None
        self.frames_written = 0
        self.duration = 0.0
        self.is_recording = False

    def start(self, on_preview=None, preview_fps=12, live_lips=True):
        os.makedirs(os.path.dirname(self.out_path) or ".", exist_ok=True)
        self._stop.clear()
        self.frames_written = 0
        self.is_recording = True
        self._thread = threading.Thread(
            target=self._loop, args=(on_preview, preview_fps, live_lips), daemon=True)
        self._thread.start()

    def _open(self):
        if isinstance(self.source, int) and os.name == "nt":
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.source)
        if isinstance(self.source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        return cap

    def _loop(self, on_preview, preview_fps, live_lips):
        cap = self._open()
        if not cap.isOpened():
            self.is_recording = False
            raise RuntimeError("Could not open camera / video source")

        ok, frame = cap.read()
        if not ok:
            self.is_recording = False
            raise RuntimeError("Camera opened but returned no frames")
        h, w = frame.shape[:2]

        tmp = self.out_path + ".tmp.mp4"
        writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"),
                                 self.target_fps, (w, h))
        mesh = make_face_mesh() if (on_preview and live_lips) else None
        is_file = not isinstance(self.source, int)

        t0 = time.time()
        last_preview = 0.0
        while not self._stop.is_set():
            if self.frames_written > 0:
                ok, frame = cap.read()
                if not ok:
                    break
            writer.write(frame)
            self.frames_written += 1
            if is_file:
                time.sleep(1.0 / self.target_fps)

            now = time.time()
            if on_preview and now - last_preview >= 1.0 / preview_fps:
                last_preview = now
                shown = frame
                if mesh is not None:
                    shown, _, _ = process_frame(frame, mesh, draw=True)
                on_preview(shown, self.frames_written, now - t0)

        self.duration = time.time() - t0
        cap.release()
        writer.release()
        if mesh is not None:
            mesh.close()

        real_fps = self.frames_written / max(self.duration, 1e-6)
        if not is_file and abs(real_fps - self.target_fps) > 1.0:
            self._rewrite_with_fps(tmp, self.out_path, real_fps)
            os.remove(tmp)
        else:
            os.replace(tmp, self.out_path)
        self.is_recording = False

    @staticmethod
    def _rewrite_with_fps(src, dst, fps):
        cap = cv2.VideoCapture(src)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        wr = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        while True:
            ok, f = cap.read()
            if not ok:
                break
            wr.write(f)
        cap.release()
        wr.release()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
        return self.out_path


def analyse_recording(video_path, on_frame=None,
                      tracked_out="outputs/lip_tracked.mp4"):
    os.makedirs(os.path.dirname(tracked_out) or ".", exist_ok=True)
    return track_video(video_path, out_path=tracked_out, on_frame=on_frame)


if __name__ == "__main__":
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else 0
    rec = WebcamRecorder(out_path="outputs/webcam_test/recording.mp4", source=src)
    rec.start(on_preview=lambda f, n, t: print(f"\rrecording {t:4.1f}s  {n} frames", end=""))
    time.sleep(5)
    path = rec.stop()
    print(f"\nSaved {path}: {rec.frames_written} frames in {rec.duration:.1f}s "
          f"({rec.frames_written / rec.duration:.1f} fps)")
    res = analyse_recording(path)
    print(f"Analysed {res['n_frames']} frames -> outputs/lip_tracked.mp4")