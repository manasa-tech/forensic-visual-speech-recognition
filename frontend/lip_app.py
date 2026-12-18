"""
lip_app.py - Forensic VSR: record the webcam to a real video, show live lip tracking,
analyse EVERY frame of the recording, and replay the tracked video.

Needs lip_tracker.py and recorder.py in the same folder.

Run as desktop app :  python frontend\\lip_app.py
Run in the browser :  python frontend\\lip_app.py web
"""
import base64
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import flet as ft

from lip_tracker import make_face_mesh, process_frame, track_video
from recorder import WebcamRecorder

OUT = Path(__file__).resolve().parent.parent / "outputs"
RAW = OUT / "webcam_test" / "recording.mp4"
TRACKED = OUT / "lip_tracked.mp4"
OUT.mkdir(parents=True, exist_ok=True)
RAW.parent.mkdir(parents=True, exist_ok=True)

BLANK = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA"
         "60e6kgAAAABJRU5ErkJggg==")


def run_inference(rois):
    """
    rois: numpy array (1, T, 50, 100) of grayscale mouth crops, one per video frame.
    TODO: connect your model here (forensic_engine.py / forensic_vsr_ctc.pt) and
    return (transcript, cer, wer, confidence).
    """
    raise NotImplementedError("model not connected yet")


def main(page: ft.Page):
    page.title = "Forensic VSR - Archival Visual Speech Workbench"
    page.theme_mode = ft.ThemeMode.DARK
    page.padding = 20
    page.scroll = ft.ScrollMode.AUTO

    def button(label, fn):
        if hasattr(ft, "Button"):
            try:
                return ft.Button(content=label, on_click=fn)
            except TypeError:
                return ft.Button(text=label, on_click=fn)
        return ft.ElevatedButton(text=label, on_click=fn)

    try:
        img = ft.Image(src=BLANK, width=640, fit=ft.ImageFit.CONTAIN)
        img_attr = "src"
    except TypeError:
        img = ft.Image(src_base64=BLANK, width=640, fit=ft.ImageFit.CONTAIN)
        img_attr = "src_base64"
    except AttributeError:
        img = ft.Image(src=BLANK, width=640)
        img_attr = "src"

    status = ft.Text("Ready", size=16)
    transcript = ft.Text("-", size=28, weight=ft.FontWeight.BOLD)
    metrics = ft.Text("", size=14)
    path_box = ft.TextField(label="Video file path (optional)",
                            value=str(OUT / "sample_lip_test.mp4"), width=640)

    rec = WebcamRecorder(out_path=str(RAW))
    state = {"latest": None, "busy": False}

    def show(frame):
        h, w = frame.shape[:2]
        if w > 640:
            frame = cv2.resize(frame, (640, int(h * 640 / w)))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            setattr(img, img_attr, base64.b64encode(buf).decode())
            img.update()

    def say(text):
        status.value = text
        status.update()

    def on_preview(frame, n, secs):
        state["latest"] = frame
        state["n"], state["secs"] = n, secs

    def preview_loop():
        mesh = make_face_mesh()
        last = None
        while rec.is_recording:
            f = state["latest"]
            if f is not None and f is not last:
                last = f
                shown, _, _ = process_frame(f, mesh, draw=True)
                show(shown)
                say(f"REC {state.get('secs', 0):.1f}s - {state.get('n', 0)} frames")
            time.sleep(0.04)
        mesh.close()

    def start_click(e):
        if state["busy"] or rec.is_recording:
            return
        state["latest"] = None
        rec.start(on_preview=on_preview, preview_fps=60, live_lips=False)
        threading.Thread(target=preview_loop, daemon=True).start()
        say("Recording... speak now, press Stop when done")

    def stop_click(e):
        if not rec.is_recording:
            return
        threading.Thread(target=lambda: analyse(rec.stop(), True), daemon=True).start()

    def analyse(video_path, from_recording=False):
        if state["busy"]:
            return
        state["busy"] = True
        try:
            if from_recording:
                say(f"Saved {rec.frames_written} frames "
                    f"({rec.frames_written / max(rec.duration, 1e-6):.1f} fps). Analysing...")

            def cb(frame, i, total):
                show(frame)
                say(f"Tracking lips: frame {i + 1}/{total}")

            res = track_video(str(video_path), out_path=str(TRACKED), on_frame=cb)
            rois = np.stack(res["rois"])[None]
            say(f"Done: {res['n_frames']} frames tracked ({res['fps']:.1f} fps). "
                f"ROI sequence {rois.shape}. Tracked video: {TRACKED.name}")
            try:
                text, cer, wer, conf = run_inference(rois)
                transcript.value = text
                metrics.value = f"CER {cer:.1f}%   WER {wer:.1f}%   Confidence {conf:.1f}%"
            except NotImplementedError:
                transcript.value = "(model not connected yet)"
                metrics.value = f"ROI sequence ready for the model: {rois.shape}"
            transcript.update()
            metrics.update()
        except Exception as ex:
            say(f"Error: {ex}")
        finally:
            state["busy"] = False

    def run_click(e):
        src = RAW if RAW.exists() else None
        if src is None:
            say("Record something first, or use 'Analyse file'.")
            return
        threading.Thread(target=lambda: analyse(src), daemon=True).start()

    def file_click(e):
        p = Path(path_box.value.strip().strip('"'))
        if not p.exists():
            say(f"File not found: {p}")
            return
        threading.Thread(target=lambda: analyse(p), daemon=True).start()

    def play_click(e):
        if not TRACKED.exists():
            say("No tracked video yet - analyse a recording first.")
            return

        def play():
            cap = cv2.VideoCapture(str(TRACKED))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                show(f)
                time.sleep(1 / fps)
            cap.release()
            say("Playback finished")

        threading.Thread(target=play, daemon=True).start()

    page.add(
        ft.Text("FORENSIC VSR - Archival Visual Speech Workbench", size=22,
                weight=ft.FontWeight.BOLD),
        ft.Row([button("Start Recording", start_click),
                button("Stop & Analyse", stop_click),
                button("Run VSR Inference", run_click),
                button("Play Tracked Video", play_click)], wrap=True),
        ft.Row([path_box, button("Analyse file", file_click)], wrap=True),
        status,
        img,
        ft.Text("Decoded Lip-Read Transcript", size=18),
        transcript,
        metrics,
    )


if __name__ == "__main__":
    web = len(sys.argv) > 1 and sys.argv[1].lower() == "web"
    if hasattr(ft, "run"):
        ft.run(main, view=ft.AppView.WEB_BROWSER) if web else ft.run(main)
    else:
        ft.app(target=main, view=ft.AppView.WEB_BROWSER) if web else ft.app(target=main)
