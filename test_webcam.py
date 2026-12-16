from pathlib import Path
import threading
import time
import cv2
import flet as ft
import numpy as np
from PIL import Image, ImageDraw

OUT_DIR = Path("outputs/webcam_test")


def _save_gray_png(gray_u8: np.ndarray, out_path: Path, target_w: int, target_h: int) -> str:
    resized = cv2.resize(gray_u8, (target_w, target_h), interpolation=cv2.INTER_AREA)
    Image.fromarray(resized, mode="L").save(out_path)
    return str(out_path.resolve())


def _make_placeholder(w: int, h: int, label: str, out_path: Path) -> str:
    img = Image.new("L", (w, h), color=90)
    draw = ImageDraw.Draw(img)
    draw.rectangle([4, 4, w - 5, h - 5], outline=210, width=2)
    draw.text((12, h // 2 - 6), label, fill=240)
    img.save(out_path)
    return str(out_path.resolve())


def main(page: ft.Page):
    page.title = "Live Webcam Mouth ROI Test"
    page.padding = 20
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    running = {"active": False}
    status = ft.Text("Camera stopped.", font_family="monospace", size=12)

    cam_placeholder = _make_placeholder(320, 180, "WEBCAM PREVIEW", OUT_DIR / "cam_idle.png")
    roi_placeholder = _make_placeholder(100, 50, "ROI 100x50", OUT_DIR / "roi_idle.png")

    cam_img = ft.Image(src=cam_placeholder, width=480, height=270, fit=ft.BoxFit.CONTAIN, gapless_playback=True)
    roi_img = ft.Image(src=roi_placeholder, width=200, height=100, fit=ft.BoxFit.FILL, gapless_playback=True)

    def capture_loop():
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            status.value = "Could not open webcam (index 0)."
            running["active"] = False
            page.update()
            return

        status.value = "Camera streaming (press Stop Camera to release)."
        page.update()

        tick = 0
        while running["active"]:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            x1, x2 = max(0, w // 2 - 90), min(w, w // 2 + 90)
            y1, y2 = max(0, int(h * 0.55)), min(h, int(h * 0.78))
            mouth_crop = gray[y1:y2, x1:x2]
            roi_100x50 = (
                cv2.resize(mouth_crop, (100, 50), interpolation=cv2.INTER_AREA)
                if mouth_crop.size > 0
                else np.full((50, 100), 120, dtype=np.uint8)
            )

            # Alternate two filenames so Flet reloads the image without caching stale frames
            slot = tick % 2
            cam_path = _save_gray_png(gray, OUT_DIR / f"cam_live_{slot}.png", 480, 270)
            roi_path = _save_gray_png(roi_100x50, OUT_DIR / f"roi_live_{slot}.png", 100, 50)

            cam_img.src = cam_path
            roi_img.src = roi_path
            status.value = f"Streaming frame #{tick + 1} ({w}x{h})"
            page.update()

            tick += 1
            time.sleep(0.08)

        cap.release()
        cam_img.src = cam_placeholder
        roi_img.src = roi_placeholder
        status.value = "Camera released."
        page.update()

    def start_cam(_):
        if running["active"]:
            return
        running["active"] = True
        page.run_thread(capture_loop)

    def stop_cam(_):
        running["active"] = False

    page.add(
        ft.Column(
            [
                ft.Row(
                    [
                        ft.FilledButton("Start Camera", on_click=start_cam),
                        ft.OutlinedButton("Stop Camera", on_click=stop_cam),
                        status,
                    ],
                    spacing=12,
                ),
                ft.Row(
                    [
                        ft.Column([ft.Text("Webcam Feed", size=12), cam_img]),
                        ft.Column([ft.Text("Mouth ROI (100×50)", size=12), roi_img]),
                    ],
                    spacing=20,
                ),
            ],
            spacing=14,
        )
    )


if __name__ == "__main__":
    ft.run(main)
