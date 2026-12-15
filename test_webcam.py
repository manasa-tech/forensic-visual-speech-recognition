import threading
import time
import cv2
import flet as ft
import numpy as np
from PIL import Image, ImageDraw
import base64
import io


def _frame_to_b64(gray_u8: np.ndarray, w: int = 320, h: int = 180) -> str:
    resized = cv2.resize(gray_u8, (w, h), interpolation=cv2.INTER_AREA)
    img = Image.fromarray(resized, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main(page: ft.Page):
    page.title = "Live Webcam Mouth ROI Test"
    page.padding = 20

    running = {"active": False}
    status = ft.Text("Camera stopped.", font_family="monospace", size=12)
    cam_img = ft.Image(width=480, height=270, fit=ft.BoxFit.CONTAIN)
    roi_img = ft.Image(width=200, height=100, fit=ft.BoxFit.FILL)

    def set_b64(img_ctrl: ft.Image, b64: str):
        try:
            img_ctrl.src_base64 = b64
        except AttributeError:
            img_ctrl.src = f"data:image/png;base64,{b64}"

    def capture_loop():
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            status.value = "Could not open webcam (index 0)."
            running["active"] = False
            page.update()
            return

        status.value = "Camera streaming (press Stop Camera to release)."
        page.update()

        while running["active"]:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            # Center-lower mouth region fallback (100x50 ROI)
            x1, x2 = max(0, w // 2 - 90), min(w, w // 2 + 90)
            y1, y2 = max(0, int(h * 0.55)), min(h, int(h * 0.78))
            mouth_crop = gray[y1:y2, x1:x2]
            roi_100x50 = (
                cv2.resize(mouth_crop, (100, 50), interpolation=cv2.INTER_AREA)
                if mouth_crop.size > 0
                else np.zeros((50, 100), dtype=np.uint8)
            )

            set_b64(cam_img, _frame_to_b64(gray, 480, 270))
            set_b64(roi_img, _frame_to_b64(roi_100x50, 200, 100))
            page.update()
            time.sleep(0.06)

        cap.release()
        status.value = "Camera released."
        page.update()

    def start_cam(_):
        if running["active"]:
            return
        running["active"] = True
        threading.Thread(target=capture_loop, daemon=True).start()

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
