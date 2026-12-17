from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from ml_pipeline.roi_extractor import extract_video_mouth_tensor

out_dir = Path("outputs")
out_dir.mkdir(parents=True, exist_ok=True)
video_file = out_dir / "sample_lip_test.mp4"

fps = 25
num_frames = 50
w, h = 640, 480

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(str(video_file), fourcc, fps, (w, h))

for idx in range(num_frames):
    img = Image.new("RGB", (w, h), color=(35, 35, 42))
    draw = ImageDraw.Draw(img)

    # Head/lower-face silhouette
    draw.ellipse([180, 70, 460, 430], fill=(95, 92, 90))

    # Animated mouth opening
    phase = (idx / max(1, num_frames - 1)) * 4 * np.pi
    open_px = max(4, int(round(22 * abs(np.sin(phase)))))
    cx, cy = 320, 310
    draw.ellipse([cx - 55, cy - open_px, cx + 55, cy + open_px], fill=(175, 110, 110))
    draw.ellipse([cx - 38, cy - max(2, open_px // 2), cx + 38, cy + max(2, open_px // 2)], fill=(30, 20, 22))

    frame_bgr = cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    writer.write(frame_bgr)

writer.release()

tensor_1tchw, roi_frames = extract_video_mouth_tensor(video_file, target_fps=25)
print("Created video:", video_file.resolve())
print("Extracted ROI frames:", len(roi_frames))
print("Tensor shape (1, T, 50, 100):", tensor_1tchw.shape)
