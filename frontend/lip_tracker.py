"""
lip_tracker.py  -  track the lips on EVERY frame of a video (or webcam)
and draw the green/yellow lip contour like the reference video.

Install:  pip install mediapipe==0.10.21 opencv-python numpy
"""
import cv2
import numpy as np
import mediapipe as mp

_FM = mp.solutions.face_mesh

OUTER_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
             409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER_LIP = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
             415, 310, 311, 312, 13, 82, 81, 80, 191]

GREEN = (160, 230, 120)   # BGR  (outer contour)
YELLOW = (60, 200, 245)   # BGR  (inner contour)


def make_face_mesh(static=False):
    return _FM.FaceMesh(
        static_image_mode=static,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def lip_points(face_landmarks, w, h, idx):
    return np.array([[face_landmarks.landmark[i].x * w,
                      face_landmarks.landmark[i].y * h] for i in idx], np.int32)


def process_frame(frame_bgr, mesh, draw=True, roi_size=(100, 50), pad=0.35):
    """Returns (annotated_frame, roi_gray_or_None, lip_opening_or_None)"""
    h, w = frame_bgr.shape[:2]
    res = mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return frame_bgr, None, None

    lm = res.multi_face_landmarks[0]
    outer = lip_points(lm, w, h, OUTER_LIP)
    inner = lip_points(lm, w, h, INNER_LIP)

    out = frame_bgr.copy()
    if draw:
        cv2.polylines(out, [outer], True, GREEN, 2, cv2.LINE_AA)
        cv2.polylines(out, [inner], True, YELLOW, 2, cv2.LINE_AA)
        for p in outer:
            cv2.circle(out, tuple(p), 2, GREEN, -1, cv2.LINE_AA)
        for p in inner:
            cv2.circle(out, tuple(p), 2, YELLOW, -1, cv2.LINE_AA)

    x, y, bw, bh = cv2.boundingRect(outer)
    cx, cy = x + bw / 2, y + bh / 2
    rw = bw * (1 + 2 * pad)
    rh = max(bh * (1 + 2 * pad), rw / 2)
    rw = rh * 2
    x0, y0 = int(max(cx - rw / 2, 0)), int(max(cy - rh / 2, 0))
    x1, y1 = int(min(cx + rw / 2, w)), int(min(cy + rh / 2, h))
    roi = None
    if x1 > x0 and y1 > y0:
        crop = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        roi = cv2.resize(crop, roi_size, interpolation=cv2.INTER_AREA)
        if draw:
            cv2.rectangle(out, (x0, y0), (x1, y1), (0, 200, 255), 1)

    opening = abs(lm.landmark[14].y - lm.landmark[13].y) * h / max(bw, 1)
    return out, roi, float(opening)


def track_video(path, out_path=None, on_frame=None, draw=True):
    """
    Process the WHOLE video frame by frame.
    on_frame(annotated_bgr, idx, total) is called for every frame.
    Returns dict: rois, openings, fps, n_frames
    """
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if out_path:
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    rois, openings = [], []
    last_roi = None
    with make_face_mesh() as mesh:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ann, roi, op = process_frame(frame, mesh, draw=draw)
            if roi is None:
                roi = last_roi if last_roi is not None else np.zeros((50, 100), np.uint8)
            else:
                last_roi = roi
            rois.append(roi)
            openings.append(op if op is not None else 0.0)
            if writer:
                writer.write(ann)
            if on_frame:
                on_frame(ann, i, total)
            i += 1
    cap.release()
    if writer:
        writer.release()
    return {"rois": rois, "openings": openings, "fps": fps, "n_frames": len(rois)}


if __name__ == "__main__":
    import sys
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else "lip_tracked.mp4"
    r = track_video(src, dst)
    print(f"{r['n_frames']} frames processed -> {dst}")
