try:
    from frontend.lip_overlay import (
        build_speculative_lip_readout,
        draw_lip_contour_overlay,
        save_motion_waveform_png,
        save_numbered_roi_contact_sheet,
    )
except ImportError:
    from lip_overlay import (
        build_speculative_lip_readout,
        draw_lip_contour_overlay,
        save_motion_waveform_png,
        save_numbered_roi_contact_sheet,
    )

try:
    from frontend.recorder import WebcamRecorder
except ImportError:
    from recorder import WebcamRecorder
"""
patch_main.py - applies the fixes to frontend/main.py (all-or-nothing, with backup).
Run from the project folder:   python patch_main.py
"""
import py_compile
import shutil
import sys
from pathlib import Path

TARGET = Path("frontend") / "main.py"

PATCHES = []


def patch(name, old, new):
    PATCHES.append((name, old, new))


# 1. placeholders must not look like results ---------------------------------
patch("status placeholder",
      '        "Ready · Local Workbench Simulation",\n',
      '        "Ready · record a clip or open a video",\n')
patch("transcript placeholder",
      '        "PLACE GREEN AT J TWO PLEASE",\n',
      '        "— no result yet —",\n')
patch("reference placeholder",
      '        "GRID Reference: PLACE GREEN AT J TWO PLEASE",\n',
      '        "Reference: type the spoken sentence in the box under the header for real CER/WER",\n')
patch("cer placeholder",
      'cer_val = ft.Text("4.2%", size=20, weight=ft.FontWeight.BOLD)',
      'cer_val = ft.Text("—", size=20, weight=ft.FontWeight.BOLD)')
patch("wer placeholder",
      'wer_val = ft.Text("8.5%", size=20, weight=ft.FontWeight.BOLD)',
      'wer_val = ft.Text("—", size=20, weight=ft.FontWeight.BOLD)')
patch("conf placeholder",
      'conf_val = ft.Text("94.8%", size=20, weight=ft.FontWeight.BOLD)',
      'conf_val = ft.Text("—", size=20, weight=ft.FontWeight.BOLD)')

# 2. new "spoken sentence" field ----------------------------------------------
patch("reference field",
      '    sha_text = ft.Text(\n',
      '    reference_input = ft.TextField(\n'
      '        label="Spoken sentence (for real CER/WER)",\n'
      '        hint_text="e.g. LAY RED IN F FOUR SOON",\n'
      '        width=420,\n'
      '        text_size=13,\n'
      '        dense=True,\n'
      '    )\n'
      '    sha_text = ft.Text(\n')
patch("show reference field",
      '            [\n                header,\n                ft.ResponsiveRow(\n',
      '            [\n                header,\n                reference_input,\n                ft.ResponsiveRow(\n')

# 3. stop = save video + lip-tracked video (off the UI thread) ---------------
patch("finalize recording",
      '''    def _finalize_webcam_recording() -> None:
        rec: ContinuousWebcamRecorder | None = recorder_holder.get("instance")
        recorder_holder["instance"] = None
        state["webcam_enabled"] = False
        if rec is not None:
            summary = rec.stop()
            if summary.get("clip_path"):
                state["video_path"] = summary["clip_path"]
                file_path_text.value = f"Recorded Clip: {summary['clip_path']}"
            state["webcam_tensor"] = summary.get("tensor_1tchw")
            state["webcam_frames"] = summary.get("roi_frames") or state["webcam_frames"]
            state["recorded_bgr_frames"] = summary.get("recorded_bgr_frames") or state["recorded_bgr_frames"]
            state["webcam_preview_path"] = summary.get("preview_path") or state["webcam_preview_path"]
            state["sha256"] = summary.get("sha256") or state["sha256"]
            sha_text.value = f"SHA-256: {state['sha256'][:16]}...{state['sha256'][-12:]}"
''',
      '''    def _apply_recording_summary(summary: dict) -> None:
        if summary.get("clip_path"):
            state["video_path"] = summary["clip_path"]
            file_path_text.value = (
                f"Recorded Clip: {summary['clip_path']} · {summary.get('frame_count', 0)} frames "
                f"@ {summary.get('measured_fps', '?')} fps"
            )
        state["clip_fps"] = summary.get("measured_fps")
        state["webcam_tensor"] = summary.get("tensor_1tchw")
        state["webcam_frames"] = summary.get("roi_frames") or state["webcam_frames"]
        state["recorded_bgr_frames"] = summary.get("recorded_bgr_frames") or state["recorded_bgr_frames"]
        state["webcam_preview_path"] = summary.get("preview_path") or state["webcam_preview_path"]
        state["sha256"] = summary.get("sha256") or state["sha256"]
        sha_text.value = f"SHA-256: {state['sha256'][:16]}...{state['sha256'][-12:]}"

    def _finalize_webcam_recording() -> None:
        rec: ContinuousWebcamRecorder | None = recorder_holder.get("instance")
        recorder_holder["instance"] = None
        state["webcam_enabled"] = False
        if rec is not None:
            _apply_recording_summary(rec.stop())

    async def _finalize_webcam_recording_async() -> bool:
        rec = recorder_holder.get("instance")
        recorder_holder["instance"] = None
        state["webcam_enabled"] = False
        if rec is None:
            return False
        status_text.value = "Saving video and tracking the lips on every frame..."
        render_screen()
        safe_update()
        summary = await asyncio.to_thread(rec.stop)
        _apply_recording_summary(summary)
        return True
''')

# 4. playback: whole video, real fps -----------------------------------------
patch("playback max frames",
      '            state["recorded_bgr_frames"],\n            120,\n',
      '            state["recorded_bgr_frames"],\n            600,\n')
patch("playback delay",
      '        delay = max(0.03, 1.0 / max(10, state["fps"]))\n',
      '        play_fps = float(state.get("clip_fps") or state["fps"])\n'
      '        delay = max(0.02, 1.0 / max(5.0, play_fps))\n')

# 5. remove the FAKE live transcript -----------------------------------------
patch("fake live transcript",
      '''            live_readout = live_lip_speech_preview(
                roi_frames=state["webcam_frames"] or [],
                sha256_hash=state["sha256"],
                lip_motion_score=motion,
            )
            transcript_text.value = live_readout["transcript"]
            ref_text.value = f"GRID Target / Candidate: {live_readout['reference']}"
            conf_val.value = f"{live_readout['confidence']}%"
''',
      '''            transcript_text.value = "Recording... decoding starts when you press Stop"
            ref_text.value = f"Lip motion: {motion:.1f}"
''')

# 6. stop button -> save, then analyse automatically --------------------------
patch("stop button",
      '''        if state["webcam_enabled"]:
            _finalize_webcam_recording()
            status_text.value = (
                f"Recording saved · {state['video_path']}"
                if state["video_path"]
                else "Recording stopped"
            )
            render_screen()
            safe_update()
            return
''',
      '''        if state["webcam_enabled"]:
            page.run_task(_stop_and_analyse_task)
            return
''')
patch("capture fps independent of degradation slider",
      'rec = ContinuousWebcamRecorder(camera_index=0, fps=state["fps"])',
      'rec = ContinuousWebcamRecorder(camera_index=0, fps=25)')

# 7. inference off the UI thread, with the real reference sentence ------------
patch("run inference",
      '''    def run_inference(_=None):
        state["playing_video"] = False
        if state["webcam_enabled"]:
            _finalize_webcam_recording()

        state["case_id"] = case_input.value.strip() or "F-2026-UNLABELED"
        res = run_vsr_analysis(
            case_id=state["case_id"],
            sha256_hash=state["sha256"],
            mode=state["mode"],
            blur_radius=state["blur"],
            res_width=state["res_width"],
            fps=state["fps"],
            contrast_pct=state["contrast"],
            video_path=state["video_path"],
            webcam_tensor=state["webcam_tensor"],
        )
        transcript_text.value = res["transcript"]
        ref_text.value = f"GRID Reference: {res['reference']}"
        cer_val.value = f"{res['cer']}%"
        wer_val.value = f"{res['wer']}%"
        conf_val.value = f"{res['confidence']}%"
        forensic_note_text.value = res["forensic_note"]
        status_text.value = f"Analyzed · {res['source_mode']}"
        render_screen()
        safe_update()
''',
      '''    async def _run_inference_task():
        state["playing_video"] = False
        state["case_id"] = case_input.value.strip() or "F-2026-UNLABELED"
        typed_ref = (reference_input.value or "").strip()
        status_text.value = "Running the VSR model on the full video..."
        render_screen()
        safe_update()

        def _call():
            return run_vsr_analysis(
                case_id=state["case_id"],
                sha256_hash=state["sha256"],
                mode=state["mode"],
                blur_radius=state["blur"],
                res_width=state["res_width"],
                fps=state["fps"],
                contrast_pct=state["contrast"],
                video_path=state["video_path"],
                webcam_tensor=state["webcam_tensor"],
                reference=typed_ref or None,
            )

        try:
            res = await asyncio.to_thread(_call)
        except Exception as exc:
            status_text.value = f"Inference error: {exc}"
            render_screen()
            safe_update()
            return

        transcript_text.value = res["transcript"]
        if res.get("reference_is_preset"):
            ref_text.value = "Reference: not provided - type the spoken sentence to get real CER/WER"
            cer_val.value = "n/a"
            wer_val.value = "n/a"
            conf_val.value = "n/a"
        else:
            ref_text.value = f"Reference: {res['reference']}"
            cer_val.value = f"{res['cer']}%"
            wer_val.value = f"{res['wer']}%"
            conf_val.value = f"{res['confidence']}%"
        forensic_note_text.value = res["forensic_note"]
        frames = res.get("frames_analysed")
        status_text.value = f"Analyzed · {res['source_mode']}" + (f" · {frames} frames" if frames else "")
        render_screen()
        safe_update()

    async def _stop_and_analyse_task():
        await _finalize_webcam_recording_async()
        await _run_inference_task()

    def run_inference(_=None):
        if state["webcam_enabled"]:
            page.run_task(_stop_and_analyse_task)
            return
        page.run_task(_run_inference_task)
''')


def apply_patches(text):
    missing, out = [], text
    for name, old, new in PATCHES:
        n = out.count(old)
        if n != 1:
            missing.append((name, n))
        else:
            out = out.replace(old, new)
    return out, missing


def main():
    if not TARGET.exists():
        sys.exit(f"Cannot find {TARGET}. Run this from the project folder.")
    raw = TARGET.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    if "_run_inference_task" in text:
        sys.exit("main.py already looks patched. Nothing changed.")

    new_text, missing = apply_patches(text)
    if missing:
        print("Patch NOT applied. These parts of main.py did not match exactly:")
        for name, n in missing:
            print(f"  - {name} (found {n} times, expected 1)")
        print("Nothing was changed. Send me this output and the current main.py.")
        sys.exit(1)

    backup = TARGET.with_suffix(".py.bak")
    shutil.copy2(TARGET, backup)
    out = new_text.replace("\n", "\r\n") if crlf else new_text
    TARGET.write_bytes(out.encode("utf-8"))
    try:
        py_compile.compile(str(TARGET), doraise=True)
    except py_compile.PyCompileError as exc:
        shutil.copy2(backup, TARGET)
        sys.exit(f"Patched file failed to compile, original restored:\n{exc}")
    print(f"OK - main.py patched ({len(PATCHES)} changes). Backup: {backup}")


if __name__ == "__main__":
    main()


recorder = WebcamRecorder(Path("outputs/webcam_test/live_recording.mp4"))

def on_stop_webcam(_=None, frames=None, motion_history=None, landmarks_per_frame=None, transcript_value=""):
    saved_path = recorder.stop()
    if saved_path and saved_path.exists():
        import cv2
        if not frames:
            cap = cv2.VideoCapture(str(saved_path))
            frames = []
            prev = None
            motion_history = []
            while True:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                frames.append(frm)
                gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
                motion_history.append(0.0 if prev is None else float(cv2.absdiff(prev, gray).mean()))
                prev = gray
            cap.release()
        if frames:
            save_numbered_roi_contact_sheet(frames, landmarks_per_frame=landmarks_per_frame)
            save_motion_waveform_png(motion_history or [0.0])
    return saved_path

def on_play_or_infer(_=None):
    saved_path = recorder.stop()
    if saved_path and saved_path.exists():
        return saved_path
    return None

def on_disconnect(_=None):
    recorder.stop()
