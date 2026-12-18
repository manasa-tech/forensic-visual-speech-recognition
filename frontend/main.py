from lip_overlay import build_speculative_lip_readout, draw_lip_contour_overlay, save_motion_waveform_png, save_numbered_roi_contact_sheet
import asyncio
import flet as ft

from components import (
    build_evidence_panel,
    build_header_bar,
    build_transcript_panel,
)
from exporter import save_forensic_report
from forensic_engine import (
    ContinuousWebcamRecorder,
    compute_sha256_bytes,
    compute_sha256_file,
    generate_mouth_roi_frames,
    live_lip_speech_preview,
    load_video_playback_frames,
    run_vsr_analysis,
    write_playback_frame_preview,
)
from theme import get_palette


def _make_roi_image(item: dict) -> ft.Image:
    return ft.Image(
        src=item["path"],
        width=100,
        height=50,
        fit=ft.BoxFit.FILL,
        gapless_playback=False,
    )


def main(page: ft.Page):
    page.title = "Forensic VSR — Archival Visual Speech Workbench"
    page.padding = 20
    page.scroll = getattr(page, 'scroll', None) or 'auto'
    page.scroll = ft.ScrollMode.AUTO

    state = {
        "screen": "landing",
        "use_paper": False,
        "case_id": "F-2026-GRID-S04",
        "sha256": compute_sha256_bytes(b"GRID_SPEAKER_S04_SILENT_SAMPLE"),
        "mode": "CCTV",
        "video_path": None,
        "webcam_enabled": False,
        "playing_video": False,
        "webcam_tensor": None,
        "webcam_frames": None,
        "recorded_bgr_frames": None,
        "webcam_preview_path": None,
        "playback_preview_path": None,
        "webcam_stats": "0 frames (0.0s)",
        "blur": 0.0,
        "res_width": 100,
        "fps": 25,
        "contrast": 100,
    }

    recorder_holder: dict = {"instance": None, "alive": True}

    def safe_update() -> bool:
        if not recorder_holder.get("alive", True):
            return False
        try:
            page.update()
            return True
        except RuntimeError:
            recorder_holder["alive"] = False
            state["webcam_enabled"] = False
            state["playing_video"] = False
            return False

    case_input = ft.TextField(
        value=state["case_id"],
        label="Case ID",
        width=185,
        text_size=13,
        dense=True,
    )
    sha_text = ft.Text(
        f"SHA-256: {state['sha256'][:16]}...{state['sha256'][-12:]}",
        font_family="monospace",
        size=12,
    )
    status_text = ft.Text(
        "Ready · Local Workbench Simulation",
        size=12,
    )
    file_path_text = ft.Text(
        "Source: GRID Unseen Speaker Preset (S04)",
        size=12,
    )

    transcript_text = ft.Text(
        "PLACE GREEN AT J TWO PLEASE",
        size=24,
        weight=ft.FontWeight.W_500,
        font_family="Georgia",
    )
    ref_text = ft.Text(
        "GRID Reference: PLACE GREEN AT J TWO PLEASE",
        size=12,
        font_family="monospace",
    )
    cer_val = ft.Text("4.2%", size=20, weight=ft.FontWeight.BOLD)
    wer_val = ft.Text("8.5%", size=20, weight=ft.FontWeight.BOLD)
    conf_val = ft.Text("94.8%", size=20, weight=ft.FontWeight.BOLD)
    forensic_note_text = ft.Text(
        "Corroborative lead only; verify bilabial (/p/, /b/, /m/) and velar visemes.",
        size=12,
        italic=True,
    )

    blur_label = ft.Text("Blur: 0.0 px", size=12, font_family="monospace")
    res_label = ft.Text("Width: 100 px", size=12, font_family="monospace")
    fps_label = ft.Text("Rate: 25 FPS", size=12, font_family="monospace")
    contrast_label = ft.Text("Contrast: 100%", size=12, font_family="monospace")

    roi_row = ft.Row(spacing=8, scroll=ft.ScrollMode.AUTO)

    def refresh_roi_strip():
        p = get_palette(state["use_paper"])
        frame_items = generate_mouth_roi_frames(
            seed_hex=state["sha256"],
            num_frames=8,
            blur_radius=state["blur"],
            res_width=state["res_width"],
            contrast_pct=state["contrast"],
            video_path=state["video_path"],
            fps=state["fps"],
            webcam_frames=state["webcam_frames"],
        )
        roi_row.controls = [
            ft.Container(
                content=ft.Column(
                    [
                        _make_roi_image(item),
                        ft.Text(f"F{idx + 1:02d}", size=10, font_family="monospace", color=p.muted),
                    ],
                    spacing=2,
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                padding=4,
                bgcolor=p.inset,
                border=ft.Border.all(1, p.border),
                border_radius=4,
            )
            for idx, item in enumerate(frame_items)
        ]

    def _finalize_webcam_recording() -> None:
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

    def on_page_disconnect(_):
        recorder_holder["alive"] = False
        state["playing_video"] = False
        _finalize_webcam_recording()

    page.on_disconnect = on_page_disconnect

    async def _video_playback_task():
        frames = await asyncio.to_thread(
            load_video_playback_frames,
            state["video_path"],
            state["recorded_bgr_frames"],
            120,
        )
        if not frames:
            state["playing_video"] = False
            status_text.value = "No video frames available to play"
            render_screen()
            safe_update()
            return

        delay = max(0.03, 1.0 / max(10, state["fps"]))
        idx = 0
        while state["playing_video"] and recorder_holder.get("alive", True):
            frame_bgr = frames[idx % len(frames)]
            preview_file = await asyncio.to_thread(
                write_playback_frame_preview,
                frame_bgr,
                idx % len(frames),
                len(frames),
            )
            state["playback_preview_path"] = preview_file
            idx += 1
            render_screen()
            if not safe_update():
                break
            await asyncio.sleep(delay)

        state["playing_video"] = False
        if recorder_holder.get("alive", True):
            render_screen()
            safe_update()

    def on_toggle_playback(_):
        if state["playing_video"]:
            state["playing_video"] = False
            status_text.value = "Video playback stopped"
            render_screen()
            safe_update()
            return

        if state["webcam_enabled"]:
            _finalize_webcam_recording()

        state["playing_video"] = True
        status_text.value = f"Playing video: {state['video_path'] or 'Recorded Clip'}"
        render_screen()
        if not safe_update():
            return
        page.run_task(_video_playback_task)

    async def _ui_poll_task():
        rec = recorder_holder.get("instance")
        if rec is None or not recorder_holder.get("alive", True):
            return

        await asyncio.sleep(0.25)
        while state["webcam_enabled"] and recorder_holder.get("alive", True) and recorder_holder.get("instance") is rec:
            snap = rec.snapshot()
            if snap.get("error"):
                state["webcam_enabled"] = False
                file_path_text.value = f"Webcam error: {snap['error']}"
                status_text.value = "Webcam unavailable"
                render_screen()
                safe_update()
                break

            state["webcam_frames"] = snap["roi_frames"]
            state["recorded_bgr_frames"] = snap["recorded_bgr_frames"]
            if snap.get("preview_path"):
                state["webcam_preview_path"] = snap["preview_path"]
            motion = float(snap.get("lip_motion_score", 0.0))
            state["webcam_stats"] = f"{snap['frame_count']}f · Lip Δ {motion:.1f}"
            file_path_text.value = f"Recording Video + Lip Capture · {snap['frame_count']} frames ({snap['elapsed_sec']:.1f}s)"
            status_text.value = f"Recording live video · Capturing lip movement ({motion:.1f})"

            live_readout = live_lip_speech_preview(
                roi_frames=state["webcam_frames"] or [],
                sha256_hash=state["sha256"],
                lip_motion_score=motion,
            )
            transcript_text.value = live_readout["transcript"]
            ref_text.value = f"GRID Target / Candidate: {live_readout['reference']}"
            conf_val.value = f"{live_readout['confidence']}%"

            render_screen()
            if not safe_update():
                break
            await asyncio.sleep(0.12)

        _finalize_webcam_recording()
        if recorder_holder.get("alive", True):
            render_screen()
            safe_update()

    def on_toggle_webcam(_):
        if state["webcam_enabled"]:
            _finalize_webcam_recording()
            status_text.value = (
                f"Recording saved · {state['video_path']}"
                if state["video_path"]
                else "Recording stopped"
            )
            render_screen()
            safe_update()
            return

        state["playing_video"] = False
        state["webcam_enabled"] = True
        state["webcam_stats"] = "Starting video stream..."
        status_text.value = "Starting live video capture..."
        rec = ContinuousWebcamRecorder(camera_index=0, fps=state["fps"])
        recorder_holder["instance"] = rec
        rec.start()
        render_screen()
        if not safe_update():
            return
        page.run_task(_ui_poll_task)

    def run_inference(_=None):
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

    def on_blur_change(e):
        state["blur"] = round(float(e.control.value), 1)
        blur_label.value = f"Blur: {state['blur']:.1f} px"
        refresh_roi_strip()
        safe_update()

    def on_res_change(e):
        state["res_width"] = int(e.control.value)
        res_label.value = f"Width: {state['res_width']} px"
        refresh_roi_strip()
        safe_update()

    def on_fps_change(e):
        state["fps"] = int(e.control.value)
        fps_label.value = f"Rate: {state['fps']} FPS"
        refresh_roi_strip()
        safe_update()

    def on_contrast_change(e):
        state["contrast"] = int(e.control.value)
        contrast_label.value = f"Contrast: {state['contrast']}%"
        refresh_roi_strip()
        safe_update()

    async def on_pick_video(_):
        state["playing_video"] = False
        if state["webcam_enabled"]:
            _finalize_webcam_recording()
        picker = ft.FilePicker()
        files = await picker.pick_files(
            allow_multiple=False,
            file_type=ft.FilePickerFileType.VIDEO,
        )
        if files and len(files) > 0:
            picked = files[0]
            if picked.path:
                state["webcam_frames"] = None
                state["webcam_tensor"] = None
                state["recorded_bgr_frames"] = None
                state["video_path"] = picked.path
                state["sha256"] = compute_sha256_file(picked.path)
                file_path_text.value = f"Source: {picked.name}"
                sha_text.value = f"SHA-256: {state['sha256'][:16]}...{state['sha256'][-12:]}"
                run_inference()

    def on_export_click(_):
        saved_path = save_forensic_report(
            {
                "case_id": case_input.value.strip() or "F-2026-UNLABELED",
                "sha256": state["sha256"],
                "mode": "WEBCAM_RECORDING" if state["video_path"] and "live_recording.mp4" in str(state["video_path"]) else state["mode"],
                "video_path": state["video_path"],
                "degradations": {
                    "blur_px": state["blur"],
                    "width_px": state["res_width"],
                    "fps": state["fps"],
                    "contrast_pct": state["contrast"],
                },
                "transcript": transcript_text.value,
                "cer_pct": cer_val.value,
                "wer_pct": wer_val.value,
                "confidence_pct": conf_val.value,
            }
        )
        status_text.value = f"Saved report: {saved_path}"
        safe_update()

    def on_toggle_theme(_):
        state["use_paper"] = not state["use_paper"]
        render_screen()
        safe_update()

    def go_to_workbench(_=None):
        state["screen"] = "workbench"
        render_screen()
        safe_update()

    def go_to_landing(_=None):
        state["playing_video"] = False
        if state["webcam_enabled"]:
            _finalize_webcam_recording()
        state["screen"] = "landing"
        render_screen()
        safe_update()

    def _feature_card(p, step: str, title: str, body: str) -> ft.Container:
        return ft.Container(
            padding=20,
            bgcolor=p.surface,
            border=ft.Border.all(1, p.border),
            border_radius=8,
            content=ft.Column(
                [
                    ft.Text(step, size=11, weight=ft.FontWeight.BOLD, font_family="monospace", color=p.accent),
                    ft.Text(title, size=17, weight=ft.FontWeight.W_600, font_family="Georgia", color=p.ink),
                    ft.Text(body, size=13, color=p.muted),
                ],
                spacing=8,
            ),
        )

    def _build_landing_view(p) -> ft.Column:
        toggle_label = "Midnight Studio" if p.name == "Archival Paper" else "Archival Paper"

        nav = ft.Container(
            padding=ft.Padding.symmetric(horizontal=18, vertical=12),
            bgcolor=p.surface,
            border=ft.Border.all(1, p.border),
            border_radius=8,
            content=ft.Row(
                [
                    ft.Row(
                        [
                            ft.Text("FORENSIC VSR", size=15, weight=ft.FontWeight.BOLD, font_family="monospace", color=p.accent),
                            ft.Text("·", size=16, color=p.muted),
                            ft.Text("GRID CORPUS (S21 HELD-OUT)", size=12, font_family="monospace", color=p.muted),
                        ],
                        spacing=10,
                        wrap=True,
                    ),
                    ft.Row(
                        [
                            ft.OutlinedButton(toggle_label, on_click=on_toggle_theme),
                            ft.FilledButton(
                                "Open Workbench",
                                on_click=go_to_workbench,
                                bgcolor=p.accent,
                                color=p.accent_contrast,
                            ),
                        ],
                        spacing=10,
                        wrap=True,
                    ),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                wrap=True,
            ),
        )

        hero = ft.Container(
            padding=30,
            bgcolor=p.surface,
            border=ft.Border.all(1, p.border),
            border_radius=10,
            content=ft.Column(
                [
                    ft.Text(
                        "SILENT VISUAL SPEECH DECODING & CCTV STRESS LAB",
                        size=12,
                        weight=ft.FontWeight.BOLD,
                        font_family="monospace",
                        color=p.accent,
                    ),
                    ft.Text(
                        "Archival Lip-Reading Workbench for Degraded Forensic Footage",
                        size=30,
                        weight=ft.FontWeight.W_600,
                        font_family="Georgia",
                        color=p.ink,
                    ),
                    ft.Text(
                        "Extract 100×50 grayscale mouth ROIs with MediaPipe Face Landmarker, decode silent speech "
                        "via a 3D CNN + 2-Layer BiLSTM + CTC network, and evaluate CER/WER under optical blur, "
                        "downsampling, reduced FPS, and contrast shifts.",
                        size=14,
                        color=p.muted,
                    ),
                    ft.Row(
                        [
                            ft.FilledButton(
                                "Launch Forensic Workbench",
                                on_click=go_to_workbench,
                                bgcolor=p.accent,
                                color=p.accent_contrast,
                            ),
                        ],
                        spacing=12,
                    ),
                ],
                spacing=14,
            ),
        )

        cards = ft.ResponsiveRow(
            [
                ft.Column(
                    [
                        _feature_card(
                            p,
                            "01 · CHAIN OF CUSTODY",
                            "SHA-256 Evidence Hashing",
                            "Fingerprints recorded webcam clips or uploaded videos and logs case metadata and metrics to JSON reports.",
                        )
                    ],
                    col={"sm": 12, "md": 4},
                ),
                ft.Column(
                    [
                        _feature_card(
                            p,
                            "02 · SPATIOTEMPORAL CTC",
                            "3D CNN + 2× BiLSTM Model",
                            "Processes (B, 1, T, 50, 100) mouth tensors around landmarks 61 & 291 to decode silent GRID utterances.",
                        )
                    ],
                    col={"sm": 12, "md": 4},
                ),
                ft.Column(
                    [
                        _feature_card(
                            p,
                            "03 · STRESS SUITE",
                            "CCTV Degradation Controls",
                            "Adjusts blur, resolution width, frame rate, and contrast live to inspect ROI strip and transcript stability.",
                        )
                    ],
                    col={"sm": 12, "md": 4},
                ),
            ],
            run_spacing=16,
        )

        disclaimer = ft.Container(
            padding=14,
            bgcolor=p.inset,
            border=ft.Border.all(1, p.border),
            border_radius=6,
            content=ft.Text(
                "Forensic Notice: Visual speech recognition outputs serve strictly as corroborative investigative leads "
                "and must be verified alongside independent evidence and viseme/phonetic review.",
                size=12,
                italic=True,
                color=p.muted,
            ),
        )

        return ft.Column([nav, hero, cards, disclaimer], spacing=18)

    def _build_monitor_preview(p) -> ft.Container | None:
        if state["webcam_enabled"] and state["webcam_preview_path"]:
            return ft.Container(
                padding=10,
                bgcolor=p.inset,
                border=ft.Border.all(1, p.accent),
                border_radius=6,
                content=ft.Column(
                    [
                        ft.Row(
                            [
                                ft.Text("LIVE VIDEO FEED", size=11, font_family="monospace", color=p.accent),
                                ft.Text(state["webcam_stats"], size=11, weight=ft.FontWeight.BOLD, font_family="monospace", color=p.ink),
                            ],
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        ),
                        ft.Image(
                            src=state["webcam_preview_path"],
                            width=480,
                            height=270,
                            fit=ft.BoxFit.FILL,
                            gapless_playback=False,
                        ),
                    ],
                    spacing=6,
                ),
            )

        if state["playing_video"] and state["playback_preview_path"]:
            return ft.Container(
                padding=10,
                bgcolor=p.inset,
                border=ft.Border.all(1, p.accent),
                border_radius=6,
                content=ft.Column(
                    [
                        ft.Row(
                            [
                                ft.Text("VIDEO CLIP PLAYBACK", size=11, font_family="monospace", color=p.accent),
                                ft.Text("PLAYING", size=11, weight=ft.FontWeight.BOLD, font_family="monospace", color=p.ink),
                            ],
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        ),
                        ft.Image(
                            src=state["playback_preview_path"],
                            width=480,
                            height=270,
                            fit=ft.BoxFit.FILL,
                            gapless_playback=False,
                        ),
                    ],
                    spacing=6,
                ),
            )

        return None

    def _build_workbench_view(p) -> ft.Column:
        sha_text.color = p.accent
        status_text.color = p.muted
        file_path_text.color = p.muted
        transcript_text.color = p.ink
        ref_text.color = p.muted
        cer_val.color = p.ink
        wer_val.color = p.ink
        conf_val.color = p.accent
        forensic_note_text.color = p.muted

        refresh_roi_strip()

        header = build_header_bar(
            palette=p,
            case_input=case_input,
            sha_text=sha_text,
            on_toggle_theme=on_toggle_theme,
            on_back_to_landing=go_to_landing,
        )

        left_panel = build_evidence_panel(
            palette=p,
            state=state,
            file_path_text=file_path_text,
            roi_row=roi_row,
            blur_label=blur_label,
            res_label=res_label,
            fps_label=fps_label,
            contrast_label=contrast_label,
            on_pick_video=on_pick_video,
            on_run_inference=run_inference,
            on_blur_change=on_blur_change,
            on_res_change=on_res_change,
            on_fps_change=on_fps_change,
            on_contrast_change=on_contrast_change,
            on_toggle_webcam=on_toggle_webcam,
            on_toggle_playback=on_toggle_playback,
            monitor_preview=_build_monitor_preview(p),
        )

        right_panel = build_transcript_panel(
            palette=p,
            transcript_text=transcript_text,
            ref_text=ref_text,
            cer_val=cer_val,
            wer_val=wer_val,
            conf_val=conf_val,
            forensic_note_text=forensic_note_text,
            status_text=status_text,
            on_export_click=on_export_click,
        )

        return ft.Column(
            [
                header,
                ft.ResponsiveRow(
                    [
                        ft.Column([left_panel], col={"sm": 12, "md": 6}),
                        ft.Column([right_panel], col={"sm": 12, "md": 6}),
                    ],
                    run_spacing=16,
                ),
            ],
            spacing=16,
        )

    def render_screen():
        p = get_palette(state["use_paper"])
        page.bgcolor = p.canvas
        page.theme_mode = p.theme_mode
        if state["screen"] == "landing":
            page.controls = [_build_landing_view(p)]
        else:
            page.controls = [_build_workbench_view(p)]

    render_screen()
    safe_update()


if __name__ == "__main__":
    ft.run(main)
from lip_overlay import (
    build_speculative_lip_readout,
    draw_lip_contour_overlay,
    save_motion_waveform_png,
    save_numbered_roi_contact_sheet,
)
from lip_overlay import (
    build_speculative_lip_readout,
    draw_lip_contour_overlay,
    save_motion_waveform_png,
    save_numbered_roi_contact_sheet,
)

def _wire_lip_overlay_hooks(
    frame_bgr,
    landmarks,
    motion_history,
    recorded_bgr_frames,
    recorded_landmarks,
    transcript_text,
    forensic_note_text,
):
    vis_frame = draw_lip_contour_overlay(frame_bgr, landmarks)
    waveform_path = save_motion_waveform_png(motion_history)
    contact_sheet_path = save_numbered_roi_contact_sheet(
        bgr_frames=recorded_bgr_frames,
        landmarks_per_frame=recorded_landmarks,
    )
    readout = build_speculative_lip_readout(transcript_text.value, has_ground_truth=False)
    forensic_note_text.value = readout["forensic_note"]
    return vis_frame, waveform_path, contact_sheet_path, readout


# === WORKBENCH_UI_POLISH_V1 ===
def clamp_mouth_roi_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int):
    """Keeps the mouth ROI box inside frame bounds so edge crops never clip."""
    box_w = max(40, min(width, x2 - x1))
    box_h = max(24, min(height, y2 - y1))
    nx1 = max(0, min(x1, width - box_w))
    ny1 = max(0, min(y1, height - box_h))
    return nx1, ny1, nx1 + box_w, ny1 + box_h


def build_roi_preview_strip(tile_paths, waveform_path=None):
    """Builds a non-clipped ROI strip + optional waveform row for Flet."""
    import flet as ft

    tiles = []
    for idx, p in enumerate((tile_paths or [])[:8], start=1):
        p_str = str(p)
        tiles.append(
            ft.Container(
                width=74,
                height=52,
                border=ft.border.all(1, "#2E3440"),
                border_radius=6,
                bgcolor="#11141A",
                clip_behavior=ft.ClipBehavior.HARD_EDGE,
                content=ft.Stack(
                    [
                        ft.Image(src=p_str, fit=ft.ImageFit.COVER, width=74, height=52),
                        ft.Container(
                            left=4,
                            top=2,
                            padding=ft.padding.symmetric(horizontal=4, vertical=1),
                            bgcolor="#CC0B0E14",
                            border_radius=3,
                            content=ft.Text(f"F{idx:02d}", size=9, color="#FDE68A"),
                        ),
                    ]
                ),
            )
        )

    children = [ft.Row(controls=tiles, wrap=True, spacing=6, run_spacing=6)]
    if waveform_path and Path(waveform_path).exists():
        children.append(
            ft.Container(
                height=58,
                border=ft.border.all(1, "#262C36"),
                border_radius=6,
                bgcolor="#0E1117",
                clip_behavior=ft.ClipBehavior.HARD_EDGE,
                content=ft.Image(
                    src=str(waveform_path),
                    fit=ft.ImageFit.FILL,
                    expand=True,
                ),
            )
        )
    return ft.Column(controls=children, spacing=6)


def sync_workbench_overlay_state(
    frame_bgr,
    landmarks,
    motion_history,
    recorded_bgr_frames,
    recorded_landmarks,
    transcript_value: str,
    has_ground_truth: bool = False,
):
    """Applies contour overlay, updates waveform & contact sheet, and returns honest readout."""
    overlaid = draw_lip_contour_overlay(frame_bgr, landmarks)
    waveform_file = save_motion_waveform_png(motion_history)
    contact_sheet_file = None
    if recorded_bgr_frames:
        contact_sheet_file = save_numbered_roi_contact_sheet(
            bgr_frames=recorded_bgr_frames,
            landmarks_per_frame=recorded_landmarks,
        )
    readout = build_speculative_lip_readout(
        transcript_value,
        has_ground_truth=has_ground_truth,
    )
    return overlaid, waveform_file, contact_sheet_file, readout
