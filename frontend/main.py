from __future__ import annotations

import flet as ft

from components import (
    build_evidence_panel,
    build_header_bar,
    build_transcript_panel,
)
from exporter import save_forensic_report
from forensic_engine import (
    capture_live_webcam_session,
    compute_sha256_bytes,
    compute_sha256_file,
    generate_mouth_roi_frames,
    run_vsr_analysis,
)
from theme import get_palette


def _make_roi_image(item: dict) -> ft.Image:
    return ft.Image(
        src=item["path"],
        width=100,
        height=50,
        fit=ft.BoxFit.FILL,
        gapless_playback=True,
    )


def main(page: ft.Page):
    page.title = "Forensic VSR — Archival Visual Speech Workbench"
    page.padding = 20
    page.scroll = ft.ScrollMode.AUTO

    state = {
        "screen": "landing",  # "landing" -> "workbench"
        "use_paper": False,
        "case_id": "F-2026-GRID-S04",
        "sha256": compute_sha256_bytes(b"GRID_SPEAKER_S04_SILENT_SAMPLE"),
        "mode": "CCTV",
        "video_path": None,
        "webcam_enabled": False,
        "webcam_tensor": None,
        "webcam_frames": None,
        "webcam_preview_path": None,
        "blur": 0.0,
        "res_width": 100,
        "fps": 25,
        "contrast": 100,
    }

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
            webcam_frames=state["webcam_frames"] if state["webcam_enabled"] else None,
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

    def _capture_webcam_now() -> bool:
        status_text.value = "Opening webcam & capturing mouth ROIs..."
        page.update()
        try:
            session = capture_live_webcam_session(num_frames=16, camera_index=0)
        except Exception as exc:
            state["webcam_enabled"] = False
            file_path_text.value = f"Webcam error: {exc}"
            status_text.value = "Webcam unavailable · Using file/preset source"
            page.update()
            return False

        state["webcam_enabled"] = True
        state["webcam_tensor"] = session["tensor_1tchw"]
        state["webcam_frames"] = session["roi_frames"]
        state["webcam_preview_path"] = session["preview_path"]
        state["sha256"] = session["sha256"]
        file_path_text.value = f"Source: Live Webcam ({session['frame_count']} ROI frames captured)"
        sha_text.value = f"SHA-256: {state['sha256'][:16]}...{state['sha256'][-12:]}"
        return True

    def on_toggle_webcam(_):
        if state["webcam_enabled"]:
            state["webcam_enabled"] = False
            state["webcam_tensor"] = None
            state["webcam_frames"] = None
            file_path_text.value = (
                f"Source: {state['video_path']}"
                if state["video_path"]
                else "Source: GRID Unseen Speaker Preset (S04)"
            )
            status_text.value = "Webcam stopped"
            render_screen()
            page.update()
            return

        if _capture_webcam_now():
            run_inference()

    def run_inference(_=None):
        state["case_id"] = case_input.value.strip() or "F-2026-UNLABELED"
        if state["webcam_enabled"]:
            if not _capture_webcam_now():
                return

        res = run_vsr_analysis(
            case_id=state["case_id"],
            sha256_hash=state["sha256"],
            mode=state["mode"],
            blur_radius=state["blur"],
            res_width=state["res_width"],
            fps=state["fps"],
            contrast_pct=state["contrast"],
            video_path=state["video_path"],
            webcam_tensor=state["webcam_tensor"] if state["webcam_enabled"] else None,
        )
        transcript_text.value = res["transcript"]
        ref_text.value = f"GRID Reference: {res['reference']}"
        cer_val.value = f"{res['cer']}%"
        wer_val.value = f"{res['wer']}%"
        conf_val.value = f"{res['confidence']}%"
        forensic_note_text.value = res["forensic_note"]
        status_text.value = f"Analyzed · {res['source_mode']}"
        if state["webcam_enabled"]:
            render_screen()
        else:
            refresh_roi_strip()
        page.update()

    def on_blur_change(e):
        state["blur"] = round(float(e.control.value), 1)
        blur_label.value = f"Blur: {state['blur']:.1f} px"
        refresh_roi_strip()
        page.update()

    def on_res_change(e):
        state["res_width"] = int(e.control.value)
        res_label.value = f"Width: {state['res_width']} px"
        refresh_roi_strip()
        page.update()

    def on_fps_change(e):
        state["fps"] = int(e.control.value)
        fps_label.value = f"Rate: {state['fps']} FPS"
        refresh_roi_strip()
        page.update()

    def on_contrast_change(e):
        state["contrast"] = int(e.control.value)
        contrast_label.value = f"Contrast: {state['contrast']}%"
        refresh_roi_strip()
        page.update()

    async def on_pick_video(_):
        picker = ft.FilePicker()
        files = await picker.pick_files(
            allow_multiple=False,
            file_type=ft.FilePickerFileType.VIDEO,
        )
        if files and len(files) > 0:
            picked = files[0]
            if picked.path:
                state["webcam_enabled"] = False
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
                "mode": "WEBCAM" if state["webcam_enabled"] else state["mode"],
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
        page.update()

    def on_toggle_theme(_):
        state["use_paper"] = not state["use_paper"]
        render_screen()
        page.update()

    def go_to_workbench(_=None):
        state["screen"] = "workbench"
        render_screen()
        page.update()

    def go_to_landing(_=None):
        state["screen"] = "landing"
        render_screen()
        page.update()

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
                            "Fingerprints uploaded clips or live webcam captures and logs case metadata and metrics to JSON reports.",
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

    def _build_webcam_preview(p) -> Optional[ft.Container]:
        if not state["webcam_enabled"] or not state["webcam_preview_path"]:
            return None
        return ft.Container(
            padding=10,
            bgcolor=p.inset,
            border=ft.Border.all(1, p.accent),
            border_radius=6,
            content=ft.Column(
                [
                    ft.Row(
                        [
                            ft.Text("WEBCAM CAPTURE MONITOR (100×50 TILES)", size=11, font_family="monospace", color=p.accent),
                            ft.Text("CAMERA ACTIVE", size=10, weight=ft.FontWeight.BOLD, font_family="monospace", color=p.ink),
                        ],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    ),
                    ft.Image(
                        src=state["webcam_preview_path"],
                        width=400,
                        height=200,
                        fit=ft.BoxFit.FILL,
                        gapless_playback=True,
                    ),
                ],
                spacing=6,
            ),
        )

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
            webcam_preview=_build_webcam_preview(p),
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
    page.update()


if __name__ == "__main__":
    ft.run(main)
