from __future__ import annotations

import flet as ft

from components import (
    build_evidence_panel,
    build_header_bar,
    build_transcript_panel,
)
from exporter import save_forensic_report
from forensic_engine import (
    compute_sha256_bytes,
    compute_sha256_file,
    generate_mouth_roi_frames,
    run_vsr_analysis,
)
from theme import get_palette


def _make_roi_image(item: dict) -> ft.Image:
    b64 = item["base64"]
    try:
        return ft.Image(src_base64=b64, width=100, height=50, fit=ft.BoxFit.FILL)
    except TypeError:
        return ft.Image(src=f"data:image/png;base64,{b64}", width=100, height=50, fit=ft.BoxFit.FILL)


def main(page: ft.Page):
    page.title = "Forensic VSR — Archival Visual Speech Workbench"
    page.padding = 20
    page.scroll = ft.ScrollMode.AUTO

    state = {
        "use_paper": False,
        "case_id": "F-2026-GRID-S04",
        "sha256": compute_sha256_bytes(b"GRID_SPEAKER_S04_SILENT_SAMPLE"),
        "mode": "CCTV",
        "video_path": None,
        "blur": 0.0,
        "res_width": 100,
        "fps": 25,
        "contrast": 100,
    }

    palette = get_palette(state["use_paper"])
    page.bgcolor = palette.canvas
    page.theme_mode = palette.theme_mode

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
        color=palette.accent,
    )
    status_text = ft.Text(
        "Ready · Local Workbench Simulation",
        size=12,
        color=palette.muted,
    )
    file_path_text = ft.Text(
        "Source: GRID Unseen Speaker Preset (S04)",
        size=12,
        color=palette.muted,
    )

    transcript_text = ft.Text(
        "PLACE GREEN AT J TWO PLEASE",
        size=24,
        weight=ft.FontWeight.W_500,
        font_family="Georgia",
        color=palette.ink,
    )
    ref_text = ft.Text(
        "GRID Reference: PLACE GREEN AT J TWO PLEASE",
        size=12,
        font_family="monospace",
        color=palette.muted,
    )
    cer_val = ft.Text("4.2%", size=20, weight=ft.FontWeight.BOLD, color=palette.ink)
    wer_val = ft.Text("8.5%", size=20, weight=ft.FontWeight.BOLD, color=palette.ink)
    conf_val = ft.Text("94.8%", size=20, weight=ft.FontWeight.BOLD, color=palette.accent)
    forensic_note_text = ft.Text(
        "Corroborative lead only; verify bilabial (/p/, /b/, /m/) and velar visemes.",
        size=12,
        italic=True,
        color=palette.muted,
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

    def run_inference(_=None):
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
        )
        transcript_text.value = res["transcript"]
        ref_text.value = f"GRID Reference: {res['reference']}"
        cer_val.value = f"{res['cer']}%"
        wer_val.value = f"{res['wer']}%"
        conf_val.value = f"{res['confidence']}%"
        forensic_note_text.value = res["forensic_note"]
        status_text.value = f"Analyzed · {res['source_mode']}"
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
                "mode": state["mode"],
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
        p = get_palette(state["use_paper"])
        page.bgcolor = p.canvas
        page.theme_mode = p.theme_mode

        sha_text.color = p.accent
        status_text.color = p.muted
        file_path_text.color = p.muted
        transcript_text.color = p.ink
        ref_text.color = p.muted
        cer_val.color = p.ink
        wer_val.color = p.ink
        conf_val.color = p.accent
        forensic_note_text.color = p.muted

        rebuild_ui()
        page.update()

    def rebuild_ui():
        p = get_palette(state["use_paper"])
        refresh_roi_strip()

        header = build_header_bar(
            palette=p,
            case_input=case_input,
            sha_text=sha_text,
            on_toggle_theme=on_toggle_theme,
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

        page.controls = [
            ft.Column(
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
        ]

    rebuild_ui()
    page.update()


if __name__ == "__main__":
    ft.run(main)
