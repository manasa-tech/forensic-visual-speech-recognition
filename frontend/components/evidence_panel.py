from __future__ import annotations

from typing import Callable, Optional
import flet as ft
from theme import ThemePalette


def build_evidence_panel(
    palette: ThemePalette,
    state: dict,
    file_path_text: ft.Text,
    roi_row: ft.Row,
    blur_label: ft.Text,
    res_label: ft.Text,
    fps_label: ft.Text,
    contrast_label: ft.Text,
    on_pick_video: Callable,
    on_run_inference: Callable,
    on_blur_change: Callable,
    on_res_change: Callable,
    on_fps_change: Callable,
    on_contrast_change: Callable,
    on_toggle_webcam: Optional[Callable] = None,
    on_toggle_playback: Optional[Callable] = None,
    monitor_preview: Optional[ft.Control] = None,
) -> ft.Container:
    webcam_active = bool(state.get("webcam_enabled", False))
    playing_active = bool(state.get("playing_video", False))
    has_video = bool(state.get("video_path") or state.get("recorded_bgr_frames"))

    webcam_btn = ft.OutlinedButton(
        "Stop Webcam" if webcam_active else "Live Webcam",
        on_click=on_toggle_webcam,
        style=ft.ButtonStyle(
            bgcolor=palette.accent if webcam_active else None,
            color=palette.accent_contrast if webcam_active else palette.ink,
        ),
    )

    play_btn = ft.OutlinedButton(
        "Stop Video" if playing_active else "Play Video",
        on_click=on_toggle_playback if has_video else None,
        disabled=not has_video and not playing_active,
    )

    action_row = [
        ft.OutlinedButton("Upload Video Clip", on_click=on_pick_video),
        webcam_btn,
        play_btn,
        ft.FilledButton(
            "Run VSR Inference",
            on_click=on_run_inference,
            bgcolor=palette.accent,
            color=palette.accent_contrast,
        ),
    ]

    body_controls = [
        ft.Text(
            "01 · EVIDENCE INTAKE & DEGRADATION",
            size=11,
            weight=ft.FontWeight.BOLD,
            font_family="monospace",
            color=palette.accent,
        ),
        ft.Text(
            "Silent Mouth ROI (100×50 Grayscale)",
            size=20,
            weight=ft.FontWeight.W_600,
            font_family="Georgia",
            color=palette.ink,
        ),
        file_path_text,
        ft.Row(action_row, spacing=8, wrap=True),
    ]

    if monitor_preview is not None:
        body_controls.append(monitor_preview)

    body_controls.extend(
        [
            ft.Divider(height=1, color=palette.border),
            ft.Text(
                "MOUTH ROI SEQUENCE (1×T×50×100)",
                size=11,
                font_family="monospace",
                color=palette.muted,
            ),
            ft.Container(
                content=roi_row,
                padding=10,
                bgcolor=palette.inset,
                border=ft.Border.all(1, palette.border),
                border_radius=6,
            ),
            ft.Divider(height=1, color=palette.border),
            ft.ResponsiveRow(
                [
                    ft.Column(
                        [
                            blur_label,
                            ft.Slider(
                                min=0.0,
                                max=10.0,
                                divisions=100,
                                value=state["blur"],
                                active_color=palette.accent,
                                on_change=on_blur_change,
                            ),
                        ],
                        col={"sm": 12, "md": 6},
                    ),
                    ft.Column(
                        [
                            res_label,
                            ft.Slider(
                                min=24,
                                max=100,
                                divisions=76,
                                value=state["res_width"],
                                active_color=palette.accent,
                                on_change=on_res_change,
                            ),
                        ],
                        col={"sm": 12, "md": 6},
                    ),
                    ft.Column(
                        [
                            fps_label,
                            ft.Slider(
                                min=5,
                                max=25,
                                divisions=20,
                                value=state["fps"],
                                active_color=palette.accent,
                                on_change=on_fps_change,
                            ),
                        ],
                        col={"sm": 12, "md": 6},
                    ),
                    ft.Column(
                        [
                            contrast_label,
                            ft.Slider(
                                min=20,
                                max=180,
                                divisions=160,
                                value=state["contrast"],
                                active_color=palette.accent,
                                on_change=on_contrast_change,
                            ),
                        ],
                        col={"sm": 12, "md": 6},
                    ),
                ],
                run_spacing=8,
            ),
        ]
    )

    return ft.Container(
        padding=20,
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=8,
        content=ft.Column(body_controls, spacing=14),
    )
