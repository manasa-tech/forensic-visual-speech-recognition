from __future__ import annotations

from typing import Callable, Dict
import flet as ft
from theme import ThemePalette


def build_evidence_panel(
    palette: ThemePalette,
    state: Dict,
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
) -> ft.Container:
    return ft.Container(
        padding=20,
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=8,
        content=ft.Column(
            [
                ft.Text(
                    "01 · EVIDENCE INTAKE & DEGRADATION",
                    size=11,
                    weight=ft.FontWeight.BOLD,
                    font_family="monospace",
                    color=palette.accent,
                ),
                ft.Text(
                    "Silent Mouth ROI (100×50 Grayscale)",
                    size=18,
                    weight=ft.FontWeight.W_600,
                    font_family="Georgia",
                    color=palette.ink,
                ),
                file_path_text,
                ft.Row(
                    [
                        ft.OutlinedButton(
                            "Upload Video Clip",
                            on_click=on_pick_video,
                            expand=True,
                        ),
                        ft.FilledButton(
                            "Run VSR Inference",
                            on_click=on_run_inference,
                            bgcolor=palette.accent,
                            color=palette.accent_contrast,
                            expand=True,
                        ),
                    ],
                    spacing=10,
                ),
                ft.Divider(height=12, color=palette.border),
                ft.Text(
                    "MOUTH ROI SEQUENCE (1×T×50×100)",
                    size=11,
                    font_family="monospace",
                    color=palette.muted,
                ),
                ft.Container(
                    padding=8,
                    bgcolor=palette.inset,
                    border=ft.Border.all(1, palette.border),
                    border_radius=6,
                    content=roi_row,
                ),
                ft.Divider(height=12, color=palette.border),
                ft.ResponsiveRow(
                    [
                        ft.Column(
                            [
                                blur_label,
                                ft.Slider(
                                    min=0.0,
                                    max=12.0,
                                    divisions=24,
                                    value=state["blur"],
                                    active_color=palette.accent,
                                    on_change=on_blur_change,
                                ),
                            ],
                            col={"xs": 12, "sm": 6},
                            spacing=2,
                        ),
                        ft.Column(
                            [
                                res_label,
                                ft.Slider(
                                    min=24,
                                    max=100,
                                    divisions=19,
                                    value=state["res_width"],
                                    active_color=palette.accent,
                                    on_change=on_res_change,
                                ),
                            ],
                            col={"xs": 12, "sm": 6},
                            spacing=2,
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
                            col={"xs": 12, "sm": 6},
                            spacing=2,
                        ),
                        ft.Column(
                            [
                                contrast_label,
                                ft.Slider(
                                    min=40,
                                    max=160,
                                    divisions=24,
                                    value=state["contrast"],
                                    active_color=palette.accent,
                                    on_change=on_contrast_change,
                                ),
                            ],
                            col={"xs": 12, "sm": 6},
                            spacing=2,
                        ),
                    ],
                    run_spacing=8,
                ),
            ],
            spacing=10,
        ),
    )
