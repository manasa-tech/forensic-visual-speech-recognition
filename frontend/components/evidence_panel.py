from typing import Callable, Dict
import flet as ft

from theme import ArchivalPalette


def build_evidence_panel(
    palette: ArchivalPalette,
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
        content=ft.Column(
            [
                ft.Text(
                    "01 · EVIDENCE INTAKE & DEGRADATION",
                    size=11,
                    weight=ft.FontWeight.BOLD,
                    color=palette.accent,
                ),
                ft.Text(
                    "Silent Mouth ROI (100×50 Grayscale)",
                    size=18,
                    font_family="Georgia",
                    color=palette.ink,
                ),
                file_path_text,
                ft.Row(
                    [
                        ft.OutlinedButton(
                            content=ft.Text("Upload Video Clip"),
                            on_click=on_pick_video,
                        ),
                        ft.Button(
                            content=ft.Text("Run VSR Inference"),
                            on_click=on_run_inference,
                        ),
                    ],
                    spacing=10,
                    wrap=True,
                ),
                ft.Divider(color=palette.border),
                ft.Text("MOUTH ROI SEQUENCE (1×T×50×100)", size=11, color=palette.muted),
                roi_row,
                ft.Divider(color=palette.border),
                blur_label,
                ft.Slider(min=0, max=12, divisions=24, value=state["blur"], on_change=on_blur_change),
                res_label,
                ft.Slider(min=24, max=100, divisions=19, value=state["res_width"], on_change=on_res_change),
                fps_label,
                ft.Slider(min=5, max=25, divisions=4, value=state["fps"], on_change=on_fps_change),
                contrast_label,
                ft.Slider(min=40, max=140, divisions=20, value=state["contrast"], on_change=on_contrast_change),
            ],
            spacing=8,
        ),
        padding=18,
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=6,
        expand=1,
    )
