from __future__ import annotations

from typing import Callable, Optional
import flet as ft
from theme import ThemePalette


def build_header_bar(
    palette: ThemePalette,
    case_input: ft.TextField,
    sha_text: ft.Text,
    on_toggle_theme: Callable,
    on_back_to_landing: Optional[Callable] = None,
) -> ft.Container:
    toggle_label = "Midnight Studio" if palette.name == "Archival Paper" else "Archival Paper"

    right_controls = []
    if on_back_to_landing is not None:
        right_controls.append(
            ft.OutlinedButton("Landing Page", on_click=on_back_to_landing)
        )
    right_controls.append(
        ft.OutlinedButton(toggle_label, on_click=on_toggle_theme)
    )

    return ft.Container(
        padding=ft.Padding.symmetric(horizontal=18, vertical=12),
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=8,
        content=ft.Row(
            [
                ft.Row(
                    [
                        ft.Text(
                            "FORENSIC VSR",
                            size=15,
                            weight=ft.FontWeight.BOLD,
                            font_family="monospace",
                            color=palette.accent,
                        ),
                        ft.Text("/", size=15, color=palette.muted),
                        case_input,
                        sha_text,
                    ],
                    spacing=14,
                    wrap=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                ft.Row(right_controls, spacing=10, wrap=True),
            ],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            wrap=True,
        ),
    )
