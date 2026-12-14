from typing import Callable
import flet as ft

from theme import ArchivalPalette


def build_header_bar(
    palette: ArchivalPalette,
    case_input: ft.TextField,
    sha_text: ft.Text,
    on_toggle_theme: Callable,
) -> ft.Container:
    return ft.Container(
        content=ft.Row(
            [
                ft.Row(
                    [
                        ft.Text(
                            "FORENSIC VSR",
                            size=15,
                            weight=ft.FontWeight.BOLD,
                            color=palette.accent,
                        ),
                        ft.Text("/", color=palette.muted),
                        case_input,
                    ],
                    spacing=10,
                    wrap=True,
                ),
                ft.Row(
                    [
                        sha_text,
                        ft.OutlinedButton(
                            "Archival Paper" if palette.name == "Midnight Studio" else "Midnight Studio",
                            on_click=on_toggle_theme,
                        ),
                    ],
                    spacing=12,
                    wrap=True,
                ),
            ],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            wrap=True,
        ),
        padding=14,
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=6,
    )

