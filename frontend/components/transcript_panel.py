from __future__ import annotations

from typing import Callable
import flet as ft
from theme import ThemePalette


def build_transcript_panel(
    palette: ThemePalette,
    transcript_text: ft.Text,
    ref_text: ft.Text,
    cer_val: ft.Text,
    wer_val: ft.Text,
    conf_val: ft.Text,
    forensic_note_text: ft.Text,
    status_text: ft.Text,
    on_export_click: Callable,
) -> ft.Container:
    return ft.Container(
        padding=20,
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=8,
        content=ft.Column(
            [
                ft.Text(
                    "02 · 3D CNN + 2× BiLSTM + CTC OUTPUT",
                    size=11,
                    weight=ft.FontWeight.BOLD,
                    font_family="monospace",
                    color=palette.accent,
                ),
                ft.Text(
                    "Decoded Lip-Read Transcript",
                    size=18,
                    weight=ft.FontWeight.W_600,
                    font_family="Georgia",
                    color=palette.ink,
                ),
                ft.Container(
                    padding=18,
                    bgcolor=palette.inset,
                    border=ft.Border.all(1, palette.border),
                    border_radius=6,
                    content=ft.Column(
                        [
                            transcript_text,
                            ref_text,
                        ],
                        spacing=8,
                    ),
                ),
                ft.Row(
                    [
                        ft.Column(
                            [
                                ft.Text("CER", size=11, font_family="monospace", color=palette.muted),
                                cer_val,
                            ],
                            spacing=2,
                        ),
                        ft.Column(
                            [
                                ft.Text("WER", size=11, font_family="monospace", color=palette.muted),
                                wer_val,
                            ],
                            spacing=2,
                        ),
                        ft.Column(
                            [
                                ft.Text("CONFIDENCE", size=11, font_family="monospace", color=palette.muted),
                                conf_val,
                            ],
                            spacing=2,
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                ),
                ft.Divider(height=12, color=palette.border),
                forensic_note_text,
                ft.Row(
                    [
                        ft.OutlinedButton("Export Forensic Report", on_click=on_export_click),
                        status_text,
                    ],
                    spacing=12,
                    wrap=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
            ],
            spacing=12,
        ),
    )
