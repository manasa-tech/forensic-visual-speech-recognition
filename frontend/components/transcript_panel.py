from typing import Callable
import flet as ft

from theme import ArchivalPalette


def build_transcript_panel(
    palette: ArchivalPalette,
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
        content=ft.Column(
            [
                ft.Text(
                    "02 · 3D CNN + 2× BiLSTM + CTC OUTPUT",
                    size=11,
                    weight=ft.FontWeight.BOLD,
                    color=palette.accent,
                ),
                ft.Text(
                    "Decoded Lip-Read Transcript",
                    size=18,
                    font_family="Georgia",
                    color=palette.ink,
                ),
                ft.Container(
                    content=ft.Column([transcript_text, ref_text], spacing=6),
                    padding=16,
                    bgcolor=palette.inset,
                    border=ft.Border.all(1, palette.border),
                    border_radius=6,
                ),
                ft.Row(
                    [
                        ft.Column([ft.Text("CER", size=11, color=palette.muted), cer_val]),
                        ft.Column([ft.Text("WER", size=11, color=palette.muted), wer_val]),
                        ft.Column([ft.Text("CONFIDENCE", size=11, color=palette.muted), conf_val]),
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_AROUND,
                ),
                ft.Divider(color=palette.border),
                forensic_note_text,
                ft.Row(
                    [
                        ft.OutlinedButton("Export Forensic Report", on_click=on_export_click),
                        status_text,
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    wrap=True,
                ),
            ],
            spacing=12,
        ),
        padding=18,
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=6,
        expand=1,
    )

