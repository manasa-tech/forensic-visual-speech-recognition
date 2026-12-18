 from __future__ import annotations

import flet as ft
from main import main as workbench_main
from theme import get_palette


def landing(page: ft.Page):
    page.title = "Forensic VSR — Visual Speech Recognition Platform"
    page.padding = 28
    page.scroll = ft.ScrollMode.AUTO

    state = {"use_paper": False}

    def launch_workbench(_):
        page.controls.clear()
        workbench_main(page)

    def toggle_theme(_):
        state["use_paper"] = not state["use_paper"]
        render()
        page.update()

    def feature_card(p, step: str, title: str, body: str) -> ft.Container:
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

    def render():
        p = get_palette(state["use_paper"])
        page.bgcolor = p.canvas
        page.theme_mode = p.theme_mode
        toggle_label = "Midnight Studio" if p.name == "Archival Paper" else "Archival Paper"

        nav = ft.Row(
            [
                ft.Row(
                    [
                        ft.Text("FORENSIC VSR", size=15, weight=ft.FontWeight.BOLD, font_family="monospace", color=p.accent),
                        ft.Text("·", size=16, color=p.muted),
                        ft.Text("GRID CORPUS (S21 HELD-OUT)", size=12, font_family="monospace", color=p.muted),
                    ],
                    spacing=10,
                ),
                ft.Row(
                    [
                        ft.OutlinedButton(toggle_label, on_click=toggle_theme),
                        ft.FilledButton(
                            "Open Workbench",
                            on_click=launch_workbench,
                            bgcolor=p.accent,
                            color=p.accent_contrast,
                        ),
                    ],
                    spacing=10,
                ),
            ],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            wrap=True,
        )

        hero = ft.Container(
            padding=32,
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
                        size=32,
                        weight=ft.FontWeight.W_600,
                        font_family="Georgia",
                        color=p.ink,
                    ),
                    ft.Text(
                        "Extract 100×50 grayscale mouth ROIs with MediaPipe Face Landmarker, decode silent speech "
                        "via a 3D CNN + 2-Layer BiLSTM + CTC network, and benchmark CER/WER resilience under "
                        "blur, downsampling, frame drops, and low-contrast conditions.",
                        size=15,
                        color=p.muted,
                    ),
                    ft.Row(
                        [
                            ft.FilledButton(
                                "Launch Forensic Workbench",
                                on_click=launch_workbench,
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
                        feature_card(
                            p,
                            "01 · CHAIN OF CUSTODY",
                            "SHA-256 Evidence Hashing",
                            "Every uploaded video clip is fingerprinted client-side with SHA-256 and logged to immutable JSON forensic audit reports.",
                        )
                    ],
                    col={"sm": 12, "md": 4},
                ),
                ft.Column(
                    [
                        feature_card(
                            p,
                            "02 · SPATIOTEMPORAL CTC",
                            "3D CNN + 2× BiLSTM Architecture",
                            "Processes (B, 1, T, 50, 100) mouth tensors around landmarks 61 & 291 to decode 6-word GRID syntax without audio.",
                        )
                    ],
                    col={"sm": 12, "md": 4},
                ),
                ft.Column(
                    [
                        feature_card(
                            p,
                            "03 · DEGRADATION BENCHMARK",
                            "Real-Time CCTV Stress Controls",
                            "Test how Gaussian blur, low resolution, FPS reduction, and contrast loss affect CER, WER, and confidence.",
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

        page.controls = [
            ft.Column(
                [nav, hero, cards, disclaimer],
                spacing=20,
            )
        ]

    render()
    page.update()


if __name__ == "__main__":
    ft.run(landing)
