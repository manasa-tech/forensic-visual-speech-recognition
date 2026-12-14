from dataclasses import dataclass
import flet as ft


@dataclass(frozen=True)
class ArchivalPalette:
    name: str
    theme_mode: ft.ThemeMode
    canvas: str
    surface: str
    inset: str
    border: str
    ink: str
    muted: str
    accent: str


MIDNIGHT_STUDIO = ArchivalPalette(
    name="Midnight Studio",
    theme_mode=ft.ThemeMode.DARK,
    canvas="#111110",
    surface="#181816",
    inset="#121210",
    border="#2C2B27",
    ink="#F2EFE9",
    muted="#8E897F",
    accent="#C79E5E",
)

ARCHIVAL_PAPER = ArchivalPalette(
    name="Archival Paper",
    theme_mode=ft.ThemeMode.LIGHT,
    canvas="#F7F5F0",
    surface="#FCFBF8",
    inset="#EFECE4",
    border="#D8D2C5",
    ink="#181816",
    muted="#6E695F",
    accent="#9A6F2C",
)


def get_palette(use_paper: bool) -> ArchivalPalette:
    return ARCHIVAL_PAPER if use_paper else MIDNIGHT_STUDIO

