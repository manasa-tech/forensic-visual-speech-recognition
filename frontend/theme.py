from __future__ import annotations

from dataclasses import dataclass
import flet as ft


@dataclass(frozen=True)
class ThemePalette:
    name: str
    theme_mode: ft.ThemeMode
    canvas: str
    surface: str
    inset: str
    border: str
    ink: str
    muted: str
    accent: str
    accent_contrast: str


MIDNIGHT_STUDIO = ThemePalette(
    name="Midnight Studio",
    theme_mode=ft.ThemeMode.DARK,
    canvas="#0D0E12",
    surface="#15171E",
    inset="#101218",
    border="#262936",
    ink="#F3F4F6",
    muted="#9CA3AF",
    accent="#D9A84E",
    accent_contrast="#0D0E12",
)

ARCHIVAL_PAPER = ThemePalette(
    name="Archival Paper",
    theme_mode=ft.ThemeMode.LIGHT,
    canvas="#F6F3EC",
    surface="#FFFFFF",
    inset="#EFECE4",
    border="#D6D0C4",
    ink="#18181B",
    muted="#52525B",
    accent="#8C5A1E",
    accent_contrast="#FFFFFF",
)


def get_palette(use_paper: bool) -> ThemePalette:
    return ARCHIVAL_PAPER if use_paper else MIDNIGHT_STUDIO
