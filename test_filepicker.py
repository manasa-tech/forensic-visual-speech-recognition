import hashlib
import flet as ft


def main(page: ft.Page):
    page.title = "Live FilePicker Test"
    page.padding = 24

    info_text = ft.Text("No file selected yet.", font_family="monospace", size=13)
    picker = ft.FilePicker()

    async def pick_video(_):
        files = await picker.pick_files(
            allow_multiple=False,
            file_type=ft.FilePickerFileType.VIDEO,
            with_data=True,
        )
        if not files:
            info_text.value = "Selection cancelled."
            page.update()
            return

        f = files[0]
        if f.path:
            h = hashlib.sha256()
            with open(f.path, "rb") as fp:
                for chunk in iter(lambda: fp.read(1024 * 1024), b""):
                    h.update(chunk)
            digest = h.hexdigest()
            info_text.value = f"Name: {f.name}\nSize: {f.size} bytes\nPath: {f.path}\nSHA-256: {digest}"
        elif f.bytes:
            digest = hashlib.sha256(f.bytes).hexdigest()
            info_text.value = f"Name: {f.name}\nSize: {f.size} bytes\nWeb bytes SHA-256: {digest}"
        else:
            info_text.value = f"Name: {f.name}\nSize: {f.size} bytes (no local path/bytes returned)"

        page.update()

    page.add(
        ft.Column(
            [
                ft.FilledButton("Pick Video File", on_click=pick_video),
                info_text,
            ],
            spacing=14,
        )
    )


if __name__ == "__main__":
    ft.run(main)
