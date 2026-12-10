"""Check real Tk stack controls at small window sizes for both import formats.

Run explicitly on a Windows desktop; this is excluded from headless pytest
discovery. The test window is transparent and closes automatically.

Author: Sam Fincham
Created: 2026-09-14
Last Modified: 2026-12-10
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
from unittest.mock import patch

import numpy as np

from app import MtfToolApp
from psyros_algorithms.image_io import save_tiff_image, save_tiff_stack


def _assert_fully_visible(widget):
    """Check mapping and clipping through every ancestor up to the root."""

    assert widget.winfo_ismapped(), f"Hidden control: {widget}"
    assert widget.winfo_height() >= widget.winfo_reqheight()
    left = widget.winfo_rootx()
    top = widget.winfo_rooty()
    right = left + widget.winfo_width()
    bottom = top + widget.winfo_height()
    parent = widget.master
    while parent is not None:
        assert left >= parent.winfo_rootx()
        assert top >= parent.winfo_rooty()
        assert right <= parent.winfo_rootx() + parent.winfo_width()
        assert bottom <= parent.winfo_rooty() + parent.winfo_height()
        parent = parent.master


def main():
    """Exercise the actual buttons and image redraws without operator input."""

    original_tk = tk.Tk

    def invisible_root(*args, **kwargs):
        root = original_tk(*args, **kwargs)
        root.withdraw()
        root.attributes("-alpha", 0)
        return root

    with patch("app.tk.Tk", invisible_root):
        explorer = MtfToolApp()
    try:
        explorer.root.deiconify()
        explorer.notebook.select(explorer.stack_tab)
        explorer.root.update()
        controls = explorer.stack_index_entry.master
        buttons = {
            widget.cget("text"): widget
            for widget in controls.winfo_children()
            if isinstance(widget, tk.Button)
        }
        with TemporaryDirectory() as temporary:
            source_dir = Path(temporary)
            folder = source_dir / "stack"
            folder.mkdir()
            frames = [
                np.full((128, 128), value, dtype=np.uint8)
                for value in (30, 80, 130)
            ]
            for index, frame in enumerate(frames):
                save_tiff_image(
                    frame, folder / f"frame_{index:03d}_z_{101-index}_um.tiff"
                )
            stack_file = source_dir / "stack.tiff"
            save_tiff_stack(frames, stack_file)

            def unexpected_dialog(title, message):
                raise AssertionError(f"{title}: {message}")

            with patch("app.messagebox.showerror", unexpected_dialog):
                for source, kind in (
                    (stack_file, "file"), (folder, "slice_folder")
                ):
                    assert explorer._import_stack_from_path(
                        str(source), source_kind=kind
                    )
                    for size in ("800x650", "800x600", "640x480"):
                        explorer.root.geometry(size)
                        explorer.root.update()
                        for widget in (
                            *buttons.values(), explorer.stack_index_entry,
                            explorer.stack_toolbar,
                        ):
                            _assert_fully_visible(widget)
                        # Check the coordinate/filename row as well as buttons.
                        navigation = controls.master
                        for widget in navigation.winfo_children():
                            if isinstance(widget, tk.Label):
                                _assert_fully_visible(widget)
                        for button, expected in (
                            ("<<", 0), (">", 1), (">>", 2), ("<", 1)
                        ):
                            buttons[button].invoke()
                            explorer.root.update()
                            assert explorer.stack_index == expected
                            np.testing.assert_array_equal(
                                explorer.stack_image_artist.source,
                                frames[expected],
                            )
                            if kind == "slice_folder":
                                assert f"Z: {101-expected} µm" in (
                                    explorer.slice_details_var.get()
                                )
                        print(f"Navigation passed: {kind}, {size}")
    finally:
        explorer.on_close()


if __name__ == "__main__":
    main()
