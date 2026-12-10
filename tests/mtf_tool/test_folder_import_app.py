"""Check folder imports, navigation and slice exports without Tk.

Author: Sam Fincham
Created: 2026-09-14
Last Modified: 2026-12-10
"""

from types import SimpleNamespace

import numpy as np
import pytest

from app import MtfToolApp
from psyros_algorithms.image_io import load_tiff_image, save_tiff_stack
from test_slice_folder import write_commissioning_scan, write_slice


class Value:
    """Record a Tk variable or label value for headless assertions."""

    def __init__(self, text=""):
        self.text = text

    def set(self, value):
        self.text = value

    def cget(self, key):
        assert key == "text"
        return self.text

    def config(self, *, text):
        self.text = text


class Details:
    """Record the details table's rows without a GUI window."""

    def __init__(self):
        self.rows = {}

    def get_children(self):
        return list(self.rows)

    def delete(self, key):
        del self.rows[key]

    def insert(self, parent, index, *, values):
        self.rows[values[0]] = values[1]


@pytest.fixture
def explorer(monkeypatch):
    """Use the real importer with inert display widgets."""

    app = MtfToolApp.__new__(MtfToolApp)
    app.root = SimpleNamespace(update_idletasks=lambda: None)
    app.status_label = Value("No image loaded.")
    app.slice_details_var = Value()
    app.details_tree = Details()
    app._show_loading = lambda *args, **kwargs: None
    app._update_stack_view = app._update_slice_details
    app.errors = []
    monkeypatch.setattr(
        "app.messagebox.showerror",
        lambda title, message: app.errors.append((title, message)),
    )
    monkeypatch.setattr(
        "app.messagebox.showinfo",
        lambda title, message: pytest.fail(f"Unexpected dialog: {message}"),
    )
    app.clear_display()
    return app


def test_folder_import_preserves_pixels_and_displays_current_z(explorer, tmp_path):
    folder, _ = write_commissioning_scan(tmp_path)

    assert explorer._import_stack_from_path(
        str(folder), source_kind="slice_folder"
    )
    assert explorer.errors == []
    assert len(explorer.stack_images) == 3
    assert explorer.stack_images[0].shape == (64, 65)
    assert int(explorer.stack_images[2][0, 0]) == 2
    assert explorer.source_kind == "slice_folder"
    assert "Slice 0 | Z: 101 µm" in explorer.slice_details_var.text

    explorer._set_stack_index(2)

    assert "Slice 2 | Z: 99 µm" in explorer.slice_details_var.text
    assert "frame_002_z_99_um.tiff" in explorer.slice_details_var.text
    assert explorer.details_tree.rows["source_frame_index"] == 2
    assert explorer.details_tree.rows["z_position_um"] == 99
    assert explorer.details_tree.rows["exposure_ms"] == 3.25


def test_switching_between_file_and_folder_clears_source_metadata(
    explorer, tmp_path
):
    folder, _ = write_commissioning_scan(tmp_path)
    explorer._import_stack_from_path(str(folder), source_kind="slice_folder")
    path = tmp_path / "original_stack.tif"
    save_tiff_stack(
        [np.full((64, 65), i, dtype=np.uint8) for i in (5, 6)], path
    )

    assert explorer._import_stack_from_path(str(path))

    assert explorer.source_kind == "file"
    assert len(explorer.slice_metadata) == 2
    assert [record["source_page_index"] for record in explorer.slice_metadata] == [0, 1]
    assert len(explorer.stack_images) == 2
    assert "Z: unavailable" in explorer.slice_details_var.text
    assert "z_position_um" not in explorer.details_tree.rows
    assert all("source_frame_index" not in record for record in explorer.slice_metadata)

    assert explorer._import_stack_from_path(
        str(folder), source_kind="slice_folder"
    )
    assert len(explorer.stack_images) == 3
    assert explorer.slice_metadata[0]["z_position_um"] == 101


def test_equivalent_folder_and_stack_file_preserve_the_same_pixels(
    explorer, tmp_path
):
    """Both import routes must retain every original pixel and the same slice order."""

    folder = tmp_path / "slices"
    folder.mkdir()
    rng = np.random.default_rng(42)
    frames = [
        rng.integers(0, 256, size=(64, 65), dtype=np.uint8)
        for _ in range(3)
    ]
    for index, frame in enumerate(frames):
        save_tiff_stack([frame], folder / f"slice_{index}.tif")
    stack_file = tmp_path / "stack.tif"
    save_tiff_stack(frames, stack_file)
    assert explorer._import_stack_from_path(
        str(folder), source_kind="slice_folder"
    )
    folder_pixels = np.stack(explorer.stack_images)

    assert explorer._import_stack_from_path(str(stack_file))

    np.testing.assert_array_equal(explorer.stack_images, folder_pixels)
    np.testing.assert_array_equal(folder_pixels, frames)


def test_clear_removes_folder_state(explorer, tmp_path):
    folder, _ = write_commissioning_scan(tmp_path)
    explorer._import_stack_from_path(str(folder), source_kind="slice_folder")

    explorer.clear_display()

    assert explorer.stack_images == []
    assert explorer.slice_metadata == ()
    assert explorer.last_file_path is None
    assert explorer.source_kind == "file"
    assert explorer.slice_details_var.text == "No slice loaded."
    assert explorer.details_tree.rows == {}


def test_failed_import_keeps_loaded_stack_metadata_and_results(explorer, tmp_path):
    folder, _ = write_commissioning_scan(tmp_path)
    explorer._import_stack_from_path(str(folder), source_kind="slice_folder")
    images = explorer.stack_images
    records = explorer.slice_metadata
    invalidations = []
    explorer._invalidate_mtf_results = invalidations.append
    status = explorer.status_label.text
    invalid = tmp_path / "invalid"
    invalid.mkdir()
    write_slice(invalid, "bad.tif", dtype=np.uint16)

    assert not explorer._import_stack_from_path(
        str(invalid), source_kind="slice_folder",
    )

    assert explorer.stack_images is images
    assert explorer.slice_metadata is records
    assert invalidations == []
    assert explorer.status_label.text == status
    assert explorer.last_file_path == str(folder)
    assert explorer.errors[0][0] == "Import Error"


def test_folder_exports_preserve_order_and_selected_slice_provenance(
    explorer, tmp_path, monkeypatch
):
    folder, metadata = write_commissioning_scan(tmp_path)
    explorer._import_stack_from_path(str(folder), source_kind="slice_folder")
    explorer._set_stack_index(1)
    saved = tmp_path / "saved.tif"
    dialog_arguments = {}

    def save_dialog(**kwargs):
        dialog_arguments.update(kwargs)
        return str(saved)

    monkeypatch.setattr("app.filedialog.asksaveasfilename", save_dialog)

    explorer.save_slice()

    result = load_tiff_image(saved, merge_filename_metadata=False)
    assert int(result.image[0, 0]) == 1
    assert result.metadata["slice_index"] == 1
    assert result.metadata["source_frame_index"] == 1
    assert result.metadata["z_position_um"] == 100.0
    assert result.metadata["exposure_ms"] == 2.25
    assert result.metadata["source_file_name"] == "frame_001_z_100_um.tiff"
    assert result.metadata["source_scan_metadata"] == metadata
    assert result.metadata["source_metadata"]["image_description"][
        "camera_geometry"
    ]["returned_width"] == 65
    assert dialog_arguments["initialfile"] == f"{tmp_path.name}_slice_001.tif"

    assert explorer.errors == []


def test_folder_dialog_and_cancellation(explorer, tmp_path, monkeypatch):
    folder, _ = write_commissioning_scan(tmp_path)
    monkeypatch.setattr(
        "app.filedialog.askdirectory", lambda **kwargs: str(folder)
    )
    explorer.import_slice_folder()
    assert explorer.source_kind == "slice_folder"
    images = explorer.stack_images
    monkeypatch.setattr("app.filedialog.askdirectory", lambda **kwargs: "")

    explorer.import_slice_folder()

    assert explorer.stack_images is images
    assert explorer.errors == []
