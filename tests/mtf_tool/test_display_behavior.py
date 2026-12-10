"""Display and stack-index behavior checks for MTF Tool.

Author: Sam Fincham
Created: 2026-07-02
Last Modified: 2026-12-10
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from app import (  # noqa: E402
    GRAYSCALE_DISPLAY_MAX,
    GRAYSCALE_DISPLAY_MIN,
    MtfToolApp,
)
from psyros_algorithms.image_io import (  # noqa: E402
    IMAGE_ROLE_STACK,
    IMAGE_ROLE_STACK_SLICE,
    load_tiff_image,
)


class FakeCanvas:
    """Minimal canvas stand-in that records draw requests."""

    def __init__(self):
        """Create a canvas double with no draw calls recorded."""

        self.draw_count = 0

    def draw_idle(self):
        """Record that the app requested a redraw."""

        self.draw_count += 1


class FakeStatusLabel:
    """Minimal Tk label stand-in that records configured text."""

    def __init__(self):
        """Create a label double with no displayed text."""

        self.text = None

    def config(self, **kwargs):
        """Record label configuration values used by the app."""

        if "text" in kwargs:
            self.text = kwargs["text"]


class FakeStringVar:
    """Minimal StringVar stand-in for stack index tests."""

    def __init__(self, value=""):
        """Create a variable double with an initial string value."""

        self.value = str(value)

    def set(self, value):
        """Store a string value."""

        self.value = str(value)

    def get(self):
        """Return the stored string value."""

        return self.value


def _make_axis():
    """Return a Matplotlib axis backed by a non-GUI Agg canvas."""

    fig = Figure(figsize=(2, 2))
    FigureCanvasAgg(fig)
    return fig.add_subplot(1, 1, 1)


def _make_app_without_tk():
    """Create a MtfToolApp instance without starting Tk."""

    app = MtfToolApp.__new__(MtfToolApp)
    app.source_kind = "file"
    app.slice_metadata = ()
    app.slice_details_var = FakeStringVar()
    app._update_details_tab = lambda: None
    return app


def test_stack_display_uses_full_uint8_grayscale_range_after_slice_change():
    """Check stack slices keep fixed display limits when the artist is reused."""

    app = _make_app_without_tk()
    app.stack_ax = _make_axis()
    app.stack_canvas = FakeCanvas()
    app.stack_image_artist = None
    app.stack_index_var = FakeStringVar()
    app.stack_total_var = FakeStringVar()
    app.stack_images = [
        np.array([[10, 20]], dtype=np.uint8),
        np.array([[0, 255]], dtype=np.uint8),
    ]
    app.stack_index = 0

    app._update_stack_view()
    first_artist = app.stack_image_artist
    app.stack_index = 1
    app._update_stack_view()

    assert app.stack_image_artist is first_artist
    assert first_artist.get_clim() == (GRAYSCALE_DISPLAY_MIN, GRAYSCALE_DISPLAY_MAX)
    assert first_artist.source is app.stack_images[1]
    assert app.stack_index_var.value == "1"
    assert app.stack_total_var.value == "1"


def test_stack_jump_entry_uses_zero_based_index():
    """Check direct stack index entry matches the displayed slice index."""

    app = _make_app_without_tk()
    app.stack_images = [np.zeros((1, 1), dtype=np.uint8) for _ in range(3)]
    app.stack_index = 0
    app.stack_index_var = FakeStringVar("2")
    app.stack_total_var = FakeStringVar()
    app._update_stack_view = lambda: None

    app._jump_to_stack()

    assert app.stack_index == 2


def test_save_slice_uses_zero_based_index_in_default_filename(monkeypatch, tmp_path):
    """Check saved slice filenames and status text use the displayed index."""

    save_path = tmp_path / "saved.tif"
    captured_dialog_kwargs = {}

    def fake_asksaveasfilename(**kwargs):
        captured_dialog_kwargs.update(kwargs)
        return str(save_path)

    app = _make_app_without_tk()
    app.stack_images = [np.full((2, 2), value, dtype=np.uint8) for value in range(3)]
    app.stack_index = 2
    app.last_file_path = str(Path("sample_stack.tif"))
    app.stack_file_name = "sample_stack.tif"
    app.stack_metadata = {
        "image_role": IMAGE_ROLE_STACK,
        "scan_group_id": "coarse",
    }
    app.slice_metadata = tuple({
        "source_file_name": "sample_stack.tif",
        "source_file_path": app.last_file_path,
        "source_page_index": index,
        "source_metadata": dict(app.stack_metadata),
        "source_filename_metadata": {},
    } for index in range(3))
    app.status_label = FakeStatusLabel()

    monkeypatch.setattr("app.filedialog.asksaveasfilename", fake_asksaveasfilename)

    app.save_slice()

    result = load_tiff_image(save_path, merge_filename_metadata=False)

    assert captured_dialog_kwargs["initialfile"] == "sample_stack_slice_002.tif"
    assert result.image[0, 0] == 2
    assert result.metadata["image_role"] == IMAGE_ROLE_STACK_SLICE
    assert result.metadata["slice_index"] == 2
    assert result.metadata["stack_index"] == 2
    assert result.metadata["stack_size"] == 3
    assert result.metadata["source_file_name"] == "sample_stack.tif"
    assert result.metadata["source_metadata"]["scan_group_id"] == "coarse"
    assert app.status_label.text == "Saved slice index 2 to saved.tif"
