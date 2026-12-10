"""Headless interaction checks using real Matplotlib image coordinates."""

from copy import deepcopy
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pytest

from support.mtf_mask import MaskSettings, MaskState
from support.mtf_mask_gui import MaskOverlay, MtfMaskView
from test_folder_import_app import explorer  # noqa: F401
from test_slice_folder import write_commissioning_scan
from psyros_algorithms.image_io import save_tiff_stack


class Value:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


@pytest.fixture
def view():
    v = MtfMaskView.__new__(MtfMaskView)
    v.mask_state = MaskState()
    v.fields = {key: Value(initial) for key, _label, initial in v.FIELDS}
    for key, value in dict(sampling_um=1, rows=2, columns=2, side_um=100,
                           pitch_um=150, angle_deg=5, region_width_px=30, x=100, y=100).items():
        v.fields[key].set(str(value))
    v.message, v.summary = Value(), Value()
    v.labels_visible, v.drag_enabled = Value(True), Value(True)
    v.index_var = Value("0")
    v._last_index = 0
    v._editing = False
    v._apply_after = None
    v._drag_start = None
    v._placing = False
    v._preserve_position_next_source = False
    fig = Figure(figsize=(5, 5))
    v.canvas = FigureCanvasAgg(fig)
    v.ax = fig.add_subplot()
    v.toolbar = SimpleNamespace(mode="", update=lambda: None)
    v.overlay = MaskOverlay(v.ax)
    v.image_artist = None
    v.show_slice(np.full((400, 400), 100, dtype=np.uint8), "stack-a")
    v._write_position(100, 100)
    assert v.apply()
    v.canvas.draw()
    return v


def event(view, name, x, y):
    px, py = view.ax.transData.transform((x, y))
    return MouseEvent(name, view.canvas, px, py, button=1)


@pytest.mark.parametrize("zoom", [False, True])
def test_drag_uses_image_coordinates_at_any_zoom(view, zoom):
    if zoom:
        view.ax.set_xlim(70, 210)
        view.ax.set_ylim(210, 70)
        view.canvas.draw()
    original = view.mask_state.settings
    press = event(view, "button_press_event", 120, 130)
    motion = event(view, "motion_notify_event", 140, 145)
    view._on_press(press)
    view._on_motion(motion)
    assert view.mask_state.settings.x == pytest.approx(original.x + motion.xdata - press.xdata)
    assert view.mask_state.settings.y == pytest.approx(original.y + motion.ydata - press.ydata)
    view._on_release(SimpleNamespace(inaxes=None))
    stopped = view.mask_state.settings
    view._on_motion(event(view, "motion_notify_event", 150, 160))
    assert view.mask_state.settings == stopped


@pytest.mark.parametrize("mode", ["pan/zoom", "zoom rect"])
def test_toolbar_modes_prevent_placement_and_drag(view, mode):
    original = view.mask_state.squares
    view.toolbar.mode = mode
    view._placing = True
    view._on_press(event(view, "button_press_event", 150, 150))
    assert view.mask_state.squares is original
    view._placing = False
    view._on_press(event(view, "button_press_event", 150, 150))
    assert view._drag_start is None
    assert view.mask_state.squares is original


def test_toolbar_activated_during_drag_stops_translation(view):
    view._on_press(event(view, "button_press_event", 120, 130))
    view.toolbar.mode = "pan/zoom"
    original = view.mask_state.settings
    view._on_motion(event(view, "motion_notify_event", 160, 170))
    assert view._drag_start is None
    assert view.mask_state.settings == original


def test_click_places_first_centre_and_nudges_use_one_image_pixel(view):
    view._placing = True
    click = event(view, "button_press_event", 145, 155)
    view._on_press(click)
    assert view.mask_state.settings.x == pytest.approx(click.xdata)
    assert view.mask_state.settings.y == pytest.approx(click.ydata)
    assert not view._placing
    view.nudge(1, -1)
    assert view.mask_state.settings.x == pytest.approx(click.xdata + 1)
    assert view.mask_state.settings.y == pytest.approx(click.ydata - 1)
    assert float(view.fields["x"].get()) == pytest.approx(click.xdata + 1)


def test_bad_field_keeps_mask_and_prevents_nudge(view):
    original = view.mask_state.squares
    view.fields["sampling_um"].set("nan")
    assert not view.apply()
    assert "Last valid mask retained" in view.message.get()
    assert view.mask_state.squares is original
    view.nudge(1, 0)
    assert view.mask_state.squares is original
    view.fields["sampling_um"].set("1")
    view.fields["x"].set("125")
    assert view.apply()
    assert view.mask_state.settings.x == 125


def test_slice_update_preserves_zoom_placement_and_read_only_source(view):
    source = np.arange(400 * 400, dtype=np.uint8).reshape(400, 400)
    before = source.copy()
    source.flags.writeable = False
    original = view.mask_state.squares
    view.ax.set_xlim(90, 200)
    view.ax.set_ylim(220, 70)
    view.index_var.set("2")
    view.show_slice(source, "stack-a")
    assert view.mask_state.squares is original
    assert view.ax.get_xlim() == (90, 200)
    assert view.ax.get_ylim() == (220, 70)
    assert np.array_equal(source, before)
    assert view.image_artist.source is source


def test_new_source_and_clear_remove_previous_overlay(view):
    view.show_slice(np.zeros((300, 200), dtype=np.uint8), "stack-b")
    assert view.mask_state.settings is None
    assert not view.overlay.rectangles
    assert view.ax.get_xlim() == (-.5, 199.5)
    assert view.ax.get_ylim() == (299.5, -.5)
    assert view.fields["x"].get() == "99.5"
    view.show_slice(None, None)
    assert view.image_artist is None
    assert not view.mask_state.squares


def test_overlay_reuses_artists_and_displays_actual_pixel_boundaries(view):
    old_artists = tuple(view.overlay.rectangles)
    limits = view.ax.get_xlim(), view.ax.get_ylim()
    view.nudge(1, 0)
    assert tuple(view.overlay.rectangles) == old_artists
    assert (view.ax.get_xlim(), view.ax.get_ylim()) == limits
    first = view.mask_state.squares[0].regions[0]
    x0, y0, x1, y1 = first.bounds
    assert old_artists[0].get_bbox().bounds == (x0-.5, y0-.5, x1-x0, y1-y0)
    view.labels_visible.set(False)
    view._render()
    assert all(not text.get_visible() for text in view.overlay.labels)


def test_bad_slice_entry_restores_last_slice(view):
    jumps = []
    view.on_index = jumps.append
    view._last_index = 2
    view.index_var.set("bad")
    view._jump()
    assert view.index_var.get() == "2"
    assert not jumps


def test_app_reload_failure_and_navigation_preserve_mask_correctly(explorer, tmp_path):
    class View:
        def __init__(self):
            self.mask_state = MaskState()
            self.last_image = None

        def show_slice(self, image, key):
            self.mask_state.bind_source(key, tuple(image.shape) if image is not None else None)
            self.last_image = image

    explorer.mtf_mask_view = View()
    old_refresh = explorer._update_stack_view

    def refresh():
        old_refresh()
        explorer._update_mtf_mask_view()

    explorer._update_stack_view = refresh
    folder, _ = write_commissioning_scan(tmp_path)
    assert explorer._import_stack_from_path(str(folder), source_kind="slice_folder")
    state = explorer.mtf_mask_view.mask_state
    state.apply(MaskSettings(1, 1, 1, 20, 30, 5, .7, 8, 32, 32))
    original = state.squares
    metadata = deepcopy(explorer.slice_metadata)
    pixels = [image.copy() for image in explorer.stack_images]
    explorer._set_stack_index(2)
    assert state.squares is original
    assert explorer.mtf_mask_view.last_image is explorer.stack_images[2]
    assert explorer.slice_metadata == metadata
    assert all(np.array_equal(a, b) for a, b in zip(pixels, explorer.stack_images))
    assert explorer._import_stack_from_path(
        str(folder), source_kind="slice_folder"
    )
    assert state.squares is original
    assert not explorer._import_stack_from_path(str(tmp_path / "absent.tiff"))
    assert state.squares is original
    path = tmp_path / "new.tiff"
    save_tiff_stack([np.full((64, 65), i, dtype=np.uint8) for i in (20, 30)], path)
    assert explorer._import_stack_from_path(str(path))
    assert state.settings is None
    state.apply(MaskSettings(1, 1, 1, 20, 30, 5, .7, 8, 32, 32))
    explorer.clear_display()
    assert state.settings is None
