"""Check pixels actually rendered, native coordinates and static mask caching."""

from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pytest
from PIL import Image

from support.image_view import ViewportImage
from support.mtf_mask import MaskSettings, build_mask
from support.mtf_mask_gui import MaskOverlay


def make_view(width=120, height=80):
    figure = Figure(figsize=(width / 100, height / 100), dpi=100)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    canvas = FigureCanvasAgg(figure)
    return ViewportImage(figure.add_subplot()), canvas


def frame(canvas):
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()


def test_native_pixels_pan_outside_resize_and_cursor():
    original = np.random.default_rng(19).integers(0, 256, (263, 421), dtype=np.uint8)
    original.flags.writeable = False
    image = original[5:236, 8:401]
    expected = np.repeat(image[:, :, None], 3, axis=2)
    view, canvas = make_view(101, 77)
    view.set_source(image)
    view.fit()
    frame(canvas)
    view.axes.set_xlim(22.5, 123.5)
    view.axes.set_ylim(110.5, 33.5)
    np.testing.assert_array_equal(frame(canvas), expected[34:111, 23:124])
    assert view.get_cursor_data(SimpleNamespace(xdata=24.1, ydata=35.1)) == image[35, 24]
    view.axes.set_xlim(-10.5, 90.5)
    partial = frame(canvas)
    assert np.all(partial[:, :10] == 255)
    np.testing.assert_array_equal(partial[:, 10:], expected[34:111, :91])
    view.axes.set_xlim(-201.5, -100.5)
    assert np.all(frame(canvas) == 255)
    view.fit()
    view.figure.set_size_inches(1.60, 1.20)
    frame(canvas)
    view.axes.set_xlim(86.5, 246.5)
    view.axes.set_ylim(160.5, 40.5)
    np.testing.assert_array_equal(frame(canvas), expected[41:161, 87:247])
    assert view.source is image
    assert not original.flags.writeable


def test_zoom_beyond_native_repeats_source_pixels_without_smoothing():
    view, canvas = make_view()
    image = np.random.default_rng(28).integers(0, 256, (160, 240), dtype=np.uint8)
    view.set_source(image)
    view.fit()
    view.axes.set_xlim(89.5, 149.5)
    view.axes.set_ylim(99.5, 59.5)
    expected = image[60:100, 90:150].repeat(2, axis=0).repeat(2, axis=1)
    np.testing.assert_array_equal(frame(canvas), np.repeat(expected[:, :, None], 3, axis=2))


@pytest.mark.parametrize('size', [(113, 97), (131, 111), (127, 82)])
def test_reduced_preview_edges_and_source_change(size):
    view, canvas = make_view(*size)
    first = np.zeros((367, 550), np.uint8)
    second = np.full_like(first, 255)
    view.set_source(first)
    view.fit()
    a = frame(canvas)
    raster = view.get_array()
    frame(canvas)
    assert view.get_array() is raster
    view.set_source(second)
    b = frame(canvas)
    assert view.source is second
    assert np.any(a != b)
    assert np.all(b == 255)
    assert view.get_array().shape[0] <= size[1]
    assert view.get_array().shape[1] <= size[0]


def test_display_rejects_unsupported_source_types():
    view, _ = make_view()
    with pytest.raises(ValueError):
        view.set_source(np.zeros((8, 8), np.uint16))
    with pytest.raises(ValueError):
        view.set_source(np.zeros((8, 8, 3), np.uint8))


@pytest.fixture
def mask_view():
    view, canvas = make_view(400, 400)
    view.set_source(np.full((400, 400), 120, np.uint8))
    view.fit()
    settings = MaskSettings(1, 2, 2, 80, 150, 5, .7, 24, 100, 100)
    overlay = MaskOverlay(view.axes)
    overlay.draw(build_mask(settings, (400, 400)))
    return view, canvas, overlay, settings


def test_cached_layer_matches_direct_drawing_and_preserves_mask_coordinates(mask_view):
    view, canvas, overlay, _ = mask_view
    cached = frame(canvas)
    overlay.cache.set_visible(False)
    for artist in overlay.outlines + overlay.rectangles + overlay.labels:
        artist.set_animated(False)
    direct = frame(canvas)
    # One extra RGBA composition can round an antialiased channel by one value.
    assert np.abs(cached.astype(int) - direct.astype(int)).max() <= 2
    assert np.any(cached != 120)
    np.testing.assert_array_equal(cached[10:30, 10:30], 120)


def test_overlay_cache_survives_slice_change_but_invalidates_for_geometry_and_view(mask_view):
    view, canvas, overlay, settings = mask_view
    frame(canvas)
    pixels = overlay.cache._pixels
    view.set_source(np.full((400, 400), 80, np.uint8))
    frame(canvas)
    assert overlay.cache._pixels is pixels
    overlay.draw(overlay._squares)
    frame(canvas)
    assert overlay.cache._pixels is pixels
    for change in (
        lambda: view.axes.set_xlim(25, 325),
        lambda: view.axes.set_ylim(350, 50),
        lambda: view.figure.set_size_inches(5, 4),
        lambda: overlay.draw(build_mask(replace(settings, x=101), (400, 400))),
        lambda: overlay.draw(overlay._squares, show_labels=False),
    ):
        change()
        frame(canvas)
        assert overlay.cache._pixels is not pixels
        pixels = overlay.cache._pixels
    overlay.clear()
    frame(canvas)
    assert overlay.cache._pixels is None
    assert not overlay.rectangles


def test_toolbar_png_export_draws_mask_once(mask_view):
    view, canvas, _overlay, _settings = mask_view
    screen = frame(canvas)
    output = BytesIO()
    view.figure.savefig(output, format='png', dpi=view.figure.dpi)
    output.seek(0)
    exported = np.asarray(Image.open(output).convert('RGB'))
    assert np.abs(screen.astype(int) - exported.astype(int)).max() <= 2
    np.testing.assert_array_equal(frame(canvas), screen)
