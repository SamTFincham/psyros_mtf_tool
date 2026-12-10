"""Shared MTF values, recorded coordinates, selection and source-slice picking."""

from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
import pytest

from support.image_view import ViewportImage
from support.mtf import MtfCurve, MtfQuality
from support.mtf_analysis import AnalysisResult, RegionResult
from support.mtf_image_gui import MtfImageView
from support.mtf_mask import MaskSettings, build_mask
from support.mtf_plot import MtfValueOverlay, MtfZPlot
from support.mtf_presentation import MtfPresentation, edge_style, slice_axis
from test_mtf_mask_view import Value


def result_for(positions=(10, 8, 8, 9), missing=()):
    settings = MaskSettings(.12, 1, 1, 12, 20, 5, .7, 20, 100, 100)
    regions = build_mask(settings, (200, 200))[0].regions
    slices = tuple(tuple(RegionResult(
        i, region.identifier, region.bounds,
        None if (i, j) in missing else MtfCurve(
            np.array([0., .12, .3]), np.array([1., .9 - .15 * i - .03 * j, .1]), MtfQuality()),
        "Unavailable crop" if (i, j) in missing else "")
        for j, region in enumerate(regions)) for i in range(len(positions)))
    return AnalysisResult("source", tuple({"z_position_um": z} for z in positions), settings, slices)


def presentation_for(*args, **kwargs):
    p = MtfPresentation()
    p.set_result(result_for(*args, **kwargs))
    return p


@pytest.mark.parametrize("positions,order", [([1, 2, 3], [0, 1, 2]),
    ([10, 8, 7], [2, 1, 0]), ([10, 8, 8, 9], [1, 2, 3, 0]), ([2], [0]), ([2, 2], [0, 1])])
def test_recorded_z_keeps_original_slice_mapping_and_stable_duplicate_order(positions, order):
    records = [{"z_position_um": value} for value in positions]
    axis = slice_axis(records, len(records))
    assert axis.label == "Z position (µm)"
    np.testing.assert_array_equal(axis.values, positions)
    np.testing.assert_array_equal(axis.order, order)
    assert records == [{"z_position_um": value} for value in positions]


@pytest.mark.parametrize("missing", [None, "mixed", "8", True, np.nan, np.inf, -np.inf])
def test_one_unusable_z_uses_slice_index_for_whole_stack(missing):
    axis = slice_axis([{"z_position_um": z} for z in [10, missing, 8]], 3)
    assert axis.label == "Slice index"
    np.testing.assert_array_equal(axis.values, [0, 1, 2])
    np.testing.assert_array_equal(axis.order, [0, 1, 2])
    assert "incomplete or unavailable" in axis.note


def test_v4_z_precedence_explicit_null_and_mismatched_metadata_count():
    record = {"z_position_um": 123, "source_metadata": {
        "metadata_schema_version": 4, "position_um": {"z": 5}}}
    assert slice_axis([record], 1).values.tolist() == [5]
    record["source_metadata"]["position_um"]["z"] = None
    assert slice_axis([record], 1).label == "Slice index"
    assert slice_axis([], 3).values.tolist() == [0, 1, 2]
    assert slice_axis([record], 3).values.tolist() == [0, 1, 2]
    assert slice_axis([], 0).values.size == 0


def test_sampling_shared_missing_values_gaps_and_frequency_reuse():
    p = presentation_for(missing=((2, 0),))
    result = p.result
    assert p.values.shape == (4, 4)
    assert not p.values.flags.writeable
    assert np.isnan(p.values[2, 0])
    np.testing.assert_allclose(p.values[:, 1], [.87, .72, .57, .42])
    p.set_frequency(2000)
    assert p.result is result
    for i, rows in enumerate(result.slices):
        for j, row in enumerate(rows):
            if row.curve:
                assert p.values[i, j] == row.curve.value_at(2000, .12)
    p.set_frequency(100000)
    assert np.isnan(p.values).all()
    with pytest.raises(ValueError):
        p.set_frequency(-1)
    assert p.frequency_lpmm == 100000


def test_selection_is_shared_across_frequency_rerun_and_resets_on_invalidation():
    p = presentation_for()
    assert p.selected == set(p.edge_ids)
    retained = p.result
    p.select([p.edge_ids[1], p.edge_ids[3]])
    selected = p.selected.copy()
    p.set_frequency(2000)
    assert p.selected == selected
    p.set_result(None)
    p.set_result(retained)
    assert p.selected == selected
    p.select(())
    p.set_result(None)
    p.set_result(retained)
    assert p.selected == set()  # An intentional empty selection persists.
    p.set_result(None, reset_selection=True)
    p.set_result(retained)
    assert p.selected == set(p.edge_ids)


def make_plot(p, index=0):
    figure = Figure(figsize=(6, 4), dpi=100)
    canvas = FigureCanvasAgg(figure)
    selected = []
    plot = MtfZPlot(figure.add_subplot(), selected.append)
    plot.render(p, index)
    canvas.draw()
    return plot, canvas, selected


def test_multi_edge_plot_order_gaps_current_slice_and_zoom_preserved():
    p = presentation_for(missing=((2, 0),))
    p.select(p.edge_ids[:2])
    plot, canvas, _ = make_plot(p)
    assert list(plot.lines) == list(p.edge_ids[:2])
    line = plot.lines[p.edge_ids[0]]
    np.testing.assert_array_equal(line.get_xdata(), [8, 8, 9, 10])
    np.testing.assert_allclose(line.get_ydata(), [.75, np.nan, .45, .9], equal_nan=True)
    assert plot.source_indices[line].tolist() == [1, 2, 3, 0]
    assert plot.cursor.get_xdata() == [10, 10]
    plot.ax.set_xlim(7.8, 9.5)
    plot.ax.set_ylim(.3, .8)
    plot.render(p, 2)
    canvas.draw()
    assert plot.lines[p.edge_ids[0]] is line
    assert plot.cursor.get_xdata() == [8, 8]
    assert len(plot.current_markers) == 1  # The failed result has no ring.
    assert plot.ax.get_xlim() == (7.8, 9.5)
    assert plot.ax.get_ylim() == (.3, .8)
    p.select(())
    plot.render(p, 2)
    assert not plot.lines
    assert any(t.get_text() == "Select edges to plot" for t in plot.ax.texts)


def test_point_pick_maps_zoomed_sorted_data_to_source_slice_and_rejects_segments():
    p = presentation_for()
    p.select(p.edge_ids[:1])
    plot, canvas, selected = make_plot(p)
    plot.ax.set_xlim(7.9, 9.5)
    canvas.draw()
    point = plot.ax.transData.transform((8, .6))  # Source slice 2, not sorted index 2.
    mouse = MouseEvent("button_press_event", canvas, *point, button=1)
    canvas.callbacks.process("button_press_event", mouse)
    assert selected == [2]
    plot.toolbar_active = lambda: True
    canvas.callbacks.process("button_press_event", mouse)
    assert selected == [2]
    plot.toolbar_active = lambda: False
    middle = plot.ax.transData.transform((8.5, .525))
    mouse = MouseEvent("button_press_event", canvas, *middle, button=1)
    canvas.callbacks.process("button_press_event", mouse)
    assert selected == [2]


def test_repeated_coincident_z_points_remain_separate_and_reachable():
    p = presentation_for((5, 5, 5))
    slices = tuple(tuple(replace(row, curve=p.result.slices[0][j].curve)
                         for j, row in enumerate(rows)) for rows in p.result.slices)
    p.set_result(replace(p.result, slices=slices))
    p.select(p.edge_ids[:1])
    plot, canvas, selected = make_plot(p)
    for index in (0, 1, 2):
        plot.render(p, index)
        canvas.draw()
        xy = plot.ax.transData.transform((5, .9))
        canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", canvas, *xy, button=1))
    assert selected == [1, 2, 0]


def test_point_pick_chooses_nearest_point_across_all_selected_curves():
    p = presentation_for()
    # Another edge has a different source slice close to the exact clicked
    # point. Artist iteration order must not override the nearest measurement.
    slices = list(p.result.slices)
    rows = list(slices[1])
    rows[1] = replace(rows[1], curve=MtfCurve(np.array([0., .12, .3]), np.array([1., .609, .1]), MtfQuality()))
    slices[1] = tuple(rows)
    p.set_result(replace(p.result, slices=tuple(slices)))
    p.select(p.edge_ids[:2])
    plot, canvas, selected = make_plot(p)
    xy = plot.ax.transData.transform((8, .6))
    canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", canvas, *xy, button=1))
    assert selected == [2]


def test_image_overlay_native_bounds_values_selection_and_export_parity():
    p = presentation_for(missing=((1, 0),))
    figure = Figure(figsize=(4, 4), dpi=100)
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_subplot()
    image = ViewportImage(ax)
    source = np.arange(40000, dtype=np.uint8).reshape(200, 200)
    source.setflags(write=False)
    original = source.tobytes()
    image.set_source(source)
    image.fit()
    overlay = MtfValueOverlay(ax)
    overlay.draw(p, 0, source.shape)
    canvas.draw()
    assert [label.get_text() for label in overlay.labels] == ["0.900", "0.870", "0.840", "0.810"]
    for row, rectangle in zip(p.result.slices[0], overlay.rectangles):
        x0, y0, x1, y1 = row.bounds
        assert rectangle.get_xy() == (x0 - .5, y0 - .5)
        assert (rectangle.get_width(), rectangle.get_height()) == (x1 - x0, y1 - y0)
        assert p.region_at((x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2) == row.region_id
    assert p.region_at(-5, -5) is None
    old_cache = overlay.cache._pixels
    overlay.draw(p, 0, source.shape)
    canvas.draw()
    assert overlay.cache._pixels is old_cache
    p.select([p.edge_ids[1]])
    overlay.draw(p, 1, source.shape)
    ax.set_xlim(25, 175)
    ax.set_ylim(175, 25)
    canvas.draw()
    assert overlay.cache._pixels is not old_cache
    assert overlay.labels[0].get_text() == "—"
    assert overlay.labels[1].get_color() == "white"
    assert overlay.rectangles[1].get_edgecolor() == to_rgba(edge_style(1)[0])
    live = np.asarray(canvas.buffer_rgba()).copy()
    export = BytesIO()
    figure.savefig(export, format="png", dpi=100)
    exported = np.array(Image.open(export))
    np.testing.assert_allclose(live.astype(float), exported.astype(float), atol=2)
    assert image.source is source and source.tobytes() == original
    p.set_result(None, reset_selection=True)
    overlay.draw(p, 1, source.shape)
    assert not overlay.labels and not overlay.rectangles and not overlay.outlines


def test_image_click_toggles_native_region_but_pan_drag_and_outside_do_not():
    p = presentation_for()
    view = MtfImageView.__new__(MtfImageView)
    view.ax = object()
    view.toolbar = SimpleNamespace(mode="")
    calls = []
    view.results = SimpleNamespace(presentation=p, toggle_edge=calls.append)
    x0, y0, x1, y1 = p.result.slices[0][0].bounds
    event = SimpleNamespace(button=1, inaxes=view.ax, x=100, y=100,
                            xdata=(x0 + x1 - 1) / 2, ydata=(y0 + y1 - 1) / 2)
    view._on_press(event)
    view._on_release(event)
    assert calls == [p.edge_ids[0]]
    view.toolbar.mode = "pan/zoom"
    view._on_press(event)
    view._on_release(event)
    view.toolbar.mode = ""
    view._on_press(event)
    view._on_release(SimpleNamespace(**(vars(event) | {"x": 110})))
    view._on_press(event)
    view._on_release(SimpleNamespace(**(vars(event) | {"inaxes": None})))
    assert calls == [p.edge_ids[0]]
    selected = [0]
    view.get_index = lambda: selected[0]
    view.on_index = lambda index: selected.__setitem__(0, index)
    view.index_var = Value("unsubmitted")
    view._step(1)
    view._step(1)
    assert selected == [2]
    view._jump()
    assert selected == [2] and view.index_var.get() == "2"
