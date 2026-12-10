"""Peak field mapping, shared scales, missing data and original-slice navigation."""

from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

from matplotlib.backend_bases import NavigationToolbar2, ResizeEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
import pytest

from support.mtf import MtfCurve, MtfQuality
from support.mtf_analysis import AnalysisResult, RegionResult
from support.mtf_best_gui import MtfBestView
from support.mtf_best_plot import MtfBestPlot, peak_grids
from support.mtf_mask import MaskSettings, SIDES, build_mask
from support.mtf_presentation import MtfPresentation, peak_mtf
from test_mtf_presentation import result_for
from test_mtf_mask_view import Value


def best_presentation(positions=(10, 8, 8, 9)):
    result = result_for(positions)
    # Peaks: slice 1 (ties with 2), slice 2, missing, slice 0 (all zero).
    values = [[.2, .1, np.nan, 0], [.8, .2, np.nan, 0],
              [.8, .9, np.nan, 0], [.1, .3, np.nan, 0]]
    slices = tuple(tuple(replace(row, curve=None if j == 2 else MtfCurve(
        np.array([0., .12, .24, .4]), np.array([1., values[i][j], .95 - .2 * i - .01 * j, 0.]), MtfQuality()))
        for j, row in enumerate(rows)) for i, rows in enumerate(result.slices))
    p = MtfPresentation()
    p.set_result(replace(result, slices=slices))
    return p


def field_presentation(rows=2, columns=3):
    settings = MaskSettings(.12, rows, columns, 12, 20, x=100, y=100)
    regions = [region for square in build_mask(settings, (2000, 2000)) for region in square.regions]
    slices = tuple(tuple(RegionResult(i, region.identifier, region.bounds, MtfCurve(
        np.array([0., .096, .12, .3]),
        np.array([1., .7 + .001 * j if i == (j + 1) % 3 else .01,
                  .1 + .03 * j if i == j % 3 else .01, 0.]), MtfQuality()))
        for j, region in reversed(list(enumerate(regions)))) for i in range(3))
    # Reversed region order catches accidental reshape/transposition or side swaps.
    result = AnalysisResult("field", tuple({"z_position_um": z} for z in (12, 10, 10)), settings, slices)
    p = MtfPresentation()
    p.set_result(result)
    return p


def make_plot(p, metric="mtf", size=(8, 5), calls=None, active=lambda: False):
    figure = Figure(figsize=size, dpi=100)
    canvas = FigureCanvasAgg(figure)
    plot = MtfBestPlot(figure, metric, (calls if calls is not None else []).append, active)
    plot.render(p)
    canvas.draw()
    return plot, canvas


def test_peaks_ignore_nonfinite_values_keep_negative_zero_and_unclamped_maxima():
    values = np.array([[np.nan, -.4, 0, np.inf, 1.4],
                       [.7, -.2, 0, np.nan, 1.2],
                       [.7, -.8, 0, -np.inf, np.nan]])
    original = values.copy()
    peaks = peak_mtf(values)
    np.testing.assert_array_equal(peaks.slice_indices, [1, 1, 0, -1, 0])
    np.testing.assert_allclose(peaks.values, [.7, -.2, 0, np.nan, 1.4], equal_nan=True)
    np.testing.assert_array_equal(values, original)
    assert not peaks.values.flags.writeable and not peaks.slice_indices.flags.writeable


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (3, 0)])
def test_empty_peak_inputs_have_no_invented_slice(shape):
    peaks = peak_mtf(np.empty(shape))
    assert peaks.values.shape == peaks.slice_indices.shape == (shape[1],)
    assert np.isnan(peaks.values).all() and (peaks.slice_indices == -1).all()


def test_peaks_use_original_slice_order_for_unsorted_and_duplicate_z():
    p = best_presentation()
    assert p.axis.order.tolist() == [1, 2, 3, 0]
    np.testing.assert_array_equal(p.peaks.slice_indices, [1, 2, -1, 0])
    np.testing.assert_allclose(p.peaks.values, [.8, .9, np.nan, 0], equal_nan=True)
    assert [p.best_slice(edge) for edge in p.edge_ids] == [1, 2, None, 0]
    assert p.best_slice("unknown") is None
    peaks = p.peaks
    p.select(())
    assert p.peaks is peaks


def test_frequency_resamples_peaks_from_retained_curves_and_invalidation_clears_them():
    p = best_presentation()
    result, before = p.result, p.peaks
    p.set_frequency(2000)
    assert p.result is result and p.peaks is not before
    np.testing.assert_array_equal(p.peaks.slice_indices, [0, 0, -1, 0])
    np.testing.assert_allclose(p.peaks.values, [.95, .94, np.nan, .92], equal_nan=True)
    p.set_frequency(100000)
    assert np.isnan(p.peaks.values).all() and (p.peaks.slice_indices == -1).all()
    assert all(p.best_slice(edge) is None for edge in p.edge_ids)
    p.set_frequency(1000)
    np.testing.assert_array_equal(p.peaks.slice_indices, before.slice_indices)
    p.set_result(None, reset_selection=True)
    assert p.peaks.values.size == p.peaks.slice_indices.size == 0
    assert p.best_slice(result.slices[0][0].region_id) is None
    p.set_result(result)
    np.testing.assert_array_equal(p.peaks.slice_indices, before.slice_indices)


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (5, 7), (12, 2)])
def test_field_mapping_uses_region_ids_and_configured_rows_columns(shape):
    p = field_presentation(*shape)
    mtf, z = peak_grids(p, "mtf"), peak_grids(p, "z")
    for row, column in np.ndindex(shape):
        for side_index, side in enumerate(SIDES):
            j = (row * shape[1] + column) * 4 + side_index
            assert mtf[side][row, column] == pytest.approx(.1 + .03 * j)
            assert z[side][row, column] == [12, 10, 10][j % 3]
    assert all(grid.shape == shape and not grid.flags.writeable for grid in mtf.values())
    retained = p.result
    p.set_frequency(800)
    changed = peak_grids(p, "z")
    for row, column in np.ndindex(shape):
        for side_index, side in enumerate(SIDES):
            j = (row * shape[1] + column) * 4 + side_index
            assert changed[side][row, column] == [12, 10, 10][(j + 1) % 3]
    assert p.result is retained


def test_missing_region_is_not_filled_by_a_neighbour():
    p = field_presentation()
    p.set_result(replace(p.result, slices=tuple(tuple(row for row in rows
        if row.region_id != "R1C2:right") for rows in p.result.slices)))
    for metric in ("mtf", "z"):
        grid = peak_grids(p, metric)
        assert np.isnan(grid["right"][0, 1])
        assert np.isfinite(grid["right"][1, 1])
        assert np.isfinite(grid["left"][0, 1])


@pytest.mark.parametrize("metric,labels,limits,label", [
    ("mtf", ["0.800", "0.900", "—", "0.000"], (0, .9), "Best MTF (ratio)"),
    ("z", ["12437", "12437", "—", "12436"], (12436, 12437), "Best Z position (µm)"),
])
def test_four_grids_have_correct_numbers_shared_scale_and_export_parity(metric, labels, limits, label):
    p = best_presentation((12436, 12437, 12437, 12439))
    before = p.values.copy()
    plot, canvas = make_plot(p, metric)
    assert list(plot.axes) == list(SIDES)
    assert [plot.labels[side][0].get_text() for side in SIDES] == labels
    assert [ax.get_title() for ax in plot.axes.values()] == [side.title() for side in SIDES]
    assert (plot.colour_map.norm.vmin, plot.colour_map.norm.vmax) == limits
    assert all(image.norm is plot.colour_map.norm for image in plot.images.values())
    assert plot.colourbar.ax.get_ylabel() == label and not plot.colourbar.ax.get_navigate()
    assert np.ma.getmaskarray(plot.images["top"].get_array()).all()
    assert not np.ma.getmaskarray(plot.images["bottom"].get_array()).any()
    assert plot.axes["left"].get_ylim() == (.5, -.5)
    assert [tick.get_text() for tick in plot.axes["left"].get_xticklabels()] == ["C1"]
    assert [tick.get_text() for tick in plot.axes["left"].get_yticklabels()] == ["R1"]
    renderer = canvas.get_renderer()
    for text in [plot.colourbar.ax.yaxis.label, *plot.colourbar.ax.get_yticklabels()]:
        assert text.get_window_extent(renderer).x1 < plot.figure.bbox.x1
    live = np.asarray(canvas.buffer_rgba()).copy()
    export = BytesIO()
    plot.figure.savefig(export, format="png", dpi=100)
    np.testing.assert_array_equal(live, np.array(Image.open(export)))
    np.testing.assert_array_equal(p.values, before)


@pytest.mark.parametrize("metric", ["mtf", "z"])
def test_selection_and_slice_independent_cache_refreshes_frequency_and_clear(metric):
    p = field_presentation()
    plot, canvas = make_plot(p, metric)
    images = dict(plot.images)
    p.select(())
    plot.axes["left"].set_xlim(.5, 2.5)
    assert not plot.render(p) and plot.images == images
    assert plot.axes["left"].get_xlim() == (.5, 2.5)
    p.set_frequency(800)
    assert plot.render(p) and plot.images != images
    assert "800 lp/mm" in plot.figure._suptitle.get_text()
    p.set_frequency(100000)
    assert plot.render(p)
    assert all(label.get_text() == "—" for labels in plot.labels.values() for label in labels)
    assert not plot.colourbar.ax.get_visible()
    p.set_result(None)
    assert plot.render(p) and not plot.images and not plot.labels
    assert not plot.colourbar.ax.get_visible()
    canvas.draw()
    p.set_result(best_presentation().result)
    assert plot.render(p)
    assert all(image.get_array().shape == (1, 1) for image in plot.images.values())


@pytest.mark.parametrize("positions", [(10, None, 8, 9), (10, np.nan, 8, 9), (None,)])
def test_best_z_explicitly_labels_slice_indices_when_any_z_is_unusable(positions):
    p = best_presentation(positions)
    plot, _canvas = make_plot(p, "z")
    index = p.best_slice("R1C1:left")
    assert plot.labels["left"][0].get_text() == str(index)
    assert plot.colourbar.ax.get_ylabel() == "Best slice index"
    view = MtfBestView.__new__(MtfBestView)
    view.metric = "z"
    assert "Z incomplete" in view._summary(p)
    assert "Best slice index" in plot.figure._suptitle.get_text()
    ticks = plot.colourbar.get_ticks()
    assert np.array_equal(ticks, np.round(ticks))


@pytest.mark.parametrize("positions", [(12436,), (5, 5, 5, 5)])
def test_constant_position_uses_one_tick_and_scale_recovers(positions):
    plot, canvas = make_plot(best_presentation(positions), "z")
    assert plot.colourbar.get_ticks().tolist() == [positions[0]]
    plot.render(best_presentation())
    canvas.draw()
    assert len(plot.colourbar.get_ticks()) > 1
    assert (plot.colourbar.norm.vmin, plot.colourbar.norm.vmax) == (8, 10)


def test_mtf_scale_keeps_negative_and_above_one_values_and_constant_zero():
    p = best_presentation()
    p.peaks = peak_mtf(np.array([[-.2, 1.4, np.nan, 0.]]))
    plot, _canvas = make_plot(p)
    assert (plot.colourbar.norm.vmin, plot.colourbar.norm.vmax) == (-.2, 1.4)
    assert plot.labels["left"][0].get_text() == "-0.200"
    assert plot.labels["right"][0].get_text() == "1.400"
    p.peaks = peak_mtf(np.zeros((1, 4)))
    plot.render(p)
    assert plot.colourbar.get_ticks().tolist() == [0]
    assert all(label.get_text() == "0.000" for labels in plot.labels.values() for label in labels)


@pytest.mark.parametrize("metric", ["mtf", "z"])
def test_cell_picking_retains_original_slice_and_ignores_missing_toolbar_and_drags(metric):
    p = best_presentation()
    calls, toolbar = [], SimpleNamespace(mode="")
    plot, _canvas = make_plot(p, metric, calls=calls, active=lambda: bool(toolbar.mode))
    selected = p.selected.copy()

    def event(side, **changes):
        return SimpleNamespace(**(dict(button=1, inaxes=plot.axes[side], x=100, y=100,
                                       xdata=0, ydata=0) | changes))

    for side in SIDES:
        plot._on_press(event(side))
        plot._on_release(event(side))
    assert calls == [1, 2, 0] and p.selected == selected
    toolbar.mode = "pan/zoom"
    plot._on_press(event("left"))
    plot._on_release(event("left"))
    toolbar.mode = ""
    for changes in ({"x": 110}, {"inaxes": None}, {"button": 3}, {"xdata": -.6}):
        plot._on_press(event("left"))
        plot._on_release(event("left", **changes))
    assert calls == [1, 2, 0]
    assert "MTF 0.8" in plot._coordinate_text(plot.axes["left"], 0, 0)
    assert "Z 8 µm" in plot._coordinate_text(plot.axes["left"], 0, 0)
    assert "Slice 1" in plot._coordinate_text(plot.axes["left"], 0, 0)
    p.set_result(None)
    plot.render(p)
    plot._on_press(event("left"))
    plot._on_release(event("left"))
    assert calls == [1, 2, 0]


def test_cell_boundaries_use_rows_down_columns_right_without_wrapping():
    plot, _canvas = make_plot(field_presentation())
    ax = plot.axes["bottom"]
    assert plot.region_at(ax, -.5, -.5) == "R1C1:bottom"
    assert plot.region_at(ax, 2.49, 1.49) == "R2C3:bottom"
    assert plot.region_at(ax, .5, .5) == "R2C2:bottom"
    for x, y in ((2.5, 1), (2, 1.5), (-.51, 0), (np.nan, 0), (None, 0)):
        assert plot.region_at(ax, x, y) is None


def test_zoom_makes_dense_grid_numbers_readable():
    plot, canvas = make_plot(field_presentation(20, 20), size=(6.4, 3.2))
    label = plot.labels["left"][0]
    before = label.get_fontsize()
    plot.axes["left"].set_xlim(-.5, 2.5)
    plot.axes["left"].set_ylim(2.5, -.5)
    canvas.draw()
    assert label.get_fontsize() > before
    assert label.get_fontsize() >= 8


@pytest.mark.parametrize("metric", ["mtf", "z"])
@pytest.mark.parametrize("size", [(10, 5.5), (6.2, 2.5)])
def test_default_field_layout_keeps_titles_ticks_and_colour_scale_visible_after_resize(metric, size):
    p = field_presentation(5, 7)
    p.set_result(replace(p.result, slice_metadata=tuple(
        {"z_position_um": value} for value in (12454, 12455, 12456))))
    plot, canvas = make_plot(p, metric)
    plot.figure.set_size_inches(*size)
    canvas.callbacks.process("resize_event", ResizeEvent("resize_event", canvas))
    canvas.draw()
    renderer = canvas.get_renderer()
    main_title = plot.title.get_window_extent(renderer)
    for ax in plot.axes.values():
        assert not ax.title.get_window_extent(renderer).overlaps(main_title)
        for label in [ax.title, *ax.get_xticklabels(), *ax.get_yticklabels()]:
            box = label.get_window_extent(renderer)
            assert box.x0 >= 0 and box.x1 <= plot.figure.bbox.x1
            assert box.y0 >= 0 and box.y1 <= plot.figure.bbox.y1
    for label in [plot.colourbar.ax.yaxis.label, *plot.colourbar.ax.get_yticklabels()]:
        assert label.get_window_extent(renderer).x1 <= plot.figure.bbox.x1


def test_toolbar_history_cannot_restore_old_result_scale_or_grid():
    p = field_presentation()
    view = MtfBestView.__new__(MtfBestView)
    view.metric = "z"
    figure = Figure(figsize=(8, 5))
    view.canvas = FigureCanvasAgg(figure)
    view.plot = MtfBestPlot(figure, "z", lambda _index: None)
    view.toolbar = NavigationToolbar2(view.canvas)
    view.canvas.mpl_connect("resize_event", view._reset_navigation)
    view.results = SimpleNamespace(presentation=p)
    view.summary = Value()
    view.refresh()
    view.toolbar.push_current()
    view.plot.axes["left"].set_xlim(.5, 2.5)
    view.toolbar.push_current()
    p.set_result(best_presentation((101, 102, 103, 104)).result)
    view.refresh()
    view.toolbar.home()
    assert (view.plot.colourbar.norm.vmin, view.plot.colourbar.norm.vmax) == (101, 103)
    assert view.plot.axes["left"].get_xlim() == (-.5, .5)
    view.toolbar.push_current()
    figure.set_size_inches(6.2, 2.5)
    view.canvas.callbacks.process("resize_event", ResizeEvent("resize_event", view.canvas))
    positions = [ax.get_position().bounds for ax in figure.axes]
    view.toolbar.home()
    assert [ax.get_position().bounds for ax in figure.axes] == positions
