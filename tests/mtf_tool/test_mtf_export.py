"""Export coverage, numerical fidelity, source identity and UI lifecycle."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from support.mtf import MtfCurve, MtfQuality
from support.mtf_analysis import AnalysisResult, RegionResult
from support.mtf_export import ExportSnapshot, MtfExport, square_figure
from support.mtf_mask import MaskSettings
from support.mtf_presentation import MtfPresentation
from test_mtf_results import results_view, finish  # noqa: F401


@pytest.fixture
def presentation():
    slices = []
    records = []
    for index, z in enumerate((12., 10., 10.)):
        records.append({"source_file_path": f'C:/data/target,{index}.tif',
                        "source_file_name": f'µm "target"\n{index}.tif',
                        "source_page_index": index, "z_position_um": z})
        rows = []
        for square in (1, 2):
            for side in ("left", "right", "top", "bottom"):
                frequencies = np.array([0., .1, .2, .3])
                values = np.array([1., .8 - index * .1, .5, np.nan])
                if square == 1 and side == "top":
                    values[1:3] = 1.3, 1.2  # Never truncate responses above 1.
                if square == 1 and side == "bottom":
                    values[:3] = 0  # A real zero is distinct from missing data.
                frequencies.setflags(write=False)
                values.setflags(write=False)
                curve, error = MtfCurve(frequencies, values, MtfQuality()), ""
                if (square == 1 and side == "left" and index == 1) or (square == 2 and side == "right"):
                    curve, error = None, 'Cannot fit edge, "flat"\nregion'
                rows.append(RegionResult(index, f"R1C{square}:{side}", (10, 20, 30, 40), curve, error))
        slices.append(tuple(rows))
    p = MtfPresentation()
    p.set_result(AnalysisResult("synthetic", tuple(records), MaskSettings(.12, 1, 2, 12, 20), tuple(slices)))
    return p


def complete(job):
    while job.state == "running":
        job.step()
    assert job.state == "complete", job.error
    assert job.completed == job.total


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_csv_contains_all_scores_curves_metadata_and_unrounded_calibration(presentation, tmp_path):
    p = presentation
    p.select(())
    job = MtfExport(tmp_path, p, "csv")
    complete(job)
    scores = read_csv(job.folder / "mtf_scores.csv")
    curves = read_csv(job.folder / "mtf_curves.csv")
    assert len(scores) == 24
    assert len(curves) == (24 - 4) * 4
    assert [int(row["slice_index"]) for row in scores] == [0] * 8 + [1] * 8 + [2] * 8
    for index, row in enumerate(scores):
        source_index, column = divmod(index, 8)
        assert row["region_id"] == p.edge_ids[column]
        expected = p.values[source_index, column]
        if np.isfinite(expected):
            assert float(row["mtf"]) == expected
            assert row["status"] == "calculated" and row["error"] == ""
        else:
            assert row["mtf"] == "" and row["status"] == "calculation_failed"
            assert row["error"] == 'Cannot fit edge, "flat"\nregion'
        assert float(row["sampling_um_per_pixel"]) == .12
        assert float(row["requested_frequency_lpmm"]) == 1000
        assert float(row["requested_frequency_cpp"]) == pytest.approx(.12)
        assert [int(row[f"crop_{key}_px"]) for key in ("x0", "y0", "x1", "y1")] == [10, 20, 30, 40]
        assert row["source_file_name"] == p.result.slice_metadata[source_index]["source_file_name"]
        assert row["source_page_index"] == str(source_index)
        assert float(row["z_um"]) == [12, 10, 10][source_index]
        assert row["mask_rows"] == "1" and row["mask_columns"] == "2"
    assert float(scores[0]["mtf"]) == pytest.approx(.74)
    assert float(scores[2]["mtf"]) == pytest.approx(1.28)
    assert scores[3]["mtf"] == "0.0"
    assert [row["slice_index"] for row in scores if row["region_id"] == "R1C1:top"
            and row["is_best_slice"] == "1"] == ["0"]  # Original order wins a tie.
    assert all(row["is_best_slice"] == "0" for row in scores if row["region_id"] == "R1C2:right")
    for row in curves:
        result = p.result.slices[int(row["slice_index"])][p.edge_ids.index(row["region_id"])]
        k = int(row["sample_index"])
        assert float(row["frequency_cpp"]) == result.curve.frequency_cpp[k]
        assert float(row["frequency_lpmm"]) == pytest.approx(result.curve.frequency_cpp[k] * 1000 / .12)
        assert row["mtf"] == (str(result.curve.mtf[k]) if np.isfinite(result.curve.mtf[k]) else "")
    assert (job.folder / "export_status.txt").read_text().startswith("COMPLETE")


def test_snapshot_survives_frequency_selection_and_result_changes(presentation, tmp_path):
    retained, values = presentation.result, presentation.values.copy()
    job = MtfExport(tmp_path, presentation, "csv")
    presentation.set_frequency(2000)
    presentation.select(())
    presentation.set_result(None)
    complete(job)
    assert job.snapshot.result is retained
    np.testing.assert_equal(job.snapshot.values, values)
    assert {row["requested_frequency_lpmm"] for row in read_csv(job.folder / "mtf_scores.csv")} == {"1000.0"}


@pytest.mark.parametrize("positions, label, order", [
    ((12, 10, 10), "Z position (µm)", [1, 2, 0]),
    ((12, None, 10), "Slice index", [0, 1, 2]),
    ((12, float("nan"), 10), "Slice index", [0, 1, 2]),
])
def test_plot_axis_order_four_curves_and_missing_gaps(presentation, positions, label, order):
    records = tuple({"z_position_um": value} for value in positions)
    presentation.set_result(replace(presentation.result, slice_metadata=records))
    snapshot = ExportSnapshot.capture(presentation)
    square, columns = snapshot.squares()[0]
    figure = square_figure(snapshot, square, columns)
    try:
        ax = figure.axes[0]
        assert ax.get_xlabel() == label
        assert [line.get_label() for line in ax.lines] == ["top", "bottom", "left", "right"]
        assert "R1C1" in ax.get_title() and "1000 lp/mm" in ax.get_title()
        for line in ax.lines:
            column = columns[line.get_label()]
            np.testing.assert_equal(line.get_xdata(), snapshot.axis.values[order])
            np.testing.assert_equal(line.get_ydata(), snapshot.values[order, column])
        assert ax.get_ylim()[1] > 1.28
        assert np.isnan(ax.lines[2].get_ydata()[order.index(1)])
    finally:
        figure.clear()


def test_pngs_cover_unselected_squares_and_do_not_change_live_plot_selection(presentation, tmp_path):
    presentation.select(["R1C1:left"])
    job = MtfExport(tmp_path, presentation, "plots")
    complete(job)
    assert {p.name for p in job.files} == {"R1C1.png", "R1C2.png"}
    for path in job.files:
        with Image.open(path) as image:
            assert image.format == "PNG" and image.size == (1280, 800)
            image.load()
    assert presentation.selected == {"R1C1:left"}


def test_unavailable_frequency_exports_blanks_and_explicit_empty_plot(presentation, tmp_path):
    presentation.set_frequency(100000)
    job = MtfExport(tmp_path, presentation, "csv")
    complete(job)
    rows = read_csv(job.folder / "mtf_scores.csv")
    assert all(row["mtf"] == "" and row["is_best_slice"] == "0" for row in rows)
    assert {row["status"] for row in rows} == {"calculation_failed", "frequency_unavailable"}
    figure = square_figure(job.snapshot, *job.snapshot.squares()[0])
    assert any("No MTF values" in text.get_text() for text in figure.axes[0].texts)
    figure.clear()


def test_new_folders_and_exclusive_file_creation_preserve_existing_outputs(presentation, tmp_path):
    first = MtfExport(tmp_path, presentation, "csv")
    complete(first)
    before = {path: path.read_bytes() for path in first.folder.iterdir()}
    second = MtfExport(tmp_path, presentation, "csv")
    complete(second)
    assert second.folder != first.folder
    assert all(path.read_bytes() == content for path, content in before.items())
    blocked = MtfExport(tmp_path, presentation, "plots")
    destination = blocked.folder / "R1C1.png"
    destination.write_bytes(b"already present")
    blocked.step()
    assert blocked.state == "failed" and destination.read_bytes() == b"already present"
    assert "INCOMPLETE" in (blocked.folder / "export_status.txt").read_text()


def test_write_failure_keeps_partial_data_and_closes_streams(presentation, tmp_path, monkeypatch):
    original = ExportSnapshot.curve_rows
    def interrupted(snapshot):
        yield next(original(snapshot))
        raise OSError("simulated disk failure")
    monkeypatch.setattr(ExportSnapshot, "curve_rows", interrupted)
    job = MtfExport(tmp_path, presentation, "csv")
    while job.state == "running":
        job.step()
    assert job.state == "failed" and "disk failure" in job.error
    assert len(read_csv(job.folder / "mtf_scores.csv")) == 24
    assert len(read_csv(job.folder / "mtf_curves.csv")) == 1
    assert "INCOMPLETE" in (job.folder / "export_status.txt").read_text()


def test_cancellation_releases_open_streams_after_bounded_work(presentation, tmp_path, monkeypatch):
    original = ExportSnapshot.curve_rows
    monkeypatch.setattr(ExportSnapshot, "curve_rows", lambda snapshot:
                        (row for _ in range(100) for row in original(snapshot)))
    streams = []
    original_open = Path.open
    def track_open(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        streams.append(stream)
        return stream
    monkeypatch.setattr(Path, "open", track_open)
    job = MtfExport(tmp_path, presentation, "csv")
    job.step()  # Score file.
    job.step()  # First 512 curve rows, with stream still open.
    assert job.completed == 24 + 512 and any(not s.closed for s in streams)
    job.cancel()
    assert job.state == "cancelled" and all(s.closed for s in streams)
    assert "INCOMPLETE" in (job.folder / "export_status.txt").read_text()


def test_csv_quotes_text_and_preserves_negative_numeric_z(presentation, tmp_path):
    records = tuple({"source_file_name": '=HYPERLINK("example")', "z_position_um": -2.5}
                    for _ in range(3))
    presentation.set_result(replace(presentation.result, slice_metadata=records))
    job = MtfExport(tmp_path, presentation, "csv")
    complete(job)
    row = read_csv(job.folder / "mtf_scores.csv")[0]
    assert row["source_file_name"].startswith("'=")
    assert float(row["z_um"]) == -2.5 and row["source_page_index"] == ""


def test_status_publish_failure_never_reports_a_complete_batch(presentation, tmp_path, monkeypatch):
    job = MtfExport(tmp_path, presentation, "csv")
    marker = job.folder / "export_status.txt"
    before = marker.read_bytes()
    def unavailable(*args, **kwargs):
        raise PermissionError("status file unavailable")
    monkeypatch.setattr(Path, "replace", unavailable)
    while job.state == "running":
        job.step()
    assert job.state == "failed" and "status file unavailable" in job.error
    assert marker.read_bytes() == before and before.startswith(b"INCOMPLETE")


def finish_export(view):
    while view.export_job is not None:
        view.callbacks.pop("poll")()


def test_export_buttons_follow_result_lifecycle_and_apply_pending_frequency(results_view, tmp_path, monkeypatch):
    view = results_view
    view._update_export_buttons()
    assert view.export_csv_button.options["state"] == "disabled"
    view.calculate()
    finish(view)
    assert view.export_csv_button.options["state"] == "normal"
    monkeypatch.setattr("support.mtf_results_gui.filedialog.askdirectory", lambda **kw: str(tmp_path))
    view.frequency_var.set("2000")
    view.export("csv")
    job = view.export_job
    assert job.snapshot.frequency_lpmm == 2000
    assert view.export_csv_button.options["state"] == "disabled"
    view.calculate()
    view.export("plots")
    assert view.job is None and view.export_job is job
    finish_export(view)
    assert job.state == "complete" and "Exported 2 files" in view.message.get()
    assert view.export_csv_button.options["state"] == "normal"
    view.invalidate()
    assert view.export_csv_button.options["state"] == "disabled"


@pytest.mark.parametrize("action", ["cancel", "invalidate", "close"])
def test_ui_export_cancellation_and_shutdown_leave_no_callbacks(results_view, tmp_path, monkeypatch, action):
    view = results_view
    view.calculate()
    finish(view)
    monkeypatch.setattr("support.mtf_results_gui.filedialog.askdirectory", lambda **kw: str(tmp_path))
    view.export("csv")
    job = view.export_job
    getattr(view, action)()
    assert view.export_job is None and not view.callbacks and job.state == "cancelled"
    if action == "cancel":
        assert view.result is not None and "Incomplete files" in view.message.get()


def test_dialog_cancellation_bad_frequency_stale_results_and_write_error(results_view, tmp_path, monkeypatch):
    view = results_view
    view.calculate()
    finish(view)
    monkeypatch.setattr("support.mtf_results_gui.filedialog.askdirectory", lambda **kw: "")
    view.export("csv")
    assert view.export_job is None and not list(tmp_path.iterdir())
    view.frequency_var.set("nan")
    monkeypatch.setattr("support.mtf_results_gui.filedialog.askdirectory", lambda **kw: pytest.fail("invalid frequency"))
    view.export("csv")
    assert view.export_job is None
    view.frequency_var.set("1000")
    protected = tmp_path / "source.tif"
    protected.write_bytes(b"source")
    monkeypatch.setattr("support.mtf_results_gui.filedialog.askdirectory", lambda **kw: str(protected))
    view.export("csv")
    assert "Could not start export" in view.message.get() and protected.read_bytes() == b"source"
    def stale(**kw):
        view.invalidate()
        return str(tmp_path)
    monkeypatch.setattr("support.mtf_results_gui.filedialog.askdirectory", stale)
    view.export("csv")
    assert view.export_job is None and list(tmp_path.iterdir()) == [protected]
