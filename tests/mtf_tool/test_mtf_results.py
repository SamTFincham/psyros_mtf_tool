"""Headless UI lifecycle checks with real worker jobs and deferred callbacks."""

from threading import Event

import pytest

from support.mtf_analysis import AnalysisJob
from support.mtf_results_gui import MtfResultsView
from support.mtf_presentation import MtfPresentation
from test_mtf_analysis import constant_curve, snapshot
from test_mtf_mask_view import Value, view  # noqa: F401
from test_folder_import_app import explorer  # noqa: F401
from test_slice_folder import write_commissioning_scan


class Widget:
    def __init__(self):
        self.options = {}
        self.rows = {}

    def configure(self, **options):
        self.options.update(options)

    def heading(self, column, **options):
        self.options[column] = options

    def get_children(self):
        return tuple(self.rows)

    def delete(self, *rows):
        for row in rows:
            del self.rows[row]

    def insert(self, _parent, _position, *, iid, values):
        self.rows[iid] = values


@pytest.fixture
def results_view(monkeypatch):
    v = MtfResultsView.__new__(MtfResultsView)
    data, _, _ = snapshot()
    v.get_input = lambda: data
    v.frequency_var, v.index_var, v.message = Value("1000"), Value("0"), Value()
    v.frequency_lpmm = 1000.
    v.presentation = MtfPresentation()
    v.on_change = None
    v.tree, v.progress, v.calculate_button, v.cancel_button = (Widget() for _ in range(4))
    v.export_plots_button, v.export_csv_button = Widget(), Widget()
    v.export_job = v._export_after = None
    v.job = v.result = v._poll_after = None
    v._generation = v._job_generation = v._last_index = 0
    v._closed = False
    v.get_index = lambda: v._last_index
    v.callbacks = {}
    v.after = lambda _delay, callback: v.callbacks.setdefault("poll", callback) and "poll"
    v.after_cancel = lambda key: v.callbacks.pop(key)
    monkeypatch.setattr("support.mtf_results_gui.AnalysisJob",
                        lambda data: AnalysisJob(data, lambda _roi, *, edge_is_vertical: constant_curve()))
    return v


def finish(view):
    assert view.job.finished.wait(5)
    view.callbacks.pop("poll")()


def test_calculation_navigation_frequency_reuses_curves_and_invalid_input_retains_heading(results_view):
    v = results_view
    v.calculate()
    assert v.calculate_button.options["state"] == "disabled"
    finish(v)
    assert v.result is not None and len(v.tree.rows) == 16
    assert v.tree.rows["R1C1:left"][1] == "0.88000"
    assert "Completed 48 regions" in v.message.get()
    result = v.result
    v.frequency_var.set("2000")
    assert v.apply_frequency()
    assert v.result is result and v.job is None
    assert v.tree.rows["R1C1:left"][1] == "0.76000"
    v.show_slice(2)
    assert v._last_index == 2 and len(v.tree.rows) == 16
    v.frequency_var.set("nan")
    assert not v.apply_frequency()
    assert v.frequency_lpmm == 2000
    assert v.tree.options["mtf"]["text"] == "MTF @ 2000 lp/mm"
    v.frequency_var.set("100000")
    assert v.apply_frequency()
    assert all(row[1] == "—" and "unavailable" in row[2] for row in v.tree.rows.values())


def test_source_or_mask_change_discards_even_already_finished_job(results_view):
    v = results_view
    v.calculate()
    assert v.job.finished.wait(5)
    v.invalidate("Source changed")
    finish(v)
    assert v.job is None and v.result is None
    assert not v.tree.rows and v.message.get() == "Source changed"


def test_completion_uses_selected_source_slice_not_an_unsubmitted_entry(results_view):
    v = results_view
    v.get_index = lambda: 2
    v.calculate()
    v.index_var.set("1")  # Text being edited; the application is still on slice 2.
    finish(v)
    assert v._last_index == 2


def test_rapid_steps_use_current_selection_before_deferred_table_refresh(results_view):
    v = results_view
    selected = [0]
    v.get_index = lambda: selected[0]
    v.on_index = lambda index: selected.__setitem__(0, index)
    for _ in range(3):
        v._step(1)
    assert selected[0] == 3


@pytest.mark.parametrize("action", ["cancel", "invalidate", "close"])
def test_pending_job_cancellation_never_delivers_results_or_calls_closed_ui(results_view, monkeypatch, action):
    v = results_view
    entered, release = Event(), Event()

    def controlled(_roi, *, edge_is_vertical):
        entered.set()
        assert release.wait(5)
        return constant_curve()

    monkeypatch.setattr("support.mtf_results_gui.AnalysisJob", lambda data: AnalysisJob(data, controlled))
    v.calculate()
    job = v.job
    try:
        assert entered.wait(3)
        getattr(v, action)()
        v.calculate()  # Cannot start a concurrent job, or restart a closed view.
        assert v.job is job
    finally:
        release.set()
        assert job.finished.wait(5)
    if action == "close":
        assert not v.callbacks
    else:
        finish(v)
        assert v.calculate_button.options["state"] == "normal"
    assert v.result is None and not v.tree.rows


def test_mask_changes_notify_but_slice_navigation_and_labels_do_not(view):
    calls = []
    view.on_change = lambda: calls.append(view.mask_state.settings)
    view.apply()
    view.index_var.set("1")
    view.show_slice(view.image_artist.source, "stack-a")
    view.labels_visible.set(False)
    view._render()
    assert not calls
    view.nudge(1, 0)
    assert len(calls) == 1
    assert calls[0].x == 101
    view.fields["angle_deg"].set("10")
    view.apply()
    assert calls[-1].angle_deg == 10


def test_successful_reload_and_clear_invalidate_results_but_failed_import_does_not(explorer, tmp_path):
    from types import SimpleNamespace
    calls = []
    explorer.mtf_results_view = SimpleNamespace(invalidate=lambda reason: calls.append(reason))
    folder, _ = write_commissioning_scan(tmp_path)
    assert explorer._import_stack_from_path(str(folder), source_kind="slice_folder")
    assert len(calls) == 1
    explorer._set_stack_index(2)
    assert len(calls) == 1
    assert not explorer._import_stack_from_path(str(tmp_path / "missing.tif"))
    assert len(calls) == 1
    assert explorer._import_stack_from_path(str(folder), source_kind="slice_folder")
    assert len(calls) == 2
    explorer.clear_display()
    assert len(calls) == 3
