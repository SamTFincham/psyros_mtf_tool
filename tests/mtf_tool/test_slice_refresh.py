"""Rapid navigation must render the latest slice once, only in the visible tab."""

from types import SimpleNamespace

import numpy as np
import pytest

from app import MtfToolApp
from test_display_behavior import FakeStringVar


class IdleQueue:
    def __init__(self):
        self.callbacks = []
    def after_idle(self, callback):
        self.callbacks.append(callback)
        return len(self.callbacks)
    def flush(self):
        pending, self.callbacks = self.callbacks, []
        for callback in pending:
            callback()


@pytest.fixture
def app_view():
    app = MtfToolApp.__new__(MtfToolApp)
    app.root = IdleQueue()
    selected = ['mask']
    app.notebook = SimpleNamespace(select=lambda: selected[0])
    app.stack_tab, app.mtf_mask_view, app.details_tab = 'stack', 'mask', 'details'
    app._dirty_slice_tabs, app._slice_refresh_id = set(), None
    app.stack_images = [np.zeros((4, 4), np.uint8) for _ in range(3)]
    app.stack_index, app.slice_metadata = 0, ()
    app.stack_index_var, app.stack_total_var, app.slice_details_var = (FakeStringVar() for _ in range(3))
    calls = []
    app._draw_stack_slice = lambda: calls.append(('stack', app.stack_index))
    app._update_mtf_mask_view = lambda: calls.append(('mask', app.stack_index))
    app._draw_details_tab = lambda: calls.append(('details', app.stack_index))
    return app, selected, calls


def test_rapid_navigation_coalesces_and_hidden_tabs_refresh_on_open(app_view):
    app, selected, calls = app_view
    app._update_stack_view()
    for index in (1, 2, 1, 2):
        app._set_stack_index(index)
    assert len(app.root.callbacks) == 1
    assert app.stack_index_var.get() == '2'
    assert not calls
    app.root.flush()
    assert calls == [('mask', 2)]
    for tab in ('stack', 'details', 'mask'):
        selected[0] = tab
        app._queue_slice_refresh()
        app.root.flush()
    assert calls == [('mask', 2), ('stack', 2), ('details', 2)]


def test_redundant_clamped_index_does_not_redraw_and_restores_index_field(app_view):
    app, _, calls = app_view
    app._set_stack_index(2)
    app.root.flush()
    app.stack_index_var.set('999')
    app._set_stack_index(999)
    assert app.stack_index_var.get() == '2'
    assert not app.root.callbacks
    assert calls == [('mask', 2)]


def test_clear_before_pending_refresh_displays_empty_state(app_view):
    app, _, calls = app_view
    app._set_stack_index(2)
    app.stack_images, app.stack_index = [], 0
    app._update_stack_view()
    app.root.flush()
    assert calls == [('mask', 0)]
    assert app.stack_total_var.get() == '0'
    assert app.slice_details_var.get() == 'No slice loaded.'


def test_mtf_images_and_plot_only_refresh_when_visible_using_latest_shared_state(app_view):
    app, selected, calls = app_view
    app.mtf_results_view, app.mtf_image_view = 'mtf', 'mtf_image'
    app.mtf_best_view = 'mtf_best'
    app.mtf_best_z_view = 'mtf_best_z'
    app._update_mtf_results_view = lambda: calls.append(('mtf', app.stack_index))
    app._update_mtf_image_view = lambda: calls.append(('mtf_image', app.stack_index))
    app._update_mtf_best_view = lambda: calls.append(('mtf_best', app.stack_index))
    app._update_mtf_best_z_view = lambda: calls.append(('mtf_best_z', app.stack_index))
    app._set_stack_index(1)
    app._set_stack_index(2)
    app._mtf_presentation_changed()
    app.root.flush()
    assert calls == [('mask', 2)]
    for tab in ('mtf_image', 'mtf', 'mtf_best', 'mtf_best_z', 'mtf_image'):
        selected[0] = tab
        app._queue_slice_refresh()
        app.root.flush()
    assert calls == [('mask', 2), ('mtf_image', 2), ('mtf', 2), ('mtf_best', 2), ('mtf_best_z', 2)]
    app._mtf_presentation_changed()
    app._mtf_presentation_changed()
    app.root.flush()
    assert calls[-1] == ('mtf_image', 2) and len(calls) == 6
    assert {'mtf', 'mtf_best', 'mtf_best_z'} <= app._dirty_slice_tabs
    selected[0] = 'mtf_best'
    app._set_stack_index(1)
    app._set_stack_index(0)
    app._queue_slice_refresh()
    app.root.flush()
    assert calls[-1] == ('mtf_best', 0) and len(calls) == 7
    # Slice changes cannot alter a whole-stack peak map.
    app._set_stack_index(2)
    app.root.flush()
    assert len(calls) == 7
    selected[0] = 'mtf_best_z'
    app._queue_slice_refresh()
    app.root.flush()
    assert calls[-1] == ('mtf_best_z', 2) and len(calls) == 8


def test_best_tabs_refresh_from_results_without_loading_an_image(app_view):
    app, _selected, calls = app_view
    app.mtf_best_view = SimpleNamespace(refresh=lambda: calls.append('mtf'))
    app.mtf_best_z_view = SimpleNamespace(refresh=lambda: calls.append('z'))
    app.stack_images = []
    app._update_mtf_best_view()
    app._update_mtf_best_z_view()
    assert calls == ['mtf', 'z']
