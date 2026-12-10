"""Explicit desktop check for MTF plots, annotations, peak grids and shared controls.

Run with python -m tests.mtf_tool.smoke_mtf_plots --out PATH [--hold SECONDS].
All source images are synthetic; the saved startup settings are only read.
"""

import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import time
import tkinter as tk
from unittest.mock import patch

import cv2
from matplotlib.backend_bases import MouseEvent
import numpy as np
from psyros_algorithms.image_io import save_tiff_image, save_tiff_stack

from app import MTF_CONFIG_DIR, MtfToolApp
from support.mtf import calculate_mtf
from support.mtf_mask_config import DEFAULT_MASK_FILE
from tests.mtf_tool.smoke_mtf_mask import fixture_images
from tests.mtf_tool.smoke_stack_navigation import _assert_fully_visible


def main(out, hold=0):
    out.mkdir(parents=True, exist_ok=True)
    image = fixture_images()[0]
    images = [cv2.GaussianBlur(image, (0, 0), sigma) for sigma in (.6, .8, 1., 1.8)]
    file_path, folder = out / "blur_stack.tiff", out / "stack"
    folder.mkdir(exist_ok=True)
    save_tiff_stack(images, file_path)
    positions = [10, 8, 8, 9]
    for index, (frame, z) in enumerate(zip(images, positions)):
        save_tiff_image(frame, folder / f"frame_{index:03d}_z_{z}_um.tiff")
    protected = [file_path, *folder.glob("*.tiff"), MTF_CONFIG_DIR / DEFAULT_MASK_FILE]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    report = {"calculator_module": calculate_mtf.__module__, "imports": [], "sizes": [], "callbacks": []}
    app = MtfToolApp()
    app.root.withdraw()
    app.root.attributes("-alpha", 0)
    app.root.title("MTF Tool - MTF plotting check")
    app.root.report_callback_exception = lambda kind, error, tb: report["callbacks"].append(str(error))
    mask, results, view = app.mtf_mask_view, app.mtf_results_view, app.mtf_image_view
    best = app.mtf_best_view
    best_z = app.mtf_best_z_view

    def pump():
        app.root.update()
        assert not report["callbacks"], report["callbacks"]

    def calculate():
        mask.calculate_button.invoke()
        assert results.job is not None, results.message.get()
        assert results.job.calculator is calculate_mtf
        deadline = time.monotonic() + 20
        while results.job is not None:
            pump()
            assert time.monotonic() < deadline
            time.sleep(.005)
        pump()
        assert results.result is not None, results.message.get()
        return results.presentation

    def click(canvas, ax, point):
        xy = ax.transData.transform(point)
        for kind in ("button_press_event", "button_release_event"):
            canvas.callbacks.process(kind, MouseEvent(kind, canvas, *xy, button=1))
        pump()

    def export(button):
        with patch("support.mtf_results_gui.filedialog.askdirectory", return_value=str(out)):
            button.invoke()
        job = results.export_job
        assert job is not None, results.message.get()
        assert results.calculate_button.instate(["disabled"])
        assert results.export_csv_button.instate(["disabled"])
        heartbeats = []
        def heartbeat():
            heartbeats.append(time.monotonic())
            if results.export_job is not None:
                app.root.after(1, heartbeat)
        app.root.after(1, heartbeat)
        deadline = time.monotonic() + 30
        while results.export_job is not None:
            pump()
            assert time.monotonic() < deadline, "Export timed out"
            time.sleep(.002)
        assert job.state == "complete", results.message.get()
        assert heartbeats, "UI callbacks were blocked throughout export"
        assert results.export_csv_button.instate(["!disabled"])
        assert results.calculate_button.instate(["!disabled"])
        return job

    try:
        app.root.geometry("1000x750")
        app.root.deiconify()
        for source, kind in ((file_path, "file"), (folder, "slice_folder")):
            assert app._import_stack_from_path(str(source), source_kind=kind)
            app.notebook.select(mask)
            pump()
            mask._editing = True
            for key, value in dict(sampling_um=.12, rows=2, columns=2, side_um=9.6,
                                   pitch_um=15.6, angle_deg=5, coverage=70,
                                   region_width_px=24, x=110, y=110).items():
                mask.fields[key].set(str(value))
            mask._editing = False
            mask.generate_button.invoke()
            source_bytes = [frame.tobytes() for frame in app.stack_images]
            metadata = deepcopy(app.slice_metadata)
            p = calculate()
            assert len(results.plot.lines) == 4
            assert results.plot_ax.get_xlabel() == ("Slice index" if kind == "file" else "Z position (µm)")
            assert len(p.edge_ids) == 16 and p.values.shape == (4, 16)
            if kind == "slice_folder":
                assert p.axis.values.tolist() == positions
                assert p.axis.order.tolist() == [1, 2, 3, 0]
            retained = results.result
            # Multi-select from the actual list and pick a measured point.
            results.edge_list.selection_clear(0, "end")
            for index in (0, 5, 12):
                results.edge_list.selection_set(index)
            results.edge_list.event_generate("<<ListboxSelect>>")
            pump()
            assert p.selected == {p.edge_ids[i] for i in (0, 5, 12)}
            assert len(results.plot.lines) == 3
            click(results.plot_canvas, results.plot_ax, (p.axis.values[2], p.values[2, 0]))
            assert app.stack_index == 2
            app.notebook.select(view)
            pump()
            assert view.image_artist.source is app.stack_images[2]
            assert view.overlay.labels[0].get_text() == f"{p.values[2, 0]:.3f}"
            assert len(view.overlay.labels) == 16
            # Select the original native-pixel region from its image annotation.
            row = p.result.slices[0][1]
            x0, y0, x1, y1 = row.bounds
            click(view.canvas, view.ax, ((x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2))
            assert p.edge_ids[1] in p.selected and len(p.selected) == 4
            selected = p.selected.copy()
            # Shared frequency updates both views without another calculation.
            view.frequency_entry.delete(0, "end")
            view.frequency_entry.insert(0, "2000")
            view.frequency_button.invoke()
            pump()
            assert p.frequency_lpmm == 2000 and results.result is retained and results.job is None
            assert view.overlay.labels[0].get_text() == f"{p.values[2, 0]:.3f}"
            assert p.selected == selected
            view.ax.set_xlim(40, 180)
            view.ax.set_ylim(190, 30)
            view._step(1)
            pump()
            assert app.stack_index == 3 and view.image_artist.source is app.stack_images[3]
            assert view.ax.get_xlim() == (40, 180) and view.ax.get_ylim() == (190, 30)
            assert view.overlay.labels[0].get_text() == f"{p.values[3, 0]:.3f}"
            view.image_artist.fit()
            view.canvas.draw()
            view.ax.figure.savefig(out / f"{kind}-mtf-image.png", dpi=140)
            # Both peak tabs cover every side/cell, with original-source navigation.
            expected_peaks = []
            for column in range(len(p.edge_ids)):
                candidates = [(float(p.values[i, column]), i) for i in range(4)
                              if p.eligible[i, column]]
                value, index = max(candidates, key=lambda pair: (pair[0], -pair[1]))
                expected_peaks.append(index)
                assert p.best_slice(p.edge_ids[column]) == index
            for tab in (best, best_z):
                app.notebook.select(tab)
                pump()
                assert len(tab.plot.images) == 4 and tab.plot.colourbar.ax.get_visible()
                assert sum(len(labels) for labels in tab.plot.labels.values()) == 16
                for column, identifier in enumerate(p.edge_ids):
                    square, side = identifier.split(":")
                    row, col = (int(value) - 1 for value in square[1:].split("C"))
                    index = expected_peaks[column]
                    expected = p.peaks.values[column] if tab is best else p.axis.values[index]
                    assert tab.plot.grids[side][row, col] == expected
                images_before = dict(tab.plot.images)
                tab.plot.axes["left"].set_xlim(-.5, .5)
                app._set_stack_index(2)
                pump()
                assert tab.plot.images == images_before
                assert tab.plot.axes["left"].get_xlim() == (-.5, .5)
                click(tab.canvas, tab.plot.axes["left"], (0, 0))
                assert app.stack_index == expected_peaks[0] and p.selected == selected
                assert f"Slice {expected_peaks[0]}" in app.slice_details_var.get()
            best.frequency_entry.delete(0, "end")
            best.frequency_entry.insert(0, "1000")
            best.frequency_button.invoke()
            pump()
            assert p.frequency_lpmm == 1000 and results.result is retained and results.job is None
            assert p.selected == selected and view.frequency_entry.get() == "1000"
            best_z.frequency_entry.delete(0, "end")
            best_z.frequency_entry.insert(0, "800")
            best_z.frequency_button.invoke()
            pump()
            assert p.frequency_lpmm == 800 and best.frequency_entry.get() == "800"
            assert results.result is retained and results.job is None
            results.frequency_var.set("1000")
            results.apply_frequency()
            for tab, name in ((best, "best-mtf"), (best_z, "best-z")):
                app.notebook.select(tab)
                pump()
                tab.canvas.draw()
                tab.plot.figure.savefig(out / f"{kind}-{name}.png", dpi=140)
            app._set_stack_index(3)
            pump()
            # Hidden image canvases do not render while navigating the graph.
            draws = []
            connection = view.canvas.mpl_connect("draw_event", lambda _event: draws.append(1))
            best_connection = best.canvas.mpl_connect("draw_event", lambda _event: draws.append(2))
            best_z_connection = best_z.canvas.mpl_connect("draw_event", lambda _event: draws.append(3))
            app.notebook.select(results)
            pump()
            draws.clear()
            results._step(-1)
            results._step(-1)
            pump()
            assert app.stack_index == 1 and not draws
            assert results.plot.cursor.get_xdata() == [p.axis.values[1]] * 2
            assert set(results.plot.lines) == selected
            results.plot_ax.figure.savefig(out / f"{kind}-mtf-z.png", dpi=140)
            results.view_tabs.select(results.table_frame)
            pump()
            assert float(results.tree.item(p.edge_ids[0], "values")[1]) == round(p.values[1, 0], 5)
            results.view_tabs.select(0)
            pump()
            # Export controls use all squares, not the current edge selection.
            plots = export(results.export_plots_button)
            assert {path.name for path in plots.files} == {"R1C1.png", "R1C2.png", "R2C1.png", "R2C2.png"}
            for path in plots.files:
                assert cv2.imread(str(path)).shape[:2] == (800, 1280)
            csv_job = export(results.export_csv_button)
            completed_export_message = results.message.get()
            with (csv_job.folder / "mtf_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
                scores = list(csv.DictReader(stream))
            assert len(scores) == 64
            for row in scores:
                i, column = int(row["slice_index"]), p.edge_ids.index(row["region_id"])
                assert float(row["mtf"]) == p.values[i, column]
                if kind == "file":
                    assert row["z_um"] == ""
                else:
                    assert float(row["z_um"]) == positions[i]
            with (csv_job.folder / "mtf_curves.csv").open(encoding="utf-8-sig", newline="") as stream:
                curve_count = sum(1 for _ in csv.DictReader(stream))
            assert curve_count == sum(len(row.curve.mtf) for rows in retained.slices for row in rows)
            assert p.selected == selected and results.result is retained and app.stack_index == 1
            with patch("support.mtf_results_gui.filedialog.askdirectory", return_value=str(out)):
                results.export_csv_button.invoke()
            cancelled = results.export_job
            results.cancel_button.invoke()
            assert cancelled.state == "cancelled" and results.export_job is None
            report.setdefault("exports", []).append({"kind": kind, "plots": len(plots.files),
                "score_rows": len(scores), "curve_rows": curve_count, "cancel": "passed",
                "png_folder": str(plots.folder), "csv_folder": str(csv_job.folder)})
            view.canvas.mpl_disconnect(connection)
            best.canvas.mpl_disconnect(best_connection)
            best_z.canvas.mpl_disconnect(best_z_connection)
            results.clear_selection()
            pump()
            assert not results.plot.lines
            results.select_all()
            pump()
            assert len(results.plot.lines) == 16
            results.frequency_var.set("100000")
            results.frequency_button.invoke()
            pump()
            assert np.isnan(p.values).all()
            app.notebook.select(view)
            pump()
            assert all(label.get_text() == "—" for label in view.overlay.labels)
            for tab in (best, best_z):
                app.notebook.select(tab)
                pump()
                assert all(label.get_text() == "—" for labels in tab.plot.labels.values() for label in labels)
                assert not tab.plot.colourbar.ax.get_visible()
                old_index = app.stack_index
                click(tab.canvas, tab.plot.axes["left"], (0, 0))
                assert app.stack_index == old_index
            results.frequency_var.set("1000")
            results.apply_frequency()
            pump()
            assert [frame.tobytes() for frame in app.stack_images] == source_bytes
            assert app.slice_metadata == metadata
            report["imports"].append({"kind": kind, "axis": p.axis.label,
                                      "source_order": p.axis.values.tolist(), "best_source_indices": expected_peaks,
                                      "result": "passed"})

        for width, height in ((1000, 750), (800, 650), (800, 600), (640, 480)):
            app.root.geometry(f"{width}x{height}")
            for tab in (results, view, best, best_z):
                app.notebook.select(tab)
                if tab is results:
                    results.message.set(completed_export_message)
                pump()
                for widget in (tab.frequency_entry, tab.details_label):
                    _assert_fully_visible(widget)
                if tab in (results, view):
                    _assert_fully_visible(tab.index_entry)
                if tab is results:
                    for widget in (results.edge_list, results.plot_canvas.get_tk_widget(), results.plot_toolbar,
                                   results.export_plots_button, results.export_csv_button):
                        _assert_fully_visible(widget)
                    assert results.plot_canvas.get_tk_widget().winfo_height() >= 100
                else:
                    _assert_fully_visible(tab.canvas.get_tk_widget())
                    _assert_fully_visible(tab.summary_label)
                    assert tab.canvas.get_tk_widget().winfo_height() >= 100
            visible_tabs = set()
            for x in range(app.notebook.winfo_width()):
                try:
                    visible_tabs.add(app.notebook.index(f"@{x},12"))
                except tk.TclError:
                    pass
            assert visible_tabs == set(range(app.notebook.index("end"))), visible_tabs
            report["sizes"].append({"width": width, "height": height, "result": "passed"})
        # Mask edits and reloads must clear the graph, image and both peak tabs.
        mask.fields["x"].set("111")
        pump()
        assert results.result is None
        for tab in (best, best_z):
            app.notebook.select(tab)
            pump()
            assert not tab.plot.images and not tab.plot.colourbar.ax.get_visible()
        app.notebook.select(view)
        pump()
        assert not view.overlay.labels
        app.notebook.select(results)
        pump()
        assert not results.plot.lines and results.edge_list.size() == 0
        mask.fields["x"].set("110")
        mask.generate_button.invoke()
        calculate()
        assert app._import_stack_from_path(str(folder), source_kind="slice_folder")
        pump()
        assert results.result is None and not results.plot.lines
        for tab in (best, best_z):
            app.notebook.select(tab)
            pump()
            assert not tab.plot.images and not tab.plot.colourbar.ax.get_visible()
        calculate()
        app.clear_display()
        app.notebook.select(view)
        pump()
        assert view.image_artist.source is None and not view.overlay.labels
        for tab in (best, best_z):
            app.notebook.select(tab)
            pump()
            assert not tab.plot.images and not tab.plot.colourbar.ax.get_visible()
        assert hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
        assert not report["callbacks"]
        report.update(result="passed", selections_and_picking="passed", shared_frequency="passed",
                      best_grids_and_navigation="passed", hidden_canvas_and_zoom="passed",
                      invalidation="passed", sources_and_default_unchanged=True)
        if hold:
            assert app._import_stack_from_path(str(folder), source_kind="slice_folder")
            app.notebook.select(mask)
            pump()
            mask.fields["x"].set("110")
            mask.fields["y"].set("110")
            mask.generate_button.invoke()
            calculate()
            app.root.geometry("1000x750")
            app.root.attributes("-alpha", 1)
            app.notebook.select(best)
            app.root.after(int(hold * 1000), app.root.quit)
            print("Ready for visual inspection", flush=True)
            app.root.mainloop()
    except Exception:
        report["result"] = "failed"
        raise
    finally:
        (out / "desktop-check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        app.on_close()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hold", type=float, default=0)
    args = parser.parse_args()
    main(args.out.resolve(), args.hold)
