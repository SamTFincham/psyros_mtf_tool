"""Explicit desktop check: python -m tests.mtf_tool.smoke_mtf_calculation --out PATH.

Exercises the actual Tk controls with synthetic file/folder stacks. --hold N
leaves the completed results visible for N seconds for a separate visual check.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from threading import Event
import time
from unittest.mock import patch

import cv2
import numpy as np

from app import MTF_CONFIG_DIR, MtfToolApp
from support.mtf import calculate_mtf
from support.mtf_analysis import AnalysisJob
from support.mtf_mask_config import DEFAULT_MASK_FILE
from tests.mtf_tool.smoke_mtf_mask import fixture_images
from tests.mtf_tool.smoke_stack_navigation import _assert_fully_visible
from psyros_algorithms.image_io import save_tiff_image, save_tiff_stack


def main(out, hold=0):
    out.mkdir(parents=True, exist_ok=True)
    image = fixture_images()[0]
    images = [cv2.GaussianBlur(image, (0, 0), sigma) for sigma in (.6, 1.0, 1.8)]
    file_path = out / "blur_stack.tiff"
    folder = out / "stack"
    folder.mkdir(exist_ok=True)
    save_tiff_stack(images, file_path)
    for index, frame in enumerate(images):
        save_tiff_image(frame, folder / f"frame_{index:03d}_z_{10-index}_um.tiff")
    protected = [file_path, *folder.glob("*.tiff"), MTF_CONFIG_DIR / DEFAULT_MASK_FILE]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    report = {"calculator_module": calculate_mtf.__module__, "imports": [], "sizes": [], "callbacks": []}
    app = MtfToolApp()
    app.root.withdraw()
    app.root.attributes("-alpha", 0)
    app.root.title("MTF Tool - MTF calculation check")
    app.root.report_callback_exception = lambda kind, error, tb: report["callbacks"].append(str(error))
    mask, results = app.mtf_mask_view, app.mtf_results_view

    def pump_until_finished():
        deadline = time.monotonic() + 20
        while results.job is not None:
            app.root.update()
            assert time.monotonic() < deadline, "MTF worker did not finish"
            time.sleep(.005)
        app.root.update()
        assert not report["callbacks"], report["callbacks"]

    def calculate():
        mask.calculate_button.invoke()
        assert results.job is not None, results.message.get()
        assert results.job.calculator is calculate_mtf
        pump_until_finished()
        assert results.result is not None, results.message.get()
        assert [len(rows) for rows in results.result.slices] == [16, 16, 16]
        results.view_tabs.select(results.table_frame)
        app.root.update()
        return results.result

    def interrupted(action):
        entered, release = Event(), Event()

        def controlled(roi, *, edge_is_vertical):
            entered.set()
            assert release.wait(5)
            return calculate_mtf(roi, edge_is_vertical=edge_is_vertical)

        with patch("support.mtf_results_gui.AnalysisJob", lambda data: AnalysisJob(data, controlled)):
            results.calculate_button.invoke()
        try:
            assert entered.wait(3)
            action()
        finally:
            release.set()
        pump_until_finished()
        assert results.result is None and not results.tree.get_children()

    try:
        app.root.geometry("1000x750")
        app.root.deiconify()
        for source, kind in ((file_path, "file"), (folder, "slice_folder")):
            assert app._import_stack_from_path(str(source), source_kind=kind)
            assert results.result is None
            app.notebook.select(mask)
            app.root.update()
            mask._editing = True
            for key, value in dict(sampling_um=.12, rows=2, columns=2, side_um=9.6,
                                   pitch_um=15.6, angle_deg=5, coverage=70,
                                   region_width_px=24, x=110, y=110).items():
                mask.fields[key].set(str(value))
            mask._editing = False
            mask.generate_button.invoke()
            metadata = deepcopy(app.slice_metadata)
            source_bytes = [frame.tobytes() for frame in app.stack_images]
            ticks = []

            def tick():
                ticks.append(time.monotonic())
                if results.job is not None:
                    app.root.after(5, tick)

            app.root.after(5, tick)
            start = time.perf_counter()
            result = calculate()
            elapsed = time.perf_counter() - start
            assert ticks, "The event loop did not run during calculation"
            assert len(results.tree.get_children()) == 16
            assert all(row.curve is not None for rows in result.slices for row in rows)
            values = [rows[0].curve.value_at(1000, .12) for rows in result.slices]
            assert values[0] > values[1] > values[2]
            for _ in range(2):
                results._step(1)
            app.root.update()
            assert app.stack_index == results._last_index == 2
            assert float(results.tree.item("R1C1:left", "values")[1]) == round(values[2], 5)
            if kind == "slice_folder":
                assert "Z: 8 µm" in app.slice_details_var.get()
            results.frequency_var.set("2000")
            results.frequency_button.invoke()
            app.root.update()
            assert results.result is result and results.job is None
            assert float(results.tree.item("R1C1:left", "values")[1]) == round(
                result.slices[2][0].curve.value_at(2000, .12), 5)
            results.frequency_var.set("not a frequency")
            results.frequency_button.invoke()
            assert results.frequency_lpmm == 2000 and results.result is result
            results.frequency_var.set("1000")
            results.frequency_button.invoke()
            assert [frame.tobytes() for frame in app.stack_images] == source_bytes
            assert app.slice_metadata == metadata
            report["imports"].append({"kind": kind, "regions_per_slice": 16, "slices": 3,
                                      "seconds": elapsed, "ui_ticks": len(ticks),
                                      "mtf_1000_first_edge": values, "result": "passed"})

        interrupted(results.cancel_button.invoke)
        assert "Cancelled" in results.message.get()
        interrupted(lambda: mask.fields["x"].set("111"))
        assert "Mask changed" in results.message.get()
        mask.fields["x"].set("35")
        mask.generate_button.invoke()
        failed_edges = calculate()
        failures = [row for rows in failed_edges.slices for row in rows if row.curve is None]
        assert sum("outside" in row.error for row in failures) == 6
        # Shifting the entire mask also places some remaining crops on flat
        # pixels. Those fits may fail, while other regions still calculate.
        assert 0 < len(failures) < 48
        assert len(results.tree.get_children()) == 16
        assert results.tree.item("R1C1:left", "values")[1] == "—"
        mask.fields["x"].set("110")
        mask.generate_button.invoke()
        calculate()
        # Even reloading the same filename can load changed image bytes.
        interrupted(lambda: app._import_stack_from_path(str(folder), source_kind="slice_folder"))
        assert "Source reloaded" in results.message.get()
        calculate()
        for width, height in ((1000, 750), (800, 650), (800, 600), (640, 480)):
            app.root.geometry(f"{width}x{height}")
            app.root.update()
            for widget in (results.calculate_button, results.cancel_button, results.frequency_entry,
                           results.frequency_button, results.index_entry, results.details_label,
                           results.export_plots_button, results.export_csv_button):
                _assert_fully_visible(widget)
            assert results.tree.winfo_height() >= 90
            app.notebook.select(mask)
            app.root.update()
            _assert_fully_visible(mask.calculate_button)
            _assert_fully_visible(mask.generate_button)
            app.notebook.select(results)
            app.root.update()
            report["sizes"].append({"width": width, "height": height, "result": "passed"})
        assert hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
        assert not report["callbacks"]
        report.update(result="passed", cancellation="passed", stale_mask_and_reload="passed",
                      per_region_failure="passed", sources_and_default_unchanged=True)
        if hold:
            app.root.geometry("1000x750")
            app.root.attributes("-alpha", 1)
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
