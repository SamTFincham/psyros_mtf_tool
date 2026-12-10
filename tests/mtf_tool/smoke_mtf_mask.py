"""Explicit Windows desktop smoke check for mask alignment; not a pytest test.

Run from the repository root: python -m tests.mtf_tool.smoke_mtf_mask --out PATH.
Creates synthetic TIFFs and a JSON report in PATH; opens and closes a Tk window.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import MTF_CONFIG_DIR, MtfToolApp
from support.mtf_mask_config import DEFAULT_MASK_FILE, load_mask_config
from psyros_algorithms.image_io import save_tiff_image, save_tiff_stack
from tests.mtf_tool.smoke_stack_navigation import _assert_fully_visible


def fixture_images():
    yy, xx = np.mgrid[:400, :400]
    image = np.full((400, 400), 220, dtype=np.uint8)
    angle = np.radians(5)
    for x in (110, 240):
        for y in (110, 240):
            u = (xx - x) * np.cos(angle) + (yy - y) * np.sin(angle)
            v = -(xx - x) * np.sin(angle) + (yy - y) * np.cos(angle)
            image[(abs(u) <= 40) & (abs(v) <= 40)] = 30
    return [image, np.maximum(image, 40), np.maximum(image, 50)]


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    images = fixture_images()
    file_path = out / "mask_demo.tiff"
    folder = out / "stack"
    folder.mkdir(exist_ok=True)
    save_tiff_stack(images, file_path)
    for i, image in enumerate(images):
        save_tiff_image(image, folder / f"frame_{i:03d}_z_{10-i}_um.tiff")
    paths = [file_path, *folder.glob("*.tiff")]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report = {"imports": [], "sizes": [], "callbacks": []}
    app = MtfToolApp()
    app.root.withdraw()
    app.root.attributes("-alpha", 0)
    app.root.report_callback_exception = lambda kind, error, tb: report["callbacks"].append(str(error))
    view = app.mtf_mask_view
    defaults = load_mask_config(MTF_CONFIG_DIR / DEFAULT_MASK_FILE)
    default_bytes = (MTF_CONFIG_DIR / DEFAULT_MASK_FILE).read_bytes()
    try:
        assert view._read_settings() == defaults
        assert view.config_dir == MTF_CONFIG_DIR
        app.root.geometry("1000x750")
        app.root.deiconify()
        app.notebook.select(view)
        app.root.update()
        for source, kind in ((file_path, "file"), (folder, "slice_folder")):
            assert app._import_stack_from_path(str(source), source_kind=kind)
            app.root.update()
            assert view.mask_state.settings == (defaults if kind == "file" else None)
            view._editing = True
            for key, value in dict(sampling_um=.12, rows=2, columns=2, side_um=9.6,
                                   pitch_um=15.6, angle_deg=5, coverage=70,
                                   region_width_px=24, x=110, y=110).items():
                view.fields[key].set(str(value))
            view._editing = False
            view.generate_button.invoke()
            app.root.update()
            assert len(view.mask_state.squares) == 4
            assert sum(len(s.regions) for s in view.mask_state.squares) == 16
            original = view.mask_state.squares
            metadata = deepcopy(app.slice_metadata)
            app._set_stack_index(2)
            app.root.update()
            assert view.mask_state.squares is original
            assert np.array_equal(view.image_artist.source, images[2])
            assert app.slice_metadata == metadata
            config_path = out / f"{kind}_mask.json"
            view.fields["x"].set("111.25")
            with patch("support.mtf_mask_gui.filedialog.asksaveasfilename", return_value=str(config_path)):
                view.save_button.invoke()
            assert load_mask_config(config_path).x == 111.25
            with patch("support.mtf_mask_gui.filedialog.askopenfilename", return_value=str(config_path)):
                view.load_button.invoke()
            assert view.mask_state.settings.x == 111.25
            assert (MTF_CONFIG_DIR / DEFAULT_MASK_FILE).read_bytes() == default_bytes
            view.fields["x"].set("110")
            view.generate_button.invoke()
            view.nudge_buttons["→"].invoke()
            assert view.mask_state.settings.x == 111
            view.nudge_buttons["←"].invoke()
            assert view.mask_state.settings.x == 110
            # Real Tk mouse events routed through the Matplotlib canvas.
            widget = view.canvas.get_tk_widget()

            def mouse(sequence, x, y):
                px, py = view.ax.transData.transform((x, y))
                widget.event_generate(sequence, x=round(px),
                                      y=round(view.canvas.figure.bbox.height - py))
                app.root.update()

            view.place_button.invoke()
            mouse("<ButtonPress-1>", 120, 115)
            mouse("<ButtonRelease-1>", 120, 115)
            tolerance = 2 * 400 / view.ax.bbox.width
            assert abs(view.mask_state.settings.x - 120) < tolerance
            assert abs(view.mask_state.settings.y - 115) < tolerance
            before = view.mask_state.settings
            mouse("<ButtonPress-1>", 160, 170)
            mouse("<B1-Motion>", 180, 180)
            mouse("<ButtonRelease-1>", 180, 180)
            assert abs(view.mask_state.settings.x - before.x - 20) < tolerance
            assert abs(view.mask_state.settings.y - before.y - 10) < tolerance
            view.toolbar.pan()
            before = view.mask_state.settings
            mouse("<ButtonPress-1>", 160, 170)
            mouse("<B1-Motion>", 180, 180)
            mouse("<ButtonRelease-1>", 180, 180)
            assert view.mask_state.settings == before
            view.toolbar.pan()
            view.fields["sampling_um"].set("nan")
            app.root.after(350, app.root.quit)
            app.root.mainloop()
            assert view.mask_state.settings == before
            assert "Last valid mask retained" in view.message.get()
            view.fields["sampling_um"].set(".12")
            view.generate_button.invoke()
            app.root.update()
            # Hidden canvases keep their last frame until opened; rapid input
            # still ends on the requested source slice and preserves mask zoom.
            limits = view.ax.get_xlim(), view.ax.get_ylim()
            app.notebook.select(app.stack_tab)
            app.root.update()
            for index in (0, 1, 2, 1):
                app._set_stack_index(index)
            app.root.update()
            assert app.stack_image_artist.source is app.stack_images[1]
            assert view.image_artist.source is app.stack_images[2]
            app.notebook.select(view)
            app.root.update()
            assert view.image_artist.source is app.stack_images[1]
            assert (view.ax.get_xlim(), view.ax.get_ylim()) == limits
            report["imports"].append({"kind": kind, "slices": len(images), "regions": 16,
                                      "mouse_placement_drag_pan": "passed",
                                      "json_buttons_and_visible_edits": "passed",
                                      "rapid_navigation_and_hidden_tabs": "passed",
                                      "invalid_input_retention": "passed"})
        for width, height in ((1000, 750), (800, 650), (800, 600), (640, 480)):
            app.root.geometry(f"{width}x{height}")
            app.root.update()
            _assert_fully_visible(view.generate_button)
            _assert_fully_visible(view.load_button)
            _assert_fully_visible(view.save_button)
            _assert_fully_visible(view.index_entry)
            assert view.canvas.get_tk_widget().winfo_width() > 200
            assert view.canvas.get_tk_widget().winfo_height() > 90
            view.controls_canvas.yview_moveto(1)
            app.root.update()
            _assert_fully_visible(view.nudge_buttons["→"])
            report["sizes"].append({"width": width, "height": height, "result": "passed"})
        assert not report["callbacks"], report["callbacks"]
        assert hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        view.fields["x"].set("110")
        view.fields["y"].set("110")
        view.generate_button.invoke()
        view.image_artist.fit()
        app.root.geometry("1000x750")
        app.root.update()
        view.canvas.figure.savefig(out / "mask-preview.png")
        report["startup_default_and_named_config_separation"] = "passed"
        report["source_hashes_unchanged"] = True
        report["result"] = "passed"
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
    main(parser.parse_args().out.resolve())
