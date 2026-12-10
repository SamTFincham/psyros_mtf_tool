"""Exercise portable libraries, external masks, TIFF I/O and MTF workflows.

The executable --self-test command writes synthetic inputs beside its report.
Source checks may call check_workflow explicitly in a desktop session.

Author: Sam Fincham
Created: 2026-09-14
Last Modified: 2026-12-10
"""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import numpy.core._multiarray_umath as numpy_native
import tifffile

import app
from psyros_algorithms.image_io import (
    load_tiff_image, save_tiff_image, save_tiff_stack,
)
from support.mtf import ALGORITHM_VERSION, QUALITY_VERSION
from support.mtf_export import MtfExport
from support.mtf_mask import MaskSettings
from support.mtf_mask_config import DEFAULT_MASK_FILE, load_mask_config


def check_v4_exports(explorer, output_dir):
    """Check selected-page pixels, acquisition metadata and export identity."""
    frames = np.random.default_rng(42).integers(0, 256, (2, 129, 131), dtype=np.uint8)
    record = {
        "metadata_schema_version": 4, "image_role": "single_image",
        "captured_at_utc": "2026-12-02T10:00:00Z", "machine_id": "TEST",
        "software": {"application_name": "package-check", "application_version": "1",
                     "psyros_algorithms_version": app.ALGORITHM_VERSION},
        "assay": {"experiment": "TEST", "batch": 0, "cartridge": 0, "well": 1,
                  "region": 0, "analyte_concentrations": []},
        "scan": {"group_id": "test", "segment_name": "test", "segment_index": 0},
        "exposure_time_ms": 100.5, "binning": 1, "gain": 0, "temperature_c": 20,
        "position_um": {"x": 0, "y": 0, "z": 160},
        "illumination": {"excitation": {"state": "on", "value": 1, "unit": "mA"},
                         "photoactivation": {"state": "off", "value": 0, "unit": "mA"}},
    }
    records = [record, deepcopy(record)]
    records[1]["position_um"]["z"] = 120
    records[1]["exposure_time_ms"] = 101
    source = output_dir / "v4_stack.tif"
    save_tiff_stack(frames, source, page_metadata=records)
    if not explorer._import_stack_from_path(str(source)):
        raise RuntimeError("V4 stack import failed.")
    explorer._set_stack_index(1)
    slice_path = output_dir / "v4_slice_001.tif"
    save_tiff_image(explorer.stack_images[1], slice_path,
                    metadata=explorer._build_slice_metadata(1))
    selected = load_tiff_image(slice_path)
    np.testing.assert_array_equal(selected.image, frames[1])
    for key, value in records[1].items():
        if selected.metadata[key] != value:
            raise RuntimeError(f"V4 acquisition field changed: {key}")
    provenance = selected.metadata["mtf_tool_export"]
    if (provenance["source_page_index"] != 1
            or provenance["software"]["application_name"] != "MTF Tool"):
        raise RuntimeError("V4 slice provenance is incorrect.")


def _synthetic_stack():
    """A rotated square at three blur widths exercises all four mask edges."""
    yy, xx = np.mgrid[:200, :200]
    angle = np.radians(5)
    dx, dy = xx - 100, yy - 100
    x = dx * np.cos(angle) + dy * np.sin(angle)
    y = -dx * np.sin(angle) + dy * np.cos(angle)
    distance = np.maximum(np.abs(x), np.abs(y)) - 40
    return np.array([
        np.rint(20 + 210 / (1 + np.exp(np.clip(distance / width, -100, 100))))
        .astype(np.uint8) for width in (.6, 1.0, 1.5)
    ])


def check_workflow(output_dir: Path) -> dict:
    """Run the same application checks from source or a portable executable."""
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_settings = load_mask_config(app.MTF_CONFIG_DIR / DEFAULT_MASK_FILE)
    frames = _synthetic_stack()
    stack_path = output_dir / "synthetic_stack.tiff"
    tifffile.imwrite(stack_path, frames, photometric="minisblack", compression="lzw")
    np.testing.assert_array_equal(np.stack(app._load_stack(stack_path)), frames)
    np.testing.assert_allclose(
        np.linalg.solve(np.array([[2.0, 1.0], [1.0, 3.0]]), [5.0, 7.0]), [1.6, 1.8]
    )

    def report_gui_error(title, message, **kwargs):
        raise RuntimeError(f"{title}: {message}")

    original_showerror = app.messagebox.showerror
    app.messagebox.showerror = report_gui_error
    explorer = None
    callback_errors = []
    try:
        explorer = app.MtfToolApp()
        explorer.root.withdraw()
        explorer.root.report_callback_exception = (
            lambda kind, error, tb: callback_errors.append(str(error))
        )
        if explorer.mtf_mask_view._read_settings() != mask_settings:
            raise RuntimeError("The GUI did not load the external MTF default.")
        expected_tabs = ["stack", "file_details", "MTF Mask", "MTF Results",
                         "MTF Image", "Best MTF", "Best Z"]
        tabs = [explorer.notebook.tab(tab, "text") for tab in explorer.notebook.tabs()]
        if tabs != expected_tabs:
            raise RuntimeError(f"Unexpected application tabs: {tabs}")
        if not explorer._import_stack_from_path(str(stack_path)):
            raise RuntimeError("The GUI could not import the synthetic stack.")
        explorer._update_mtf_mask_view()
        explorer.mtf_mask_view._install_settings(
            MaskSettings(.12, 1, 1, 9.6, 18, 5, .7, 24, 100, 100)
        )
        explorer._calculate_mtf()
        results = explorer.mtf_results_view
        deadline = time.monotonic() + 30
        while results.job is not None:
            explorer.root.update()
            if time.monotonic() > deadline:
                raise RuntimeError("MTF calculation timed out.")
            time.sleep(.005)
        if results.result is None or callback_errors:
            raise RuntimeError(f"MTF calculation failed: {callback_errors or results.message.get()}")
        presentation = results.presentation
        if not np.isfinite(presentation.peaks.values).all():
            raise RuntimeError("Synthetic square has unavailable Best MTF values.")
        for kind in ("csv", "plots"):
            export = MtfExport(output_dir, presentation, kind)
            while export.state == "running":
                export.step()
            if export.error:
                raise RuntimeError(f"MTF {kind} export failed: {export.error}")
        check_v4_exports(explorer, output_dir)
        explorer.root.update_idletasks()
        if callback_errors:
            raise RuntimeError(f"GUI callback failures: {callback_errors}")
        if any(name.startswith("psyros_algorithms.image_stitching") for name in sys.modules):
            raise RuntimeError("The application imported the stitching module.")
    finally:
        app.messagebox.showerror = original_showerror
        if explorer is not None:
            explorer.on_close()
    return {
        "passed": True, "app_version": app.APP_VERSION,
        "io_package_version": app.ALGORITHM_VERSION,
        "mtf_algorithm_version": ALGORITHM_VERSION, "quality_version": QUALITY_VERSION,
        "config_dir": str(app.CONFIG_DIR), "mask_settings": asdict(mask_settings),
        "checks": [
            "external MTF configuration", "LZW TIFF pixels", "NumPy linear algebra",
            "Tk/Matplotlib startup", "MTF tabs and calculation", "MTF PNG/CSV export",
            "V4 selected-page metadata and pixels", "no stitching imports",
        ],
    }


def check_package(output_dir: Path) -> dict:
    """Require native libraries and configuration to resolve inside the package."""
    if not getattr(sys, "frozen", False):
        raise RuntimeError("Run this check through the packaged executable.")
    bundle = Path(sys._MEIPASS).resolve()
    libraries = {
        "opencv": Path(cv2._native.__file__).resolve(),
        "numpy": Path(numpy_native.__file__).resolve(),
    }
    for name, path in libraries.items():
        if not path.is_relative_to(bundle):
            raise RuntimeError(f"{name} loaded outside the bundle: {path}")
    expected_config = Path(sys.executable).resolve().parent / "config"
    if app.CONFIG_DIR != expected_config or app.MTF_CONFIG_DIR != expected_config / "mtf":
        raise RuntimeError(f"Unexpected configuration directory: {app.CONFIG_DIR}")
    report = check_workflow(output_dir)
    report.update(bundle_dir=str(bundle),
                  native_libraries={name: str(path) for name, path in libraries.items()})
    report["checks"].append("bundled native imports")
    return report
