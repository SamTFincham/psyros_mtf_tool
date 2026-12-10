"""Guard the application's import boundary and slice-export compatibility.

Created: 2026-12-10
Last Modified: 2026-12-10
"""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import app
from psyros_algorithms.image_io import load_tiff_image, save_tiff_image
from support.export_metadata import EXPORT_CONTEXT_KEY, LEGACY_EXPORT_CONTEXT_KEY
from test_folder_import_app import explorer  # noqa: F401
from test_v4_integration import record, save_to  # noqa: F401


def test_import_routes_work_when_stitching_imports_are_blocked(tmp_path):
    # A fresh interpreter detects eager imports hidden by pytest's module cache.
    code = r'''
import sys
from pathlib import Path
from types import SimpleNamespace

class NoStitching:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("psyros_algorithms.image_stitching"):
            raise AssertionError("Stitching import attempted: " + fullname)

sys.meta_path.insert(0, NoStitching())
import numpy as np
import app
from psyros_algorithms.image_io import save_tiff_stack

folder = Path(sys.argv[1])
pixels = np.arange(120, dtype=np.uint8).reshape(10, 12)
save_tiff_stack([pixels, pixels + 1], folder / "stack.tif")
slices = folder / "slices"
slices.mkdir()
for i in range(2):
    save_tiff_stack([pixels + i], slices / f"slice_{i}.tif")
viewer = app.MtfToolApp.__new__(app.MtfToolApp)
viewer.status_label = SimpleNamespace(cget=lambda key: "", config=lambda **kw: None)
viewer._show_loading = lambda *args, **kw: None
viewer._update_stack_view = lambda: None
viewer._update_details_tab = lambda: None
viewer._invalidate_mtf_results = lambda *args: None
viewer.clear_display()
for source, kind in ((folder / "stack.tif", "file"), (slices, "slice_folder")):
    assert viewer._import_stack_from_path(str(source), source_kind=kind)
    np.testing.assert_array_equal(viewer.stack_images, [pixels, pixels + 1])
assert not any(n.startswith("psyros_algorithms.image_stitching") for n in sys.modules)
'''
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("context_key", [EXPORT_CONTEXT_KEY, LEGACY_EXPORT_CONTEXT_KEY])
def test_reexport_preserves_filename_context_and_acquisition(
    explorer, tmp_path, monkeypatch, record, context_key,
):
    original = deepcopy(record)
    original[context_key] = {
        "source_filename_metadata": {"conc": 2.5, "well": 2},
        "source_page_index": 7,
        "software": {"application_name": "previous exporter"},
    }
    pixels = np.full((64, 65), 27, np.uint8)
    source = tmp_path / "renamed_slice.tif"
    save_tiff_image(pixels, source, metadata=original)
    source_bytes = source.read_bytes()
    assert explorer._import_stack_from_path(str(source))
    assert explorer.details_tree.rows["filename.conc"] == 2.5
    destination = tmp_path / "saved_again.tif"
    save_to(monkeypatch, destination)
    explorer.save_slice()
    assert not explorer.errors
    loaded = load_tiff_image(destination)
    np.testing.assert_array_equal(loaded.image, pixels)
    for key, value in record.items():
        assert loaded.metadata[key] == value
    context = loaded.metadata[EXPORT_CONTEXT_KEY]
    assert context["operation_type"] == "mtf_slice_export"
    assert context["software"]["application_name"] == "MTF Tool"
    assert context["source_filename_metadata"]["conc"] == 2.5
    if context_key == EXPORT_CONTEXT_KEY:
        assert context["previous_export"] == original[context_key]
    else:
        assert loaded.metadata[context_key] == original[context_key]
    assert source.read_bytes() == source_bytes
    assert explorer._import_stack_from_path(str(destination))
    assert explorer.details_tree.rows["filename.conc"] == 2.5


def test_metadata_failure_keeps_previous_source_and_results(explorer, tmp_path, monkeypatch):
    source = tmp_path / "valid.tif"
    save_tiff_image(np.zeros((64, 65), np.uint8), source)
    assert explorer._import_stack_from_path(str(source))
    pixels, records, status = explorer.stack_images, explorer.slice_metadata, explorer.status_label.text
    invalidations = []
    explorer._invalidate_mtf_results = invalidations.append

    def invalid_records(result):
        raise ValueError("page records do not match")

    monkeypatch.setattr(app, "file_slice_records", invalid_records)
    assert not explorer._import_stack_from_path(str(source))
    assert explorer.stack_images is pixels and explorer.slice_metadata is records
    assert explorer.status_label.text == status and invalidations == []
    assert "page records do not match" in explorer.errors[-1][1]
