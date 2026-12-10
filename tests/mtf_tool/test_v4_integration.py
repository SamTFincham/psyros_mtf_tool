"""Exercise MTF Tool's real TIFF import/export paths with distinct page records."""

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json

import numpy as np
import pytest
import tifffile

import app
from psyros_algorithms.filenames import encode_assay_file_name
from psyros_algorithms.image_io import (
    load_tiff_image, load_tiff_stack, save_tiff_image, save_tiff_stack,
)
from support.export_metadata import EXPORT_CONTEXT_KEY
from test_folder_import_app import explorer  # noqa: F401 - shared headless fixture
from test_slice_folder import write_commissioning_scan


@pytest.fixture
def record():
    return {
        "metadata_schema_version": 4, "image_role": "single_image",
        "captured_at_utc": "2026-12-02T10:00:00.000Z", "machine_id": "LP007",
        "software": {"application_name": "capture", "application_version": "2.0",
                     "psyros_algorithms_version": "1.8.0"},
        "assay": {"experiment": "EXP1", "batch": 12, "cartridge": 3, "well": 2,
                  "region": 1, "analyte_concentrations": [
                      {"name": "Troponin", "concentration": 1.5, "concentration_unit": "ng/L"}]},
        "scan": {"group_id": "coarse", "segment_name": "focus", "segment_index": 0},
        "exposure_time_ms": 100.5, "binning": 2, "gain": 20, "temperature_c": 41,
        "position_um": {"x": 1000, "y": 2000, "z": 160},
        "illumination": {"excitation": {"state": "on", "value": 10, "unit": "mA"},
                         "photoactivation": {"state": "off", "value": 20, "unit": "mA"}},
        "extension": {"nested": [None, True, "preserved"]},
    }


def assay_name(version=4):
    fields = dict(experiment="EXP1", mach="LP007", batch=12, conc=1.5, cart=3,
                  well=2, region=1, timestamp=datetime(2026, 12, 2, 10, tzinfo=timezone.utc))
    if version == 1:
        fields.pop("mach")
    if version < 3:
        fields.pop("region")
    return encode_assay_file_name(version=version, **fields)


def frames_and_records(record):
    noise = np.random.default_rng(42).integers(0, 256, (129, 131), dtype=np.uint8)
    frames = [np.zeros_like(noise), np.zeros_like(noise)]
    frames[0][:, :66] = noise[:, :66]
    frames[1][:, 66:] = noise[:, 66:]
    records = [deepcopy(record), deepcopy(record)]
    records[1]["position_um"]["z"] = 120
    records[1]["exposure_time_ms"] = 101
    return frames, records


def import_v4(explorer, tmp_path, record):
    frames, records = frames_and_records(record)
    source = tmp_path / assay_name()
    save_tiff_stack(frames, source, page_metadata=records)
    assert explorer._import_stack_from_path(str(source)), explorer.errors
    return source, frames, records


def save_to(monkeypatch, destination):
    arguments = {}
    def dialog(**kwargs):
        arguments.update(kwargs)
        return str(destination)
    monkeypatch.setattr(app.filedialog, "asksaveasfilename", dialog)
    return arguments


def test_selected_v4_slice_retains_its_measurements_and_identity(
    explorer, tmp_path, monkeypatch, record,
):
    source, frames, records = import_v4(explorer, tmp_path, record)
    explorer._set_stack_index(1)
    assert "Z: 120 µm" in explorer.slice_details_var.text
    assert "Exposure: 101 ms" in explorer.slice_details_var.text
    assert explorer.details_tree.rows["assay.region"] == 1
    assert explorer.details_tree.rows["machine_id"] == "LP007"
    assert explorer.details_tree.rows["position_um.z"] == 120
    assert explorer.details_tree.rows["filename.conc"] == 1.5
    saved = tmp_path / "arbitrary_slice.tif"
    arguments = save_to(monkeypatch, saved)
    explorer.save_slice()
    assert not explorer.errors
    loaded = load_tiff_image(saved)
    np.testing.assert_array_equal(loaded.image, frames[1])
    for key, value in records[1].items():
        assert loaded.metadata[key] == value
    provenance = loaded.metadata[EXPORT_CONTEXT_KEY]
    assert provenance["source_file_name"] == source.name
    assert provenance["source_page_index"] == 1
    assert provenance["source_filename_metadata"]["conc"] == 1.5
    assert provenance["software"]["application_name"] == "MTF Tool"
    assert arguments["initialfile"] == source.stem + "_slice_001.tif"
    assert arguments["confirmoverwrite"] is True
    assert explorer._import_stack_from_path(str(saved))
    assert explorer.details_tree.rows["filename.conc"] == 1.5
    assert explorer.details_tree.rows["position_um.z"] == 120


def test_reordered_input_keeps_original_tiff_page_indices(
    explorer, tmp_path, monkeypatch, record,
):
    source, frames, records = import_v4(explorer, tmp_path, record)
    loaded = load_tiff_stack(source)
    reordered = replace(loaded, images=loaded.images[::-1],
                        page_metadata=loaded.page_metadata[::-1], page_indices=(1, 0))
    monkeypatch.setattr(app, "_load_stack_result", lambda path: reordered)
    assert explorer._import_stack_from_path(str(source))
    assert explorer._build_slice_metadata(0)[EXPORT_CONTEXT_KEY]["source_page_index"] == 1
    assert explorer._build_slice_metadata(0)["position_um"]["z"] == 120


@pytest.mark.parametrize("filename_version", [1, 2, 3, 4])
@pytest.mark.parametrize("schema_version", [None, 0, 1, 4])
def test_historical_filenames_and_metadata_versions_remain_independent(
    explorer, tmp_path, record, filename_version, schema_version,
):
    path = tmp_path / assay_name(filename_version)
    frame = np.random.default_rng(1).integers(0, 256, (64, 65), dtype=np.uint8)
    if schema_version is None:
        tifffile.imwrite(path, frame)
    elif schema_version == 0:
        tifffile.imwrite(path, frame, extratags=[(11, "s", 0, json.dumps({"gain": 20}), True)])
    else:
        save_tiff_image(frame, path, metadata=record if schema_version == 4 else {"gain": 20})
    assert explorer._import_stack_from_path(str(path)), explorer.errors
    exported = explorer._build_slice_metadata(0)
    destination = tmp_path / "exported_slice.tif"
    save_tiff_image(explorer.stack_images[0], destination, metadata=exported)
    loaded = load_tiff_image(destination)
    np.testing.assert_array_equal(loaded.image, frame)
    if schema_version == 4:
        assert loaded.metadata["assay"]["well"] == 2
        assert loaded.metadata["metadata_schema_version"] == 4
        assert "conc" not in loaded.metadata["assay"]
    else:
        assert loaded.metadata["well"] == 2
        assert loaded.metadata["conc"] == 1.5
        assert loaded.metadata["metadata_schema_version"] == 1


def test_null_v4_fields_and_filename_conflicts_survive_export(explorer, tmp_path, record):
    record["machine_id"] = None
    record["assay"]["region"] = None
    record["position_um"]["z"] = None
    record["exposure_time_ms"] = None
    source = tmp_path / assay_name()
    save_tiff_image(np.zeros((64, 65), dtype=np.uint8), source, metadata=record)
    assert explorer._import_stack_from_path(str(source))
    assert "Z: unavailable" in explorer.slice_details_var.text
    assert explorer.details_tree.rows["assay.region"] == "unavailable"
    assert "assay.region" in explorer.details_tree.rows["filename_metadata_conflicts"]
    result = explorer._build_slice_metadata(0)
    assert result["machine_id"] is None
    assert result["assay"]["region"] is None
    assert result["position_um"]["z"] is None
    assert result["exposure_time_ms"] is None


def test_missing_legacy_page_tag_does_not_inherit_page_zero(explorer, tmp_path):
    source = tmp_path / "legacy.tif"
    frame = np.zeros((64, 65), dtype=np.uint8)
    with tifffile.TiffWriter(source) as writer:
        writer.write(frame, extratags=[(11, "s", 0, json.dumps({"z_position_um": 160, "exposure_ms": 100.5}), True)])
        writer.write(frame + 1)
    assert explorer._import_stack_from_path(str(source))
    explorer._set_stack_index(1)
    assert "Z: unavailable" in explorer.slice_details_var.text
    result = explorer._build_slice_metadata(1)
    assert result["source_metadata"] == {}
    assert "z_position_um" not in result
    assert "exposure_ms" not in result
    assert result["source_stack_metadata"]["z_position_um"] == 160


def test_mixed_records_preserve_each_pages_format_and_context(explorer, tmp_path, record):
    frames, records = frames_and_records(record)
    records[1] = {"experiment": "legacy", "exposure_ms": 10}
    source = tmp_path / "mixed.tif"
    save_tiff_stack(frames, source, page_metadata=records)
    assert explorer._import_stack_from_path(str(source))
    assert explorer._build_slice_metadata(0)["extension"] == record["extension"]
    assert explorer._build_slice_metadata(1)["source_metadata"]["exposure_ms"] == 10


def test_each_page_keeps_its_own_capture_record(explorer, tmp_path, record):
    noise = np.random.default_rng(42).integers(0, 256, (64, 65), dtype=np.uint8)
    source = tmp_path / "partial-records.tif"
    save_tiff_stack([noise, np.zeros_like(noise)], source, page_metadata=[record, {}])
    assert explorer._import_stack_from_path(str(source))
    assert explorer._build_slice_metadata(0)["position_um"]["z"] == 160
    later = explorer._build_slice_metadata(1)["source_metadata"]
    assert "position_um" not in later and "exposure_time_ms" not in later


def test_volume_keeps_metadata_without_inventing_tiff_pages(explorer, tmp_path):
    source = tmp_path / "volume.tif"
    frames = np.zeros((2, 64, 65), dtype=np.uint8)
    tifffile.imwrite(source, frames, photometric="minisblack", volumetric=True,
                     extratags=[(11, "s", 0, json.dumps({"gain": 20}), True)])
    assert explorer._import_stack_from_path(str(source))
    assert [record["source_page_index"] for record in explorer.slice_metadata] == [None, None]
    result = explorer._build_slice_metadata(1)
    assert result["source_metadata"] == {}
    assert result["source_stack_metadata"]["gain"] == 20


def test_metadata_state_survives_reload_and_failed_import(explorer, tmp_path, record):
    source, _, _ = import_v4(explorer, tmp_path, record)
    before = deepcopy(explorer.slice_metadata)
    assert explorer._import_stack_from_path(str(source))
    assert explorer.slice_metadata == before
    images = explorer.stack_images
    assert not explorer._import_stack_from_path(str(tmp_path / "missing.tif"))
    assert explorer.slice_metadata == before
    assert explorer.stack_images is images
    explorer.clear_display()
    assert explorer.slice_metadata == () and explorer.stack_images == []


@pytest.mark.parametrize("source_kind", ["file", "slice_folder"])
def test_export_cancellation_and_loaded_source_protection(
    explorer, tmp_path, monkeypatch, record, source_kind,
):
    if source_kind == "file":
        source, _, _ = import_v4(explorer, tmp_path, record)
    else:
        folder, _ = write_commissioning_scan(tmp_path)
        assert explorer._import_stack_from_path(str(folder), source_kind="slice_folder")
        source = folder / explorer.slice_metadata[1]["source_file_name"]
    original = source.read_bytes()
    metadata = deepcopy(explorer.slice_metadata)
    monkeypatch.setattr(app.filedialog, "asksaveasfilename", lambda **kwargs: "")
    explorer.save_slice()
    assert not explorer.errors and explorer.slice_metadata == metadata
    save_to(monkeypatch, source)
    explorer.save_slice()
    assert source.read_bytes() == original
    assert "different from the loaded source" in explorer.errors[0][1]


def test_hard_link_to_source_is_protected(explorer, tmp_path, record):
    source, _, _ = import_v4(explorer, tmp_path, record)
    alias = tmp_path / "alias.tif"
    alias.hardlink_to(source)
    with pytest.raises(ValueError, match="different from the loaded source"):
        explorer._check_export_path(alias)
