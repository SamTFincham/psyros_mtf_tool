"""Exercise slice-folder ordering and TIFF validation with actual files.

Author: Sam Fincham
Created: 2026-09-14
Last Modified: 2026-12-10
"""

import json

import numpy as np
import pytest
import tifffile

from support.slice_folder import load_slice_folder


def write_slice(folder, name, value=0, shape=(8, 9), dtype=np.uint8):
    """Write a distinguishable slice using commissioning's TIFF writer."""

    path = folder / name
    tifffile.imwrite(path, np.full(shape, value, dtype=dtype))
    return path


def test_generic_folder_uses_natural_order_and_ignores_subfolders(tmp_path):
    for index in (10, 2, 1):
        write_slice(tmp_path, f"slice_{index}.TIFF", index)
    nested = tmp_path / "another_segment"
    nested.mkdir()
    write_slice(nested, "slice_0.tif", 99)
    (tmp_path / "notes.txt").write_text("Not a slice", encoding="utf-8")

    result = load_slice_folder(tmp_path)

    assert [int(image[0, 0]) for image in result.images] == [1, 2, 10]
    assert result.file_path == str(tmp_path.resolve())
    assert result.slice_metadata[1]["source_file_name"] == "slice_2.TIFF"


def test_commissioning_order_preserves_descending_fractional_z(tmp_path):
    for index, position in ((2, -0.5), (0, 1.5), (1, 0.5)):
        write_slice(tmp_path, f"frame_{index}_z_{position}_um.tiff", index)

    result = load_slice_folder(tmp_path)

    assert [int(image[0, 0]) for image in result.images] == [0, 1, 2]
    assert [record["z_position_um"] for record in result.slice_metadata] == [
        1.5, 0.5, -0.5
    ]


@pytest.mark.parametrize(
    "names, message",
    [
        (["frame_001_z_1_um.tiff"], "Missing"),
        (["frame_000_z_2_um.tif", "frame_002_z_0_um.tif"], "Missing"),
        (["frame_000_z_2_um.tif", "frame_000_z_1_um.tif"], "Duplicate"),
        (["frame_000_z_2_um.tif", "stitched.tiff"], "Mixed"),
        (["frame_000_z_1e999_um.tif"], "Invalid Z"),
    ],
)
def test_invalid_commissioning_sequence_is_rejected(tmp_path, names, message):
    for name in names:
        write_slice(tmp_path, name)
    with pytest.raises(ValueError, match=message):
        load_slice_folder(tmp_path)


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_unsupported_slice_dtype_is_rejected(tmp_path, dtype):
    write_slice(tmp_path, "slice.tif", dtype=dtype)
    with pytest.raises(ValueError, match="grayscale uint8"):
        load_slice_folder(tmp_path)


def test_rgb_slice_is_rejected(tmp_path):
    write_slice(tmp_path, "rgb.tif", shape=(8, 9, 3))
    with pytest.raises(ValueError, match="grayscale uint8"):
        load_slice_folder(tmp_path)


def test_multipage_tiff_is_rejected_in_folder_import(tmp_path):
    with tifffile.TiffWriter(tmp_path / "stack.tiff") as writer:
        for _ in range(2):
            writer.write(np.zeros((8, 9), dtype=np.uint8))
    with pytest.raises(ValueError, match="multiple pages"):
        load_slice_folder(tmp_path)


def test_mismatched_shapes_are_rejected(tmp_path):
    write_slice(tmp_path, "slice_0.tif")
    write_slice(tmp_path, "slice_1.tif", shape=(9, 9))
    with pytest.raises(ValueError, match="same shape"):
        load_slice_folder(tmp_path)


def test_empty_and_missing_folders_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="No TIFF slices"):
        load_slice_folder(tmp_path)
    with pytest.raises(ValueError, match="does not exist"):
        load_slice_folder(tmp_path / "missing")


def test_corrupt_tiff_error_identifies_file(tmp_path):
    (tmp_path / "bad.tiff").write_bytes(b"not a TIFF")
    with pytest.raises(ValueError, match="bad.tiff"):
        load_slice_folder(tmp_path)


def write_commissioning_scan(tmp_path, positions=(101.0, 100.0, 99.0)):
    """Create a moved commissioning segment with its original saved paths."""

    folder = tmp_path / "stack"
    folder.mkdir()
    frames = []
    for index, position in enumerate(positions):
        name = f"frame_{index:03d}_z_{position:g}_um.tiff"
        tifffile.imwrite(
            folder / name,
            np.full((64, 65), index, dtype=np.uint8),
            metadata={"camera_geometry": {"returned_width": 65}},
        )
        frames.append({
            "index": index,
            "z_position_um": position,
            "exposure_ms": 1.25 + index,
            "stack_path": "C:\\old_machine\\scan\\stack\\" + name,
            "auto_exposure_converged": True,
        })
    metadata = {
        "segment": {"name": "fine_focus"},
        "frames": frames,
        "z_positions_um": list(positions),
        "stack_paths": [frame["stack_path"] for frame in frames],
    }
    write_sidecar(tmp_path, metadata)
    return folder, metadata


def write_sidecar(folder, metadata):
    """Write a segment sidecar without depending on commissioning imports."""

    (folder / "metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )


def test_moved_scan_retains_sidecar_and_tiff_metadata(tmp_path):
    folder, metadata = write_commissioning_scan(tmp_path)
    metadata["frames"].reverse()
    write_sidecar(tmp_path, metadata)

    result = load_slice_folder(folder)

    assert result.metadata == metadata
    record = result.slice_metadata[1]
    assert record["source_frame_index"] == 1
    assert record["z_position_um"] == 100.0
    assert record["exposure_ms"] == 2.25
    assert record["commissioning_frame_metadata"]["auto_exposure_converged"]
    assert record["source_metadata"]["image_description"][
        "camera_geometry"
    ]["returned_width"] == 65


def test_sidecar_retains_more_precision_than_filename(tmp_path):
    position = 123.456789
    folder, _ = write_commissioning_scan(tmp_path, positions=(position,))
    assert load_slice_folder(folder).slice_metadata[0]["z_position_um"] == (
        position
    )


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda m: m["frames"].pop(), "Missing or extra"),
        (lambda m: m["frames"].append(m["frames"][0]), "Duplicate"),
        (lambda m: m["frames"][0].update(index=True), "integer index"),
        (
            lambda m: m["frames"][0].update(stack_path="wrong.tif"),
            "different file",
        ),
        (lambda m: m["frames"][0].update(z_position_um=999), "conflicts"),
        (lambda m: m["frames"][0].update(z_position_um=None), "finite number"),
        (
            lambda m: m["frames"][0].update(z_position_um=float("nan")),
            "finite",
        ),
        (lambda m: m["z_positions_um"].pop(), "slice count"),
        (
            lambda m: m["z_positions_um"].__setitem__(0, 999),
            "conflicts within",
        ),
        (lambda m: m["stack_paths"].reverse(), "stack_paths"),
    ],
)
def test_inconsistent_sidecar_is_rejected(tmp_path, mutation, message):
    folder, metadata = write_commissioning_scan(tmp_path)
    mutation(metadata)
    write_sidecar(tmp_path, metadata)
    with pytest.raises(ValueError, match=message):
        load_slice_folder(folder)


def test_sidecar_detects_missing_final_slice(tmp_path):
    folder, metadata = write_commissioning_scan(tmp_path)
    # Keep the original sidecar but place only the first two images in a
    # second folder, representing a scan copied incompletely.
    partial = tmp_path / "partial"
    partial.mkdir()
    for frame in metadata["frames"][:2]:
        name = frame["stack_path"].rsplit("\\", 1)[-1]
        (partial / name).write_bytes((folder / name).read_bytes())
    with pytest.raises(ValueError, match="Missing or extra"):
        load_slice_folder(partial)


@pytest.mark.parametrize("contents", ["not JSON", "[]", '{"frames": {}}'])
def test_malformed_sidecar_is_rejected(tmp_path, contents):
    folder, _ = write_commissioning_scan(tmp_path)
    (tmp_path / "metadata.json").write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="metadata.json"):
        load_slice_folder(folder)


def test_generic_folder_does_not_consume_unrelated_parent_metadata(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    write_slice(folder, "slice_1.tif")
    write_sidecar(tmp_path, {"unrelated": "data"})
    assert load_slice_folder(folder).metadata == {}
