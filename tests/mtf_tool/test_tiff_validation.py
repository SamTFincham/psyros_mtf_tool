"""Strict TIFF input validation checks for MTF Tool.

Author: Sam Fincham
Created: Unknown
Last Modified: 2026-12-10
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from app import _load_stack, _load_stack_result
from psyros_algorithms.image_io import IMAGE_ROLE_STACK, save_tiff_stack


def expect_reject(path: Path):
    """Check that MTF Tool rejects an unsupported TIFF file."""

    try:
        _load_stack(path)
    except ValueError:
        return
    raise AssertionError(f"{path.name} should have been rejected")


def test_z_stack_explorer_rejects_unsupported_tiff_formats():
    """Check MTF Tool accepts only grayscale uint8 TIFF slices."""

    with TemporaryDirectory() as td:
        root = Path(td)
        gray = root / "gray_uint8.tif"
        stack = root / "stack_uint8.tif"
        rgb = root / "rgb_uint8.tif"
        gray16 = root / "gray_uint16.tif"
        gray_float = root / "gray_float32.tif"
        stack16 = root / "stack_uint16.tif"
        mismatch = root / "mismatch_uint8.tif"

        tifffile.imwrite(gray, np.zeros((32, 33), dtype=np.uint8))
        tifffile.imwrite(stack, np.zeros((3, 32, 33), dtype=np.uint8))
        tifffile.imwrite(rgb, np.zeros((32, 33, 3), dtype=np.uint8))
        tifffile.imwrite(gray16, np.zeros((32, 33), dtype=np.uint16))
        tifffile.imwrite(gray_float, np.zeros((32, 33), dtype=np.float32))
        tifffile.imwrite(stack16, np.zeros((3, 32, 33), dtype=np.uint16))
        with tifffile.TiffWriter(mismatch) as writer:
            writer.write(np.zeros((32, 33), dtype=np.uint8))
            writer.write(np.zeros((32, 34), dtype=np.uint8))

        assert len(_load_stack(gray)) == 1
        assert len(_load_stack(stack)) == 3

        for path in (rgb, gray16, gray_float, stack16, mismatch):
            expect_reject(path)


def test_z_stack_explorer_loads_shared_stack_metadata():
    """Check shared TIFF stack metadata is available to the app."""

    with TemporaryDirectory() as td:
        path = Path(td) / "stack_uint8.tif"
        frames = [np.full((4, 5), value, dtype=np.uint8) for value in range(3)]

        save_tiff_stack(
            frames,
            path,
            metadata={
                "experiment": "EXP",
                "batch": 12,
                "mach": "LP007",
                "image_role": IMAGE_ROLE_STACK,
                "scan_group_id": "coarse",
                "scan_segment_name": "focus",
            },
        )

        result = _load_stack_result(path)

    assert len(result.images) == 3
    assert np.array_equal(result.images[2], frames[2])
    assert result.metadata["experiment"] == "EXP"
    assert result.metadata["batch"] == 12
    assert result.metadata["mach"] == "LP007"
    assert result.metadata["image_role"] == IMAGE_ROLE_STACK
    assert result.metadata["scan_group_id"] == "coarse"
    assert result.metadata["scan_segment_name"] == "focus"


def main():
    """Run the TIFF validation test from the command line."""

    test_z_stack_explorer_rejects_unsupported_tiff_formats()
    print("MTF Tool TIFF validation test passed.")


if __name__ == "__main__":
    main()
