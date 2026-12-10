"""Load one TIFF per slice while preserving source order and provenance.

Author: Sam Fincham
Created: 2026-09-14
Last Modified: 2026-09-14
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path, PureWindowsPath
import re

import numpy as np
import tifffile

from psyros_algorithms.filenames import AssayFileNameException
from psyros_algorithms.image_io import (
    ImageIoException,
    decode_tiff_filename_metadata,
    read_tiff_metadata,
    validate_grayscale_uint8_image,
)
from .export_metadata import filename_context


_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?"
_FRAME_NAME = re.compile(
    rf"frame_(\d+)_z_({_NUMBER})_um\.tiff?", re.IGNORECASE
)


@dataclass
class SliceFolderResult:
    """Images and source records in the same zero-based display order."""

    images: tuple[np.ndarray, ...]
    metadata: dict
    file_name: str
    file_path: str
    slice_metadata: tuple[dict, ...]


def _natural_key(path: Path) -> tuple:
    """Order filename numbers numerically, so slice_2 precedes slice_10."""

    return tuple(
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", path.name.casefold())
    )


def _ordered_paths(folder: Path) -> tuple[list[Path], dict[str, tuple]]:
    """Keep a commissioning segment in acquisition order, not Z order."""

    paths = [
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.casefold() in {".tif", ".tiff"}
    ]
    if not paths:
        raise ValueError(
            "No TIFF slices found. Select the folder containing the slice "
            "files (the 'stack' folder for a commissioning z-scan)."
        )

    frames = {}
    for path in paths:
        match = _FRAME_NAME.fullmatch(path.name)
        if match:
            index, position = int(match[1]), float(match[2])
            if not math.isfinite(position):
                raise ValueError(f"Invalid Z position in {path.name}.")
            frames[path.name] = (index, position)

    if frames:
        if len(frames) != len(paths):
            raise ValueError(
                "Mixed TIFF files: select a folder containing only the "
                "frame_<index>_z_<position>_um TIFFs for one scan segment."
            )
        paths.sort(key=lambda path: frames[path.name][0])
        indices = [frames[path.name][0] for path in paths]
        if len(set(indices)) != len(indices):
            raise ValueError("Duplicate commissioning frame indices.")
        if indices != list(range(len(paths))):
            raise ValueError(
                "Missing commissioning frame indices: expected consecutive "
                "frames starting at 0."
            )
    else:
        paths.sort(key=lambda path: (_natural_key(path), path.name))
    return paths, frames


def _read_slice(path: Path) -> tuple[np.ndarray, dict]:
    """Require exactly one grayscale uint8 image in each selected TIFF."""

    try:
        with tifffile.TiffFile(path) as tif:
            if len(tif.pages) != 1:
                raise ValueError(
                    f"{path.name} contains multiple pages. Use Import "
                    "Image/Stack for a stack saved in one TIFF file."
                )
            page = tif.pages[0]
            image = validate_grayscale_uint8_image(
                page.asarray(), source=path.name
            )
            # Commissioning uses ImageDescription; the shared I/O library
            # reads ProcessingSoftware. Keep both without losing either.
            description = page.description
        metadata = read_tiff_metadata(path)
        if description:
            try:
                description_metadata = json.loads(description)
            except (ValueError, TypeError):
                description_metadata = None
            if isinstance(description_metadata, dict):
                metadata["image_description"] = description_metadata
    except (ImageIoException, OSError, tifffile.TiffFileError) as exc:
        raise ValueError(f"Cannot load {path.name}: {exc}") from exc
    if 0 in image.shape:
        raise ValueError(f"{path.name} contains an empty image.")
    return image, metadata


def _finite_coordinate(value, label: str) -> float:
    """Require numeric, finite scan coordinates rather than guessing units."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number in micrometres.")
    try:
        coordinate = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be finite.") from exc
    if not math.isfinite(coordinate):
        raise ValueError(f"{label} must be finite.")
    return coordinate


def _saved_file_name(value) -> str:
    """Match copied scans by basename, ignoring obsolete capture paths."""

    if not isinstance(value, str) or not value:
        raise ValueError("Expected a saved slice path in metadata.json.")
    return PureWindowsPath(value).name.casefold()


def _commissioning_metadata(folder: Path, records: list[dict]) -> dict:
    """Attach sidecar frame data after verifying that it describes this scan.

    Only commissioning filenames trigger discovery of the parent's sidecar.
    A present but inconsistent sidecar is an error; silently ignoring it could
    conceal a truncated scan or associate a slice with the wrong coordinate.
    """

    sidecar = folder.parent / "metadata.json"
    if "source_frame_index" not in records[0] or not sidecar.exists():
        return {}
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {sidecar}: {exc}") from exc
    if not isinstance(metadata, dict) or not isinstance(
        metadata.get("frames"), list
    ):
        raise ValueError(
            "metadata.json must contain a commissioning frames list."
        )

    frames = {}
    for frame in metadata["frames"]:
        if not isinstance(frame, dict) or type(frame.get("index")) is not int:
            raise ValueError(
                "Each metadata.json frame needs an integer index."
            )
        index = frame["index"]
        if index in frames:
            raise ValueError("Duplicate frame indices in metadata.json.")
        frames[index] = frame
    if set(frames) != {record["source_frame_index"] for record in records}:
        raise ValueError(
            "Missing or extra slices: frame indices in metadata.json do not "
            "match the selected folder."
        )

    positions = metadata.get("z_positions_um")
    if positions is not None and (
        not isinstance(positions, list) or len(positions) != len(records)
    ):
        raise ValueError("z_positions_um does not match the slice count.")
    stack_paths = metadata.get("stack_paths")
    if stack_paths is not None and (
        not isinstance(stack_paths, list)
        or [_saved_file_name(path) for path in stack_paths]
        != [record["source_file_name"].casefold() for record in records]
    ):
        raise ValueError(
            "stack_paths in metadata.json do not match the slices."
        )

    for record in records:
        index = record["source_frame_index"]
        frame = frames[index]
        if _saved_file_name(frame.get("stack_path")) != (
            record["source_file_name"].casefold()
        ):
            raise ValueError(
                f"metadata.json names a different file at {index}."
            )
        position = _finite_coordinate(
            frame.get("z_position_um"), f"Frame {index} z_position_um"
        )
        # Commissioning formats filenames with :g (six significant digits).
        # Retain the more precise JSON coordinate when those values agree.
        if not math.isclose(
            position, record["z_position_um"], rel_tol=5e-6, abs_tol=1e-12
        ):
            raise ValueError(
                f"Z position conflicts with filename at frame {index}."
            )
        if positions is not None and _finite_coordinate(
            positions[index], f"z_positions_um[{index}]"
        ) != position:
            raise ValueError(
                f"Z position conflicts within metadata at {index}."
            )
        record["z_position_um"] = position
        record["commissioning_frame_metadata"] = dict(frame)
        if "exposure_ms" in frame:
            record["exposure_ms"] = frame["exposure_ms"]
    return metadata


def load_slice_folder(folder: Path) -> SliceFolderResult:
    """Load only TIFF files directly inside one slice folder.

    Commissioning frame numbers must be unique and consecutive from zero.
    Other filenames use natural numeric order. Subfolders are never searched,
    so separate scan segments cannot be silently combined.
    """

    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise ValueError(f"Slice folder does not exist: {folder}")
    paths, frames = _ordered_paths(folder)
    images = []
    records = []
    for path in paths:
        image, metadata = _read_slice(path)
        if images and image.shape != images[0].shape:
            raise ValueError(
                f"All slices must have the same shape: {path.name} is "
                f"{image.shape}, expected {images[0].shape}."
            )
        images.append(image)
        record = {
            "source_file_name": path.name,
            "source_file_path": str(path),
            "source_metadata": metadata,
            "source_page_index": 0,
        }
        try:
            decoded = decode_tiff_filename_metadata(path)
        except AssayFileNameException:
            decoded = {}
        record["source_filename_metadata"] = filename_context(metadata, decoded)
        if path.name in frames:
            index, position = frames[path.name]
            record.update(source_frame_index=index, z_position_um=position)
        records.append(record)

    metadata = _commissioning_metadata(folder, records)
    return SliceFolderResult(
        images=tuple(images),
        metadata=metadata,
        file_name=folder.name,
        file_path=str(folder),
        slice_metadata=tuple(records),
    )
