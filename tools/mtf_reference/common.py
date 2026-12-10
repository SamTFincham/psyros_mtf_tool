"""Pinned sources, immutable input fixtures and explicit numerical missingness."""

import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURES = ROOT / "tests/mtf_tool/fixtures/sfrmat5"
PROFILE = {"io": 1, "del_val": 1, "npol": 5, "wflag": 0, "alpha": 1}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pixels_sha256(pixels):
    return hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_sources():
    lock = json.loads((HERE / "reference.lock.json").read_text(encoding="utf-8"))
    expected = set()
    for reference in lock["references"].values():
        for relative, record in {**reference["files"], **reference.get("extra_files", {})}.items():
            path = HERE / relative
            if not path.resolve().is_relative_to(HERE / "vendor"):
                raise ValueError(f"Source path escapes vendor directory: {relative}")
            if sha256(path) != record["sha256"]:
                raise ValueError(f"Pinned reference source changed: {relative}")
            expected.add(path.resolve())
    actual = {p.resolve() for p in (HERE / "vendor").rglob("*") if p.is_file()
              and "__pycache__" not in p.parts}
    if actual != expected:
        raise ValueError("Unexpected or missing files in the reference source directory.")
    return lock


def pack_array(value):
    """JSON has no NaN/Inf: retain their positions and kinds explicitly."""
    array = np.asarray(value, dtype=np.float64)
    flat = array.ravel()
    return {
        "shape": list(array.shape),
        "values": [float(x) if np.isfinite(x) else None for x in flat],
        "nan_indices": np.flatnonzero(np.isnan(flat)).tolist(),
        "positive_infinity_indices": np.flatnonzero(np.isposinf(flat)).tolist(),
        "negative_infinity_indices": np.flatnonzero(np.isneginf(flat)).tolist(),
    }


def unpack_array(record):
    flat = np.array([np.nan if x is None else x for x in record["values"]], dtype=float)
    marked = set()
    for key, value in (("nan_indices", np.nan), ("positive_infinity_indices", np.inf),
                       ("negative_infinity_indices", -np.inf)):
        indices = record[key]
        if any(i in marked or i < 0 or i >= len(flat) for i in indices):
            raise ValueError("Invalid non-finite positions in reference array.")
        if any(record["values"][i] is not None for i in indices):
            raise ValueError("Non-finite marker replaces a finite value.")
        marked.update(indices)
        flat[indices] = value
    if marked != {i for i, x in enumerate(record["values"]) if x is None}:
        raise ValueError("Unspecified non-finite value in reference array.")
    return flat.reshape(record["shape"])


def sample_curve(dat, frequency_cpp):
    """Independent sampler: no extrapolation and no interpolation over gaps."""
    dat = np.asarray(dat, dtype=float)
    if dat.ndim != 2 or dat.shape[1] != 2 or not len(dat):
        return None
    frequency, values = dat.T
    if not np.isfinite(frequency).all() or not np.all(np.diff(frequency) > 0):
        return None
    if not np.isfinite(frequency_cpp) or frequency_cpp < frequency[0] or frequency_cpp > frequency[-1]:
        return None
    upper = int(np.searchsorted(frequency, frequency_cpp))
    if frequency[upper] == frequency_cpp:
        result = values[upper]
    elif np.isfinite(values[upper - 1:upper + 1]).all():
        fraction = (frequency_cpp - frequency[upper - 1]) / (frequency[upper] - frequency[upper - 1])
        result = values[upper - 1] + fraction * (values[upper] - values[upper - 1])
    else:
        return None
    return float(result) if np.isfinite(result) else None


def load_inputs(directory=FIXTURES):
    directory = Path(directory)
    manifest = json.loads((directory / "inputs.json").read_text(encoding="utf-8"))
    cases = manifest["cases"]
    identifiers = [case["id"] for case in cases]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate fixture identifiers.")
    result = []
    with np.load(directory / "pixels.npz", allow_pickle=False) as archive:
        if set(archive.files) != set(identifiers):
            raise ValueError("Input archive and manifest contain different cases.")
        for case in cases:
            pixels = archive[case["id"]]
            if pixels.dtype != np.uint8 or list(pixels.shape) != case["shape"]:
                raise ValueError(f"Wrong pixel format for {case['id']}")
            if pixels_sha256(pixels) != case["pixels_sha256"]:
                raise ValueError(f"Input pixels changed for {case['id']}")
            pixels.setflags(write=False)
            result.append((case, pixels))
    return manifest, result
