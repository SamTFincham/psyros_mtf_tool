"""Create synthetic native-pixel crops independently of either MTF engine."""

import argparse
from math import erf
from pathlib import Path

import numpy as np

from .common import FIXTURES, load_inputs, pixels_sha256, sha256, verify_sources, write_json


SAMPLING_UM = 0.11924764148611074
CASES = [
    ("sharp_vertical", "edge", {"sigma": .6}),
    ("standard_vertical", "edge", {}),
    ("reverse_vertical", "edge", {"reverse": True}),
    ("standard_horizontal", "edge", {"horizontal": True}),
    ("reverse_horizontal_negative", "edge", {"horizontal": True, "reverse": True, "angle_deg": -5}),
    ("negative_eight_degrees", "edge", {"sigma": 1.5, "angle_deg": -8}),
    ("positive_eight_degrees", "edge", {"sigma": 2, "angle_deg": 8}),
    ("defocused", "edge", {"sigma": 4}),
    ("thirty_degrees", "edge", {"height": 96, "width": 160, "angle_deg": 30}),
    ("forty_four_degrees", "edge", {"height": 96, "width": 128, "angle_deg": 44}),
    ("near_axis", "edge", {"angle_deg": .2}),
    ("axis_aligned", "edge", {"angle_deg": 0}),
    ("odd_dimensions_subpixel", "edge", {"height": 127, "width": 95, "phase_px": .37}),
    ("half_pixel_phase", "edge", {"phase_px": .5}),
    ("off_centre", "edge", {"phase_px": 20}),
    ("curved_edge", "edge", {"curvature_px": 3}),
    ("low_contrast", "edge", {"black": 120, "contrast": 8}),
    ("noisy_edge", "edge", {"sigma": 2, "noise_sigma": 8, "seed": 2026}),
    ("clipped_edge", "edge", {"black": -20, "contrast": 300, "noise_sigma": 4, "seed": 17}),
    ("defocused_direction_regression", "defocused_noise", {}),
    ("orientation_conflict", "mixed_edges", {}),
    ("constant_midgrey", "constant", {"value": 128}),
    ("constant_black", "constant", {"value": 0}),
    ("single_row", "edge", {"height": 1, "width": 20}),
]


def edge_pixels(height=128, width=96, sigma=.8, angle_deg=5, phase_px=0,
                curvature_px=0, black=20, contrast=210, noise_sigma=0, seed=0,
                horizontal=False, reverse=False):
    rows, columns = np.mgrid[:height, :width]
    slope = np.tan(np.radians(angle_deg))
    erf_array = np.vectorize(erf, otypes=[float])
    signal = np.zeros((height, width))
    half_height = max(height / 2, 1)
    for dy in (np.arange(6) + .5) / 6 - .5:
        y = rows + dy - height / 2
        edge = width / 2 + phase_px + slope * y + curvature_px * (y / half_height) ** 2
        local_slope = slope + 2 * curvature_px * y / half_height ** 2
        for dx in (np.arange(6) + .5) / 6 - .5:
            distance = (columns + dx - edge) / np.sqrt(1 + local_slope ** 2)
            signal += .5 * (1 + erf_array(distance / (np.sqrt(2) * sigma)))
    values = black + contrast * signal / 36
    if noise_sigma:
        values += np.random.default_rng(seed).normal(0, noise_sigma, values.shape)
    pixels = np.rint(values).clip(0, 255).astype(np.uint8)
    if reverse:
        pixels = 255 - pixels
    return pixels.T.copy() if horizontal else pixels


def make_pixels(kind, parameters):
    if kind == "edge":
        return edge_pixels(**parameters)
    if kind == "constant":
        return np.full((128, 96), parameters["value"], dtype=np.uint8)
    erf_array = np.vectorize(erf, otypes=[float])
    if kind == "defocused_noise":
        rows, columns = np.mgrid[:277, :101]
        angle = np.radians(5)
        distance = (columns - 50) * np.cos(angle) - (rows - 138) * np.sin(angle)
        signal = 20 + 90 * (1 + erf_array(distance / (np.sqrt(2) * 40)))
        rng = np.random.default_rng(6)
        noise = rng.normal(0, 4, signal.shape) + rng.normal(0, 1, (signal.shape[0], 1))
        return np.rint(signal + noise).clip(0, 255).astype(np.uint8)
    if kind == "mixed_edges":
        rows, columns = np.mgrid[:128, :96]
        weak_vertical = 6 * (1 + erf_array((columns - 48) / (np.sqrt(2) * 4)))
        strong_horizontal = 75 * (1 + erf_array((rows - 64 - .08 * (columns - 48)) / np.sqrt(2)))
        return np.rint(20 + weak_vertical + strong_horizontal).astype(np.uint8)
    raise ValueError(f"Unknown fixture kind: {kind}")


def build_inputs(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "inputs.json").exists() or (directory / "pixels.npz").exists():
        raise FileExistsError("Generate into a new directory; do not overwrite frozen inputs.")
    cases, images = [], {}
    for identifier, kind, parameters in CASES:
        pixels = make_pixels(kind, parameters)
        images[identifier] = pixels
        cases.append(dict(id=identifier, kind=kind, parameters=parameters,
                          edge_is_vertical=not parameters.get("horizontal", False),
                          shape=list(pixels.shape), pixels_sha256=pixels_sha256(pixels),
                          sampling_um=SAMPLING_UM, frequency_lpmm=1000.0))
    np.savez_compressed(directory / "pixels.npz", **images)
    write_json(directory / "inputs.json", {
        "schema_version": 1, "dtype": "uint8", "pixel_order": "row-major",
        "description": "Synthetic crops; no private recorded images. Frozen pixels are authoritative inputs.",
        "generator": "tools/mtf_reference/fixture_set.py", "cases": cases})
    return len(cases)


def export_matlab_inputs(destination, directory=FIXTURES):
    if Path(destination).exists():
        raise FileExistsError("Use a fresh output path for the MATLAB input export.")
    lock = verify_sources()
    _, cases = load_inputs(directory)
    write_json(destination, {"schema_version": 1,
        "inputs_manifest_sha256": sha256(Path(directory) / "inputs.json"),
        "reference_archive_sha256": lock["references"]["matlab"]["archive_sha256"],
        "reference_files": [{"name": Path(name).name, "sha256": record["sha256"]}
                            for name, record in lock["references"]["matlab"]["files"].items()],
        "cases": [
        {**case, "pixels_row_major": pixels.ravel().tolist()} for case, pixels in cases]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", type=Path, help="Create frozen inputs in a new directory")
    group.add_argument("--export-matlab", type=Path, help="Export the frozen pixels as JSON for MATLAB")
    args = parser.parse_args()
    if args.build:
        print(f"Created {build_inputs(args.build)} input fixtures.")
    else:
        export_matlab_inputs(args.export_matlab)
        print(f"Exported MATLAB inputs to {args.export_matlab}")


if __name__ == "__main__":
    main()
