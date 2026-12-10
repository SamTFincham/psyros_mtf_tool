"""Compare the SFRMAT5-derived engine with the pinned Python reference."""

import argparse
import inspect
import json
from pathlib import Path
import platform

import numpy as np

from support.mtf_sfr import ENGINE_ID, calculate_mtf
from support.mtf_analysis import calculate_mtf as application_calculator
from .common import (FIXTURES, PROFILE, ROOT, load_inputs, pack_array, pixels_sha256,
                     sha256, unpack_array, verify_sources, write_json)


FREQUENCY_ATOL = 1e-12
MTF_RTOL = 1e-7
MTF_ATOL = 1e-8
EXPECTED_FAILURES = frozenset({"near_axis", "axis_aligned", "constant_midgrey",
                               "constant_black", "single_row"})
INTENTIONAL_DIFFERENCES = {
    "orientation_conflict": "mask_direction",
    "clipped_edge": "occupied_zero_intensities",
}


def reference_records(directory, path):
    lock = verify_sources()
    reference = json.loads(Path(path).read_text(encoding="utf-8"))
    if (reference.get("reference_kind") != "author_python_release_candidate"
            or reference.get("source_archive_sha256") != lock["references"]["python"]["archive_sha256"]
            or reference.get("inputs_manifest_sha256") != sha256(Path(directory) / "inputs.json")
            or reference.get("profile") != PROFILE
            or not reference.get("trace_enabled") or reference.get("blocked_io_calls")):
        raise ValueError("Reference identity, input manifest or profile does not match the pinned baseline.")
    _, cases = load_inputs(directory)
    records = {r["id"]: r for r in reference["cases"]}
    if len(records) != len(reference["cases"]) or set(records) != {c["id"] for c, _ in cases}:
        raise ValueError("Reference and input case sets differ.")
    for case, pixels in cases:
        row = records[case["id"]]
        if row["pixels_sha256"] != case["pixels_sha256"]:
            raise ValueError("Reference pixels differ from the frozen inputs.")
        canonical_hash = pixels_sha256(pixels if case["edge_is_vertical"] else pixels.T)
        if row["reference_input_sha256"] != canonical_hash:
            raise ValueError("Reference orientation differs from the input manifest.")
    return cases, records


def compare_case(case, pixels, reference):
    identifier = case["id"]
    result = {"id": identifier, "pixels_sha256": case["pixels_sha256"],
              "edge_is_vertical": case["edge_is_vertical"],
              "frequency_lpmm": case["frequency_lpmm"], "sampling_um": case["sampling_um"],
              "reference_flags": reference["flags"],
              "reference_mtf_1000_lpmm": reference["sample_1000_lpmm"]}
    diagnostics = {}
    curve = None
    try:
        curve = calculate_mtf(pixels, edge_is_vertical=case["edge_is_vertical"],
                              diagnostics=diagnostics)
        result.update(outcome="returned", curve=pack_array(np.column_stack((curve.frequency_cpp, curve.mtf))),
                      candidate_mtf_1000_lpmm=curve.value_at(case["frequency_lpmm"], case["sampling_um"]))
    except ValueError as exc:
        result.update(outcome="calculation_failure", error=str(exc), candidate_mtf_1000_lpmm=None)
    if pixels_sha256(pixels) != case["pixels_sha256"]:
        raise RuntimeError("Candidate engine modified the input pixels.")

    if identifier in EXPECTED_FAILURES:
        result.update(expectation="calculation_failure", passed=curve is None)
    elif identifier == "orientation_conflict":
        # This fixture's selected vertical edge cannot populate the required
        # profile. The reference instead rotates and measures its other edge.
        result.update(expectation="mask_direction", passed=curve is None)
    elif identifier == "clipped_edge":
        projected = unpack_array(reference["trace"]["projection"]["esf_before_zero_value_interpolation"])
        preserved = curve is not None and np.array_equal(diagnostics["esf"], projected)
        result.update(expectation="occupied_zero_intensities", passed=preserved,
                      preserved_zero_bins=int(np.count_nonzero(np.asarray(diagnostics.get("esf", [])) == 0)))
    else:
        result.update(expectation="python_agreement", passed=False)
        if reference["outcome"] != "returned" or reference["status"] != 0 or reference["flags"]:
            raise ValueError(f"Unexpected reference failure or flag in direct comparison: {identifier}")
        if curve is not None:
            expected = unpack_array(reference["dat"])
            if len(curve.mtf) == len(expected):
                frequency_delta = float(np.max(abs(curve.frequency_cpp - expected[:, 0])))
                mtf_delta = float(np.max(abs(curve.mtf - expected[:, 1])))
                result.update(max_frequency_absolute_difference=frequency_delta,
                              max_mtf_absolute_difference=mtf_delta,
                              absolute_difference_1000_lpmm=abs(result["candidate_mtf_1000_lpmm"]
                                                                - reference["sample_1000_lpmm"]),
                              passed=bool(np.allclose(curve.frequency_cpp, expected[:, 0], rtol=0, atol=FREQUENCY_ATOL)
                                          and np.allclose(curve.mtf, expected[:, 1], rtol=MTF_RTOL, atol=MTF_ATOL)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--reference", type=Path, default=FIXTURES / "python_reference.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; use a fresh path to preserve earlier comparisons.")
    cases, records = reference_records(args.fixtures, args.reference)
    comparisons = [compare_case(case, pixels, records[case["id"]]) for case, pixels in cases]
    passed = all(row["passed"] for row in comparisons)
    write_json(args.output, {
        "schema_version": 1, "purpose": "SFRMAT5-derived engine comparison against the pinned Python reference",
        "engine_id": ENGINE_ID, "candidate_engine_sha256": sha256(ROOT / "support/mtf_sfr.py"),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "application_engine_sha256": sha256(inspect.getsourcefile(application_calculator)),
        "application_uses_candidate_engine": application_calculator is calculate_mtf,
        "legacy_engine_sha256": sha256(ROOT / "support/mtf.py"),
        "reference_sha256": sha256(args.reference),
        "inputs_manifest_sha256": sha256(args.fixtures / "inputs.json"), "reference_profile": PROFILE,
        "matlab_parity_verified": False, "iso_conformity_established": False,
        "tolerances": {"frequency_atol": FREQUENCY_ATOL, "mtf_rtol": MTF_RTOL, "mtf_atol": MTF_ATOL},
        "all_expectations_met": passed, "comparisons": comparisons})
    print(json.dumps({"cases": len(comparisons), "all_expectations_met": passed, "output": str(args.output)}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
