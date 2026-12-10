"""Describe differences against the Python reference without requiring parity."""

import argparse
import json
from pathlib import Path

import numpy as np

from support.mtf import calculate_mtf
from .common import (FIXTURES, PROFILE, ROOT, load_inputs, pack_array, pixels_sha256,
                     sample_curve, sha256, unpack_array, verify_sources, write_json)


def curve_differences(reference, current, upper_frequency):
    """Compare on the reference grid; count missing pairs instead of filling them."""
    frequency = reference[:, 0]
    wanted = np.isfinite(frequency) & (frequency >= 0) & (frequency <= upper_frequency)
    selected = reference[wanted]
    pairs = [(float(value), sample_curve(current, float(f))) for f, value in selected]
    differences = [abs(a - b) for a, b in pairs if np.isfinite(a) and b is not None]
    return {"reference_samples": len(pairs), "compared_samples": len(differences),
            "missing_pairs": len(pairs) - len(differences),
            "max_absolute_difference": max(differences) if differences else None}


def compare_case(case, reference, current):
    report = {"id": case["id"], "reference_outcome": reference["outcome"],
              "current_outcome": current["outcome"], "reference_flags": reference["flags"],
              "reference_mtf_1000_lpmm": reference["sample_1000_lpmm"],
              "current_mtf_1000_lpmm": current["sample_1000_lpmm"]}
    if reference["outcome"] != "returned" or current["outcome"] != "returned":
        report["comparison_status"] = "calculation_failure"
    elif "orientation_disagrees_with_mask" in reference["flags"]:
        report["comparison_status"] = "orientation_mismatch"
    elif "upstream_undefined_response_replaced_by_zeros" in reference["flags"]:
        report["comparison_status"] = "undefined_reference_response"
    elif reference["status"] != 0:
        report["comparison_status"] = "reference_nonzero_status"
    else:
        report["comparison_status"] = "compared_not_a_parity_assertion"
        a, b = unpack_array(reference["dat"]), unpack_array(current["dat"])
        report["through_native_nyquist"] = curve_differences(a, b, .5)
        report["through_reference_band"] = curve_differences(a, b, float(a[-1, 0]))
        m1, m2 = report["reference_mtf_1000_lpmm"], report["current_mtf_1000_lpmm"]
        report["absolute_difference_1000_lpmm"] = abs(m1 - m2) if m1 is not None and m2 is not None else None
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--reference", type=Path, default=FIXTURES / "python_reference.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; use a fresh path to preserve the baseline.")
    lock = verify_sources()
    _, cases = load_inputs(args.fixtures)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if (reference["reference_kind"] != "author_python_release_candidate"
            or reference["source_archive_sha256"] != lock["references"]["python"]["archive_sha256"]):
        raise ValueError("Reference identity does not match the pinned Python source.")
    if (reference.get("inputs_manifest_sha256") != sha256(args.fixtures / "inputs.json")
            or reference.get("profile") != PROFILE):
        raise ValueError("Reference input metadata or calculation profile changed.")
    if not reference.get("trace_enabled") or reference.get("blocked_io_calls"):
        raise ValueError("Comparison requires a traced reference run with no GUI/export calls.")
    refs = {row["id"]: row for row in reference["cases"]}
    if len(refs) != len(reference["cases"]) or set(refs) != {case["id"] for case, _ in cases}:
        raise ValueError("Reference cases do not match the fixture set.")
    reports, current_records = [], []
    for case, pixels in cases:
        if refs[case["id"]]["pixels_sha256"] != case["pixels_sha256"]:
            raise ValueError(f"Reference used different input pixels: {case['id']}")
        if (refs[case["id"]]["outcome"] == "returned"
                and "final" not in refs[case["id"]]["trace"]):
            raise ValueError("A returned reference curve is missing orientation/DC observations.")
        current = {"id": case["id"], "pixels_sha256": case["pixels_sha256"]}
        try:
            curve = calculate_mtf(pixels, edge_is_vertical=case["edge_is_vertical"])
            current.update(outcome="returned", dat=pack_array(np.column_stack((curve.frequency_cpp, curve.mtf))))
            value = curve.value_at(case["frequency_lpmm"], case["sampling_um"])
            current["sample_1000_lpmm"] = float(value) if np.isfinite(value) else None
        except Exception as exc:
            current.update(outcome="exception", error_type=type(exc).__name__, error=str(exc), sample_1000_lpmm=None)
        if pixels_sha256(pixels) != case["pixels_sha256"]:
            raise RuntimeError("Application engine modified fixture pixels.")
        current_records.append(current)
        reports.append(compare_case(case, refs[case["id"]], current))
    write_json(args.output, {"schema_version": 1, "purpose": "Pre-upgrade differences, not an agreement claim",
                            "matlab_parity_verified": False,
                            "reference_sha256": sha256(args.reference),
                            "current_engine_sha256": sha256(ROOT / "support/mtf.py"),
                            "current_engine_cases": current_records, "comparisons": reports})
    statuses = {}
    for report in reports:
        status = report["comparison_status"]
        statuses[status] = statuses.get(status, 0) + 1
    print(json.dumps({"cases": len(reports), "statuses": statuses, "output": str(args.output)}))


if __name__ == "__main__":
    main()
