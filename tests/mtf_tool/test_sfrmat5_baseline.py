"""Reproducible reference inputs/outputs; no assertion that the app matches ISO."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tools.mtf_reference import common
from tools.mtf_reference.common import (FIXTURES, ROOT, load_inputs, pack_array,
                                        sample_curve, sha256, unpack_array, verify_sources)
from tools.mtf_reference.compare_current import compare_case, curve_differences
from tools.mtf_reference.fixture_set import export_matlab_inputs, make_pixels


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def assert_equivalent(actual, expected):
    """Check intermediate arrays too; preserve each kind of non-finite result."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        if "nan_indices" in expected:
            assert actual["shape"] == expected["shape"]
            for field in ("nan_indices", "positive_infinity_indices", "negative_infinity_indices"):
                assert actual[field] == expected[field]
            np.testing.assert_allclose(unpack_array(actual), unpack_array(expected),
                                       rtol=1e-10, atol=1e-10, equal_nan=True)
        else:
            for key in expected:
                assert_equivalent(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_equivalent(a, b)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-10)
    else:
        assert actual == expected


def run_tool(module, *arguments, timeout=90):
    result = subprocess.run([sys.executable, "-B", "-m", module, *map(str, arguments)],
                            cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_sources_are_pinned_and_reference_is_explicitly_python_only():
    lock = verify_sources()
    baseline = read_json(FIXTURES / "python_reference.json")
    assert baseline["source_archive_sha256"] == lock["references"]["python"]["archive_sha256"]
    assert baseline["inputs_manifest_sha256"] == sha256(FIXTURES / "inputs.json")
    assert baseline["reference_kind"] == "author_python_release_candidate"
    assert baseline["matlab_executed"] is False
    assert baseline["matlab_parity_verified"] is False
    assert baseline["blocked_io_calls"] == []
    assert baseline["profile"] == common.PROFILE


@pytest.mark.parametrize("autocrlf", ["true", "false"])
@pytest.mark.parametrize("name", ["inputs.json", "python_reference.json", "current_engine_comparison.json"])
def test_git_preserves_frozen_fixture_bytes_with_either_line_ending_setting(name, autocrlf):
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("Git checkout required to check fixture storage rules.")
    path = (FIXTURES / name).relative_to(ROOT).as_posix()
    raw = subprocess.check_output(["git", "hash-object", "--no-filters", "--", path], cwd=ROOT)
    filtered = subprocess.check_output(
        ["git", "-c", f"core.autocrlf={autocrlf}", "hash-object", "--", path], cwd=ROOT)
    assert filtered == raw, "Git line-ending conversion would invalidate frozen reference hashes."


def test_source_hash_failure_is_not_ignored(tmp_path, monkeypatch):
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    source = vendor / "sample.py"
    source.write_text("original\n")
    lock = {"references": {"sample": {"files": {
        "vendor/sample.py": {"sha256": sha256(source)}}}}}
    (tmp_path / "reference.lock.json").write_text(json.dumps(lock))
    monkeypatch.setattr(common, "HERE", tmp_path)
    common.verify_sources()
    source.write_text("changed\n")
    with pytest.raises(ValueError, match="source changed"):
        common.verify_sources()


@pytest.mark.parametrize("case,pixels", load_inputs()[1], ids=lambda value: value["id"] if isinstance(value, dict) else None)
def test_frozen_input_is_reproducible_and_immutable(case, pixels):
    np.testing.assert_array_equal(make_pixels(case["kind"], case["parameters"]), pixels)
    assert not pixels.flags.writeable


def test_input_digest_rejects_changed_pixels(tmp_path):
    manifest, cases = load_inputs()
    (tmp_path / "inputs.json").write_text(json.dumps(manifest))
    arrays = {case["id"]: pixels.copy() for case, pixels in cases}
    arrays["standard_vertical"][0, 0] ^= 1
    np.savez_compressed(tmp_path / "pixels.npz", **arrays)
    with pytest.raises(ValueError, match="Input pixels changed"):
        load_inputs(tmp_path)


def test_nonfinite_arrays_round_trip_without_turning_missing_into_zero():
    array = np.array([[1, np.nan], [np.inf, -np.inf]])
    record = pack_array(array)
    assert record["values"] == [1, None, None, None]
    np.testing.assert_equal(unpack_array(record), array)
    broken = deepcopy(record)
    broken["nan_indices"] = []
    with pytest.raises(ValueError, match="Unspecified non-finite"):
        unpack_array(broken)


def test_sampling_and_comparison_keep_gaps_and_no_extrapolation():
    curve = np.array([[0, 1], [.1, .8], [.2, np.nan], [.3, .2], [.4, np.inf]])
    assert sample_curve(curve, .05) == pytest.approx(.9)
    assert sample_curve(curve, .1) == .8
    for frequency in (-.01, .15, .2, .35, .4, .41):
        assert sample_curve(curve, frequency) is None
    result = curve_differences(np.array([[0, 1], [.1, .8], [.2, .5], [.3, .2]]), curve, .5)
    assert result == {"reference_samples": 4, "compared_samples": 3,
                      "missing_pairs": 1, "max_absolute_difference": 0}


def test_reference_replays_all_outputs_and_intermediate_traces(tmp_path):
    output = tmp_path / "replay.json"
    run_tool("tools.mtf_reference.run_python", "--output", output)
    replay = read_json(output)
    baseline = read_json(FIXTURES / "python_reference.json")
    assert_equivalent(replay["cases"], baseline["cases"])
    assert replay["blocked_io_calls"] == []


@pytest.mark.parametrize("identifier", ["sharp_vertical", "standard_vertical", "negative_eight_degrees",
                                        "positive_eight_degrees", "defocused", "thirty_degrees",
                                        "forty_four_degrees"])
def test_reference_clean_edges_match_independent_analytic_response(identifier):
    records = {row["id"]: row for row in read_json(FIXTURES / "python_reference.json")["cases"]}
    cases = {case["id"]: case for case, _ in load_inputs()[1]}
    parameters = cases[identifier]["parameters"]
    sigma = parameters.get("sigma", .8)
    angle = np.radians(parameters.get("angle_deg", 5))
    dat = unpack_array(records[identifier]["dat"])
    dat = dat[dat[:, 0] <= .5]
    frequency = dat[:, 0]
    # Continuous Gaussian blur times the square-pixel aperture. Quantisation,
    # finite profile windows and projection bins make this an approximation.
    expected = (np.exp(-2 * np.pi ** 2 * sigma ** 2 * frequency ** 2)
                * abs(np.sinc(frequency * np.cos(angle)) * np.sinc(frequency * np.sin(angle))))
    assert np.max(abs(dat[:, 1] - expected)) < .035


def test_passive_trace_does_not_change_any_return_value(tmp_path):
    output = tmp_path / "untraced.json"
    run_tool("tools.mtf_reference.run_python", "--no-trace", "--output", output)
    plain = read_json(output)
    traced = read_json(FIXTURES / "python_reference.json")
    assert len(plain["cases"]) == len(traced["cases"]) == 24
    for a, b in zip(plain["cases"], traced["cases"]):
        assert a["trace"] == {}
        # Flags from passive local-variable observations are intentionally absent.
        assert_equivalent({k: v for k, v in a.items() if k not in ("trace", "flags")},
                          {k: v for k, v in b.items() if k not in ("trace", "flags")})


def test_degenerate_and_orientation_cases_are_not_false_agreements():
    baseline = read_json(FIXTURES / "python_reference.json")
    reference = {row["id"]: row for row in baseline["cases"]}
    assert reference["single_row"]["outcome"] == "exception"
    for identifier in ("near_axis", "axis_aligned", "constant_midgrey", "constant_black"):
        row = reference[identifier]
        assert row["status"] == 0 and row["sample_1000_lpmm"] == 0
        assert "upstream_undefined_response_replaced_by_zeros" in row["flags"]
    conflict = reference["orientation_conflict"]
    assert "orientation_disagrees_with_mask" in conflict["flags"]
    fake_current = {"outcome": "returned", "sample_1000_lpmm": conflict["sample_1000_lpmm"]}
    report = compare_case({"id": "orientation_conflict"}, conflict, fake_current)
    assert report["comparison_status"] == "orientation_mismatch"
    assert "absolute_difference_1000_lpmm" not in report


def test_current_engine_report_accounts_for_every_case(tmp_path):
    output = tmp_path / "comparison.json"
    run_tool("tools.mtf_reference.compare_current", "--output", output)
    report = read_json(output)
    _, cases = load_inputs()
    assert [r["id"] for r in report["comparisons"]] == [case["id"] for case, _ in cases]
    assert report["matlab_parity_verified"] is False
    assert report["current_engine_sha256"] == sha256(ROOT / "support/mtf.py")
    # Values are observations: future engine changes must not be forced to match this old baseline.
    assert all("comparison_status" in row for row in report["comparisons"])


def test_comparison_rejects_changed_reference_calibration(tmp_path):
    baseline = read_json(FIXTURES / "python_reference.json")
    baseline["inputs_manifest_sha256"] = "0" * 64
    path = tmp_path / "wrong-inputs.json"
    path.write_text(json.dumps(baseline))
    result = subprocess.run([sys.executable, "-B", "-m", "tools.mtf_reference.compare_current",
                             "--reference", str(path), "--output", str(tmp_path / "out.json")],
                            cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert "input metadata or calculation profile changed" in result.stderr
    assert not (tmp_path / "out.json").exists()


def test_matlab_export_preserves_exact_native_pixels_and_source_identity(tmp_path):
    path = tmp_path / "matlab-inputs.json"
    export_matlab_inputs(path)
    exported = read_json(path)
    _, cases = load_inputs()
    for exported_case, (case, pixels) in zip(exported["cases"], cases):
        assert exported_case["id"] == case["id"]
        np.testing.assert_array_equal(np.array(exported_case["pixels_row_major"], dtype=np.uint8)
                                      .reshape(exported_case["shape"]), pixels)
        assert exported_case["edge_is_vertical"] == case["edge_is_vertical"]
    assert exported["reference_archive_sha256"] == verify_sources()["references"]["matlab"]["archive_sha256"]
    with pytest.raises(FileExistsError):
        export_matlab_inputs(path)
