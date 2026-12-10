"""Candidate numerical checks; the application continues using support.mtf."""

import importlib.util
import json
import math
import subprocess
import sys

import numpy as np
import pytest

from support import mtf, mtf_analysis, mtf_sfr
from tests.mtf_tool.mtf_fixtures import expected_mtf, noisy_defocused_edge, slanted_edge
from tools.mtf_reference.common import (FIXTURES, HERE, ROOT, load_inputs, pixels_sha256,
                                        unpack_array)
from tools.mtf_reference.compare_candidate import (EXPECTED_FAILURES, FREQUENCY_ATOL,
                                                   INTENTIONAL_DIFFERENCES, MTF_ATOL, MTF_RTOL)
from tools.mtf_reference import compare_candidate
from tools.mtf_reference.fixture_set import edge_pixels


CASES = {case["id"]: (case, pixels) for case, pixels in load_inputs()[1]}
REFERENCE = {row["id"]: row for row in json.loads((FIXTURES / "python_reference.json").read_text())["cases"]}
DIRECT = [name for name in CASES if name not in EXPECTED_FAILURES | INTENTIONAL_DIFFERENCES.keys()]


@pytest.mark.parametrize("identifier", DIRECT)
def test_candidate_matches_reference_curves_and_intermediates(identifier):
    case, pixels = CASES[identifier]
    ref = REFERENCE[identifier]
    diagnostics = {}
    curve = mtf_sfr.calculate_mtf(pixels, edge_is_vertical=case["edge_is_vertical"], diagnostics=diagnostics)
    expected = unpack_array(ref["dat"])
    np.testing.assert_allclose(curve.frequency_cpp, expected[:, 0], rtol=0, atol=FREQUENCY_ATOL)
    np.testing.assert_allclose(curve.mtf, expected[:, 1], rtol=MTF_RTOL, atol=MTF_ATOL)
    assert curve.value_at(1000, case["sampling_um"]) == pytest.approx(ref["sample_1000_lpmm"], rel=MTF_RTOL, abs=MTF_ATOL)

    trace = ref["trace"]
    intermediates = {
        "first_centroids": trace["fits"][0]["centroids"], "first_fit": trace["fits"][0]["coefficients"],
        "centroids": trace["fits"][1]["centroids"], "fit": trace["fits"][1]["coefficients"],
        "linear_fit": trace["fits"][2]["coefficients"],
        "esf": trace["projection"]["esf_before_zero_value_interpolation"],
        "counts": trace["projection"]["counts_after_empty_bin_repair"],
        "sums": trace["projection"]["sums_after_empty_bin_repair"],
        "lsf": trace["lsf_centring"]["before"], "centred_lsf": trace["lsf_centring"]["after"],
        "window": trace["final"]["window"],
        "windowed_lsf": trace["final"]["windowed_lsf_after_upstream_scale"],
        "fft_magnitude": trace["final"]["fft_magnitude"],
        "derivative_correction": trace["final"]["derivative_correction"],
    }
    for name, value in intermediates.items():
        np.testing.assert_allclose(diagnostics[name], unpack_array(value), rtol=1e-10, atol=1e-10,
                                   err_msg=f"{identifier}: {name}")
        assert not diagnostics[name].flags.writeable
    assert diagnostics["retained_rows"] == trace["final"]["cropped_shape"][0]
    assert diagnostics["empty_bins_repaired"] == trace["projection"]["empty_bins_repaired"]
    assert diagnostics["sampling_interval"] == pytest.approx(float(unpack_array(ref["del2"])), abs=1e-12)
    assert diagnostics["lsf_centre"] == float(unpack_array(trace["lsf_centring"]["input_centre"]))
    assert diagnostics["fft_dc"] == pytest.approx(float(unpack_array(trace["final"]["fft_dc"])), rel=1e-10)
    plain = mtf_sfr.calculate_mtf(pixels, edge_is_vertical=case["edge_is_vertical"])
    np.testing.assert_array_equal(plain.frequency_cpp, curve.frequency_cpp)
    np.testing.assert_array_equal(plain.mtf, curve.mtf)


@pytest.mark.parametrize("identifier", CASES)
def test_all_inputs_preserved_on_success_and_failure(identifier):
    case, pixels = CASES[identifier]
    try:
        curve = mtf_sfr.calculate_mtf(pixels, edge_is_vertical=case["edge_is_vertical"])
        assert not curve.frequency_cpp.flags.writeable and not curve.mtf.flags.writeable
    except ValueError:
        assert identifier in EXPECTED_FAILURES | {"orientation_conflict"}
    assert pixels_sha256(pixels) == case["pixels_sha256"]
    assert not pixels.flags.writeable


@pytest.mark.parametrize("identifier", sorted(EXPECTED_FAILURES))
def test_undefined_reference_responses_are_calculation_failures(identifier):
    case, pixels = CASES[identifier]
    with pytest.raises(ValueError):
        mtf_sfr.calculate_mtf(pixels, edge_is_vertical=case["edge_is_vertical"])


def test_orientation_conflict_uses_only_the_declared_edge():
    pixels = CASES["orientation_conflict"][1]
    # The unrotated mask edge lacks populated bins; do not switch to the
    # stronger perpendicular transition just because it can return a score.
    with pytest.raises(ValueError, match="Unpopulated samples"):
        mtf_sfr.calculate_mtf(pixels, edge_is_vertical=True)
    horizontal = mtf_sfr.calculate_mtf(pixels, edge_is_vertical=False)
    assert np.isfinite(horizontal.value_at(1000, .12))
    transposed = mtf_sfr.calculate_mtf(pixels.T, edge_is_vertical=True)
    np.testing.assert_array_equal(horizontal.frequency_cpp, transposed.frequency_cpp)
    np.testing.assert_array_equal(horizontal.mtf, transposed.mtf)


def test_genuine_black_pixels_preserved_and_offset_does_not_change_mtf():
    pixels = CASES["clipped_edge"][1]
    trace = {}
    curve = mtf_sfr.calculate_mtf(pixels, edge_is_vertical=True, diagnostics=trace)
    expected = unpack_array(REFERENCE["clipped_edge"]["trace"]["projection"]["esf_before_zero_value_interpolation"])
    np.testing.assert_array_equal(trace["esf"], expected)
    zeros = trace["esf"] == 0
    assert zeros.sum() == 186 and np.all(trace["original_counts"][zeros] > 0)
    # A constant intensity offset changes neither an edge's derivative nor MTF.
    shifted = mtf_sfr.calculate_mtf(pixels.astype(float) + 20, edge_is_vertical=True)
    np.testing.assert_allclose(curve.frequency_cpp, shifted.frequency_cpp, atol=1e-12, rtol=0)
    np.testing.assert_allclose(curve.mtf, shifted.mtf, atol=MTF_ATOL, rtol=MTF_RTOL)
    reference_curve = unpack_array(REFERENCE["clipped_edge"]["dat"])
    assert np.max(abs(curve.mtf - reference_curve[:, 1])) > .01


@pytest.mark.parametrize("identifier", ["sharp_vertical", "standard_vertical", "negative_eight_degrees",
                                        "positive_eight_degrees", "defocused", "thirty_degrees", "forty_four_degrees"])
def test_independent_gaussian_and_pixel_aperture_response(identifier):
    case, pixels = CASES[identifier]
    curve = mtf_sfr.calculate_mtf(pixels, edge_is_vertical=True)
    parameters = case["parameters"]
    band = curve.frequency_cpp <= .5
    expected = expected_mtf(curve.frequency_cpp[band], parameters.get("sigma", .8), parameters.get("angle_deg", 5))
    assert np.max(abs(curve.mtf[band] - expected)) < .035
    assert curve.mtf[0] == 1


@pytest.mark.parametrize("horizontal,reverse", [(False, False), (False, True), (True, False), (True, True)])
def test_noisy_defocused_edge_keeps_mask_direction(horizontal, reverse):
    pixels = noisy_defocused_edge(horizontal, reverse)
    curve = mtf_sfr.calculate_mtf(pixels, edge_is_vertical=not horizontal)
    baseline = mtf_sfr.calculate_mtf(noisy_defocused_edge(), edge_is_vertical=True)
    assert curve.value_at(1000, .12) < .05
    np.testing.assert_allclose(curve.frequency_cpp, baseline.frequency_cpp, rtol=0, atol=1e-12)
    np.testing.assert_allclose(curve.mtf, baseline.mtf, rtol=MTF_RTOL, atol=MTF_ATOL)


def test_low_contrast_and_small_angles_are_not_quality_gates():
    faint = slanted_edge().astype(float) * 1e-8 + 100
    curve = mtf_sfr.calculate_mtf(faint, edge_is_vertical=True)
    assert np.isfinite(curve.value_at(1000, .12))
    # More rows provide a complete phase cycle at the same angle as near_axis.
    pixels = edge_pixels(height=512, angle_deg=.2)
    curve = mtf_sfr.calculate_mtf(pixels, edge_is_vertical=True)
    band = curve.frequency_cpp <= .5
    assert np.max(abs(curve.mtf[band] - expected_mtf(curve.frequency_cpp[band], .8, .2))) < .035


@pytest.mark.parametrize("gain,offset", [(1e-4, 0), (2, 0), (1, 100)])
def test_intensity_gain_and_offset_preserve_response(gain, offset):
    pixels = slanted_edge()
    baseline = mtf_sfr.calculate_mtf(pixels, edge_is_vertical=True)
    actual = mtf_sfr.calculate_mtf(pixels.astype(float) * gain + offset, edge_is_vertical=True)
    np.testing.assert_allclose(actual.frequency_cpp, baseline.frequency_cpp, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual.mtf, baseline.mtf, rtol=MTF_RTOL, atol=MTF_ATOL)


def test_calibration_missing_values_and_unclamped_response():
    curve = mtf_sfr.calculate_mtf(CASES["defocused_direction_regression"][1], edge_is_vertical=True)
    assert curve.value_at(1000, .12) == curve.value_at(500, .24)
    upper = int(np.searchsorted(curve.frequency_cpp, .12))
    a, b = curve.frequency_cpp[upper - 1:upper + 1]
    x, y = curve.mtf[upper - 1:upper + 1]
    assert curve.value_at(1000, .12) == pytest.approx(x + (.12 - a) / (b - a) * (y - x))
    assert math.isnan(curve.value_at((curve.frequency_cpp[-1] + .1) * 1000 / .12, .12))
    assert curve.mtf.max() > 1
    missing = mtf.MtfCurve(np.array([0, .1, .2]), np.array([1, np.nan, .2]))
    assert math.isnan(missing.value_at(1000, .15))


@pytest.mark.parametrize("pixels", [np.zeros((0, 8)), np.zeros((8, 0)), np.zeros((5, 40)),
                                   np.zeros((40, 1)), np.zeros((6, 2)), np.zeros((8, 8, 3)),
                                   np.full((8, 8), np.nan), np.full((8, 8), np.inf),
                                   np.full((8, 8), 1 + 1j), np.full((8, 8), "1"),
                                   slanted_edge().astype(float) * 1e305])
def test_uncomputable_inputs_raise_without_fabricated_curves(pixels):
    with pytest.raises(ValueError):
        mtf_sfr.calculate_mtf(pixels, edge_is_vertical=True)


def test_explicit_direction_and_writable_strided_inputs():
    with pytest.raises(TypeError, match="edge_is_vertical"):
        mtf_sfr.calculate_mtf(slanted_edge())
    with pytest.raises(ValueError, match="boolean"):
        mtf_sfr.calculate_mtf(slanted_edge(), edge_is_vertical="vertical")
    pixels = slanted_edge().copy().T
    before = pixels.copy()
    mtf_sfr.calculate_mtf(pixels, edge_is_vertical=False)
    np.testing.assert_array_equal(pixels, before)
    assert pixels.flags.writeable


@pytest.mark.parametrize("esf", [np.ones(32), np.full(32, np.nan), np.full(32, np.inf)])
def test_undefined_profiles_are_not_replaced_with_zero_responses(esf):
    with np.errstate(invalid="ignore"), pytest.raises(ValueError):
        mtf_sfr._curve_from_esf(esf, 1, .25, None)


@pytest.mark.parametrize("slope", [.25, -.25, .25 + 1.25e-11, -.25 - 1.25e-11])
def test_projection_rounding_and_boundary_bins_match_pinned_function(slope):
    spec = importlib.util.spec_from_file_location("pinned_projection", HERE / "vendor/python/project2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pixels = np.random.default_rng(42).integers(0, 256, (32, 16)).astype(float)
    fit = np.array([slope, 5.0])
    expected, _ = module.project2(pixels, fit)
    actual = mtf_sfr._projection(pixels, fit, None)
    np.testing.assert_array_equal(actual, expected)


def test_current_application_calculator_is_not_replaced():
    assert mtf_analysis.calculate_mtf is mtf.calculate_mtf
    assert mtf_analysis.calculate_region.__defaults__[0] is mtf.calculate_mtf
    assert mtf_analysis.AnalysisJob.__init__.__defaults__[0] is mtf.calculate_mtf


def test_candidate_adds_no_reference_or_gui_runtime_dependencies():
    # support.__init__ already imports Tk through the existing configuration
    # GUI. The candidate must add no GUI/reference dependencies of its own.
    code = ("import sys; from support import mtf; before = set(sys.modules); "
            "from support.mtf_sfr import calculate_mtf; "
            "assert not any(name.startswith(('tools.', 'matplotlib', 'tkinter', 'scipy', 'openpyxl')) "
            "for name in set(sys.modules) - before)")
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_candidate_report_accounts_for_every_case_and_preserves_output(tmp_path):
    output = tmp_path / "candidate.json"
    command = [sys.executable, "-B", "-m", "tools.mtf_reference.compare_candidate", "--output", str(output)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.read_text())
    assert report["all_expectations_met"] and not report["iso_conformity_established"]
    assert not report["application_uses_candidate_engine"]
    assert report["application_engine_sha256"] == report["legacy_engine_sha256"]
    assert report["application_engine_sha256"] != report["candidate_engine_sha256"]
    assert not report["matlab_parity_verified"]
    assert [row["id"] for row in report["comparisons"]] == list(CASES)
    assert len(DIRECT) == 17
    assert sum(row["expectation"] == "python_agreement" for row in report["comparisons"]) == 17
    original = output.read_bytes()
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and output.read_bytes() == original


def test_comparison_failure_is_reported_instead_of_omitted(monkeypatch):
    def failed(*args, **kwargs):
        raise ValueError("Cannot calculate this edge.")

    monkeypatch.setattr(compare_candidate, "calculate_mtf", failed)
    case, pixels = CASES["standard_vertical"]
    result = compare_candidate.compare_case(case, pixels, REFERENCE[case["id"]])
    assert result["id"] == case["id"] and not result["passed"]
    assert result["candidate_mtf_1000_lpmm"] is None
    assert result["outcome"] == "calculation_failure"


def test_fake_zero_curve_cannot_pass_an_undefined_case(monkeypatch):
    monkeypatch.setattr(compare_candidate, "calculate_mtf",
                        lambda *args, **kwargs: mtf.MtfCurve(np.array([0, .2]), np.zeros(2)))
    case, pixels = CASES["constant_black"]
    result = compare_candidate.compare_case(case, pixels, REFERENCE[case["id"]])
    assert not result["passed"] and result["outcome"] == "returned"


def test_comparison_rejects_changed_reference_profile(tmp_path):
    reference = json.loads((FIXTURES / "python_reference.json").read_text())
    reference["profile"]["alpha"] = .5
    path = tmp_path / "changed-reference.json"
    path.write_text(json.dumps(reference))
    with pytest.raises(ValueError, match="profile"):
        compare_candidate.reference_records(FIXTURES, path)
