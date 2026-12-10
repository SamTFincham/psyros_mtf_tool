"""Numerical comparisons, calibration and preservation of missing results."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from support.mtf import MtfCurve, calculate_mtf, frequency_in_pixels
from tests.mtf_tool.mtf_fixtures import expected_mtf, noisy_defocused_edge, slanted_edge


@pytest.mark.parametrize("sigma,angle", [(0.6, 5), (0.8, -5), (1.5, 8), (2.0, -8)])
@pytest.mark.parametrize("horizontal,reverse", [(False, False), (False, True), (True, False), (True, True)])
def test_blurred_edge_matches_analytic_mtf(sigma, angle, horizontal, reverse):
    pixels = slanted_edge(sigma, angle, horizontal, reverse)
    original = pixels.tobytes()
    curve = calculate_mtf(pixels, edge_is_vertical=not horizontal)
    band = curve.frequency_cpp <= 0.5
    expected = expected_mtf(curve.frequency_cpp[band], sigma, angle)
    # Finite crops, 4x ESF bins and 8-bit quantisation make this approximate.
    assert np.max(np.abs(curve.mtf[band] - expected)) < 0.035
    assert curve.mtf[0] == pytest.approx(1)
    assert pixels.tobytes() == original
    assert not pixels.flags.writeable
    assert not curve.frequency_cpp.flags.writeable and not curve.mtf.flags.writeable


def test_clean_controls_remain_close_to_the_frozen_earlier_reference_in_baseband():
    reference = json.loads((Path(__file__).parent / "fixtures" / "mtf_reference.json").read_text())
    for case in reference["cases"]:
        pixels = slanted_edge(**case["parameters"])
        assert hashlib.sha256(pixels.tobytes()).hexdigest() == case["pixels_sha256"]
        curve = calculate_mtf(pixels, edge_is_vertical=not case["parameters"]["horizontal"])
        expected = np.array([math.nan if x is None else x for x in case["mtf"]])
        # Preserve the historical fixture, rather than regenerating expected
        # values from the revised fit. Analytic accuracy is checked above.
        band = curve.frequency_cpp <= .5
        earlier = np.interp(curve.frequency_cpp[band], case["frequency_cpp"], expected)
        np.testing.assert_allclose(curve.mtf[band], earlier, rtol=0, atol=.015)
        assert curve.quality.usable


def test_calibration_interpolation_and_missing_values():
    curve = MtfCurve(np.array([0, .1, .2, .3, .4]), np.array([1, .8, .5, np.nan, .1]))
    assert frequency_in_pixels(1000, .12) == pytest.approx(.12)
    assert frequency_in_pixels(1000, .11924764148611074) == pytest.approx(.11924764148611074)
    assert curve.value_at(1000, .12) == pytest.approx(.74)
    assert curve.value_at(500, .24) == pytest.approx(.74)
    assert curve.value_at(0, .12) == 1
    assert curve.value_at(4000, .1) == .1
    assert math.isnan(curve.value_at(4500, .1))  # outside the curve, no end clamping
    assert math.isnan(curve.value_at(2500, .1))  # do not bridge a missing sample
    assert math.isnan(curve.value_at(3000, .1))


@pytest.mark.parametrize("frequency,sampling", [(-1, .12), (math.nan, .12), (math.inf, .12),
                                               (1000, 0), (1000, -1), (1000, math.nan)])
def test_bad_calibration_inputs(frequency, sampling):
    with pytest.raises(ValueError):
        frequency_in_pixels(frequency, sampling)


@pytest.mark.parametrize("pixels", [np.zeros((32, 30)), np.full((32, 30), 200),
                                   np.zeros((1, 20)), np.zeros((0, 20)),
                                   np.full((8, 8), np.nan)])
def test_uncomputable_input_has_no_fabricated_curve(pixels):
    with pytest.raises(ValueError):
        calculate_mtf(pixels, edge_is_vertical=True)


def test_low_contrast_is_still_calculated_and_mtf_is_not_clamped():
    pixels = slanted_edge().astype(float) * 1e-8 + 100
    curve = calculate_mtf(pixels, edge_is_vertical=True)
    assert np.isfinite(curve.value_at(1000, .12))
    # Values above 1 can arise from sharpening/noise; sampling preserves them.
    curve = MtfCurve(np.array([0, .2]), np.array([1, 1.4]))
    assert curve.value_at(1000, .1) == pytest.approx(1.2)


@pytest.mark.parametrize("horizontal,reverse", [(False, False), (False, True), (True, False), (True, True)])
def test_noisy_defocused_edge_keeps_declared_direction(horizontal, reverse):
    pixels = noisy_defocused_edge(horizontal, reverse)
    original = pixels.tobytes()
    floating = pixels.astype(float)
    gradient_x = np.abs(np.diff(floating, axis=1)).mean()
    gradient_y = np.abs(np.diff(floating, axis=0)).mean()
    assert bool(gradient_y > gradient_x) != horizontal  # The old guess is wrong.
    curve = calculate_mtf(pixels, edge_is_vertical=not horizontal)
    # At this frequency the true broad Gaussian edge has negligible response;
    # finite crops/noise permit a small residual, not the spurious large peak.
    assert curve.value_at(1000, .12) < .05
    baseline = calculate_mtf(noisy_defocused_edge(), edge_is_vertical=True)
    np.testing.assert_allclose(curve.frequency_cpp, baseline.frequency_cpp, atol=1e-12)
    np.testing.assert_allclose(curve.mtf, baseline.mtf, rtol=1e-8, atol=1e-8, equal_nan=True)
    assert pixels.tobytes() == original and not pixels.flags.writeable


def test_calculation_requires_explicit_mask_direction():
    with pytest.raises(TypeError, match="edge_is_vertical"):
        calculate_mtf(slanted_edge())
