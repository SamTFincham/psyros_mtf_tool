"""Worker, raw curves and quality-aware peaks with frozen historical controls."""

from dataclasses import replace
import json

import numpy as np
import pytest

from support.mtf_analysis import AnalysisInput, AnalysisJob, calculate_region
from support.mtf_mask import EdgeRegion, MaskSettings
from support.mtf_presentation import MtfPresentation
from tools.mtf_reference.common import FIXTURES, load_inputs, sample_curve, unpack_array


PIXELS = {case["id"]: pixels for case, pixels in load_inputs()[1]}
REFERENCE = {case["id"]: case for case in json.loads(
    (FIXTURES / "current_engine_comparison.json").read_text())["current_engine_cases"]}
SAMPLING_UM = .11924764148611074
LEFT_CASES = ("curved_edge", "defocused", "constant_black", "sharp_vertical", "sharp_vertical")


@pytest.fixture
def completed_job():
    images = []
    for identifier in LEFT_CASES:
        image = np.full((128, 224), 100, dtype=np.uint8)
        image[:, :96] = PIXELS[identifier]
        image[:96, 96:] = PIXELS["standard_horizontal"]
        image.setflags(write=False)
        images.append(image)
    regions = (EdgeRegion("R1C1:left", "left", (0, 0, 96, 128), True),
               EdgeRegion("R1C2:top", "top", (96, 0, 224, 96), False),
               EdgeRegion("R1C2:bottom", "bottom", (96, 96, 224, 128), False))
    metadata = tuple({"source_page_index": i, "z_position_um": z}
                     for i, z in enumerate((10, 8, 8, 9, 9)))
    settings = MaskSettings(SAMPLING_UM, 1, 2, 15.6, 9.6, 5, .7, 24, 110, 110)
    data = AnalysisInput("reference integration", tuple(images), metadata, settings, regions)
    original = tuple(image.tobytes() for image in images)
    job = AnalysisJob(data)  # Actual application default, with no injected calculator.
    job.start()
    assert job.finished.wait(5)
    assert not job.error and job.result is not None
    assert job.total == job.completed == 15 and job.snapshot is None
    assert tuple(image.tobytes() for image in images) == original
    assert all(not image.flags.writeable for image in images)
    assert job.result.slice_metadata == metadata and job.result.settings == settings
    return job


def expected_value(identifier, frequency, sampling=SAMPLING_UM):
    if identifier == "constant_black":
        return np.nan
    return sample_curve(unpack_array(REFERENCE[identifier]["dat"]), frequency * sampling / 1000)


def test_application_worker_preserves_clean_control_responses_and_source_identity(completed_job):
    result = completed_job.result
    for index, (identifier, rows) in enumerate(zip(LEFT_CASES, result.slices)):
        assert [row.region_id for row in rows] == ["R1C1:left", "R1C2:top", "R1C2:bottom"]
        assert all(row.slice_index == index for row in rows)
        for row, name in ((rows[0], identifier), (rows[1], "standard_horizontal")):
            if name == "constant_black":
                assert row.curve is None and row.error
                continue
            expected = unpack_array(REFERENCE[name]["dat"])
            assert row.curve is not None and not row.error
            band = row.curve.frequency_cpp <= .5
            earlier = np.interp(row.curve.frequency_cpp[band], expected[:,0], expected[:,1])
            np.testing.assert_allclose(row.curve.mtf[band], earlier, rtol=0, atol=.015)
            assert row.usable
            assert row.curve.value_at(1000, SAMPLING_UM) == pytest.approx(expected_value(name, 1000), abs=.003)
        assert rows[2].curve is None and rows[2].error  # All-flat region stays missing.
    # The fit remains a straight line, rather than the inactive curved candidate.
    assert result.slices[0][0].curve.value_at(1000, SAMPLING_UM) == pytest.approx(.6583129836764908, abs=.003)


def test_frequency_selection_and_best_slice_reuse_the_retained_usable_curves(completed_job):
    result = completed_job.result
    presentation = MtfPresentation()
    presentation.set_result(result)
    presentation.select(presentation.edge_ids[:2])
    selection = presentation.selected.copy()
    assert presentation.axis.label == "Z position (µm)"
    assert presentation.axis.order.tolist() == [1, 2, 3, 4, 0]
    assert presentation.best_slice("R1C1:left") == 3  # Tie with slice 4: first source slice.
    assert presentation.best_slice("R1C2:top") == 0
    assert presentation.best_slice("R1C2:bottom") is None
    for frequency in (1000, 2000):
        presentation.set_frequency(frequency)
        expected = [row[0].curve.value_at(frequency,SAMPLING_UM) if row[0].curve else np.nan
                    for row in result.slices]
        np.testing.assert_allclose(presentation.values[:, 0], expected, rtol=0, atol=0, equal_nan=True)
        np.testing.assert_allclose(presentation.values[:, 1],
                                   result.slices[0][1].curve.value_at(frequency,SAMPLING_UM))
        assert np.isnan(presentation.values[:, 2]).all()
        assert presentation.result is result and presentation.selected == selection
        assert completed_job.completed == 15
    presentation.set_frequency(100000)
    assert np.isnan(presentation.values).all()
    assert all(presentation.best_slice(identifier) is None for identifier in presentation.edge_ids)
    presentation.set_frequency(1000)
    assert presentation.best_slice("R1C1:left") == 3


def test_sampling_calibration_and_missing_z_preserve_source_identity(completed_job):
    result = completed_job.result
    presentation = MtfPresentation()
    presentation.set_result(result)
    original = presentation.values.copy()
    records = list(result.slice_metadata)
    records[1] = {"source_page_index": 1}  # One absent Z makes the whole axis use slice index.
    recalibrated = replace(result, settings=replace(result.settings, sampling_um=SAMPLING_UM * 2),
                           slice_metadata=tuple(records))
    presentation.set_result(recalibrated)
    presentation.set_frequency(500)
    np.testing.assert_allclose(presentation.values, original, equal_nan=True)
    assert presentation.axis.label == "Slice index"
    assert presentation.axis.values.tolist() == [0, 1, 2, 3, 4]
    assert presentation.best_slice("R1C1:left") == 3


def test_near_axis_raw_curve_is_retained_but_excluded_from_best_selection():
    pixels = PIXELS["near_axis"]
    region = EdgeRegion("R1C1:left", "left", (0, 0, pixels.shape[1], pixels.shape[0]), True)
    result = calculate_region(pixels, 0, region)
    assert result.curve is not None and not result.error
    expected = unpack_array(REFERENCE["near_axis"]["dat"])
    np.testing.assert_allclose(result.curve.frequency_cpp, expected[:, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.curve.mtf, expected[:, 1], rtol=1e-8, atol=1e-8, equal_nan=True)
    assert not result.usable
    assert 'phase coverage' in result.quality_reason
