"""Exact crops, full stack coverage, source snapshots and worker cancellation."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from support.mtf import MtfCurve, MtfQuality
from support.mtf_analysis import AnalysisInput, AnalysisJob, calculate_region
from support.mtf_mask import EdgeRegion, MaskSettings, MaskState
from tests.mtf_tool.mtf_fixtures import noisy_defocused_edge, slanted_edge


def snapshot():
    # Coverage and width deliberately include corners and adjacent squares.
    # These regions must be attempted regardless of their image content.
    state = MaskState()
    state.bind_source(("file", "stack.tif", 3), (400, 400))
    state.apply(MaskSettings(.12, 2, 2, 12, 12, 0, 1, 100, 100, 100))
    images = tuple((np.arange(160000).reshape(400, 400) + offset).astype(np.uint8)
                   for offset in (0, 20, 50))
    for image in images:
        image.setflags(write=False)
    records = [{"source_page_index": index, "z_position_um": 10 - index,
                "nested": {"value": index}} for index in range(3)]
    return AnalysisInput.capture(state.source_key, images, records, state), state, records


def constant_curve(value=.5):
    return MtfCurve(np.array([0., .5]), np.array([1., value]), MtfQuality())


def test_every_region_and_slice_uses_exact_original_crop_despite_one_failure():
    data, state, records = snapshot()
    captured = []

    def calculator(roi, *, edge_is_vertical):
        captured.append((roi.copy(), edge_is_vertical))
        assert not roi.flags.writeable
        if len(captured) == 2:
            raise ValueError("example numerical failure")
        return constant_curve()

    original = [image.tobytes() for image in data.images]
    state.move_to(101, 102)
    records[0]["nested"]["value"] = "edited after snapshot"
    job = AnalysisJob(data, calculator)
    job.start()
    assert job.finished.wait(5)
    assert not job.error
    assert job.total == job.completed == 48
    assert job.result.settings.x == 100
    assert job.result.slice_metadata[0]["nested"]["value"] == 0
    assert [record["z_position_um"] for record in job.result.slice_metadata] == [10, 9, 8]
    assert job.result.source_key == data.source_key
    assert len(job.result.slices) == 3
    for index, image in enumerate(data.images):
        assert image.tobytes() == original[index]
        assert not image.flags.writeable
        for region_index, (region, result) in enumerate(zip(data.regions, job.result.slices[index])):
            x0, y0, x1, y1 = region.bounds
            crop, direction = captured[index * 16 + region_index]
            np.testing.assert_array_equal(crop, image[y0:y1, x0:x1])
            assert direction is region.is_vertical
            assert (result.slice_index, result.region_id, result.bounds) == (index, region.identifier, region.bounds)
    failed = job.result.slices[0][1]
    assert failed.curve is None and failed.error == "example numerical failure"
    assert sum(row.curve is not None for rows in job.result.slices for row in rows) == 47
    assert job.snapshot is None


@pytest.mark.parametrize("bounds", [(-1, 0, 10, 10), (0, -1, 10, 10), (0, 0, 97, 128),
                                   (0, 0, 96, 129), (0, 0, 0, 10)])
def test_unavailable_crops_never_wrap_or_silently_clip(bounds):
    def unexpected(_roi, *, edge_is_vertical):
        pytest.fail("An unavailable crop must not be substituted.")
    result = calculate_region(slanted_edge(), 3, EdgeRegion("R1C1:left", "left", bounds, True), unexpected)
    assert result.curve is None
    assert result.error
    assert result.bounds == bounds and result.slice_index == 3


def test_exact_image_boundaries_and_flat_region_failures():
    region = EdgeRegion("R1C1:left", "left", (0, 0, 96, 128), True)
    result = calculate_region(slanted_edge(), 0, region)
    assert result.curve is not None and not result.error
    assert np.isfinite(result.curve.value_at(1000, .12))
    failed = calculate_region(np.full((128, 96), 100, dtype=np.uint8), 1, region)
    assert failed.curve is None and "fit" in failed.error


def test_cancel_during_region_stops_next_region_and_discards_partial_result():
    data, _, _ = snapshot()
    entered, release = Event(), Event()

    def controlled(_roi, *, edge_is_vertical):
        entered.set()
        assert release.wait(5)
        return constant_curve()

    job = AnalysisJob(data, controlled)
    job.start()
    try:
        assert entered.wait(3)
        assert not job.finished.is_set()
        job.cancel()
    finally:
        release.set()
        assert job.finished.wait(5)
    assert job.completed == 1
    assert job.result is None and not job.error
    assert job.snapshot is None


def test_cancel_before_start_does_no_calculations():
    data, _, _ = snapshot()
    job = AnalysisJob(data)
    job.cancel()
    job.start()
    assert job.finished.wait(3)
    assert job.completed == 0 and job.result is None


def test_capture_requires_a_generated_mask():
    data, state, records = snapshot()
    state.bind_source("new source", (400, 400))
    with pytest.raises(ValueError, match="align"):
        AnalysisInput.capture("new source", data.images, records, state)


@pytest.mark.parametrize("angle,expected", [(5, (True, True, False, False)),
    (95, (False, False, True, True)), (185, (True, True, False, False)),
    (275, (False, False, True, True))])
def test_worker_receives_frozen_rotated_mask_directions(angle, expected):
    data, state, records = snapshot()
    state.apply(replace(state.settings, angle_deg=angle))
    captured = AnalysisInput.capture(state.source_key, data.images, records, state)
    state.apply(replace(state.settings, angle_deg=angle + 90))
    observed = []

    def calculator(_roi, *, edge_is_vertical):
        observed.append(edge_is_vertical)
        return constant_curve()

    job = AnalysisJob(captured, calculator)
    job.start()
    assert job.finished.wait(5)
    assert not job.error and job.result is not None
    assert observed == list(expected) * (len(data.images) * 4)


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
@pytest.mark.parametrize("angle", [5, 95])
def test_region_calculation_respects_mask_direction_on_noisy_defocused_edges(side, angle):
    data, state, _ = snapshot()
    state.apply(replace(state.settings, angle_deg=angle))
    region = next(region for region in state.squares[0].regions if region.side == side)
    horizontal = (side in ("top", "bottom")) != (angle == 95)
    pixels = noisy_defocused_edge(horizontal, reverse=side in ("right", "bottom"))
    region = replace(region, bounds=(0, 0, pixels.shape[1], pixels.shape[0]))
    result = calculate_region(pixels, 0, region)
    assert result.curve is not None and not result.error
    assert result.curve.value_at(1000, .12) < .05
