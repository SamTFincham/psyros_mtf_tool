"""Geometry and source-binding checks independent of Tk and image processing."""

from dataclasses import replace
import math

import pytest

from support.mtf_mask import MaskSettings, MaskState, build_mask


@pytest.fixture
def settings():
    return MaskSettings(1.0, 2, 2, 100.0, 150.0, 0.0, 0.7, 20.0, 100.0, 100.0)


def regions(squares):
    return [r for s in squares for r in s.regions]


def test_known_grid_and_native_crop_bounds(settings):
    mask = build_mask(settings, (400, 400))
    assert [s.centre for s in mask] == [(100, 100), (250, 100), (100, 250), (250, 250)]
    assert mask[0].vertices == ((50, 50), (150, 50), (150, 150), (50, 150))
    assert {r.side: r.bounds for r in mask[0].regions} == {
        "left": (40, 65, 60, 135), "right": (140, 65, 160, 135),
        "top": (65, 40, 135, 60), "bottom": (65, 140, 135, 160),
    }
    assert len(regions(mask)) == 16
    assert len({r.identifier for r in regions(mask)}) == 16
    assert regions(mask)[0].identifier == "R1C1:left"
    assert regions(mask)[-1].identifier == "R2C2:bottom"


@pytest.mark.parametrize("angle", [-10, -5, 5, 10, 90])
def test_slant_rotates_squares_but_not_grid(settings, angle):
    mask = build_mask(replace(settings, angle_deg=angle, region_width_px=40), (400, 400))
    assert [s.centre for s in mask] == [(100, 100), (250, 100), (100, 250), (250, 250)]
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    assert mask[0].vertices[0] == pytest.approx((100 - 50 * c + 50 * s, 100 - 50 * s - 50 * c))
    # All sides stay square and retain the declared physical side length.
    for a, b in zip(mask[0].vertices, mask[0].vertices[1:] + mask[0].vertices[:1]):
        assert math.dist(a, b) == pytest.approx(100)


def test_sampling_converts_only_physical_dimensions(settings):
    other = replace(settings, sampling_um=0.12, side_um=12, pitch_um=18)
    assert build_mask(other, (400, 400)) == build_mask(settings, (400, 400))
    smaller = build_mask(replace(settings, sampling_um=2), (400, 400))
    assert smaller[1].centre == (175, 100)
    assert math.dist(smaller[0].vertices[0], smaller[0].vertices[1]) == 50
    assert smaller[0].regions[0].bounds[2] - smaller[0].regions[0].bounds[0] == 20


@pytest.mark.parametrize("angle", [0, 5, -5])
def test_one_pixel_translation_moves_every_region_and_preserves_ids(settings, angle):
    original = build_mask(replace(settings, angle_deg=angle), (400, 400))
    moved = build_mask(replace(settings, angle_deg=angle, x=101, y=99), (400, 400))
    for a, b in zip(regions(original), regions(moved)):
        assert a.identifier == b.identifier
        assert b.bounds == tuple(v + d for v, d in zip(a.bounds, (1, -1, 1, -1)))


def test_coverage_trims_ends_without_changing_width(settings):
    mask = build_mask(replace(settings, coverage=.5), (400, 400))
    assert mask[0].regions[0].bounds == (40, 75, 60, 125)


@pytest.mark.parametrize("angle,expected", [(5, (True, True, False, False)),
    (-5, (True, True, False, False)), (85, (False, False, True, True)),
    (95, (False, False, True, True)), (-95, (False, False, True, True)),
    (185, (True, True, False, False)), (275, (False, False, True, True))])
def test_edge_direction_follows_rotated_geometry_even_for_wide_crops(settings, angle, expected):
    square = build_mask(replace(settings, rows=1, columns=1, angle_deg=angle,
                                region_width_px=200), (400, 400))[0]
    assert tuple(region.is_vertical for region in square.regions) == expected
    for region in square.regions:
        x0, y0, x1, y1 = region.bounds
        # Width exceeds the edge length: aspect-ratio guessing is inverted.
        assert (x1 - x0 > y1 - y0) is region.is_vertical


def test_outside_bounds_are_retained_and_not_clipped(settings):
    mask = build_mask(replace(settings, x=0, y=0), (400, 400))
    left = mask[0].regions[0]
    assert left.bounds == (-60, -35, -40, 35)


def test_region_on_image_boundary_keeps_its_bounds(settings):
    left = build_mask(replace(settings, x=60, rows=1, columns=1), (200, 200))[0].regions[0]
    assert left.bounds[0] == 0
    assert left.bounds == (0, 65, 20, 135)


@pytest.mark.parametrize("change", [
    {"coverage": 1}, {"region_width_px": 200},
    {"angle_deg": 20, "region_width_px": 3},
    {"pitch_um": 105}, {"coverage": .001},
])
def test_all_regions_are_kept_without_quality_filtering(settings, change):
    mask = build_mask(replace(settings, **change), (400, 400))
    assert len(regions(mask)) == 16
    assert [r.identifier for r in regions(mask)] == [
        r.identifier for r in regions(build_mask(settings, (400, 400)))]


@pytest.mark.parametrize("change", [
    {"sampling_um": 0}, {"sampling_um": -1}, {"sampling_um": math.nan},
    {"side_um": math.inf}, {"pitch_um": 0}, {"region_width_px": -2},
    {"rows": 0}, {"rows": 1.5}, {"columns": True}, {"columns": -1},
    {"rows": 401}, {"coverage": 0}, {"coverage": 1.1},
    {"coverage": math.nan}, {"angle_deg": math.inf}, {"x": math.nan},
    {"y": math.inf}, {"sampling_um": 1e-308, "side_um": 1e308},
])
def test_invalid_settings_do_not_replace_last_valid_mask(settings, change):
    state = MaskState()
    state.bind_source("stack-a", (400, 400))
    state.apply(settings)
    original = state.squares
    with pytest.raises(ValueError):
        state.apply(replace(settings, **change))
    assert state.settings == settings
    assert state.squares is original


def test_source_change_or_clear_discards_placement_but_same_source_keeps_it(settings):
    state = MaskState()
    with pytest.raises(ValueError, match="Import"):
        state.apply(settings)
    state.bind_source(("file", "a.tif", 3), (400, 400))
    state.apply(settings)
    original = state.squares
    assert not state.bind_source(("file", "a.tif", 3), (400, 400))
    assert state.squares is original
    assert state.bind_source(("file", "b.tif", 3), (400, 400))
    assert state.settings is None and not state.squares
    state.apply(settings)
    assert state.bind_source(("file", "b.tif", 3), (300, 300))
    assert state.settings is None
    state.apply(settings)
    state.bind_source(None, None)
    assert state.settings is None and not state.squares
