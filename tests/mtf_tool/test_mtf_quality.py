"""Quality gates, robust localisation and selection on independent controls."""

from dataclasses import replace
import json
import hashlib
from pathlib import Path

import numpy as np
import pytest

from support.mtf import MtfCurve, MtfQuality, calculate_mtf
from support.mtf_analysis import AnalysisResult, RegionResult, calculate_region
from support.mtf_export import CURVE_FIELDS, SCORE_FIELDS, ExportSnapshot, square_figure
from support.mtf_mask import EdgeRegion, MaskSettings, build_mask
from support.mtf_presentation import MtfPresentation
from support.mtf_plot import MtfValueOverlay, MtfZPlot
from tests.mtf_tool.mtf_fixtures import expected_mtf, noisy_defocused_edge, slanted_edge
from test_mtf_results import results_view  # noqa: F401


@pytest.mark.parametrize("sigma", [.6, 1.5, 4, 8])
@pytest.mark.parametrize("angle", [-8., -5., 5., 8.])
@pytest.mark.parametrize("horizontal", [False, True])
def test_contained_gaussian_edges_remain_usable_including_low_mtf(sigma, angle, horizontal):
    pixels = slanted_edge(sigma, angle, horizontal)
    curve = calculate_mtf(pixels, edge_is_vertical=not horizontal, expected_angle_deg=angle)
    assert curve.quality.usable, curve.quality
    assert curve.quality.angle_deg == pytest.approx(angle, abs=.12)
    assert curve.value_at(1000, .12) == pytest.approx(expected_mtf(.12, sigma, angle), abs=.035)
    if sigma == 8:
        assert curve.value_at(1000, .12) < .02


def test_declared_angle_guides_but_does_not_replace_a_conflicting_measured_angle():
    curve = calculate_mtf(slanted_edge(), edge_is_vertical=True, expected_angle_deg=-5)
    assert curve.quality.angle_deg == pytest.approx(5, abs=.1)
    assert not curve.quality.usable
    assert any("angle disagrees" in reason for reason in curve.quality.reasons)


@pytest.mark.parametrize("angle", [0, .1, 45])
def test_phase_coverage_rejects_undersampled_edges(angle):
    curve = calculate_mtf(slanted_edge(angle_deg=angle), edge_is_vertical=True, expected_angle_deg=angle)
    assert not curve.quality.usable
    assert any("phase coverage" in reason for reason in curve.quality.reasons)


def test_broad_cropped_transition_keeps_raw_curve_but_cannot_compete_for_best_z():
    curve = calculate_mtf(noisy_defocused_edge(), edge_is_vertical=True, expected_angle_deg=5)
    assert np.isfinite(curve.value_at(1000, .12))
    assert curve.value_at(1000, .12) < .05
    assert not curve.quality.usable
    assert any("not contained" in reason for reason in curve.quality.reasons)


def test_row_blemishes_do_not_drag_fit_away_from_the_clean_edge():
    pixels = slanted_edge().copy()
    # Independent occlusion: ten rows have a displaced edge plus a bright patch.
    pixels[42:52] = np.roll(pixels[42:52], 18, axis=1)
    pixels[80:84, 15:30] = 255
    curve = calculate_mtf(pixels, edge_is_vertical=True, expected_angle_deg=5)
    assert curve.quality.angle_deg == pytest.approx(5, abs=.25)
    assert curve.quality.inlier_fraction < 1
    # Quality is based on the full measurement, not solely a well-fitted subset.
    assert np.isfinite(curve.value_at(1000, .12))


def test_noise_without_an_edge_is_never_usable():
    pixels = np.random.default_rng(117).normal(100, 8, (200, 100))
    row = calculate_region(pixels, 0, EdgeRegion('R1C1:left', 'left', (0,0,100,200), True, 5))
    assert not row.usable
    assert row.quality_status in ('unreliable', 'failed')


@pytest.mark.parametrize("angle", [5, 95, 185, 275, -5])
def test_generated_regions_carry_the_actual_oriented_edge_angle(angle):
    settings = MaskSettings(.12, 1, 1, 12, 24, angle, .7, 40, 100, 100)
    square = build_mask(settings, (200, 200))[0]
    pairs = ((3,0), (1,2), (0,1), (3,2))
    for region, (i,j) in zip(square.regions, pairs):
        a, b = np.array(square.vertices[i]), np.array(square.vertices[j])
        delta = b-a
        expected = np.degrees(np.arctan(delta[0]/delta[1] if region.is_vertical else delta[1]/delta[0]))
        assert region.expected_angle_deg == pytest.approx(expected)


def test_quality_is_retained_through_frequency_updates_exports_and_all_rejected_edges():
    frequencies = np.array([0., .1, .2, .3])
    usable = MtfCurve(frequencies, np.array([1., .3, .2, .1]), MtfQuality())
    rejected = MtfCurve(frequencies, np.array([1., .99, .95, .9]),
                        MtfQuality(reasons=("Transition is not contained",)))
    bounds = (0,0,96,128)
    records = tuple({'z_position_um':z} for z in [12,10,10])
    slices = tuple((RegionResult(i, 'R1C1:left', bounds, curve),
                    RegionResult(i, 'R1C1:right', bounds, rejected))
                   for i,curve in enumerate((rejected, usable, usable)))
    p = MtfPresentation()
    p.set_result(AnalysisResult('quality', records, MaskSettings(.12,1,1,12,24), slices))
    result = p.result
    for frequency in (1000,2000,0,1000):
        p.set_frequency(frequency)
        assert p.result is result
        assert p.best_slice('R1C1:left') == 1  # Original-index tie, despite sorted/repeated Z.
        assert p.best_slice('R1C1:right') is None
        assert np.isfinite(p.values).all()  # Inspectable raw rejected values.
        assert not p.eligible[0].any() and not p.eligible[:,1].any()
        assert not p.eligible.flags.writeable
    snapshot = ExportSnapshot.capture(p)
    rows = [dict(zip(SCORE_FIELDS,row)) for row in snapshot.score_rows()]
    assert len(rows[0]) == len(SCORE_FIELDS)
    assert rows[0]['quality'] == 'unreliable' and rows[0]['best_eligible'] == 0
    assert rows[0]['mtf'] > rows[2]['mtf']
    assert rows[0]['quality_reason'] == 'Transition is not contained'
    assert rows[0]['algorithm_version'] and rows[0]['quality_version']
    assert [row['slice_index'] for row in rows if row['is_best_slice']] == [1]
    curves = [dict(zip(CURVE_FIELDS,row)) for row in snapshot.curve_rows()]
    assert len(curves) == 6*4
    figure = square_figure(snapshot,*snapshot.squares()[0])
    assert any(line.get_marker() == 'x' for line in figure.axes[0].lines)
    assert any('unreliable' in t.get_text() for t in figure.texts)
    figure.clear()
    p.set_frequency(100000)
    assert not p.eligible.any()
    assert all(p.best_slice(edge) is None for edge in p.edge_ids)
    assert all(row.curve is not None for rows in p.result.slices for row in rows)


FIXTURES = Path(__file__).parent / 'fixtures'


def test_a_curve_with_no_quality_assessment_cannot_bypass_best_selection():
    curve = MtfCurve(np.array([0.,.2]), np.array([1.,.8]))
    row = RegionResult(0,'R1C1:left',(0,0,50,100),curve)
    assert row.quality_status == 'unreliable' and not row.usable
    assert 'not assessed' in row.quality_reason
    p = MtfPresentation()
    p.set_result(AnalysisResult('unassessed', ({},), MaskSettings(.12,1,1,12,24), ((row,),)))
    assert p.best_slice(row.region_id) is None
    assert np.isfinite(p.values[0,0])


def test_unreliable_points_are_marked_and_still_navigate_to_their_original_slice():
    from matplotlib.backend_bases import MouseEvent
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    curve = MtfCurve(np.array([0.,.12,.3]), np.array([1.,.9,.5]),
                     MtfQuality(reasons=('Transition is not contained',)))
    good = replace(curve, mtf=np.array([1.,.3,.1]), quality=MtfQuality())
    bounds = (40,30,90,170)
    rows = tuple((RegionResult(i,'R1C1:left',bounds,c),) for i,c in enumerate((curve,good)))
    p = MtfPresentation()
    p.set_result(AnalysisResult('marked', ({'z_position_um':12},{'z_position_um':10}),
                               MaskSettings(.12,1,1,12,24,x=100,y=100), rows))
    figure = Figure(figsize=(7,4))
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_subplot()
    selected = []
    plot = MtfZPlot(ax,selected.append)
    plot.render(p,1)
    canvas.draw()
    line = plot.lines['R1C1:left']
    assert np.isnan(line.get_ydata()[1])  # Sorted Z puts original slice 0 last.
    marks = [artist for artist in plot.source_indices if artist.get_marker() == 'x']
    assert len(marks) == 1 and plot.source_indices[marks[0]].tolist() == [0]
    x,y = ax.transData.transform((12,.9))
    canvas.callbacks.process('button_press_event',MouseEvent('button_press_event',canvas,x,y,button=1))
    assert selected == [0]
    assert p.best_slice('R1C1:left') == 1
    overlay = MtfValueOverlay(ax)
    overlay.draw(p,0,(200,200))
    assert overlay.labels[0].get_text() == '0.900*'
    overlay.draw(p,1,(200,200))
    assert overlay.labels[0].get_text() == '0.300'
    overlay.clear()
    figure.clear()


def test_table_distinguishes_failure_from_unreliable_raw_measurement(results_view):
    v = results_view
    bad = MtfCurve(np.array([0.,.12]), np.array([1.,.9]))  # Explicitly unassessed.
    rows = (RegionResult(0,'R1C1:left',(0,0,50,100),None),
            RegionResult(0,'R1C1:right',(100,0,150,100),bad))
    v.result = AnalysisResult('table', ({},), MaskSettings(.12,1,1,12,24), (rows,))
    v.presentation.set_result(v.result)
    v.show_slice(0)
    assert v.tree.rows['R1C1:left'][1:] == ('—','Failed: No curve')
    assert v.tree.rows['R1C1:right'][1:] == ('0.90000','Unreliable: Quality was not assessed')


def test_real_false_peaks_and_focus_controls_across_all_three_stacks():
    manifest = json.loads((FIXTURES/'mtf_quality_crops.json').read_text())
    assert {case['dataset'] for case in manifest} == {'lp004-no-cover','lp004-cover','alignment-jig'}
    with np.load(FIXTURES/'mtf_quality_crops.npz', allow_pickle=False) as arrays:
        for case in manifest:
            pixels = arrays[case['key']]
            assert hashlib.sha256(pixels.tobytes()).hexdigest() == case['pixels_sha256']
            pixels.setflags(write=False)
            region = EdgeRegion(**case['region'])
            region = replace(region, bounds=(0,0,pixels.shape[1],pixels.shape[0]))
            row = calculate_region(pixels, case['slice'], region)
            assert row.curve is not None, row.error
            assert row.usable == case['focused'], (case['key'], row.quality_reason)
            if not case['focused']:
                assert 'not contained' in row.quality_reason
                if 'raw_mtf_upper_bound' in case:
                    assert row.curve.value_at(1000,case['sampling_um_per_pixel']) < case['raw_mtf_upper_bound']
