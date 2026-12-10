"""Shared sampled values, source coordinates and edge selection for MTF views."""

from colorsys import hls_to_rgb
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from support.export_metadata import measurement
from support.mtf import frequency_in_pixels


@dataclass(frozen=True)
class SliceAxis:
    values: np.ndarray  # indexed by original source slice
    order: np.ndarray  # display order, retaining source identity at repeated Z
    label: str
    note: str


@dataclass(frozen=True, eq=False)
class MtfPeaks:
    values: np.ndarray
    slice_indices: np.ndarray  # original source index; -1 when all values are missing


def peak_mtf(values, eligible=None):
    """Maximum eligible finite value; exact ties use the first source slice."""
    peaks = np.full(values.shape[1], np.nan)
    indices = np.full(values.shape[1], -1, dtype=np.intp)
    if values.shape[0]:
        finite = np.isfinite(values)
        if eligible is not None:
            finite &= eligible
        usable = finite.any(axis=0)
        candidates = np.argmax(np.where(finite, values, -np.inf), axis=0)
        indices[usable] = candidates[usable]
        peaks[usable] = values[candidates[usable], np.flatnonzero(usable)]
    peaks.setflags(write=False)
    indices.setflags(write=False)
    return MtfPeaks(peaks, indices)


def slice_axis(records, count):
    positions = [measurement(record, "z") for record in records]
    usable = (len(positions) == count and all(
        isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
        and math.isfinite(value) for value in positions))
    if usable and count:
        values = np.array(positions, dtype=float)
        return SliceAxis(values, np.argsort(values, kind="stable"), "Z position (µm)", "Recorded Z (µm)")
    values = np.arange(count, dtype=float)
    return SliceAxis(values, np.arange(count), "Slice index", "Z incomplete or unavailable; using slice index.")


def edge_style(index):
    """A deterministic colour/style shared by annotations, selector and plot."""
    rgb = hls_to_rgb((0.56 + index * 0.61803398875) % 1, .43, .8)
    colour = "#" + "".join(f"{round(channel * 255):02x}" for channel in rgb)
    return colour, ("-", "--", ":", "-.")[(index // 10) % 4]


class MtfPresentation:
    def __init__(self):
        self.result = None
        self.frequency_lpmm = 1000.0
        self.edge_ids = ()
        self.values = np.empty((0, 0))
        self.eligible = np.empty((0, 0), dtype=bool)
        self.peaks = peak_mtf(self.values)
        self.axis = slice_axis((), 0)
        self.selected = set()
        self._selection_initialized = False
        self.revision = 0

    def set_result(self, result, *, reset_selection=False):
        if reset_selection:
            self.selected.clear()
            self._selection_initialized = False
        self.result = result
        self.edge_ids = tuple(row.region_id for row in result.slices[0]) if result and result.slices else ()
        self.axis = slice_axis(result.slice_metadata, len(result.slices)) if result else slice_axis((), 0)
        if result:
            if not self._selection_initialized:
                self.selected = set(self.edge_ids[:4])
                self._selection_initialized = True
            else:
                self.selected.intersection_update(self.edge_ids)
        self._sample()
        self.revision += 1

    def set_frequency(self, frequency):
        frequency_in_pixels(frequency, 1)
        if frequency != self.frequency_lpmm:
            self.frequency_lpmm = frequency
            self._sample()
            self.revision += 1

    def _sample(self):
        self.values = np.full((len(self.result.slices), len(self.edge_ids)), np.nan) if self.result else np.empty((0, 0))
        self.eligible = np.zeros(self.values.shape, dtype=bool)
        if self.result:
            for slice_index, rows in enumerate(self.result.slices):
                for edge_index, row in enumerate(rows):
                    if row.curve is not None:
                        self.values[slice_index, edge_index] = row.curve.value_at(
                            self.frequency_lpmm, self.result.settings.sampling_um)
                        self.eligible[slice_index, edge_index] = row.usable and np.isfinite(
                            self.values[slice_index, edge_index])
        self.values.setflags(write=False)
        self.eligible.setflags(write=False)
        self.peaks = peak_mtf(self.values, self.eligible)

    def best_slice(self, identifier):
        if identifier not in self.edge_ids:
            return None
        index = int(self.peaks.slice_indices[self.edge_ids.index(identifier)])
        return index if index >= 0 else None

    def select(self, identifiers):
        selected = set(identifiers).intersection(self.edge_ids)
        if selected == self.selected:
            return False
        self.selected = selected
        self._selection_initialized = True
        self.revision += 1
        return True

    def toggle(self, identifier):
        return self.select(self.selected.symmetric_difference((identifier,)))

    def region_at(self, x, y):
        if self.result is None or x is None or y is None:
            return None
        candidates = []
        for row in self.result.slices[0]:
            x0, y0, x1, y1 = row.bounds
            if x0 - .5 <= x < x1 - .5 and y0 - .5 <= y < y1 - .5:
                distance = (x - (x0 + x1 - 1) / 2) ** 2 + (y - (y0 + y1 - 1) / 2) ** 2
                candidates.append((distance, row.region_id))
        return min(candidates)[1] if candidates else None
