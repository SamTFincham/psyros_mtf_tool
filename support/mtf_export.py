"""Incremental exports of retained MTF results; no edge calculations or Tk calls."""

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from numbers import Real
from pathlib import Path
import re

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from support.export_metadata import measurement
from support.mtf import ALGORITHM_VERSION, QUALITY_VERSION
from support.mtf_analysis import AnalysisResult
from support.mtf_presentation import MtfPeaks, SliceAxis, edge_style


SCORE_FIELDS = (
    "source_file_path", "source_file_name", "source_page_index", "slice_index", "z_um",
    "square", "square_row", "square_column", "edge", "region_id",
    "crop_x0_px", "crop_y0_px", "crop_x1_px", "crop_y1_px",
    "sampling_um_per_pixel", "requested_frequency_lpmm", "requested_frequency_cpp",
    "mtf", "status", "error", "is_best_slice",
    "mask_rows", "mask_columns", "mask_side_um", "mask_pitch_um", "mask_angle_deg",
    "mask_coverage", "mask_region_width_px", "mask_x_px", "mask_y_px",
    "quality", "quality_reason", "best_eligible", "algorithm_version", "quality_version",
    "fitted_angle_deg", "expected_angle_deg", "fit_residual_px", "fit_inlier_fraction",
    "contrast_to_noise", "tail_fraction", "phase_cycles", "bin_coverage",
    "normalization_ratio", "fit_rows_used",
)
CURVE_FIELDS = (
    "slice_index", "region_id", "sample_index", "frequency_cpp", "frequency_lpmm", "mtf",
)
SIDES = ("top", "bottom", "left", "right")


def region_parts(identifier):
    match = re.fullmatch(r"(R([1-9]\d*)C([1-9]\d*)):(top|bottom|left|right)", identifier)
    if match is None:
        raise ValueError(f"Unrecognised MTF region: {identifier}")
    square, row, column, side = match.groups()
    return square, int(row), int(column), side


def finite_number(value):
    """Missing coordinates and samples are blank, not a measured zero."""
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(value):
        return value
    return ""


def csv_cell(value):
    # Keep source names/errors as text in spreadsheet applications. Numbers,
    # including negative Z coordinates, remain numeric and unrounded.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


@dataclass(frozen=True)
class ExportSnapshot:
    result: AnalysisResult
    frequency_lpmm: float
    edge_ids: tuple[str, ...]
    values: np.ndarray
    axis: SliceAxis
    peaks: MtfPeaks
    eligible: np.ndarray

    @classmethod
    def capture(cls, presentation):
        if presentation.result is None or not presentation.edge_ids:
            raise ValueError("Calculate MTF before exporting.")
        # Result curves and sampled arrays are read-only. The presentation
        # replaces them on updates, so navigation/frequency edits cannot mix runs.
        return cls(presentation.result, presentation.frequency_lpmm, presentation.edge_ids,
                   presentation.values, presentation.axis, presentation.peaks, presentation.eligible)

    def squares(self):
        groups = {}
        for column, identifier in enumerate(self.edge_ids):
            square, row, col, side = region_parts(identifier)
            groups.setdefault((row, col, square), {})[side] = column
        return tuple((key[2], groups[key]) for key in sorted(groups))

    def score_rows(self):
        settings = self.result.settings
        for index, rows in enumerate(self.result.slices):
            record = self.result.slice_metadata[index] if index < len(self.result.slice_metadata) else {}
            for column, row in enumerate(rows):
                square, square_row, square_column, side = region_parts(row.region_id)
                value = self.values[index, column]
                status = ("calculation_failed" if row.curve is None else
                          "calculated" if math.isfinite(value) else "frequency_unavailable")
                error = row.error or ("Frequency unavailable in curve" if status == "frequency_unavailable" else "")
                q = row.curve.quality if row.curve is not None else None
                yield (
                    record.get("source_file_path", ""), record.get("source_file_name", ""),
                    record.get("source_page_index", ""), row.slice_index, finite_number(measurement(record, "z")),
                    square, square_row, square_column, side, row.region_id, *row.bounds,
                    settings.sampling_um, self.frequency_lpmm,
                    self.frequency_lpmm * (settings.sampling_um / 1000.0),
                    finite_number(value), status, error, int(self.peaks.slice_indices[column] == index),
                    settings.rows, settings.columns, settings.side_um, settings.pitch_um, settings.angle_deg,
                    settings.coverage, settings.region_width_px, settings.x, settings.y,
                    row.quality_status, row.quality_reason, int(self.eligible[index, column]),
                    q.algorithm_version if q else ALGORITHM_VERSION, q.quality_version if q else QUALITY_VERSION,
                    *(finite_number(getattr(q, field, None)) for field in (
                        "angle_deg", "expected_angle_deg", "residual_px", "inlier_fraction",
                        "contrast_to_noise", "tail_fraction", "phase_cycles", "bin_coverage",
                        "normalization_ratio", "rows_used")),
                )

    def curve_rows(self):
        for rows in self.result.slices:
            for row in rows:
                if row.curve is not None:
                    for sample, (frequency, value) in enumerate(zip(row.curve.frequency_cpp, row.curve.mtf)):
                        yield (row.slice_index, row.region_id, sample, finite_number(frequency),
                               finite_number(frequency * 1000.0 / self.result.settings.sampling_um),
                               finite_number(value))


def square_figure(snapshot, square, columns):
    """A standalone figure, with common limits across this batch of squares."""
    figure = Figure(figsize=(8, 5))
    FigureCanvasAgg(figure)
    ax = figure.add_subplot()
    figure.subplots_adjust(left=.12, right=.97, bottom=.18, top=.86)
    order = snapshot.axis.order
    for side in SIDES:
        if side in columns:
            column = columns[side]
            colour, style = edge_style(column)
            raw = snapshot.values[order, column]
            usable = snapshot.eligible[order, column]
            ax.plot(snapshot.axis.values[order], np.where(usable, raw, np.nan),
                    color=colour, linestyle=style, marker="o", markersize=3,
                    linewidth=1.2, label=side)
            rejected = np.isfinite(raw) & ~usable
            if rejected.any():
                ax.plot(snapshot.axis.values[order][rejected], raw[rejected], color=colour,
                        marker="x", markersize=4, linestyle="none", alpha=.55)
    ax.set_title(f"{square} — MTF at {snapshot.frequency_lpmm:g} lp/mm (object plane)", fontsize=12)
    ax.set_xlabel(snapshot.axis.label)
    ax.set_ylabel("MTF (ratio)")
    ax.grid(True, alpha=.25)
    ax.legend(loc="best")
    if snapshot.axis.label == "Slice index":
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    low, high = float(snapshot.axis.values.min()), float(snapshot.axis.values.max())
    margin = (high - low) * .04 if high > low else .5
    ax.set_xlim(low - margin, high + margin)
    finite = snapshot.values[np.isfinite(snapshot.values)]
    low, high = (min(0., float(finite.min())), max(1., float(finite.max()))) if finite.size else (0., 1.)
    margin = (high - low) * .05
    ax.set_ylim(low - margin, high + margin)
    if not any(np.isfinite(snapshot.values[:, column]).any() for column in columns.values()):
        ax.text(.5, .5, "No MTF values available at this frequency", transform=ax.transAxes,
                ha="center", va="center", color="gray")
    figure.text(.12, .045, f"{snapshot.axis.note.rstrip('.')}. × = unreliable, excluded from Best Z.", fontsize=9)
    return figure


class MtfExport:
    """Advance one PNG or at most 512 CSV rows per event-loop callback.

    Matplotlib stays on the GUI thread; small batches allow UI events between
    files/row groups. Closing the generator closes open CSV streams immediately.
    A status file distinguishes complete exports from interrupted partial files.
    """

    def __init__(self, parent, presentation, kind):
        if kind not in {"plots", "csv"}:
            raise ValueError("Choose plots or CSV data.")
        self.snapshot = ExportSnapshot.capture(presentation)
        self.squares = self.snapshot.squares()
        self.kind = kind
        self.total = (len(self.squares) if kind == "plots" else
                      sum(1 + (len(row.curve.mtf) if row.curve is not None else 0)
                          for rows in self.snapshot.result.slices for row in rows))
        self.completed = 0
        self.state = "running"
        self.error = ""
        self.files = []
        self.folder = self._new_folder(parent, kind)
        self._iterator = self._plots() if kind == "plots" else self._csv()
        self._write_status("INCOMPLETE: export in progress")

    @staticmethod
    def _new_folder(parent, kind):
        parent = Path(parent).resolve(strict=True)
        if not parent.is_dir():
            raise ValueError("Choose an output folder.")
        stem = f"mtf_{kind}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
        for suffix in range(10000):
            folder = parent / (stem if suffix == 0 else f"{stem}_{suffix}")
            try:
                folder.mkdir()
                return folder
            except FileExistsError:
                continue
        raise FileExistsError("Cannot create a new MTF export folder.")

    def _write_status(self, status):
        pending = self.folder / "export_status.tmp"
        with pending.open("x", encoding="utf-8") as stream:
            stream.write(
                f"{status}\nFrequency: {self.snapshot.frequency_lpmm:g} object-plane lp/mm\n"
                f"Sampling: {self.snapshot.result.settings.sampling_um!r} um/image pixel\n"
                f"Progress: {self.completed}/{self.total}\n")
        # Publish the new status only after closing it successfully. A write or
        # replacement failure preserves the existing INCOMPLETE marker.
        pending.replace(self.folder / "export_status.txt")

    def _plots(self):
        for square, columns in self.squares:
            figure = square_figure(self.snapshot, square, columns)
            try:
                path = self.folder / f"{square}.png"
                with path.open("xb") as stream:
                    figure.savefig(stream, format="png", dpi=160)
                self.files.append(path)
            finally:
                figure.clear()
            self.completed += 1
            yield

    def _csv(self):
        for name, fields, rows in (("mtf_scores.csv", SCORE_FIELDS, self.snapshot.score_rows()),
                                   ("mtf_curves.csv", CURVE_FIELDS, self.snapshot.curve_rows())):
            path = self.folder / name
            with path.open("x", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                for count, row in enumerate(rows, 1):
                    writer.writerow(tuple(csv_cell(value) for value in row))
                    self.completed += 1
                    if count % 512 == 0:
                        yield
            self.files.append(path)
            yield

    def step(self):
        if self.state != "running":
            return
        try:
            next(self._iterator)
        except StopIteration:
            self._finish("complete", "COMPLETE")
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            self._finish("failed", f"INCOMPLETE: export failed: {self.error}")

    def cancel(self):
        if self.state == "running":
            self._finish("cancelled", "INCOMPLETE: export cancelled")

    def _finish(self, state, description):
        self.state = state
        try:
            self._iterator.close()
            self._write_status(description)
        except OSError as exc:
            # A full disk or disconnected drive can also prevent updating the
            # status file. Its initial INCOMPLETE marker remains in that case.
            self.state = "failed"
            self.error = self.error or str(exc)
