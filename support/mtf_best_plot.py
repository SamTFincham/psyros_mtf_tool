"""Four field grids sharing one colour scale for peak MTF or its source position."""

import math

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from support.mtf_mask import SIDES


def peak_grids(presentation, metric):
    """Map explicit region IDs to field cells, independently of result ordering."""
    if metric not in ("mtf", "z"):
        raise ValueError("Peak grid metric must be 'mtf' or 'z'.")
    result = presentation.result
    shape = (result.settings.rows, result.settings.columns) if result is not None else (0, 0)
    grids = {side: np.full(shape, np.nan) for side in SIDES}
    columns = {identifier: i for i, identifier in enumerate(presentation.edge_ids)}
    for side, grid in grids.items():
        for row, col in np.ndindex(shape):
            column = columns.get(f"R{row + 1}C{col + 1}:{side}")
            if column is None:
                continue
            index = presentation.peaks.slice_indices[column]
            if index >= 0:
                grid[row, col] = (presentation.peaks.values[column] if metric == "mtf"
                                  else presentation.axis.values[index])
        grid.setflags(write=False)
    return grids


class MtfBestPlot:
    def __init__(self, figure, metric, on_index, toolbar_active=lambda: False):
        if metric not in ("mtf", "z"):
            raise ValueError("Peak grid metric must be 'mtf' or 'z'.")
        self.figure, self.metric = figure, metric
        self.on_index, self.toolbar_active = on_index, toolbar_active
        self.axes = dict(zip(SIDES, figure.subplots(2, 2).flat))
        self.title = figure.suptitle("", fontsize=11)
        self.colour_map = ScalarMappable(norm=Normalize(0, 1), cmap="viridis")
        cmap = self.colour_map.cmap.copy()
        cmap.set_bad("#d6d6d6")
        self.colour_map.set_cmap(cmap)
        self.colourbar = figure.colorbar(self.colour_map, cax=figure.add_axes([.84, .15, .02, .7]))
        self.colourbar.ax.set_navigate(False)
        self.images, self.labels, self.grids = {}, {}, {}
        self._presentation = None
        self._peaks = None
        self._result = None
        self._press = None
        figure.canvas.mpl_connect("button_press_event", self._on_press)
        figure.canvas.mpl_connect("button_release_event", self._on_release)
        figure.canvas.mpl_connect("resize_event", self._layout)
        self._layout()

    def _layout(self, _event=None):
        # Reserve text space in points, rather than shrinking it in proportion
        # to the canvas. This keeps titles/ticks apart in short desktop windows.
        width, height = self.figure.get_size_inches() * 72
        horizontal, vertical = min(1, width / 360), min(1, height / 150)
        left, right, gap_x = np.array([34, 90, 28]) * horizontal
        top, bottom, gap_y = np.array([38, 22, 32]) * vertical
        cell_width = (width - left - right - gap_x) / 2
        cell_height = (height - top - bottom - gap_y) / 2
        for i, ax in enumerate(self.axes.values()):
            row, column = divmod(i, 2)
            ax.set_position([(left + column * (cell_width + gap_x)) / width,
                             (bottom + (1 - row) * (cell_height + gap_y)) / height,
                             cell_width / width, cell_height / height])
        full_height = height - top - bottom
        self.colourbar.ax.set_position([(width - right + 12 * horizontal) / width,
            (bottom + full_height * .05) / height, 12 * horizontal / width,
            full_height * .9 / height])
        self.title.set_y(1 - 6 * vertical / height)
        self._resize_labels()

    def render(self, presentation):
        self._presentation = presentation
        if self._peaks is presentation.peaks and self._result is presentation.result:
            return False  # Slice navigation and curve selection do not change peaks.
        self._peaks, self._result = presentation.peaks, presentation.result
        self._press = None
        self.grids = peak_grids(presentation, self.metric)
        self.images.clear()
        self.labels.clear()
        position_label = ("Best slice index" if presentation.axis.label == "Slice index"
                          else "Best Z position (µm)")
        label = "Best MTF (ratio)" if self.metric == "mtf" else position_label
        self.title.set_text(f"{label} at {presentation.frequency_lpmm:g} lp/mm (object plane)")
        values = np.concatenate([grid.ravel() for grid in self.grids.values()])
        finite = values[np.isfinite(values)]
        self.colourbar.ax.set_visible(bool(finite.size))
        if finite.size:
            low, high = float(finite.min()), float(finite.max())
            padding = max(abs(low) * .01, .001) if self.metric == "mtf" else .5
            self.colour_map.set_norm(Normalize(low, high) if low < high
                                     else Normalize(low - padding, high + padding))
            self.colourbar.set_label(label, fontsize=9)
            self.colourbar.locator = MaxNLocator(nbins=5, integer=(
                self.metric == "z" and presentation.axis.label == "Slice index"))
            formatter = ScalarFormatter(useOffset=False)
            formatter.set_scientific(False)
            self.colourbar.formatter = formatter
            self.colourbar.update_ticks()
            if low == high:
                self.colourbar.set_ticks([low])
            self.colourbar.ax.tick_params(labelsize=8)
        for side, ax in self.axes.items():
            ax.clear()
            ax.set_title(side.title(), fontsize=10)
            ax.format_coord = lambda x, y, ax=ax: self._coordinate_text(ax, x, y)
            grid = self.grids[side]
            if not grid.size:
                ax.set_axis_off()
                ax.text(.5, .5, "Calculate MTF to display results", transform=ax.transAxes,
                        ha="center", va="center", color="gray", fontsize=8)
                continue
            ax.set_axis_on()
            rows, columns = grid.shape
            self.images[side] = ax.imshow(np.ma.masked_invalid(grid), origin="upper",
                interpolation="nearest", aspect="auto", cmap=self.colour_map.cmap,
                norm=self.colour_map.norm)
            ax.set_xticks(range(columns), [f"C{i + 1}" for i in range(columns)])
            ax.set_yticks(range(rows), [f"R{i + 1}" for i in range(rows)])
            ax.tick_params(axis="both", which="both", length=0, labelsize=8)
            ax.set_xticks(np.arange(columns + 1) - .5, minor=True)
            ax.set_yticks(np.arange(rows + 1) - .5, minor=True)
            ax.grid(which="minor", color="white", linewidth=.7)
            self.labels[side] = []
            for (row, col), value in np.ndenumerate(grid):
                text = self._value_text(value)
                colour = self.colour_map.to_rgba(value) if math.isfinite(value) else self.colour_map.cmap.get_bad()
                luminance = .2126 * colour[0] + .7152 * colour[1] + .0722 * colour[2]
                self.labels[side].append(ax.text(col, row, text, ha="center", va="center",
                    color="black" if luminance > .5 else "white", fontsize=9, clip_on=True))
            ax.callbacks.connect("xlim_changed", self._resize_labels)
            ax.callbacks.connect("ylim_changed", self._resize_labels)
        self._resize_labels()
        return True

    def _value_text(self, value):
        if not math.isfinite(value):
            return "—"
        return f"{value:.3f}" if self.metric == "mtf" else f"{value:.9g}"

    def _resize_labels(self, _event=None):
        # Keep the default field readable in small windows. Zoom remains available
        # for dense masks; labels are clipped to the axes when panning.
        for side, labels in self.labels.items():
            ax = self.axes[side]
            columns = abs(ax.get_xlim()[1] - ax.get_xlim()[0])
            rows = abs(ax.get_ylim()[1] - ax.get_ylim()[0])
            box = ax.get_window_extent()
            length = max(len(label.get_text()) for label in labels)
            size = min(10, box.width / columns * .85 * 72 / self.figure.dpi / (length * .65),
                       box.height / rows * .7 * 72 / self.figure.dpi)
            for label in labels:
                label.set_fontsize(max(4.5, size))

    def region_at(self, ax, x, y):
        if self._presentation is None or self._presentation.result is None:
            return None
        if x is None or y is None or not math.isfinite(x) or not math.isfinite(y):
            return None
        for side, candidate in self.axes.items():
            if candidate is ax:
                rows, columns = self.grids[side].shape
                if -.5 <= x < columns - .5 and -.5 <= y < rows - .5:
                    return f"R{math.floor(y + .5) + 1}C{math.floor(x + .5) + 1}:{side}"
        return None

    def _coordinate_text(self, ax, x, y):
        identifier = self.region_at(ax, x, y)
        if identifier is None:
            return ""
        index = self._presentation.best_slice(identifier)
        if index is None:
            return f"{identifier}: unavailable — no reliable result at this frequency"
        column = self._presentation.edge_ids.index(identifier)
        value = self._presentation.peaks.values[column]
        position = self._presentation.axis.values[index]
        location = (f"Z {position:.12g} µm · " if self._presentation.axis.label != "Slice index" else "")
        return f"{identifier} · MTF {value:.6g} · {location}Slice {index}"

    def _on_press(self, event):
        self._press = None
        if event.button == 1 and not self.toolbar_active():
            identifier = self.region_at(event.inaxes, event.xdata, event.ydata)
            if identifier is not None:
                self._press = (identifier, event.x, event.y)

    def _on_release(self, event):
        press, self._press = self._press, None
        if press is None or event.button != 1 or self.toolbar_active():
            return
        identifier = self.region_at(event.inaxes, event.xdata, event.ydata)
        if identifier != press[0] or (event.x - press[1]) ** 2 + (event.y - press[2]) ** 2 > 25:
            return
        index = self._presentation.best_slice(identifier)
        if index is not None:
            self.on_index(index)
