"""Matplotlib components for MTF versus Z and original-pixel annotations."""

import math

import numpy as np
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import MaxNLocator
import matplotlib.patheffects as pe

from support.mtf_mask import build_mask
from support.mtf_presentation import edge_style
from support.overlay_cache import OverlayCache


class MtfZPlot:
    def __init__(self, ax, on_index, toolbar_active=lambda: False):
        self.ax = ax
        self.on_index = on_index
        self.toolbar_active = toolbar_active
        self.lines = {}
        self.source_indices = {}
        self.cursor = None
        self.current_markers = []
        self._revision = None
        self._presentation = None
        self._index = 0
        ax.figure.canvas.mpl_connect("button_press_event", self._pick)

    def render(self, presentation, index):
        self._presentation = presentation
        rebuilt = self._revision != presentation.revision
        if rebuilt:
            self.ax.clear()
            self.lines.clear()
            self.source_indices.clear()
            self.current_markers = []
            self.cursor = None
            self.ax.set_xlabel(presentation.axis.label, fontsize=9)
            if presentation.axis.label == "Slice index":
                self.ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            self.ax.set_ylabel("MTF (ratio)", fontsize=9)
            self.ax.set_title(f"MTF at {presentation.frequency_lpmm:g} lp/mm (object plane)", fontsize=10)
            self.ax.tick_params(labelsize=8)
            self.ax.grid(True, alpha=.25)
            if presentation.result is not None:
                order = presentation.axis.order
                for column, identifier in enumerate(presentation.edge_ids):
                    if identifier not in presentation.selected:
                        continue
                    colour, style = edge_style(column)
                    raw = presentation.values[order, column]
                    usable = presentation.eligible[order, column]
                    line, = self.ax.plot(presentation.axis.values[order], np.where(usable, raw, np.nan),
                                         color=colour, linestyle=style, marker="o", markersize=4,
                                         linewidth=1.2, label=identifier)
                    self.lines[identifier] = line
                    self.source_indices[line] = order
                    rejected = np.isfinite(raw) & ~usable
                    if rejected.any():
                        marks, = self.ax.plot(presentation.axis.values[order][rejected], raw[rejected],
                            color=colour, marker="x", linestyle="none", markersize=4, alpha=.55)
                        self.source_indices[marks] = order[rejected]
                if self.lines:
                    # The scrollable edge selector remains the colour key for
                    # larger selections, without covering the data with a legend.
                    if len(self.lines) <= 8:
                        self.ax.legend(fontsize=7, loc="best")
                    self.ax.relim()
                    self.ax.autoscale_view()
                else:
                    self.ax.text(.5, .5, "Select edges to plot", transform=self.ax.transAxes,
                                 ha="center", va="center", color="gray")
                values = presentation.axis.values
                if len(values):
                    low, high = float(values.min()), float(values.max())
                    margin = (high - low) * .04 if high > low else .5
                    self.ax.set_xlim(low - margin, high + margin)
                self.cursor = self.ax.axvline(0, color="#555555", linestyle="--", linewidth=1, alpha=.65)
            else:
                self.ax.text(.5, .5, "Calculate MTF to display results", transform=self.ax.transAxes,
                             ha="center", va="center", color="gray")
            self._revision = presentation.revision
        self._show_current(index)
        return rebuilt

    def _show_current(self, index):
        self._index = index
        for marker in self.current_markers:
            marker.remove()
        self.current_markers.clear()
        p = self._presentation
        if self.cursor is None or not 0 <= index < len(p.axis.values):
            return
        x = p.axis.values[index]
        self.cursor.set_xdata([x, x])
        # Adding these rings must not alter the user's zoom or autoscale limits.
        limits = self.ax.get_xlim(), self.ax.get_ylim()
        for column, identifier in enumerate(p.edge_ids):
            value = p.values[index, column]
            if identifier in p.selected and math.isfinite(value):
                marker, = self.ax.plot([x], [value], marker="o", markersize=8, fillstyle="none",
                                       color=edge_style(column)[0], linestyle="none", scalex=False, scaley=False)
                self.current_markers.append(marker)
        self.ax.set_xlim(limits[0])
        self.ax.set_ylim(limits[1])

    def _pick(self, mouse):
        if self.toolbar_active() or mouse.button != 1 or mouse.inaxes is not self.ax:
            return
        candidates = []
        for line, source_indices in self.source_indices.items():
            points = np.column_stack((line.get_xdata(), line.get_ydata()))
            screen = self.ax.transData.transform(points)
            distances = np.sum((screen - [mouse.x, mouse.y]) ** 2, axis=1)
            near = np.flatnonzero(np.isfinite(distances) & (distances <= 8 ** 2))
            candidates.extend((distances[i], int(source_indices[i])) for i in near)
        if not candidates:
            return  # A click on a connecting segment is not a measured point.
        closest = min(distance for distance, _index in candidates)
        # One mouse event selects once, independent of curve drawing order.
        indices = sorted({index for distance, index in candidates if abs(distance - closest) < .01})
        # Repeated clicks can reach distinct slices whose points coincide.
        chosen = indices[(indices.index(self._index) + 1) % len(indices)] if self._index in indices else indices[0]
        self.on_index(int(chosen))


class MtfValueOverlay:
    def __init__(self, ax):
        self.ax = ax
        self.outlines, self.rectangles, self.labels = [], [], []
        self.cache = OverlayCache(ax, lambda: self.outlines + self.rectangles + self.labels)
        self._result = None
        self._key = None

    def clear(self):
        for artist in self.outlines + self.rectangles + self.labels:
            artist.remove()
        self.outlines, self.rectangles, self.labels = [], [], []
        self._result = None
        self._key = None
        self.cache.invalidate()

    def draw(self, presentation, index, image_shape):
        result = presentation.result
        if result is None or not 0 <= index < len(result.slices):
            if self._result is not None:
                self.clear()
            return
        self._ensure_regions(result, image_shape)
        key = (presentation.revision, index)
        if self._key == key:
            return
        for column, identifier in enumerate(presentation.edge_ids):
            selected = identifier in presentation.selected
            colour = edge_style(column)[0] if selected else "#3ee3e8"
            self.rectangles[column].set_edgecolor(colour)
            self.rectangles[column].set_linewidth(2 if selected else .8)
            value = presentation.values[index, column]
            text = f"{value:.3f}" if math.isfinite(value) else "—"
            if math.isfinite(value) and not presentation.eligible[index, column]:
                text += "*"
            self.labels[column].set_text(text)
            # Keep values legible on dark and light targets. The region border
            # carries the selection colour used by the plot and edge list.
            self.labels[column].set_color("white")
        self._key = key
        self.cache.invalidate()

    def _ensure_regions(self, result, image_shape):
        if result is not self._result:
            self.clear()
            for square in build_mask(result.settings, image_shape):
                outline = Polygon(square.vertices, closed=True, fill=False, edgecolor="white", alpha=.65, linewidth=.7)
                self.ax.add_patch(outline)
                self.outlines.append(outline)
            for row in result.slices[0]:
                x0, y0, x1, y1 = row.bounds
                rectangle = Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False)
                self.ax.add_patch(rectangle)
                self.rectangles.append(rectangle)
                label = self.ax.text((x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2, "", fontsize=9,
                                     ha="center", va="center", clip_on=True,
                                     path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
                self.labels.append(label)
            for artist in self.outlines + self.rectangles + self.labels:
                artist.set_animated(True)
            self._result = result
