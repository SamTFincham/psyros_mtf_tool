"""Display a native grayscale image using a raster sized to the visible viewport.

Adapted from Bagel's image view. Display reduction never changes source pixels
or image-coordinate overlays; native and enlarged views use the original pixels.
"""

import math

import cv2
from matplotlib.image import AxesImage
from matplotlib.transforms import IdentityTransform
import numpy as np


class ViewportImage(AxesImage):
    def __init__(self, axes):
        super().__init__(axes, origin="upper", interpolation="nearest", cmap="gray")
        self.set_clim(0, 255)
        self.source = None
        self._raster_key = None
        axes.set_aspect("equal", adjustable="box")
        axes.set_autoscale_on(False)
        axes.set_axis_off()
        axes.add_image(self)
        self.set_clip_path(axes.patch)

    def set_source(self, image):
        if image is self.source:
            return
        if image is not None and (image.ndim != 2 or image.dtype != np.uint8):
            raise ValueError("Display requires a grayscale uint8 image.")
        self.source = image
        self._raster_key = None
        self.stale = True

    def fit(self):
        height, width = self.source.shape
        self.axes.set_xlim(-0.5, width - 0.5)
        self.axes.set_ylim(height - 0.5, -0.5)

    def get_cursor_data(self, event):
        if self.source is not None and event.xdata is not None and event.ydata is not None:
            x, y = math.floor(event.xdata + .5), math.floor(event.ydata + .5)
            if 0 <= y < self.source.shape[0] and 0 <= x < self.source.shape[1]:
                return self.source[y, x]

    def draw(self, renderer):
        if self.source is None or not self.get_visible():
            return
        height, width = self.source.shape
        left, right = self.axes.get_xbound()
        top, bottom = self.axes.get_ybound()
        x0, x1 = max(0, math.floor(left + .5)), min(width, math.ceil(right + .5))
        y0, y1 = max(0, math.floor(top + .5)), min(height, math.ceil(bottom + .5))
        if x0 >= x1 or y0 >= y1:
            return
        if right - left >= width - 1e-7:
            x0, x1 = 0, width
        if bottom - top >= height - 1e-7:
            y0, y1 = 0, height
        w, h = x1 - x0, y1 - y0
        corners = self.axes.transData.transform([(x0-.5, y1-.5), (x1-.5, y0-.5)])
        at_edge = np.isclose(corners, self.figure.bbox.max, rtol=0, atol=1e-7)
        screen = np.where(at_edge, self.figure.canvas.get_width_height(physical=True),
                          np.rint(corners)).astype(int)
        (px0, py0), (px1, py1) = screen
        self._screen_bounds = px0, py0, px1, py1
        nx, ny = min(w, max(1, abs(px1-px0))), min(h, max(1, abs(py1-py0)))
        key = x0, x1, y0, y1, nx, ny
        if key != self._raster_key:
            pixels = self.source[y0:y1, x0:x1]
            if (nx, ny) != (w, h):
                pixels = cv2.resize(pixels, (nx, ny), interpolation=cv2.INTER_AREA)
            self.set_data(cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGBA))
            self.set_extent((x0-.5, x1-.5, y1-.5, y0-.5))
            self._raster_key = key
        super().draw(renderer)

    def make_image(self, renderer, magnification=1.0, unsampled=False):
        left, bottom, right, top = self._screen_bounds
        rgba = self.get_array()
        if magnification == 1 and not unsampled and (top-bottom, right-left) == rgba.shape[:2]:
            return rgba[::-1], left, bottom, IdentityTransform()
        return super().make_image(renderer, magnification, unsampled)
