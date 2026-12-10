"""Cache a static mask layer while the image underneath changes slices."""

from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import RendererAgg
import numpy as np


class OverlayCache(Artist):
    def __init__(self, ax, artists):
        super().__init__()
        self.artists = artists
        self._key = None
        self._pixels = None
        self.set_zorder(3)
        ax.add_artist(self)

    def invalidate(self):
        self._key = None
        self._pixels = None
        self.stale = True

    def draw(self, renderer):
        # Matplotlib includes animated child artists when saving a figure.
        # Let those draw once at export resolution, without the cached copy.
        if self.figure.canvas.is_saving():
            return
        artists = self.artists()
        if not self.get_visible() or not artists:
            return
        if not isinstance(renderer, RendererAgg):
            for artist in artists:
                artist.draw(renderer)
            return
        key = (renderer.width, renderer.height, renderer.dpi,
               *self.axes.bbox.bounds, *self.axes.transData.get_matrix().ravel())
        if self._key != key:
            layer = RendererAgg(renderer.width, renderer.height, renderer.dpi)
            layer.clear()
            for artist in artists:
                artist.draw(layer)
            self._pixels = np.asarray(layer.buffer_rgba()).copy()
            self._key = key
        gc = renderer.new_gc()
        try:
            renderer.draw_image(gc, 0, 0, self._pixels[::-1])
        finally:
            gc.restore()
        self.stale = False
