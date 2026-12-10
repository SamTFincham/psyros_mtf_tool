"""Native-image geometry for the regular slanted-square MTF mask.

Pixel coordinates identify pixel centres (x right, y down). Crop bounds are
integer, half-open NumPy slice bounds. They are rounded outwards and never
clipped to the image. No image data is transformed by this module.
"""

from dataclasses import dataclass, replace
import math

MAX_SQUARES = 400
SIDES = ("left", "right", "top", "bottom")


@dataclass(frozen=True)
class MaskSettings:
    sampling_um: float
    rows: int
    columns: int
    side_um: float
    pitch_um: float
    angle_deg: float = 5.0
    coverage: float = 0.7
    region_width_px: float = 50.0
    x: float = 0.0
    y: float = 0.0

    def validate(self):
        for name, value in (
            ("Sampling", self.sampling_um), ("Square side", self.side_um),
            ("Grid pitch", self.pitch_um), ("Region width", self.region_width_px),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number.")
        for name, value in (("Rows", self.rows), ("Columns", self.columns)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive whole number.")
        if self.rows * self.columns > MAX_SQUARES:
            raise ValueError(f"Use at most {MAX_SQUARES} squares for the mask preview.")
        if not math.isfinite(self.coverage) or not 0 < self.coverage <= 1:
            raise ValueError("Edge coverage must be greater than 0 and at most 100%.")
        if not all(math.isfinite(v) for v in (self.angle_deg, self.x, self.y)):
            raise ValueError("Angle and X/Y position must be finite numbers.")
        side, pitch = self.side_um / self.sampling_um, self.pitch_um / self.sampling_um
        extent = max(self.rows, self.columns) * pitch + side + self.region_width_px
        if not math.isfinite(extent) or not math.isfinite(abs(self.x) + abs(self.y) + extent):
            raise ValueError("The dimensions are too large for the sampling value.")


@dataclass(frozen=True)
class EdgeRegion:
    identifier: str
    side: str
    bounds: tuple[int, int, int, int]  # x0, y0, x1, y1
    is_vertical: bool  # rotated edge direction, independent of crop aspect ratio
    expected_angle_deg: float | None = None  # atan(dx/dy), or atan(dy/dx) when transposed


@dataclass(frozen=True)
class SquareMask:
    identifier: str
    centre: tuple[float, float]
    vertices: tuple[tuple[float, float], ...]  # TL, TR, BR, BL before rotation
    regions: tuple[EdgeRegion, ...]


def _rounded_bounds(lo, hi):
    # Avoid an extra row/column from round-off at an exact integer boundary.
    def snap(v):
        nearest = round(v)
        return nearest if abs(v - nearest) < 1e-9 else v
    return math.floor(snap(lo)), math.ceil(snap(hi))


def build_mask(settings: MaskSettings, image_shape) -> tuple[SquareMask, ...]:
    """Generate four original-pixel ROIs per square, without quality screening."""
    settings.validate()
    height, width = image_shape
    if height < 1 or width < 1:
        raise ValueError("Load a non-empty image before generating a mask.")
    size = settings.side_um / settings.sampling_um
    pitch = settings.pitch_um / settings.sampling_um
    c, s = math.cos(math.radians(settings.angle_deg % 360)), math.sin(
        math.radians(settings.angle_deg % 360)
    )
    half = size / 2
    local = ((-half, -half), (half, -half), (half, half), (-half, half))

    def vertices(cx, cy):
        return tuple((cx + c * x - s * y, cy + s * x + c * y) for x, y in local)

    squares = []
    for row in range(settings.rows):
        for col in range(settings.columns):
            cx, cy = settings.x + col * pitch, settings.y + row * pitch
            verts = vertices(cx, cy)
            edges = dict(left=(verts[3], verts[0]), right=(verts[1], verts[2]),
                         top=(verts[0], verts[1]), bottom=(verts[3], verts[2]))
            regions = []
            for side, (a, b) in edges.items():
                mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                p = tuple(m + settings.coverage * (v - m) for m, v in zip((mx, my), a))
                q = tuple(m + settings.coverage * (v - m) for m, v in zip((mx, my), b))
                vertical = abs(b[1] - a[1]) >= abs(b[0] - a[0])
                across = settings.region_width_px / 2
                if vertical:
                    x0, x1 = _rounded_bounds(mx - across, mx + across)
                    y0, y1 = _rounded_bounds(min(p[1], q[1]), max(p[1], q[1]))
                else:
                    x0, x1 = _rounded_bounds(min(p[0], q[0]), max(p[0], q[0]))
                    y0, y1 = _rounded_bounds(my - across, my + across)
                regions.append(EdgeRegion(
                    f"R{row + 1}C{col + 1}:{side}", side, (x0, y0, x1, y1), vertical,
                    math.degrees(math.atan((b[0] - a[0]) / (b[1] - a[1]) if vertical
                                           else (b[1] - a[1]) / (b[0] - a[0])))
                ))
            squares.append(SquareMask(f"R{row + 1}C{col + 1}", (cx, cy), verts, tuple(regions)))
    return tuple(squares)


class MaskState:
    """Keep the last valid geometry and bind its placement to one loaded source."""

    def __init__(self):
        self.source_key = None
        self.image_shape = None
        self.settings = None
        self.squares = ()

    def bind_source(self, source_key, image_shape):
        changed = source_key != self.source_key or image_shape != self.image_shape
        if changed:
            self.settings = None
            self.squares = ()
        self.source_key, self.image_shape = source_key, image_shape
        return changed

    def apply(self, settings):
        if self.image_shape is None:
            raise ValueError("Import an image or stack first.")
        squares = build_mask(settings, self.image_shape)
        self.settings, self.squares = settings, squares

    def move_to(self, x, y):
        if self.settings is None:
            raise ValueError("Generate a mask first.")
        self.apply(replace(self.settings, x=x, y=y))
