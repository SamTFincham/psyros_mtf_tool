"""Cancellable calculation of every mask region on every original slice."""

from copy import deepcopy
from dataclasses import dataclass
from threading import Event, Thread

from support.mtf import MtfCurve, calculate_mtf
from support.mtf_mask import EdgeRegion, MaskSettings


@dataclass(frozen=True)
class AnalysisInput:
    source_key: object
    images: tuple
    slice_metadata: tuple
    settings: MaskSettings
    regions: tuple[EdgeRegion, ...]

    @classmethod
    def capture(cls, source_key, images, slice_metadata, mask_state):
        if not images or mask_state.settings is None or not mask_state.squares:
            raise ValueError("Import a stack, then generate and align its mask first.")
        # Image buffers are owned by the loader and never written by analysis.
        # Keep their references, avoiding a second full copy of a large stack.
        return cls(source_key, tuple(images), tuple(deepcopy(slice_metadata)),
                   mask_state.settings,
                   tuple(region for square in mask_state.squares for region in square.regions))


@dataclass(frozen=True)
class RegionResult:
    slice_index: int
    region_id: str
    bounds: tuple[int, int, int, int]
    curve: MtfCurve | None
    error: str = ""

    @property
    def quality_status(self):
        return self.curve.quality.status if self.curve is not None else "failed"

    @property
    def usable(self):
        return self.curve is not None and self.curve.quality.usable

    @property
    def quality_reason(self):
        return "; ".join(self.curve.quality.reasons) if self.curve is not None else self.error


@dataclass(frozen=True)
class AnalysisResult:
    source_key: object
    slice_metadata: tuple
    settings: MaskSettings
    slices: tuple[tuple[RegionResult, ...], ...]


def calculate_region(image, slice_index, region, calculator=calculate_mtf):
    """Attempt the exact crop; errors belong to this result, not the stack."""
    try:
        x0, y0, x1, y1 = region.bounds
        height, width = image.shape
        if x0 >= x1 or y0 >= y1:
            raise ValueError("Crop is empty.")
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            raise ValueError("Crop extends outside the image.")
        # Injected calculators retain the simple orientation-only contract.
        options = {"edge_is_vertical": region.is_vertical}
        if calculator is calculate_mtf:
            options["expected_angle_deg"] = region.expected_angle_deg
        curve = calculator(image[y0:y1, x0:x1], **options)
        return RegionResult(slice_index, region.identifier, region.bounds, curve)
    except Exception as exc:
        # A failed fit, unavailable crop or numerical error must not abort
        # other regions. KeyboardInterrupt/SystemExit are not swallowed.
        error = str(exc).strip() or type(exc).__name__
        return RegionResult(slice_index, region.identifier, region.bounds, None, error[:300])


class AnalysisJob:
    """One worker; only progress and the terminal result cross into the UI.

    The worker never calls Tk. A cancelled run discards its partial results.
    Event completion makes the result available to the polling main thread.
    """

    def __init__(self, snapshot, calculator=calculate_mtf):
        self.snapshot = snapshot
        self.calculator = calculator
        self.total = len(snapshot.images) * len(snapshot.regions)
        self.completed = 0
        self.result = None
        self.error = ""
        self.cancel_requested = Event()
        self.finished = Event()
        self.thread = Thread(target=self._work, name="MTF calculation", daemon=True)

    def start(self):
        self.thread.start()

    def cancel(self):
        self.cancel_requested.set()

    def _work(self):
        try:
            slices = []
            for index, image in enumerate(self.snapshot.images):
                results = []
                for region in self.snapshot.regions:
                    if self.cancel_requested.is_set():
                        return
                    results.append(calculate_region(image, index, region, self.calculator))
                    self.completed += 1
                slices.append(tuple(results))
            if not self.cancel_requested.is_set():
                self.result = AnalysisResult(self.snapshot.source_key, self.snapshot.slice_metadata,
                                             self.snapshot.settings, tuple(slices))
        except Exception as exc:
            self.error = str(exc).strip() or type(exc).__name__
        finally:
            # Release source buffers promptly, especially when a new stack
            # replaces the one being calculated. Results retain only curves.
            self.snapshot = None
            self.finished.set()
