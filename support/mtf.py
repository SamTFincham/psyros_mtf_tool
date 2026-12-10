"""Slanted-edge MTF and measurement quality from original image samples.

Pooled pixels locate the edge only; the ESF uses untouched source intensities.
Intensities are treated as linear. The pixel-aperture response is retained.
"""

from dataclasses import dataclass
import math

import numpy as np

OVERSAMPLE = 4
ALGORITHM_VERSION = "robust-edge-1"
QUALITY_VERSION = "edge-quality-1"


@dataclass(frozen=True)
class MtfQuality:
    """Frequency-independent evidence; a low MTF is not itself a rejection."""

    reasons: tuple[str, ...] = ()
    angle_deg: float = math.nan
    expected_angle_deg: float = math.nan
    residual_px: float = math.nan
    inlier_fraction: float = math.nan
    contrast_to_noise: float = math.nan
    tail_fraction: float = math.nan
    phase_cycles: float = math.nan
    bin_coverage: float = math.nan
    normalization_ratio: float = math.nan
    rows_used: int = 0
    algorithm_version: str = ALGORITHM_VERSION
    quality_version: str = QUALITY_VERSION

    @property
    def usable(self):
        return not self.reasons

    @property
    def status(self):
        return "usable" if self.usable else "unreliable"


@dataclass(frozen=True, eq=False)
class MtfCurve:
    frequency_cpp: np.ndarray
    mtf: np.ndarray
    # Curves supplied by another calculator must not silently bypass screening.
    quality: MtfQuality = MtfQuality(reasons=("Quality was not assessed",),
                                    algorithm_version="unassessed", quality_version="unassessed")

    def value_at(self, frequency_lpmm, sampling_um):
        """Interpolate adjacent samples; never extrapolate or fill missing MTF."""
        target = frequency_in_pixels(frequency_lpmm, sampling_um)
        frequency = self.frequency_cpp
        if not len(frequency) or target < frequency[0] or target > frequency[-1]:
            return math.nan
        index = int(np.searchsorted(frequency, target))
        if frequency[index] == target:
            return float(self.mtf[index])
        a, b = self.mtf[index - 1:index + 1]
        if not (np.isfinite(a) and np.isfinite(b)):
            return math.nan
        fraction = (target - frequency[index - 1]) / (frequency[index] - frequency[index - 1])
        return float(a + fraction * (b - a))


def frequency_in_pixels(frequency_lpmm, sampling_um):
    if not math.isfinite(frequency_lpmm) or frequency_lpmm < 0:
        raise ValueError("Frequency must be a finite number greater than or equal to zero.")
    if not math.isfinite(sampling_um) or sampling_um <= 0:
        raise ValueError("Sampling must be a positive finite number.")
    return frequency_lpmm * (sampling_um / 1000.0)


def _smooth(values, size, axis):
    """Small centred box filter for localisation only, without SciPy."""
    size = min(size, values.shape[axis] // 2 * 2 - 1)
    if size < 3:
        return values
    pad = [(0, 0)] * values.ndim
    pad[axis] = (size // 2, size // 2)
    padded = np.pad(values, pad, mode="edge")
    pad[axis] = (1, 0)
    cumulative = np.pad(np.cumsum(padded, axis=axis), pad, mode="constant")
    # The second padding above must only add the leading cumulative zero.
    high = [slice(None)] * values.ndim
    low = high.copy()
    high[axis], low[axis] = slice(size, None), slice(None, -size)
    return (cumulative[tuple(high)] - cumulative[tuple(low)]) / size


def _row_crossings(roi, expected_slope):
    smooth = _smooth(_smooth(roi, 9, 0), 5, 1)
    strip = max(1, roi.shape[1] // 8)
    left, right = np.median(smooth[:, :strip]), np.median(smooth[:, -strip:])
    contrast = abs(right - left)
    if contrast <= np.finfo(float).eps * max(1., np.max(np.abs(roi))) * 16:
        raise ValueError("Cannot fit an edge without measurable contrast.")
    polarity = 1 if right > left else -1
    level = (left + right) / 2
    profile = np.median(smooth, axis=0)
    centre = int(np.argmin(np.abs(profile - level)))
    rows = np.arange(len(roi))
    guide = centre + (0. if expected_slope is None else expected_slope) * (rows - rows.mean())
    a, b = polarity * (smooth[:, :-1] - level), polarity * (smooth[:, 1:] - level)
    crossing = (a <= 0) & (b > 0)
    distances = np.abs(np.arange(roi.shape[1] - 1) + .5 - guide[:, None])
    index = np.argmin(np.where(crossing, distances, np.inf), axis=1)
    valid = crossing.any(axis=1)
    positions = np.full(len(roi), np.nan)
    y = rows[valid]
    x = index[valid]
    positions[valid] = x - a[y, x] / (b[y, x] - a[y, x])
    return positions, contrast


def _fit_line(rows, positions):
    valid = np.isfinite(positions)
    if valid.sum() < 3:
        raise ValueError("Cannot fit an edge from these pixel values.")
    x, y = rows[valid], positions[valid]
    weights = np.ones(len(x))
    for _ in range(8):
        design = np.column_stack((x, np.ones(len(x))))
        root_weight = np.sqrt(weights)
        slope, intercept = np.linalg.lstsq(design * root_weight[:, None], y * root_weight, rcond=None)[0]
        residual = y - (slope * x + intercept)
        scale = max(.1, 1.4826 * np.median(np.abs(residual - np.median(residual))))
        # Tukey weights bound the influence of blemishes and wrong crossings.
        u = residual / (4.685 * scale)
        updated = np.square(np.maximum(0, 1 - u * u))
        updated[np.abs(u) >= 1] = 0
        if np.count_nonzero(updated) < 3 or np.max(np.abs(updated - weights)) < .001:
            break
        weights = updated
    inliers = np.abs(residual) <= max(.5, 3 * scale)
    rms = float(np.sqrt(np.mean(residual[inliers] ** 2)))
    return float(slope), float(intercept), rms, float(inliers.sum() / len(rows))


def _fit_edge(roi, expected_slope):
    rows = np.arange(roi.shape[0])
    positions, contrast = _row_crossings(roi, expected_slope)
    slope, intercept, residual, inliers = _fit_line(rows, positions)
    # Retain an integer number of subpixel phase cycles, as in the reference.
    nphase = int(roi.shape[0] * abs(slope))
    if nphase > 0:
        count = int(nphase / abs(slope))
        if count < roi.shape[0]:
            roi = roi[:count]
            rows = np.arange(count)
            positions, contrast = _row_crossings(roi, expected_slope)
            slope, intercept, residual, inliers = _fit_line(rows, positions)
    return roi, slope, intercept, residual, inliers, contrast


def _build_esf(roi, slope, intercept):
    rows, columns = np.mgrid[:roi.shape[0], :roi.shape[1]]
    distance = (columns - (slope * rows + intercept)) / np.sqrt(1 + slope ** 2)
    bins = np.floor(distance * OVERSAMPLE).astype(np.int64)
    bins -= bins.min()
    sums = np.bincount(bins.ravel(), weights=roi.ravel())
    counts = np.bincount(bins.ravel())
    occupied = counts > 0
    index = np.arange(len(counts))
    esf = np.interp(index, index[occupied], sums[occupied] / counts[occupied])
    populated = np.flatnonzero(counts >= 0.5 * np.median(counts[occupied]))
    retained = slice(populated[0], populated[-1] + 1)
    esf = esf[retained]
    coverage = float(occupied[retained].mean())
    if len(esf) < 3:
        raise ValueError("Too few samples to differentiate the edge spread function.")
    quarter = max(1, len(esf) // 4)
    if esf[:quarter].mean() > esf[-quarter:].mean():
        esf = esf[::-1]
    return esf, coverage


def calculate_mtf(roi, *, edge_is_vertical: bool, expected_angle_deg=None):
    """Return a complete frequency/MTF curve or raise a calculation error.

    The mask geometry supplies the edge direction. Pixel gradients cannot
    reliably determine orientation when the edge is blurred or noisy.
    Transposition changes indexing only. No image rotation, gamma adjustment,
    smoothing of the measured samples, or pixel-aperture correction is applied.
    The optional angle is atan(dx/dy), or atan(dy/dx) after transposition,
    in degrees. It guides localisation; it never replaces the measured fit.
    """
    pixels = np.asarray(roi, dtype=np.float64)
    if pixels.ndim != 2 or min(pixels.shape) < 2:
        raise ValueError("A calculation needs at least two rows and two columns.")
    if not np.isfinite(pixels).all():
        raise ValueError("Crop contains non-finite pixel values.")
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        if not edge_is_vertical:
            pixels = pixels.T
        if expected_angle_deg is not None and (not math.isfinite(expected_angle_deg)
                                               or abs(expected_angle_deg) > 45.000001):
            raise ValueError("Expected edge angle must be finite and within +/-45 degrees.")
        expected_slope = None if expected_angle_deg is None else math.tan(math.radians(expected_angle_deg))
        pixels, slope, intercept, residual, inliers, contrast = _fit_edge(pixels, expected_slope)
        esf, coverage = _build_esf(pixels, slope, intercept)
        lsf = np.zeros_like(esf)
        lsf[1:-1] = 0.5 * (esf[2:] - esf[:-2])
        lsf[0], lsf[-1] = lsf[1], lsf[-2]
        amplitude = np.abs(lsf).sum()
        if amplitude == 0:
            raise ValueError("Cannot normalise a zero line spread function.")
        centre = (np.arange(len(lsf)) * np.abs(lsf)).sum() / amplitude
        half = max(centre, len(lsf) - 1 - centre)
        position = np.clip((np.arange(len(lsf)) - centre) / (2 * half) + 0.5, 0, 1)
        window = 0.54 - 0.46 * np.cos(2 * np.pi * position)
        windowed = lsf * window
        spectrum = np.abs(np.fft.rfft(windowed))
        if spectrum[0] == 0:
            raise ValueError("Cannot normalise a zero DC response.")
        mtf = spectrum / spectrum[0]
        frequency = np.fft.rfftfreq(len(lsf), d=1.0 / OVERSAMPLE)
        correction = np.sinc(2 * frequency / OVERSAMPLE)
        # The derivative correction is singular at its zero; keep missing
        # values there rather than inventing finite or zero measurements.
        supported = correction > 0.1
        mtf = np.where(supported, mtf / np.where(supported, correction, 1), np.nan)
        quality = _quality(pixels, esf, slope, intercept, residual, inliers, contrast,
                           coverage, windowed, expected_angle_deg)
    frequency.setflags(write=False)
    mtf.setflags(write=False)
    return MtfCurve(frequency, mtf, quality)


def _quality(pixels, esf, slope, intercept, residual, inliers, contrast,
             coverage, windowed, expected_angle):
    """Conservative crop/fit criteria, independent of frequency and stack Z."""
    angle = math.degrees(math.atan(slope))
    # Robust row second differences estimate noise without counting the step
    # itself. A relative floor supports both integer pixels and scaled floats.
    noise = (float(np.median(np.abs(np.diff(pixels, n=2, axis=0)))) / 1.652
             if len(pixels) > 2 else contrast)
    noise = max(noise, np.finfo(float).eps * max(1., np.max(np.abs(pixels))) * 16)
    cnr = contrast / noise
    tenth = max(1, len(esf) // 10)
    tail = max(abs(esf[:tenth].mean() - esf[tenth:2*tenth].mean()),
               abs(esf[-tenth:].mean() - esf[-2*tenth:-tenth].mean())) / contrast
    phases = abs(slope) * (len(pixels) - 1)
    normalization = float(abs(windowed.sum()) / np.abs(windowed).sum())
    ends = np.array([intercept, intercept + slope * (len(pixels) - 1)])
    margin = min(float(ends.min()), pixels.shape[1] - 1 - float(ends.max()))
    reasons = []
    if expected_angle is not None and abs(angle - expected_angle) > 2:
        reasons.append("Fitted angle disagrees with mask by more than 2 degrees")
    if inliers < .75 or residual > 1.5:
        reasons.append("Insufficient consistent row support for a straight edge")
    if cnr < 10:
        reasons.append("Edge contrast is too low relative to pixel noise")
    if margin < 5 or tail > .05:
        reasons.append("Transition is not contained; widen or recenter the region")
    if phases < 2 or coverage < .95:
        reasons.append("Insufficient subpixel phase coverage")
    if normalization < .5:
        reasons.append("Unstable line-spread normalization")
    return MtfQuality(tuple(reasons), angle, math.nan if expected_angle is None else expected_angle,
                      residual, inliers, cnr, float(tail), float(phases), coverage,
                      normalization, len(pixels))
