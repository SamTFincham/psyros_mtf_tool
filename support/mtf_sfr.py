"""Separate NumPy MTF engine derived from the pinned Python SFRMAT5 candidate.

The application still uses support.mtf.calculate_mtf. This implementation uses
the same MtfCurve/calibration interface, but does not import reference tooling.
Profile: grayscale linear samples, fifth-order fit, 4x ESF, Tukey alpha=1.
Mask direction is authoritative; occupied zero-intensity bins are preserved;
undefined calculations raise ValueError. No edge-quality gates are applied.
Agreement with the Python candidate does not establish ISO conformity.

Adapted from Peter D. Burns' SFRMAT5 and Robin Jenkin's Python port.
Copyright (c) 2015 Peter D. Burns. All rights reserved.
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Full upstream notices and BSD terms: mtf_sfr_LICENSE.txt beside this module.
"""

import math

import numpy as np

from support.mtf import MtfCurve


ENGINE_ID = "sfrmat5-python-derived-v1"
FIT_ORDER = 5
OVERSAMPLE = 4


def _record(diagnostics, **values):
    if diagnostics is None:
        return
    for name, value in values.items():
        if isinstance(value, np.ndarray):
            value = value.copy()
            value.setflags(write=False)
        diagnostics[name] = value


def _round_half_away(value):
    return int(np.floor(value + .5)) if value >= 0 else int(np.ceil(value - .5))


def _tukey_alpha_one(length, centre):
    """Reference asymmetric Tukey/Hann segment, without a large temporary."""
    if not np.isfinite(centre) or abs(centre) > 2 ** 52:
        raise ValueError("Window coordinates exceed floating-point precision.")
    extended = _round_half_away(2 * max(centre, length - centre))
    if extended < 3:
        return np.ones(length)
    index = np.arange(length, dtype=float)
    if centre < length / 2:
        index += extended - length
    index = np.minimum(index, extended - 1 - index)
    half = (extended - 1) / 2
    return .5 * (1 + np.cos(np.pi * (index / half - 1)))


def _differentiate(rows, kernel):
    """Reference convolution alignment and replicated boundary derivatives."""
    length = rows.shape[1]
    start = len(kernel) // 2
    result = np.array([np.convolve(row, kernel, mode="full")[start:start + length]
                       for row in rows])
    result[:, 0] = result[:, 1]
    result[:, -1] = result[:, -2]
    return result


def _centroids(derivative, windows):
    weighted = derivative * windows
    totals = weighted.sum(axis=1)
    if not np.isfinite(totals).all() or np.any(totals == 0):
        raise ValueError("Cannot determine an edge centroid from a zero or non-finite derivative.")
    locations = (weighted * np.arange(derivative.shape[1])).sum(axis=1) / totals + .5
    if not np.isfinite(locations).all():
        raise ValueError("Edge centroids are non-finite.")
    return locations


def _polynomial_fit(locations, order):
    rows = np.arange(len(locations))
    mean, scale = rows.mean(), rows.std(ddof=1)
    scaled, _, rank, _, _ = np.polyfit((rows - mean) / scale, locations, order, full=True)
    if rank != order + 1:
        raise ValueError("Insufficient independent samples for the edge fit.")
    # Preserve the reference coefficient conversion and evaluation convention.
    coefficients = np.zeros(order + 1)
    for i in range(order + 1):
        for j in range(i + 1):
            coefficients[order - j] += (scaled[order - i] * math.comb(i, j)
                                        * (-mean) ** (i - j) / scale ** i)
    if not np.isfinite(coefficients).all():
        raise ValueError("Edge fit did not produce finite coordinates.")
    return coefficients


def _fit_edge(pixels, diagnostics):
    height, width = pixels.shape
    polarity = -1 if pixels[:, :5].sum() > pixels[:, -5:].sum() else 1
    derivative = _differentiate(pixels, polarity * np.array([.5, -.5]))
    initial_window = .95 * _tukey_alpha_one(width, (width + 1) / 2) + .05
    first_centroids = _centroids(derivative, initial_window)
    first_fit = _polynomial_fit(first_centroids, FIT_ORDER)
    centres = np.polyval(first_fit, np.arange(height))
    windows = np.array([.95 * _tukey_alpha_one(width, centre) + .05 for centre in centres])
    centroids = _centroids(derivative, windows)
    fit = _polynomial_fit(centroids, FIT_ORDER)
    linear_fit = _polynomial_fit(centroids, 1)
    _record(diagnostics, first_centroids=first_centroids, first_fit=first_fit,
            centroids=centroids, fit=fit, linear_fit=linear_fit, polarity=polarity)
    slope = abs(linear_fit[0])
    cycles = np.floor(height * slope)
    if cycles == 0:
        raise ValueError("No rows remain after whole-phase edge alignment.")
    retained_rows = min(height, _round_half_away(cycles / slope))
    if retained_rows < 1:
        raise ValueError("No rows remain after whole-phase edge alignment.")
    interval = np.cos(np.arctan(-linear_fit[0])) / OVERSAMPLE
    _record(diagnostics, retained_rows=retained_rows, sampling_interval=interval)
    return pixels[:retained_rows], fit, polarity, interval


def _projection(pixels, fit, diagnostics):
    height, width = pixels.shape
    length = width * OVERSAMPLE
    # The reference uses the polynomial's linear coefficient for the buffer
    # offset, and the separate linear fit for normal-distance frequency units.
    slope = fit[-2]
    offset = _round_half_away(OVERSAMPLE * (-(height - 1) / (1 / slope))) if slope != 0 else 0
    extra = abs(offset)
    offset = min(offset, 0)
    buffer_length = length + extra + 150
    start = _round_half_away(.5 * extra)
    if buffer_length > 2 ** 52:
        raise ValueError("Projection coordinates exceed floating-point precision.")

    displacement = np.polyval(fit, np.arange(height)) - fit[-1]
    coordinates = (np.arange(width)[:, None] - displacement[None, :]) * OVERSAMPLE
    # Upstream round(raw, 10) operates on a NumPy float64, so it uses NumPy's
    # decimal-rounding convention rather than Python float.__round__.
    coordinates = np.round(coordinates, 10)
    indices = np.clip(np.ceil(coordinates) - offset, 0, buffer_length - 1)

    # Store only output bins and the one left neighbour needed by repair.
    # This is equivalent to the reference buffer without allocating a buffer
    # proportional to an extreme polynomial coefficient.
    first = max(0, start - 1)
    stop = start + length
    selected = (indices >= first) & (indices < stop)
    local = (indices[selected] - first).astype(np.int64)
    counts = np.bincount(local, minlength=stop - first).astype(float)
    sums = np.bincount(local, weights=pixels.T[selected], minlength=stop - first)
    output_start = start - first
    _record(diagnostics, original_counts=counts[output_start:])
    empty_bins = 0
    for i in range(output_start, len(counts)):
        if counts[i] != 0:
            continue
        empty_bins += 1
        if first + i == 0:
            counts[i], sums[i] = counts[i + 1], sums[i + 1]
        elif i == len(counts) - 1:
            counts[i], sums[i] = counts[i - 1], sums[i - 1]
        else:
            counts[i] = (counts[i - 1] + counts[i + 1]) / 2
            sums[i] = (sums[i - 1] + sums[i + 1]) / 2
    counts, sums = counts[output_start:], sums[output_start:]
    if np.any(counts <= 0):
        raise ValueError("Unpopulated samples remain after edge projection.")
    esf = sums / counts
    if not np.isfinite(esf).all():
        raise ValueError("Edge projection produced non-finite samples.")
    _record(diagnostics, counts=counts, sums=sums, empty_bins_repaired=empty_bins, esf=esf)
    return esf


def _centre_lsf(lsf):
    centre = float(np.mean(np.flatnonzero(lsf == lsf.max()) + 1))
    shift = _round_half_away(centre - _round_half_away((len(lsf) + 1) / 2))
    centred = np.zeros_like(lsf)
    if shift > 0:
        centred[:-shift] = lsf[shift:]
    elif shift < 0:
        centred[-shift:] = lsf[:shift]
    else:
        centred[:] = lsf
    return centred, centre


def _derivative_correction(length):
    correction = np.ones(length)
    # Match fir2fix(n, 3), including its 1-based frequency-index convention.
    angle = np.pi * (np.arange(1, length) + 1) * 2 / (2 * (length + 1))
    correction[1:] = np.minimum(np.abs(angle / np.sin(angle)), 10)
    return correction


def _curve_from_esf(esf, polarity, interval, diagnostics):
    lsf = _differentiate(esf[None, :], polarity * np.array([.5, 0, -.5]))[0]
    if lsf[0] == 0:
        lsf[0] = lsf[1]
    elif lsf[-1] == 0:
        lsf[-1] = lsf[-2]
    if not np.isfinite(lsf).all():
        raise ValueError("Line spread function contains non-finite values.")
    centred, centre = _centre_lsf(lsf)
    window = _tukey_alpha_one(len(lsf), len(lsf) / 2)
    windowed = centred * window
    amplitude = np.abs(windowed).max()
    if amplitude == 0:
        raise ValueError("Cannot normalise a zero line spread function.")
    windowed = windowed / amplitude
    spectrum = np.abs(np.fft.fft(windowed))
    dc = spectrum[0]
    # Same scale-invariant normalisation floor as the Python reference, but
    # an undefined response is a calculation failure rather than a zero curve.
    if not np.isfinite(spectrum).all() or dc <= 1e-15:
        raise ValueError("Cannot normalise a zero or non-finite DC response.")
    half_length = len(lsf) // 2 + 1
    correction = _derivative_correction(half_length)
    output_length = int(np.floor(half_length / 2 + .5))
    mtf = (spectrum[:half_length] / dc * correction)[:output_length].copy()
    frequency = np.arange(output_length) / (interval * len(lsf))
    if not np.isfinite(mtf).all() or not np.isfinite(frequency).all():
        raise ValueError("MTF calculation produced non-finite samples.")
    _record(diagnostics, lsf=lsf, lsf_centre=centre, centred_lsf=centred, window=window,
            windowed_lsf=windowed, fft_magnitude=spectrum, fft_dc=dc,
            derivative_correction=correction)
    frequency.setflags(write=False)
    mtf.setflags(write=False)
    return MtfCurve(frequency, mtf)


def calculate_mtf(roi, *, edge_is_vertical: bool, diagnostics=None):
    """Calculate a curve without mutating samples or guessing the edge axis.

    Optional diagnostics receives read-only intermediate arrays and scalars.
    It is cleared at entry; on failure it may contain completed stages only.
    Input intensities are assumed linear; the pixel aperture is retained.
    No resampling, gamma correction, quality rejection or MTF clamping occurs.
    """
    if diagnostics is not None:
        diagnostics.clear()
    if not isinstance(edge_is_vertical, (bool, np.bool_)):
        raise ValueError("Mask edge direction must be a boolean.")
    original = np.asarray(roi)
    if not np.issubdtype(original.dtype, np.number) or np.iscomplexobj(original):
        raise ValueError("Crop must contain real numeric samples.")
    pixels = np.asarray(original, dtype=np.float64)
    if pixels.ndim != 2 or min(pixels.shape) < 2:
        raise ValueError("A calculation needs at least two rows and two columns.")
    if not np.isfinite(pixels).all():
        raise ValueError("Crop contains non-finite pixel values.")
    if not edge_is_vertical:
        pixels = pixels.T
    if pixels.shape[0] < FIT_ORDER + 1:
        raise ValueError("A fifth-order edge fit needs at least six rows along the edge.")
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            pixels, fit, polarity, interval = _fit_edge(pixels, diagnostics)
            esf = _projection(pixels, fit, diagnostics)
            return _curve_from_esf(esf, polarity, interval, diagnostics)
    except (FloatingPointError, np.linalg.LinAlgError, OverflowError) as exc:
        raise ValueError("MTF calculation encountered undefined numerical values.") from exc
