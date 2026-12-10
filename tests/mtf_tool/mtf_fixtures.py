"""Deterministic image fixtures independent of the MTF implementation."""

from functools import lru_cache
from math import erf

import numpy as np


@lru_cache(maxsize=32)
def slanted_edge(sigma=0.8, angle_deg=5.0, horizontal=False, reverse=False):
    """Gaussian-blurred step integrated over square pixels, quantised to uint8."""
    height, width, samples = 128, 96, 6
    rows, columns = np.mgrid[:height, :width]
    angle = np.radians(angle_deg)
    image = np.zeros((height, width))
    error_function = np.vectorize(erf, otypes=[float])
    for dy in (np.arange(samples) + 0.5) / samples - 0.5:
        for dx in (np.arange(samples) + 0.5) / samples - 0.5:
            distance = ((columns + dx - width / 2) * np.cos(angle)
                        - (rows + dy - height / 2) * np.sin(angle))
            image += 0.5 * (1 + error_function(distance / (np.sqrt(2) * sigma)))
    pixels = np.rint(20 + 210 * image / samples ** 2).astype(np.uint8)
    if reverse:
        pixels = 250 - pixels
    if horizontal:
        pixels = pixels.T.copy()
    pixels.setflags(write=False)
    return pixels


def expected_mtf(frequency, sigma, angle_deg):
    """Analytic Gaussian PSF times the two-dimensional square pixel aperture."""
    angle = np.radians(angle_deg)
    return (np.exp(-2 * np.pi ** 2 * sigma ** 2 * frequency ** 2)
            * np.abs(np.sinc(frequency * np.cos(angle)) * np.sinc(frequency * np.sin(angle))))


@lru_cache(maxsize=4)
def noisy_defocused_edge(horizontal=False, reverse=False):
    """Broad known vertical transition with pixel and row read noise.

    The noise makes mean absolute pixel gradients larger along the edge than
    across it, even though the true Gaussian-blurred step is nearly vertical.
    The old orientation heuristic produces MTF about 0.335 at 0.12 cycles/pixel
    for the base fixture, where the Gaussian signal response is negligible.
    """
    rows, columns = np.mgrid[:277, :101]
    angle = np.radians(5)
    distance = (columns - 50) * np.cos(angle) - (rows - 138) * np.sin(angle)
    error_function = np.vectorize(erf, otypes=[float])
    signal = 20 + 180 * .5 * (1 + error_function(distance / (np.sqrt(2) * 40)))
    rng = np.random.default_rng(6)
    noise = rng.normal(0, 4, signal.shape) + rng.normal(0, 1, (signal.shape[0], 1))
    pixels = np.rint(signal + noise).clip(0, 255).astype(np.uint8)
    if reverse:
        pixels = 255 - pixels
    if horizontal:
        pixels = pixels.T.copy()
    pixels.setflags(write=False)
    return pixels
