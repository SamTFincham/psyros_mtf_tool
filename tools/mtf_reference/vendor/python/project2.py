# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Python port derived from SFRMAT5 (Peter D. Burns; original BSD license, see license.txt).
#
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software without
#    specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Author: Robin Jenkin - NVIDIA
# Date: May 5, 2026
#

import numpy as np
import math


def matlab_round(x):
    """
    MATLAB-compatible rounding function.
    MATLAB rounds 0.5 away from zero, while Python's round() uses banker's rounding.
    """
    if x >= 0:
        return int(np.floor(x + 0.5))
    else:
        return int(np.ceil(x - 0.5))


def project2(bb, fitme, fac=4):
    """
    [point, status] = project2(bb, fitme, fac)
    Projects 2D image data along the direction of a fitted edge to produce a
    supersampled 1D edge profile using binning.

    Parameters:
        bb : np.ndarray
            Input data array (nlin x npix).
        fitme : array-like
            Polynomial coefficients representing the edge fit:
            For vertical edge: x = f(y), i.e. fitme = [slope, offset].
        fac : int, optional
            Oversampling (binning) factor (default: 4).

    Returns:
        point : np.ndarray
            Supersampled 1D edge profile (used for ESF).
        status : int
            0 = normal execution;
            0 with message if zero-counts encountered in bins (warn only).

    Original MATLAB Author: Peter D. Burns, 24 June 2020
    Python version preserves structure and logic of the original.
    """

    status = 0  # Assume OK unless zero-counts encountered

    nlin, npix = bb.shape

    slope = fitme[-2]  # slope = 1/m from fit: x = m*y + b
    slope = 1.0 / slope  # convert to dy/dx for binning direction
    nn = int(np.floor(npix * fac))  # number of output bins

    # Calculate bin offset to align edge origin
    # Use MATLAB-compatible rounding (round 0.5 away from zero, not banker's rounding)
    offset = matlab_round(fac * (0 - (nlin - 1) / slope))
    del_val = abs(offset)
    if offset > 0:
        offset = 0

    bwidth = nn + del_val + 150  # binning width buffer
    barray = np.zeros((2, bwidth))  # [0,:] counts, [1,:] accumulations

    # Compute fitted x-location along edge for each line (y)
    p2 = np.zeros(nlin)
    for m in range(nlin):
        y = m
        p2[m] = np.polyval(fitme, y) - fitme[-1]

    # Projection: binning pixel values relative to edge fit
    # Round before ceil to reduce floating-point noise at bin boundaries (fixes ESF mismatch for edge_0073_gray)
    for n in range(npix):
        for m in range(nlin):
            x = n
            y = m
            raw = (x - p2[m]) * fac
            raw = round(raw, 10)  # avoid ceil(4.999999999999999) vs ceil(5.0) differences vs MATLAB
            ling = math.ceil(raw) + 1 - offset  # bin index (MATLAB uses ceil)
            ling = min(max(ling, 1), bwidth)  # bound check
            idx = ling - 1
            barray[0, idx] += 1           # count
            barray[1, idx] += bb[m, n]    # value sum

    # Starting bin (ignore offset)
    # Use MATLAB-compatible rounding (round 0.5 away from zero)
    start = 1 + matlab_round(0.5 * del_val)
    start_idx = start - 1

    # Handle bins with zero counts by interpolation (see INTERPOLATION_METHODS.md)
    # Interior: linear = (left + right)/2; edges: copy from single neighbor
    nz = 0
    for i in range(start_idx, start_idx + nn):
        if barray[0, i] == 0:
            nz += 1
            status = 0
            if i == 0:
                barray[:, i] = barray[:, i + 1]
            elif i == start_idx + nn - 1:
                barray[:, i] = barray[:, i - 1]
            else:
                barray[:, i] = (barray[:, i - 1] + barray[:, i + 1]) / 2.0

    if status != 0:
        print("                            WARNING")
        print("      Zero count(s) found during projection binning. The edge ")
        print("      angle may be large, or you may need more lines of data.")
        print("      Execution will continue, but see Users Guide for info.")
        print(nz)

    # Normalize bin sums by counts to form 1D profile (guard against zero count)
    point = np.zeros(nn)
    for i in range(nn):
        count = barray[0, i + start_idx]
        if count > 0:
            point[i] = barray[1, i + start_idx] / count
        else:
            point[i] = 0.0

    return point, status
