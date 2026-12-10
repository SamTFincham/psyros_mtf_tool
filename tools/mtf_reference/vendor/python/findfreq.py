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

def findfreq(dat, val, imax, fflag=0):
    """
    [freqval, sfrval] = findfreq(dat, val, imax, fflag)
    Finds frequency for specified SFR threshold value.

    Estimates the spatial frequency at which the SFR crosses a defined value,
    optionally applying smoothing before detection.

    Parameters:
        dat : np.ndarray
            SFR data, shape (n x m). First column is frequency,
            remaining columns are SFR values for each channel.
        val : float
            Threshold SFR value (e.g., 0.1 or 0.5).
        imax : int
            Row count (same as MATLAB: index of half-sampling row; use dat[imax-1] for last row).
        fflag : int, optional
            Filter flag: 1 = apply 3-point smoothing filter to SFR data,
                         0 = no filtering (default).

    Returns:
        freqval : np.ndarray
            Frequency values corresponding to the SFR threshold.
        sfrval : np.ndarray
            Actual SFR values found at those threshold crossings.

    Original MATLAB: 3rd_party/sfrmat5_dist/sfrmat5/findfreq.m (Peter Burns, 6 Dec. 2005).
    Python matches: slope = (y2-y)/dat(2,1), imax = row count, maxf = dat(imax,1).
    """

    n, m = dat.shape
    nc = m - 1  # Number of SFR channels (excluding frequency)

    freqval = np.zeros(nc)
    sfrval = np.zeros(nc)

    # imax from MATLAB = row count (1-based index of last row); we use 0-based so last row = imax-1
    maxf = dat[imax - 1, 0] if imax > 0 else dat[0, 0]
    fil = np.array([1, 1, 1], dtype=float) / 3.0  # Smoothing filter

    for c in range(nc):
        if fflag != 0:
            # Apply 3-point smoothing filter if enabled
            temp = np.convolve(dat[:, c + 1], fil, mode="same")
            dat[1:-1, c + 1] = temp[1:-1]

        # Difference between current SFR and threshold
        test = dat[:, c + 1] - val

        # Find the first point where SFR drops below the threshold
        x_indices = np.where(test < 0)[0]

        if x_indices.size == 0 or x_indices[0] == 0:
            # No crossing found, assign max frequency
            s = maxf
            sval = dat[imax - 1, c + 1]
        else:
            x = x_indices[0] - 1  # last index where SFR >= val
            sval = dat[x, c + 1]
            s = dat[x, 0]

            y = dat[x, c + 1]
            y2 = dat[x + 1, c + 1] if x + 1 < n else y
            # MATLAB findfreq line 45: slope = (y2-y)/dat(2,1) — use frequency at row 2 (index 1)
            denom = float(dat[1, 0])
            if denom == 0 or np.isclose(denom, 0):
                denom = 1e-10
            slope = (y2 - y) / denom
            slope = slope if not np.isclose(slope, 0) else 1e-12

            # Linear interpolation to refine threshold crossing (match MATLAB findfreq)
            dely = test[x]  # SFR[x] - val
            s = s - dely / slope
            sval = sval - dely

        if s > maxf:
            s = maxf
            sval = dat[imax - 1, c + 1]

        freqval[c] = s
        sfrval[c] = sval

    return freqval, sfrval
