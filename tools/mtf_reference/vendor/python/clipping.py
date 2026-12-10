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

def clipping(a, low, high, thresh1):
    """
    [nlow, nhigh, status] = clipping(a, low, high, thresh1)
    Checks for clipping in a data array.

    Equivalent to the MATLAB function 'clipping' which detects the
    percentage of clipped pixel values in each color channel of an image.

    Parameters:
        a : np.ndarray
            Input array (2D or 3D), e.g., image data.
        low : float
            Lower clip value.
        high : float
            Upper clip value.
        thresh1 : float
            Threshold fraction for reporting warnings. If 0, all clipping is reported.

    Returns:
        nlow : np.ndarray
            Fraction of pixels below the low clip value (per channel).
        nhigh : np.ndarray
            Fraction of pixels above the high clip value (per channel).
        status : int
            1 if no record exceeded the threshold; 0 if any did.

    Original MATLAB Author: Peter Burns, 10 Aug. 1999
    Python version preserves structure and logic of the original.
    """

    status = 1  # Default status = no warnings

    # Ensure input is 3D for consistent processing
    if a.ndim == 2:
        a = a[:, :, np.newaxis]

    # Extract array dimensions
    nlin, npix, ncol = a.shape
    n = nlin * npix  # Total number of pixels per record

    nhigh = np.zeros(ncol)  # Initialize high clip counts
    nlow = np.zeros(ncol)   # Initialize low clip counts

    # Loop through each color record (channel)
    for k in range(ncol):
        # Count how many pixels are clipped low or high
        nlow[k] = np.sum(a[:, :, k] <= low)
        nhigh[k] = np.sum(a[:, :, k] >= high)

    # Convert counts to fractions for output (nhigh normalized before status check in MATLAB)
    nhigh_frac = nhigh / n
    # MATLAB: status check uses nlow as COUNT (before nlow./n) and nhigh as FRACTION
    for k in range(ncol):
        if nlow[k] > thresh1:  # MATLAB compares count to thresh1 for nlow
            print(f" *** Warning: low clipping in record {k+1}")
            status = 0
        if nhigh_frac[k] > thresh1:
            print(f" *** Warning: high clipping in record {k+1}")
            status = 0
    nlow_frac = nlow / n

    return nlow_frac, nhigh_frac, status
