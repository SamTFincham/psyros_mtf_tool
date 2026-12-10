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

"""
rotatev2: Rotate edge to vertical when needed. Matches MATLAB logic and channel choice.
Author: Robin Jenkin - NVIDIA
Date: 7 Feb 2026
"""
import numpy as np
from rotate90 import rotate90

def rotatev2(a):
    """
    Rotate edge array to vertical orientation if needed.
    Uses same logic as MATLAB: testv vs testh on row/column means;
    when testv > testh, calls rotate90(a) (90 deg counterclockwise).
    For RGB, uses second channel (green) for the test; grayscale uses only channel.

    Parameters:
        a (numpy.ndarray): Input array of shape (nlin, npix, ncol) or (nlin, npix).

    Returns:
        tuple: (rotated array, nlin, npix, rflag)
    """
    a = np.array(a, dtype=np.float64)
    nlin, npix = a.shape[:2]  # Extract first two dimensions

    # Match MATLAB: nn limits test area; use single row/column (row nn and end-nn)
    nn = min(3, nlin // 2, npix // 2)  # MATLAB uses nn=3
    if nn < 1:
        return a, nlin, npix, 0
    # Channel for test: MATLAB uses mm=2 (green) for RGB; mm=1 for grayscale
    row_top = nn - 1
    row_bot = nlin - nn - 1
    col_left = nn - 1
    col_right = npix - nn - 1
    if a.ndim == 3:
        mm = 1 if a.shape[2] >= 2 else 0  # second channel (green) for RGB, same as MATLAB mm=2
        testv = abs(np.mean(a[row_bot, :, mm]) - np.mean(a[row_top, :, mm]))
        testh = abs(np.mean(a[:, col_right, mm]) - np.mean(a[:, col_left, mm]))
    else:
        testv = abs(np.mean(a[row_bot, :]) - np.mean(a[row_top, :]))
        testh = abs(np.mean(a[:, col_right]) - np.mean(a[:, col_left]))

    rflag = 0
    if testv > testh:
        rflag = 1
        a = rotate90(a)
        nlin, npix = npix, nlin  # Swap dimensions after rotation

    return a, nlin, npix, rflag