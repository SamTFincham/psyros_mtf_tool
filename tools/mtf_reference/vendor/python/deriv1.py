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

def deriv1(a, nlin, npix, fil):
    """
    [b] = deriv1(a, nlin, npix, fil)
    Computes first derivative via FIR (1 x n) filter.

    The FIR filter is applied along the horizontal (npix) direction only.
    Edge effects are suppressed and the vector size is preserved using
    'same' convolution behavior.

    Parameters:
        a : np.ndarray
            Input 2D array of size (nlin, npix)
        nlin : int
            Number of rows (lines)
        npix : int
            Number of columns (pixels)
        fil : list or np.ndarray
            Filter coefficients (e.g., [-0.5, 0.5] or [0.5, 0, -0.5])

    Returns:
        b : np.ndarray
            Output array with the same shape as 'a' representing the
            filtered (differentiated) result.

    Original MATLAB Author: Peter Burns, 1 Oct. 2008
    Python version preserves structure and logic of the original.
    """
    
    b = np.zeros((nlin, npix))  # Initialize output array
    nn = len(fil)  # Filter length
    # Slice of full conv to match MATLAB; nn//2 matches edge-fit (fil1); (nn-1)//2 would match 'same' but breaks edge-fit
    start = nn // 2

    for ii in range(nlin):
        # Convolve each row with the filter (simulate 'same' mode)
        temp_full = np.convolve(a[ii, :], fil, mode="full")
        temp = temp_full[start : start + npix]

        # Store filtered result
        b[ii, :] = temp

        # Suppress edge effects
        b[ii, 0] = b[ii, 1]
        b[ii, -1] = b[ii, -2]

    return b
