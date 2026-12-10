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

def matlab_round(x):
    # Mimics MATLAB-style rounding: rounds half away from zero
    return int(np.floor(x + 0.5)) if x >= 0 else int(np.ceil(x - 0.5))

def cent(a, center):
    """
    Usage: b = cent(a, center)
    Array shift for centering.

    Equivalent to the MATLAB function 'cent', this function shifts a one-dimensional
    array so that a[center] is relocated to b[round((n+1)/2)]. This is commonly used
    to center a line-spread function (LSF) prior to applying a smoothing window.

    Parameters:
        a (np.ndarray): Input 1D array
        center (int): Index of the signal center to shift

    Returns:
        b (np.ndarray): Output shifted array

    Original MATLAB Author: Peter Burns, 5 Aug. 2002
    Python version preserves structure and logic of the original.
    """
    
    n = len(a)
    b = np.zeros(n, dtype=a.dtype)  # Initialize output array with zeros
    mid = matlab_round((n + 1) / 2)  # Calculate mid-point of array
    delta = matlab_round(center - mid)  # Calculate shift amount

    if delta > 0:
        # Shift left: fill b[0] to b[n-delta-1] with a[delta] to a[n-1]
        for i in range(n - delta):
            b[i] = a[i + delta]
    elif delta < 1:
        # Shift right: fill b[-delta] to b[n-1] with a[0] to a[n+delta-1]
        for i in range(-delta, n):
            b[i] = a[i + delta]
    else:
        # No shift needed
        b = np.copy(a)

    return b
