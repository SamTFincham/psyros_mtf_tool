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
import matplotlib.pyplot as plt
from cent import matlab_round

def tukey2(n, alpha=1, mid=None):
    """
    tukey2: Asymmetrical Tukey Tapered Cosine Window

    Parameters:
        n (int): Length of output window.
        alpha (float): Shape parameter, alpha=1 gives Hann window.
        mid (float): Center of the window (default: n/2 for symmetry).

    Returns:
        w (ndarray): Tukey window (n-element 1D array).

    Notes:
        - Uses an extended Tukey window of length 2*max(mid, n-mid).
        - Handles both symmetric and asymmetric windows.
        - Inner function `tukey()` generates a symmetric window.

    Original MATLAB Author: Peter D. Burns, 16 March 2022
    Python version preserves structure and logic of the original.
    """
    
    if mid is None:
        mid = n / 2
    if n < 3:
        return np.ones((n, 1))

    m1 = n / 2
    m2 = mid
    m3 = n - mid
    mm = max(m2, m3)
    n2 = 2 * mm
    n2 = matlab_round(n2)  # MATLAB round (half away from zero); Python round() uses bankers

    # Compute the full Tukey window of length n2.
    w_full = tukey(n2, alpha)

    # Depending on mid relative to half-length, select the appropriate segment.
    if mid >= m1:
        w = w_full[:n]
    else:
        w = w_full[-n:]
    return w


def tukey(n, alpha=0.5):
    """
    Compute a symmetric Tukey window.

    Parameters:
        n (int): Number of points in the window.
        alpha (float, optional): Tukey window parameter (default = 0.5).

    Returns:
        w (np.ndarray): Tukey window as a column vector.
    """
    if n == 1:
        return np.array([1])
    if alpha == 0:
        return np.ones((n, 1))

    M = (n - 1) / 2.0
    w = np.zeros(n)

    # Compute the window for the first half and mirror it.
    for k in range(int(np.floor(M)) + 1):
        if k <= alpha * M:
            w[k] = 0.5 * (1 + np.cos(np.pi * (k / (alpha * M) - 1)))
        else:
            w[k] = 1
        w[n - 1 - k] = w[k]

    return w
