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

def ahamming(n, mid):
    """
    Generates a general asymmetric Hamming-type window array.
    
    Parameters:
        n (int): Length of the window array.
        mid (float): Midpoint (maximum) of the window function. For a symmetric Hamming window, mid should be (n+1)/2.

    Returns:
        data (np.ndarray): A 1D NumPy array of length n containing the window values.

    Original MATLAB Author: Peter Burns, 1 Oct. 2008
    Python version preserves structure and logic of the original.
    """
    
    # Adjust the midpoint
    mid = mid + 0.5

    # Calculate window widths
    wid1 = mid - 1
    wid2 = n - mid
    wid = max(wid1, wid2)

    # Create an array of indices from 1 to n (inclusive)
    i = np.arange(1, n + 1)

    # Compute the window values using the cosine function
    data = np.cos(np.pi * (i - mid) / wid)

    # Scale the values according to the Hamming window formula
    data = 0.54 + 0.46 * data

    return data
