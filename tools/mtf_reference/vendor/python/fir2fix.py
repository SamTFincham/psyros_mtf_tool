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
import os

def fir2fix(n, m):
    """
    [correct] = fir2fix(n, m)
    Correction for MTF of derivative (difference) filter.

    Computes correction values for the Modulation Transfer Function (MTF)
    caused by finite difference filters.

    Parameters:
        n : int
            Frequency data length (from 0 to Nyquist).
        m : int
            Length of the difference filter:
                e.g., 2-point difference: m = 2
                      3-point difference: m = 3

    Returns:
        correct : np.ndarray
            n x 1 array with MTF correction values.
            Values are clipped to a maximum of 10.

    Original MATLAB Author: Peter D. Burns, 24 July 2009
    Python version preserves structure and logic of the original.
    """

    # Initialize correction array
    correct = np.ones(n)

    m -= 1  # Adjust for filter index base
    scale = 1  # Linear scaling factor

    for i in range(1, n):
        idx = i + 1  # MATLAB-style 1-based index
        angle = np.pi * idx * m / (2 * (n + 1))

        # Avoid division by zero
        if angle == 0:
            value = 1.0
        else:
            value = abs(angle / np.sin(angle))

        correct[i] = 1 + scale * (value - 1)

        # Limit correction to range [1, 10]
        if correct[i] > 10:
            correct[i] = 10

    return correct
