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

def clip(data, low, high=None):
    """
    out = clip(data, low, high)
    Clips data (scalar, vector, or matrix) so that for every element:
    LOW <= DATA <= HIGH. LOW can be -np.inf, and HIGH can be np.inf for
    one-sided clipping operations.

    Parameters:
        data : scalar or numpy array
            Input matrix, vector, or scalar.
        low : scalar
            Lower bound.
        high : scalar, optional
            Upper bound (if omitted, only lower bound is applied).

    Returns:
        out : scalar or numpy array
            Clipped output data.

    Examples:
        out = clip(data, 0)             # All values < 0 set to 0
        out = clip(data, 0, 255)        # Clip to [0, 255]
        out = clip(data, -np.inf, 10)   # Clip to all values <= 10

    Original MATLAB Author: Peter Burns, 16 March 2004
    Python version preserves structure and logic of the original.
    """

    # Return empty input unchanged
    if np.size(data) == 0:
        return data

    # Apply lower bound clipping
    out = np.maximum(data, low)

    # Apply upper bound clipping if specified
    if high is not None:
        out = np.minimum(out, high)

    # Optional: convert to integer if output is effectively whole numbers
    if np.allclose(out, np.rint(out)):
        out = out.astype(int)

    return out
