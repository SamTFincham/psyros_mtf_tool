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
rotate90: 90 degree counterclockwise rotation. Matches MATLAB for both
grayscale and RGB; grayscale (nlin, npix, 1) is rotated per channel like RGB,
not transposed (fixed 7 Feb 2026).
Author: Robin Jenkin - NVIDIA
Date: 7 Feb 2026
"""
import numpy as np

def rotate90(inp, n=1):
    """
    rotate90: 90 degree counterclockwise rotations of a matrix
    
    Usage:
        out = rotate90(inp)
        out = rotate90(inp, n)
    
    Parameters:
        inp : input array (n,m) or (n,m,k)
        n   : number of 90 degree counterclockwise rotations (default is 1)
    
    Returns:
        out : rotated array
    """
    # Ensure the input is at least a 2D array
    if inp.ndim < 1:
        raise ValueError('input to rotate90 must be a matrix')

    # Apply 90 degree counterclockwise rotation n times
    for _ in range(n):
        out = _r90(inp)
        inp = out
    return out

def _r90(inp):
    """
    Single 90 degree counterclockwise rotation. Matches MATLAB for both
    grayscale and RGB: use 2D rotation (transpose + flip rows) on each
    channel so grayscale (nlin, npix, 1) is rotated like RGB, not just transposed.
    """
    nlin, npix = inp.shape[:2]
    nc = 1 if inp.ndim == 2 else inp.shape[2]
    out = np.zeros((npix, nlin, nc), dtype=inp.dtype)

    for c in range(nc):
        # Always take 2D slice so (nlin, npix, 1) gets proper rotation, not full .T
        slab = inp[:, :, c] if inp.ndim == 3 else inp
        # 90 CCW: transpose then flip rows (same as MATLAB temp.' then temp(npix:-1:1,:))
        temp = slab.T
        temp = temp[::-1, :]
        out[:, :, c] = temp

    return np.squeeze(out)
