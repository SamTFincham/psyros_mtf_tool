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

def imagesc1(dat, h=None):
    """
    [h] = imagesc1(dat, h)
    Displays data as a scaled image using 'imagesc' equivalent in Python.

    If a figure handle is passed, it draws on that figure;
    otherwise, it creates a new figure. Uses grayscale colormap for single-channel data.

    Parameters:
        dat : np.ndarray
            Image data array (2D or 3D) with shape (nlin x noix [x nc]).
        h : matplotlib.figure.Figure, optional
            Optional figure handle. If not provided, a new figure is created.

    Returns:
        h : matplotlib.figure.Figure
            Figure handle used to display the image.

    Original MATLAB Author: Peter Burns
    Python version preserves structure and logic of the original.
    """

    # Determine array dimensions
    if dat.ndim == 2:
        nlin, noix = dat.shape
        nc = 1
    elif dat.ndim == 3:
        nlin, noix, nc = dat.shape
    else:
        raise ValueError("Unsupported data shape: expected 2D or 3D array.")

    # Use existing figure or create a new one
    if h is None:
        h = plt.figure()
    else:
        plt.figure(h.number)

    # Display grayscale image for single-channel input
    if nc == 1:
        # For 2D arrays, display directly without squeeze to handle single-pixel case
        if dat.ndim == 2:
            plt.imshow(dat, cmap="gray", aspect="equal", interpolation="none")
        else:
            plt.imshow(dat.squeeze(), cmap="gray", aspect="equal", interpolation="none")
    else:
        # Assume color image input (e.g., RGB)
        plt.imshow(dat, aspect="equal", interpolation="none")

    plt.axis("image")  # Preserves aspect ratio
    plt.colorbar()     # Optional: display colorbar
    plt.show(block=False)

    return h
