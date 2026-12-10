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
from matplotlib.widgets import RectangleSelector

def getroi(array1, dialtext="Select ROI", tol=10):
    """
    [select, coord] = getroi(array, dialtext, tol)
    Select and return Region of Interest (ROI) using GUI interaction.

    A right-click mouse drag selects an ROI. If a simple click (without movement)
    is detected, the full image is returned.

    Parameters:
        array1 : np.ndarray
            Input image array (nlin x npix [x ncolor]).
        dialtext : str, optional
            Dialog box title (e.g., dataset name). Default = 'Select ROI'.
        tol : int, optional
            Pixel movement tolerance to detect full image selection.
            - tol > 0: small movements < tol result in full image selection.
            - tol < 0: ROI with small width/height is reduced to a line/column.

    Returns:
        select : np.ndarray
            Selected ROI array from full-resolution image.
        coord : tuple
            Coordinates of ROI: ((ul_x, ul_y), (lr_x, lr_y)) in original resolution.

    Original MATLAB Author: Peter Burns, 30 June 2021
    Python version preserves structure and logic of the original. 
    """

    # Compute downsampling factor for display
    nlin, npix = array1.shape[:2]
    fac = max(round((nlin + npix) / 1600), 1)
    disp_array = array1[::fac, ::fac, ...]  # Works for grayscale or color images

    # Setup figure window for ROI selection
    fig, ax = plt.subplots()
    fig.canvas.manager.set_window_title("Region selection")
    ax.set_title(dialtext)

    # Display image for selection
    if disp_array.ndim == 2:
        im = ax.imshow(disp_array, cmap="gray")
    else:
        im = ax.imshow(disp_array[:, :, :3]) if disp_array.shape[2] > 3 else ax.imshow(disp_array)

    ax.axis("image")
    ax.set_yticks(np.arange(0, disp_array.shape[0], 20))  # For MATLAB-style tick spacing

    # Track ROI selection coordinates
    roi_coords = {}

    def onselect(eclick, erelease):
        x1, y1 = eclick.xdata, eclick.ydata
        x2, y2 = erelease.xdata, erelease.ydata
        roi_coords["ul"] = (round(min(x1, x2)), round(min(y1, y2)))
        roi_coords["lr"] = (round(max(x1, x2)), round(max(y1, y2)))

    # Enable rectangle selector for right-click
    toggle_selector = RectangleSelector(
        ax,
        onselect,
        useblit=True,
        button=[3],  # Right mouse button
        minspanx=1,
        minspany=1,
        spancoords="pixels",
        interactive=True,
    )

    print("\nSelect ROI with right mouse button (click-and-drag).")
    print("Click without dragging selects the entire image.\n")

    plt.show()

    # If no selection, use full image bounds
    if not roi_coords:
        ul_disp = (0, 0)
        lr_disp = (disp_array.shape[1] - 1, disp_array.shape[0] - 1)
    else:
        ul_disp = roi_coords["ul"]
        lr_disp = roi_coords["lr"]

    # Apply tolerance logic
    width_disp = lr_disp[0] - ul_disp[0]
    height_disp = lr_disp[1] - ul_disp[1]

    if width_disp < tol or height_disp < tol:
        if tol >= 0:
            ul_disp = (0, 0)
            lr_disp = (disp_array.shape[1] - 1, disp_array.shape[0] - 1)
        else:
            if width_disp < abs(tol):
                lr_disp = (ul_disp[0], lr_disp[1])  # Collapse to column
            if height_disp < abs(tol):
                lr_disp = (lr_disp[0], ul_disp[1])  # Collapse to row

    # Convert to original resolution coordinates
    ul_orig = (ul_disp[0] * fac, ul_disp[1] * fac)
    lr_orig = (
        min((lr_disp[0] + 1) * fac - 1, npix - 1),
        min((lr_disp[1] + 1) * fac - 1, nlin - 1),
    )

    select = array1[ul_orig[1]:lr_orig[1] + 1, ul_orig[0]:lr_orig[0] + 1, ...]
    coord = (ul_orig, lr_orig)

    plt.close(fig)
    plt.pause(0.05)
    plt.draw()

    return select, coord
