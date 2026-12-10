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

import tkinter as tk

def centerfig(width, height, scale=0.65):
    """
    pos = centerfig(width, height, scale)
    Calculates the position vector to center a figure on the screen.

    Parameters:
        width (float): Desired width of the figure.
        height (float): Desired height of the figure.
        scale (float, optional): Screen scaling factor (default: 0.65).

    Returns:
        pos (list): [x, y, width, height] where (x,y) is the top-left
                    coordinate to center the figure on screen.
    
    Original MATLAB Author: Peter Burns, 19 Feb. 2007
    Python version preserves structure and logic of the original.
    """
    # Create hidden root window to access screen size
    root = tk.Tk()
    root.withdraw()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    root.destroy()

    # Simulate MATLAB's screen size: [left, bottom, width, height]
    ms_left = 0
    ms_bottom = 0
    ms_width = screen_width
    ms_height = screen_height

    # Compute center of screen
    center_x = ms_left + ms_width / 2
    center_y = ms_bottom + ms_height / 2

    # Aspect ratio of requested figure
    rat = width / height

    # Maximum allowable size scaled by 'scale'
    maxw = scale * ms_width - ms_left
    maxh = scale * ms_height - ms_bottom

    fw = width / maxw
    fh = height / maxh

    # Resize to fit within scaled screen if needed
    if fw > fh:
        width = maxw
        height = width / rat
    else:
        height = maxh
        width = height * rat

    # Calculate top-left corner to center the figure
    pos = [center_x - width / 2, center_y - height / 2, width, height]
    return pos
