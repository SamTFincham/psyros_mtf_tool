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
import tkinter as tk
from tkinter import filedialog

def readptw(fname=None):
    """
    [A, fname] = readptw(fname)
    Reads FLIR's PTW/PTM image files (e.g., from ALTAIR).

    Function for extracting multiple images stored in proprietary FLIR binary format.

    Parameters:
        fname : str, optional
            Filename of the .ptw or .ptm image file.
            If not provided, a file dialog is shown.

    Returns:
        A : np.ndarray
            Output image array of shape (NbRowImage, NbColImage, Nbimage), dtype uint16.
        fname : str
            Full path of the selected image file.

    Based on: script by Andrew Wade, awade@ligo.caltech.edu
    Original MATLAB Author: Peter D. Burns, 5 Oct. 2020 for Hingrid Spirlandeli
    Python version preserves structure and logic of the original.
    """

    # Open file dialog if no filename is provided
    if fname is None:
        root = tk.Tk()
        root.withdraw()
        fname = filedialog.askopenfilename(
            filetypes=[("PTW/PTM Files", "*.ptw *.ptm")],
            title="Choose a PTW image file"
        )
        if not fname:
            print("No file selected")
            return 0, 0

    # Open the file for binary reading
    with open(fname, "rb") as fid:
        # Header lengths in bytes
        LgthFileMainHeader = 3476  # File header length
        LgthImHeader = 1016        # Per-image header length

        # Read image metadata
        fid.seek(23, 0)
        NbPixelImage = np.frombuffer(fid.read(4), dtype=np.uint32)[0]

        fid.seek(27, 0)
        Nbimage = np.frombuffer(fid.read(4), dtype=np.uint32)[0]

        fid.seek(377, 0)
        NbColImage = np.frombuffer(fid.read(2), dtype=np.uint16)[0]

        fid.seek(379, 0)
        NbRowImage = np.frombuffer(fid.read(2), dtype=np.uint16)[0]

        # Move file pointer to start of image section
        fid.seek(LgthFileMainHeader, 0)

        # Initialize output buffer: (rows, cols, frames)
        A = np.zeros((NbRowImage, NbColImage, Nbimage), dtype=np.uint16)

        # Loop to extract each image frame
        for i in range(Nbimage):
            fid.read(LgthImHeader)  # Skip image header
            num_pixels = NbColImage * NbRowImage
            B = np.frombuffer(fid.read(num_pixels * 2), dtype=np.uint16)
            B = B.reshape((NbColImage, NbRowImage))  # raw layout
            A[:, :, i] = B.T  # transpose to (rows x cols)

    return A, fname
