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

import os
import sys
import numpy as np
from PIL import Image

# Import GUI file picker and PTW reader
from uigetimage import uigetimage
from readptw import readptw

# Handle DICOM support
try:
    import pydicom
    HAVE_PYDICOM = True
except ImportError:
    HAVE_PYDICOM = False

def imageread(filename=None, nlin=0, npix=0):
    """
    [status, dat1, ftype, fpath, fname, mp] = imageread(filename, nlin, npix)
    Reads image files of various formats including TIFF, JPEG, DICOM, RVG, and PTW.

    Parameters:
        filename : str, optional
            File path to the image. If not provided, opens a file dialog.
        nlin : int, optional
            Expected number of lines (unused in this version but included for compatibility).
        npix : int, optional
            Expected number of pixels (unused in this version but included for compatibility).

    Returns:
        status : int
            0 if successful, 1 if failed.
        dat1 : np.ndarray or int
            Image data array, or 0 on failure.
        ftype : str or DICOM metadata
            File extension, or DICOM metadata if applicable.
        fpath : str
            File directory path.
        fname : str
            File name.
        mp : np.ndarray
            Colormap or empty array if not available.

    Original MATLAB Author: Peter Burns, 19 June 2021
    Python version preserves structure and logic of the original.
    """

    status = 0
    mp = None  # colormap placeholder

    # If no filename is provided, prompt the user with a file dialog
    if filename is None or filename == "":
        fname, fpath = uigetimage()
        if fname is None or (isinstance(fname, int) and fname == 0):
            print("No file chosen")
            return 1, 0, 0, 0, 0, 0
        if isinstance(fname, list):
            fname = fname[0]  # Take first file if multiple selected
        filename = os.path.join(fpath, os.path.basename(fname))
    else:
        fpath = os.path.dirname(filename)
        fname = os.path.basename(filename)

    # Extract file extension and convert to lowercase
    ftype = os.path.splitext(filename)[1][1:].lower()

    # Read image based on file type
    if ftype == "dcm":
        if HAVE_PYDICOM:
            try:
                ds = pydicom.dcmread(filename)
                dat1 = ds.pixel_array
                ftype = ds  # Return metadata instead of string
            except Exception as e:
                print("Error reading DICOM file:", e)
                return 1, 0, 0, fpath, fname, 0
        else:
            print("** pydicom is required to read DICOM files. **")
            return 1, 0, 0, fpath, fname, 0

    elif ftype in ["rvg", "stv"]:
        print("RVG/STV file support not implemented in Python version.")
        return 1, 0, 0, fpath, fname, 0

    elif ftype in ["ptw", "ptm"]:
        dat1, _ = readptw(filename)  # Read .ptw or .ptm format
        ftype = ftype

    elif ftype in ["jpg", "jpeg", "tif", "tiff", "bmp", "png"]:
        try:
            with Image.open(filename) as img:
                dat1 = np.array(img)
                if ftype == "png" and dat1.shape[-1] == 4:
                    dat1 = dat1[:, :, :3]  # Drop alpha channel if present
        except Exception as e:
            print(f"Error reading {ftype.upper()} image file:", e)
            return 1, 0, 0, fpath, fname, 0

    else:
        print("Unsupported file format.")
        return 1, 0, 0, fpath, fname, 0

    # Default grayscale colormap (similar to MATLAB)
    if mp is None or len(mp) == 0:
        mp = np.array([])

    return status, dat1, ftype, fpath, fname, mp
