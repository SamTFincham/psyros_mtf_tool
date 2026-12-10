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
import tkinter as tk
from tkinter import filedialog


def uigetimage(def_path=None, titl=None):
    """
    Opens a file selection dialog tailored for choosing image files (formats supported by imread).

    Parameters:
        def_path (str, optional): Default folder from which to select file(s). If None or empty,
                                  the current working directory is used.
        titl (str, optional): Title (prompt) for the file selection dialog. If not provided,
                              a default prompt is used.

    Returns:
        fname: If a single file is selected, returns its full path as a string.
               If multiple files are selected, returns a list of full path strings.
        fpath: The common folder path for the selected file(s). (If not requested,
               fname already contains the full paths.)

    Example usage:
        fname = uigetimage(None, 'Pick a picture file')
        # or to get both the filenames and the folder path:
        fname, fpath = uigetimage()
    """
    # Set default title and folder if not provided.
    if titl is None:
        titl = "Select input image file (tif, jpg, bmp, gif, png, ptw, ptm... )"
    if not def_path:
        def_path = os.getcwd()

    # Create a Tkinter root window (hidden)
    root = tk.Tk()
    root.withdraw()

    # Define supported file types (each tuple: (label, pattern(s))).
    # Note: Tkinter requires file type patterns like "*.jpg" and supports multiple patterns separated by space.
    filetypes = [
        (
            "Supported",
            "*.tif *.TIF *.tiff *.TIFF *.jpg *.jpeg *.JPG *.JPEG *.gif *.GIF *.bmp *.BMP *.png *.PNG *.jp2 *.JP2 *.jpf *.JPF *.ptw *.PTW *.ptm *.PTM",
        ),
        ("JPEG", "*.jpg *.jpeg *.JPG *.JPEG"),
        ("JPEG 2000", "*.jp2 *.JP2 *.jpf *.JPF"),
        ("TIF", "*.tif *.TIF *.tiff *.TIFF"),
        ("GIF", "*.gif *.GIF"),
        ("BMP", "*.bmp *.BMP"),
        ("PNG", "*.png *.PNG"),
        ("PTW", "*.ptw *.PTW"),
        ("PTM", "*.ptm *.PTM"),
        ("All Files", "*.*"),
    ]

    # Open the file selection dialog with multi-selection enabled.
    # askopenfilenames returns a tuple of file names (full paths) if multiple selection is allowed.
    fnames = filedialog.askopenfilenames(
        title=titl, initialdir=def_path, filetypes=filetypes
    )

    # If no file is selected, print a message and return None.
    if not fnames:
        print("No file chosen")
        return None, None

    # Convert the tuple to a list (if multiple) or a single string if only one file is selected.
    if len(fnames) == 1:
        fname = fnames[0]
    else:
        fname = list(fnames)

    # Extract the folder path from the first selected file.
    fpath = os.path.dirname(fnames[0])

    return fname, fpath

