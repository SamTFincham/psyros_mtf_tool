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
import numpy as np
from datetime import datetime
from openpyxl import Workbook
from openpyxl.utils import get_column_letter


def results5(dat, datfile, roi, oename, sinfo, filename=""):
    """
    Writes SFR results to an Excel file.

    Parameters:
        dat (np.ndarray): SFR data array. Expected to have 2 columns or 4+ columns.
        datfile (str): Input image file used for analysis.
        roi (list or array): ROI coordinates as [ul_x, ul_y, lr_x, lr_y].
        oename (str): Name of the OECF file applied (or 'none').
        sinfo (dict): A dictionary with additional information.
                      Expected keys: 'edgelab', 'edgedat', 'samp', 'fitme',
                                     'se', 'sfr1050', 'npol', 'sunit', 'funit'.
        filename (str): Optional output Excel filename. If empty, the user is prompted.

    Returns:
        status (int): 0 if successful, 1 if error.
    """
    status = 0
    # If filename is empty, prompt the user (here we simply raise an error)
    if not filename:
        print("No output filename provided.")
        return 1

        # Display message
    print(f"* Writing results to file: {filename}")

    # Get the dimensions of dat.
    rows, cols = dat.shape

    # Extract fields from sinfo.
    edgelab = sinfo.get("edgelab", "")

    # Safely convert edgedat to numpy array
    edgedat_raw = sinfo.get("edgedat", [])
    try:
        edgedat = np.array(
            edgedat_raw, dtype=float
        )  # Try to make it a proper numeric array
    except:
        edgedat = np.array(
            edgedat_raw, dtype=object
        )  # Fallback for ragged lists or inconsistent rows

    # Safely extract misreg only if edgedat is a proper 2D array
    if isinstance(edgedat, np.ndarray) and edgedat.ndim == 2 and edgedat.shape[1] > 0:
        misreg = edgedat[:, -1].tolist()
    else:
        misreg = []
    samp = sinfo.get("samp", [])
    nbin = samp[3] if len(samp) >= 4 else None
    fitme = sinfo.get("fitme", [])
    se = sinfo.get("se", np.array([]))
    sfr1050 = sinfo.get("sfr1050", np.array([]))
    npol = sinfo.get("npol", 1)
    sunit = sinfo.get("sunit", "")
    funit = sinfo.get("funit", "")

    # print("Printing sinfo for debugging:")
    # print(sinfo)

    if isinstance(edgedat, np.ndarray) and edgedat.ndim == 2 and edgedat.shape[1] >= 2:
        dslope = edgedat[0, 1]
    else:
        dslope = None

    sfil = filename

    # Prepare header lines.
    line1 = ["Output from Python function sfrmat5.py"]
    line3 = ["Analysis:  Spatial Frequency Response"]
    line4 = [datetime.now().strftime("%m/%d/%y")]  # MATLAB datestr(now,1)
    line5 = [f"Image/data evaluated: {datfile}"]
    line6 = [f"This output file: {filename}"]
    line7 = [
        f"Selected region: ({roi[0][0]}, {roi[0][1]}), to ({roi[1][0]}, {roi[1][1]})"
    ]
    line8 = [f"OECF applied: {oename}"]

    if sunit.lower() == "mm":
        try:
            samp1 = float(samp[0])
            line8a = [
                f"Sampling (Image), {sunit}",
                f"{samp1:.3f}",
                "PPI",
                f"{round(25.4/samp1):.3f}",
            ]
        except Exception:
            line8a = [f"Sampling (Image), {sunit}", ""]
    else:
        try:
            samp1 = float(samp[0])
            line8a = [f"Sampling (Image), {sunit}", f"{samp1:.3f}"]
        except Exception:
            line8a = [f"Sampling (Image), {sunit}", ""]

    line8b = ["Edge fit order", f"{npol:2d}"]
    line8c = ["Binning", f"{nbin if nbin is not None else ''}"]
    try:
        samp3 = float(samp[2])
        line8d = [f"ESF Sampling, {sunit}", f"{samp3:.3f}"]
    except Exception:
        line8d = [f"ESF Sampling, {sunit}", ""]

    if cols > 2:
        line8e = ["", "Red", "Green", "Blue", "Lum"]
        # dslope: for slopes in degrees for 4 channels
        if dslope is not None:
            dslope_vals = (
                dslope
                if isinstance(dslope, (list, np.ndarray)) and len(dslope) >= 4
                else [dslope] * 4
            )
            line8f = [
                "Slope, degrees",
                f"{dslope_vals[0]:.3f}",
                f"{dslope_vals[1]:.3f}",
                f"{dslope_vals[2]:.3f}",
                f"{dslope_vals[3]:.3f}",
            ]
        else:
            line8f = ["Slope, degrees", "", "", "", ""]
        # line9: Color Misreg, pixels
        if misreg and len(misreg) >= 4:
            line9 = [
                "Color Misreg, pixels",
                f"{misreg[0]:.2f}",
                f"{misreg[1]:.2f}",
                f"{misreg[2]:.2f}",
                f"{misreg[3]:.2f}",
            ]
        else:
            line9 = ["Color Misreg, pixels", ""]
        # line10: Sampling Efficiency
        if se.size and se.shape[1] >= 4:
            line10 = [
                "Sampling Efficiency",
                f"{se[0,0]:.3f}",
                f"{se[0,1]:.3f}",
                f"{se[0,2]:.3f}",
                f"{se[0,3]:.3f}",
            ]
        else:
            line10 = ["Sampling Efficiency", f"{se[0]:.3f}" if se.size else ""]
        # line11: SFR50
        if sfr1050.size and sfr1050.shape[0] >= 2 and sfr1050.shape[1] >= 4:
            line11 = [
                f"SFR50, {funit}",
                f"{sfr1050[1,0]:.3f}",
                f"{sfr1050[1,1]:.3f}",
                f"{sfr1050[1,2]:.3f}",
                f"{sfr1050[1,3]:.3f}",
            ]
        else:
            line11 = [f"SFR50, {funit}", ""]
        # line12: SFR10
        if sfr1050.size and sfr1050.shape[0] >= 1 and sfr1050.shape[1] >= 4:
            line12 = [
                f"SFR10, {funit}",
                f"{sfr1050[0,0]:.3f}",
                f"{sfr1050[0,1]:.3f}",
                f"{sfr1050[0,2]:.3f}",
                f"{sfr1050[0,3]:.3f}",
            ]
        else:
            line12 = [f"SFR10, {funit}", ""]
    else:
        line8e = [""]
        line8f = ["Slope, degrees", f"{dslope:.3f}" if dslope is not None else ""]
        line9 = [""]
        if se.size:
            val = se[0]
            if isinstance(val, np.ndarray):
                val = val.item()  # Extract scalar from array
            line10 = ["Sampling Efficiency", f"{val:.3f}"]
        else:
            line10 = ["Sampling Efficiency", ""]
        if sfr1050.size:
            sfr50_val = (
                sfr1050[1].item() if isinstance(sfr1050[1], np.ndarray) else sfr1050[1]
            )
            sfr10_val = (
                sfr1050[0].item() if isinstance(sfr1050[0], np.ndarray) else sfr1050[0]
            )
            line11 = [f"SFR50, {funit}", f"{sfr50_val:.3f}"]
            line12 = [f"SFR10, {funit}", f"{sfr10_val:.3f}"]
        else:
            line11 = [f"SFR50, {funit}", ""]
            line12 = [f"SFR10, {funit}", ""]

    if cols < 4:
        line13 = [f"Frequency, {funit}", "SFR"]
    else:
        line13 = [f"Frequency, {funit}", "SFR-r", "SFR-g", "SFR-b", "Lum"]

    # Create a new workbook and select the active worksheet.
    wb = Workbook()
    ws = wb.active
    ws.title = "Results"

    # Helper function to write a list to a given cell.
    def write_line(line, cell):
        # 'cell' is a cell reference like 'B1'. Write the items of line in consecutive cells.
        col = ord(cell[0])  # starting column letter
        row = int(cell[1:])
        for item in line:
            ws.cell(row=row, column=col - ord("A") + 1, value=item)
            col += 1

    # Write header lines at specific cell positions.
    write_line(line1, "B1")
    write_line(line3, "B2")
    write_line(line4, "B4")
    write_line(line5, "B5")
    write_line(line6, "B6")
    write_line(line7, "B7")
    write_line(line8, "B8")
    write_line(line8a, "B9")
    write_line(line8b, "B10")
    write_line(line8c, "B11")
    write_line(line8d, "B12")
    write_line(line8e, "B13")
    write_line(line8f, "B14")
    write_line(line9, "B15")
    write_line(line10, "B16")
    write_line(line11, "B17")
    write_line(line12, "B18")
    write_line(line13, "B20")

    # Write the numerical data, rounded to 3 decimals, starting at B21.
    # We will write the data row-by-row.
    start_row = 21
    start_col = 2  # Column B
    dat_rounded = np.round(dat, 3)
    for r in range(dat_rounded.shape[0]):
        for c in range(dat_rounded.shape[1]):
            ws.cell(
                row=start_row + r, column=start_col + c, value=float(dat_rounded[r, c])
            )

    # Save the workbook. If the file exists, overwrite it.
    if os.path.exists(sfil):
        print(f"Overwriting: {sfil}")
        os.remove(sfil)
    wb.save(sfil)

    # Pause for 2 seconds
    import time

    time.sleep(2)

    return status
