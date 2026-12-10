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
from tkinter import messagebox

def inbox2(del_val=None, npol=None):
    """
    [del, npol] = inbox2(del, npol)
    GUI input dialog for sampling interval and edge fit order.

    Prompts the user to input image sampling data (in dpi or mm) and 
    polynomial edge fit order used in slanted-edge SFR calculations.

    Parameters:
        del_val : float, optional
            Default sampling interval (in mm or dpi).
            If >1, assumed to be dpi.
        npol : int, optional
            Default polynomial fit order (default = 1 for linear fit).

    Returns:
        del_val : float
            Sampling interval in mm (converted if input as dpi).
        npol : int
            Polynomial edge fit order.

    Original MATLAB Author: Peter Burns, 3 May 2017
    Python version preserves structure and logic of the original.
    """

    if del_val is None:
        del_val = 1
    if npol is None:
        npol = 1

    class InputDialog(tk.Toplevel):
        def __init__(self, master, defaults):
            super().__init__(master)
            self.title("Data Sampling & Edge Fit")
            self.result = None

            # Prompt: dpi input
            tk.Label(self, text="Data sampling in dpi (enter '-' if specifying mm):")\
                .grid(row=0, column=0, sticky="w")
            self.dpi_entry = tk.Entry(self)
            self.dpi_entry.insert(0, defaults["dpi"])
            self.dpi_entry.grid(row=0, column=1)

            # Prompt: mm input
            tk.Label(self, text="Or sampling in mm:")\
                .grid(row=1, column=0, sticky="w")
            self.mm_entry = tk.Entry(self)
            self.mm_entry.insert(0, defaults["mm"])
            self.mm_entry.grid(row=1, column=1)

            # Prompt: polynomial order
            tk.Label(self, text="Edge fit order (linear = 1 is default):")\
                .grid(row=2, column=0, sticky="w")
            self.npol_entry = tk.Entry(self)
            self.npol_entry.insert(0, defaults["npol"])
            self.npol_entry.grid(row=2, column=1)

            # OK and Cancel buttons
            tk.Button(self, text="OK", command=self.on_ok).grid(row=3, column=0)
            tk.Button(self, text="Cancel", command=self.destroy).grid(row=3, column=1)
            tk.Label(self, text="").grid(row=4, column=0, columnspan=2, pady=5)

            self.grab_set()
            self.wait_window()

        def on_ok(self):
            self.result = {
                "dpi": self.dpi_entry.get(),
                "mm": self.mm_entry.get(),
                "npol": self.npol_entry.get(),
            }
            self.destroy()

    root = tk.Tk()
    root.withdraw()

    # Pre-fill dialog based on input or default values
    defaults = {
        "dpi": str(del_val) if del_val > 1 else "-",
        "mm": "-" if del_val > 1 else str(del_val),
        "npol": str(npol),
    }

    dialog = InputDialog(root, defaults)

    if dialog.result is None:
        root.destroy()
        return None, None

    dpi_str = dialog.result["dpi"]
    mm_str = dialog.result["mm"]
    npol_str = dialog.result["npol"]

    # Determine if sampling was entered in dpi or mm
    try:
        if dpi_str.strip() == "-":
            del_val = float(mm_str)
        else:
            del_val = 25.4 / float(dpi_str)  # convert dpi to mm
    except ValueError:
        messagebox.showerror("Invalid input", "Sampling value must be a number.")
        root.destroy()
        return None, None

    try:
        npol = int(npol_str)
    except ValueError:
        messagebox.showerror("Invalid input", "Edge fit order must be an integer.")
        root.destroy()
        return None, None

    root.destroy()
    return abs(del_val), npol
