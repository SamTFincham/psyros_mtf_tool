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

def inbox4(del_val=1, weights=None, npol=1, test_inputs=None):
    """
    [del, weights, npol] = inbox4(del, weights, npol)
    GUI for inputting sampling interval, luminance weights, and polynomial fit order.

    This GUI allows the user to specify:
        - Sampling interval (in dpi or mm)
        - RGB weights for luminance calculation
        - Polynomial order for edge fitting in SFR computation

    Parameters:
        del_val : float, optional
            Default sampling interval (in mm or dpi).
        weights : list of lists, optional
            Default RGB luminance weights. Default is [0.213, 0.715, 0.072].
        npol : int, optional
            Polynomial edge fit order (default = 1).
        test_inputs : tuple, optional
            Optional simulated inputs for testing (bypasses GUI).

    Returns:
        del_val : float
            Sampling interval in mm.
        weights : list of lists
            RGB luminance weights.
        npol : int
            Polynomial edge fit order.

    Original MATLAB Author: Peter D. Burns, 3 May 2017
    Python version preserves structure and logic of the original.
    """

    if weights is None:
        weights = [[0.213], [0.715], [0.072]]

    class InputDialog(tk.Toplevel):
        def __init__(self, master, default_vals):
            super().__init__(master)
            self.title("Data Sampling, Weights & Edge Fit")
            self.result = None

            # Sampling input fields
            tk.Label(self, text="Data sampling in dpi (enter '-' if specifying mm):")\
                .grid(row=0, column=0, sticky="w")
            self.dpi_entry = tk.Entry(self)
            self.dpi_entry.insert(0, default_vals["dpi"])
            self.dpi_entry.grid(row=0, column=1)

            tk.Label(self, text="Or sampling in mm:").grid(row=1, column=0, sticky="w")
            self.mm_entry = tk.Entry(self)
            self.mm_entry.insert(0, default_vals["mm"])
            self.mm_entry.grid(row=1, column=1)

            # RGB luminance weights
            tk.Label(self, text="Luminance weight for R:").grid(row=2, column=0, sticky="w")
            self.r_entry = tk.Entry(self)
            self.r_entry.insert(0, default_vals["R"])
            self.r_entry.grid(row=2, column=1)

            tk.Label(self, text="Luminance weight for G:").grid(row=3, column=0, sticky="w")
            self.g_entry = tk.Entry(self)
            self.g_entry.insert(0, default_vals["G"])
            self.g_entry.grid(row=3, column=1)

            tk.Label(self, text="Luminance weight for B:").grid(row=4, column=0, sticky="w")
            self.b_entry = tk.Entry(self)
            self.b_entry.insert(0, default_vals["B"])
            self.b_entry.grid(row=4, column=1)

            # Polynomial fit order
            tk.Label(self, text="Edge fit order (linear = 1 is default):").grid(row=5, column=0, sticky="w")
            self.npol_entry = tk.Entry(self)
            self.npol_entry.insert(0, default_vals["npol"])
            self.npol_entry.grid(row=5, column=1)

            # Buttons
            tk.Button(self, text="OK", command=self.on_ok).grid(row=6, column=0)
            tk.Button(self, text="Cancel", command=self.destroy).grid(row=6, column=1)
            tk.Label(self, text="").grid(row=7, column=0, columnspan=2, pady=5)

            self.grab_set()
            self.wait_window()

        def on_ok(self):
            self.result = {
                "dpi": self.dpi_entry.get(),
                "mm": self.mm_entry.get(),
                "R": self.r_entry.get(),
                "G": self.g_entry.get(),
                "B": self.b_entry.get(),
                "npol": self.npol_entry.get(),
            }
            self.destroy()

    if test_inputs is not None:
        dpi_str, mm_str, r_str, g_str, b_str, npol_str = test_inputs
    else:
        root = tk.Tk()
        root.withdraw()

        default_vals = {
            "dpi": "-" if del_val <= 1 else str(del_val),
            "mm": str(del_val) if del_val <= 1 else "-",
            "R": f"{weights[0][0]:.3f}",
            "G": f"{weights[1][0]:.3f}",
            "B": f"{weights[2][0]:.3f}",
            "npol": str(npol),
        }

        dialog = InputDialog(root, default_vals)
        if dialog.result is None:
            root.destroy()
            return del_val, weights, npol

        dpi_str = dialog.result["dpi"]
        mm_str = dialog.result["mm"]
        r_str = dialog.result["R"]
        g_str = dialog.result["G"]
        b_str = dialog.result["B"]
        npol_str = dialog.result["npol"]

        root.destroy()

    # Process sampling input
    try:
        if dpi_str.strip() == "-":
            del_val = float(mm_str)
        else:
            dpi = float(dpi_str)
            del_val = 25.4 / dpi  # convert dpi to mm
    except ValueError:
        messagebox.showerror("Invalid input", "Sampling value must be a number.")
        return del_val, weights, npol

    # Process weights
    try:
        weights = [[float(r_str)], [float(g_str)], [float(b_str)]]
        if sum(w[0] for w in weights) > 1.0:
            messagebox.showwarning("Weight Warning", "*** WARNING: Sum of Luminance weights is greater than 1 ***")
    except Exception as e:
        messagebox.showerror("Invalid input", f"Luminance weights error: {e}")
        return del_val, weights, npol

    # Process polynomial order
    try:
        npol = int(npol_str)
    except ValueError:
        messagebox.showerror("Invalid input", "Edge fit order must be an integer.")
        return del_val, weights, npol

    return abs(del_val), weights, npol
