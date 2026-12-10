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
from datetime import datetime
import platform


def splash(name="sfrmat", version="4.0", when=None, posi=None):
    """
    Displays a splash window announcing program name, version, date, and computer info.

    Parameters:
        name (str): Program name used in window title (default "sfrmat").
        version (str): Version string appended to name (default "4.0").
        when (str): Date string, e.g., "09-Apr-1999". Defaults to today's date (mm/dd/yy format).
        posi (tuple or list): (x, y, width, height) in screen pixels.
                              If not provided, a default position is computed.

    Returns:
        h0: The Tkinter Toplevel window (splash window).
    """
    # If no date is provided, use today's date.
    if when is None:
        when = datetime.now().strftime("%m/%d/%y")

    # Create hidden root window.
    root = tk.Tk()
    root.withdraw()

    # Get screen dimensions.
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()

    # If posi is not provided, compute default position and size.
    if posi is None:
        x = (screen_width // 2) - 200
        y = int(0.075 * screen_height)
        width = 420
        height = 240  # Increased height for clear credits visibility.
        posi = (x, y, width, height)
    else:
        if len(posi) != 4:
            raise ValueError(
                "posi must be a list or tuple of 4 values: [x, y, width, height]"
            )

    # Determine computer type.
    comp = platform.system()
    if comp == "Windows":
        comp_str = "MS-Windows"
    elif comp == "Darwin":
        comp_str = "Macintosh"
    elif comp == "SunOS":
        comp_str = "Sun SPARC"
    elif comp == "Linux":
        comp_str = "Linux"
    else:
        comp_str = comp

    bkcolor = "#404040"  # Equivalent to [0.25, 0.25, 0.25]
    txtcolor = "#FFFFFF"  # White text

    # Create the splash window.
    h0 = tk.Toplevel(root)
    h0.geometry(f"{posi[2]}x{posi[3]}+{posi[0]}+{posi[1]}")
    h0.configure(bg=bkcolor)
    h0.overrideredirect(True)  # Remove window decorations.
    h0.title(f"{name}.{version}")

    # Create labels
    label1 = tk.Label(
        h0,
        text="Slanted Edge Analysis",
        bg=bkcolor,
        fg=txtcolor,
        font=("Helvetica", 12, "bold"),
    )
    label1.place(relx=0.18, rely=0.05, relwidth=0.6, relheight=0.2)

    label2 = tk.Label(h0, text=name, bg=bkcolor, fg=txtcolor, font=("Helvetica", 12))
    label2.place(relx=0.06, rely=0.28, relwidth=0.85, relheight=0.2)

    label3 = tk.Label(
        h0,
        text=f"Version: {version}    Date: {when}    {comp_str}",
        bg=bkcolor,
        fg=txtcolor,
        font=("Helvetica", 10),
    )
    label3.place(relx=0.02, rely=0.55, relwidth=0.96, relheight=0.15)

    # Credit Label (clear and readable)
    credits_text = (
        "Original Matlab version created by: Peter Burns\n"
        "Converted to Python by:\n"
        "Aditya N Khatawkar, Apeksha Bannigidad,\n"
        "Ayaan Dhamnekar, Nishchay Gaonkar, Robin Jenkin"
    )
    label4 = tk.Label(
        h0,
        text=credits_text,
        bg=bkcolor,
        fg=txtcolor,
        font=("Helvetica", 9, "italic"),
        justify="center",
    )
    label4.place(relx=0.02, rely=0.72, relwidth=0.96, relheight=0.25)

    h0.lift()
    h0.after(5000, h0.destroy)  # Auto-close after 5 seconds

    return h0

