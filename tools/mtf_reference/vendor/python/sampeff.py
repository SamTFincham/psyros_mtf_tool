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
from findfreq import findfreq
from clip import clip


def sampeff(dat, val=None, del_val=1, fflag=0, pflag=0):
    """
    Compute sampling efficiency from SFR data.

    This function estimates the spatial sampling efficiency by comparing 
    threshold crossings (e.g., SFR=0.1) to the Nyquist frequency.

    Parameters:
        dat (ndarray): SFR data (frequency + 1–4 SFR channels).
        val (float or list): Threshold SFR values (e.g., [0.1, 0.5]).
        del_val (float): Sampling interval in mm. Default is 1.
        fflag (int): Apply filtering (1 = yes, 0 = no). Default is 0.
        pflag (int): Enable plots (1 = yes, 0 = no). Default is 0.

    Returns:
        eff (ndarray): Sampling efficiency (%), size [len(val), channels].
        freqval (ndarray): Frequencies at which SFR thresholds are met.
        sfrval (ndarray): SFR values at these frequencies.

    Original MATLAB: 3rd_party/sfrmat5_dist/sfrmat5/sampeff.m (Peter D. Burns, 19 April 2009).
    Python matches: hs=0.495/del, findfreq(..., imax=n), clip to [0,hs], float output.
    """

    # Handle default val
    if val is None:
        val = [0.1] 
    elif np.isscalar(val):
        val = [val]  # Ensure it's a list

    nval = len(val)

    hs = 0.495 / del_val

    # Find the first index where frequency > hs.
    x = np.where(dat[:, 0] > hs)[0]
    if x.size == 0:
        print("Missing SFR data, frequency up to half-sampling needed")
        return 0, 0, 0
    nindex = x[0]

    # Ensure the correct size extraction 
    imax = dat.shape[0]
    dat = dat[:imax, :]

    # Determine if dat is 2D or 3D 
    if dat.ndim == 2:
        nc = dat.shape[1] - 1  # Number of SFR channels
    elif dat.ndim == 3:
        nc = dat.shape[2] - 1
    else:
        raise ValueError("Invalid data dimensions.")

    # Prepare output arrays.
    eff = np.zeros((nval, nc))
    freqval = np.zeros((nval, nc))
    sfrval = np.zeros((nval, nc))

    # Loop over each threshold value.
    for v in range(nval):
        # Find frequency at threshold value
        # MATLAB passes imax = n (row count); findfreq uses dat(imax,1) for maxf (1-based)
        freq_row, sfr_row = findfreq(dat, val[v], imax, fflag)

        # Clip frequency values between 0 and hs; keep float to match MATLAB (clip can return int)
        freq_row = np.asarray(clip(freq_row, 0, hs), dtype=np.float64)

        freqval[v, :] = freq_row
        sfrval[v, :] = sfr_row

        for c in range(nc):
            # Compute efficiency in percent (capped at 100%)
            eff[v, c] = min(round(100 * freq_row[c] / hs), 100)

    # Plot if pflag is enabled
    if pflag != 0:
        for c in range(nc):
            se = f"Sampling efficiency {eff[0, c]}%"
            print(" ", se)
            plt.figure()
            plt.plot(dat[:, 0], dat[:, c + 1], label="SFR data")
            for v in range(nval):
                plt.plot(freqval[v, c], sfrval[v, c], "r*", markersize=12)
            plt.plot(dat[:, 0], 0.1 * np.ones(len(dat[:, 0])), "b--")
            plt.plot([dat[nindex, 0], dat[nindex, 0]], [0, 0.1], "b--")
            plt.xlabel("Frequency")
            plt.ylabel("SFR")
            plt.text(0.8 * dat[-1, 0], 0.95, f"SE = {eff[0, c]}%")
            plt.axis([0, dat[imax - 1, 0], 0, 1])
            plt.title(se)
            plt.show()

    return eff, freqval, sfrval