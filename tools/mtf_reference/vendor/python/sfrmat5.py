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
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
from clip import clip
from clipping import clipping
from getroi import getroi
from imageread import imageread
from inbox2 import inbox2
from inbox4 import inbox4
from splash import splash
from ahamming import ahamming
from rotatev2 import rotatev2
from tukey2 import tukey2
from centroid import centroid
from deriv1 import deriv1
from findedge2 import findedge2
from rsquare import rsquare
from fir2fix import fir2fix
from project2 import project2
from cent import cent, matlab_round
from sampeff import sampeff
from centerfig import centerfig
from results5 import results5


def _interp_zeros_1d(x):
    """Replace zero values in 1D array with linear interpolation from neighbors.
    Used when project2 leaves zeros in ESF (e.g. zero-count bins for a channel);
    avoids distorting the derivative and MTF. Leaves array unchanged if no zeros.
    Method: (1-t)*prev + t*next for interior; copy at ends. See INTERPOLATION_METHODS.md.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return x
    zero_mask = x == 0
    if not np.any(zero_mask):
        return x
    out = x.copy()
    n = len(out)
    for i in np.where(zero_mask)[0]:
        # Find previous non-zero
        j_prev = i - 1
        while j_prev >= 0 and out[j_prev] == 0:
            j_prev -= 1
        # Find next non-zero
        j_next = i + 1
        while j_next < n and out[j_next] == 0:
            j_next += 1
        if j_prev >= 0 and j_next < n:
            t = (i - j_prev) / (j_next - j_prev)
            out[i] = (1 - t) * out[j_prev] + t * out[j_next]
        elif j_prev >= 0:
            out[i] = out[j_prev]
        elif j_next < n:
            out[i] = out[j_next]
    return out


def sfrmat5(
    io=None,
    del_val=None,
    a=None,
    npol=None,
    wflag=None,
    weight=None,
    alpha=None,
):
    """
    Slanted-edge analysis with polynomial edge fitting, similar to the MATLAB function.

    Parameters:
        io (int, optional):
            0 (default) for GUI usage; 1 for non-GUI with supplied image data.
        del_val (float, optional):
            Sampling interval in mm or pixels/inch. Defaults to 1.
        a (ndarray, optional):
            Image data array.
        npol (int, optional):
            Order of polynomial edge fit [1-5]. Defaults to 5.
        wflag (int, optional):
            Smoothing window flag (0: Tukey, 1: Hamming). Defaults to 0.
        weight (array-like, optional):
            r, g, b weights used to compute luminance. Defaults to [0.213, 0.715, 0.072].
        alpha (float, optional):
            Parameter for the Tukey window. Defaults to 1.

    Returns:
        status (int): 0 if normal execution.
        dat: Computed SFR data.
        e: Sampling efficiency.
        sfr50: Frequency where SFR = 50%.
        fitme: Polynomial fit coefficients.
        esf: Supersampled edge-profile array.
        nbin: Binning factor used.
        del2: Sampling interval for esf.
    """

    pflag = 0  # Used for diagnostic plotting

    home = os.getcwd()
    name = "sfrmat5"
    version = "1"
    when = "5 Jun. 2025"

    # Default settings
    guidefweight = np.array([0.213, 0.715, 0.072]).reshape(3, 1)  # Column vector
    defnpol = 5
    oename = "none"
    nbin = 4
    defalpha = 1  # Default Tukey window parameter
    maxalpha = 1
    minalpha = 0.5

    # Process input arguments with defaults
    if io is None:
        io = 0
    if del_val is None:
        del_val = 1
    if npol is None:
        npol = defnpol
    if wflag is None:
        wflag = 0
    if weight is None:
        weight = guidefweight
    else:
        weight = np.array(weight)
        # If weight is a row vector of shape (1, 3), then use guidefweight
        if weight.shape == (1, 3):
            weight = guidefweight

    # Convert image data to a NumPy array of floats if provided
    if a is not None:
        a = np.array(a, dtype=float)

    if alpha is None:
        alpha = defalpha

    # Limit the polynomial order to a maximum of 5
    if npol > 5:
        print("* Edge fit order must be 5 or less *")
        npol = 5

    # Clip alpha to be within [minalpha, maxalpha]
    alpha = clip(alpha, minalpha, maxalpha)
    sinfo = {}

    # --- Begin GUI / non-GUI section ---
    if io != 1:
        # Call splash window (assumed to create and display a window)
        swin = splash(name, version, when)

        # Read image using imageread function which should return:
        # status, image array, a placeholder (unused), pathname, and filename.
        status, atemp, _, pathname, f, mp = imageread()

        if status != 0:
            print("No file selected. To try again type: > sfrmat5")
            status = 1
            return status, None, None, None, None, None, nbin, None

        filename = os.path.join(pathname, f)
        ncol = atemp.shape[2] if atemp.ndim >= 3 else 1

        if ncol == 1:
            # inbox2 should return updated del_val and npol
            del_val, npol = inbox2(del_val, npol)
        else:
            # inbox4 should return updated del_val, weight, and npol
            del_val, weight, npol = inbox4(del_val, guidefweight, npol)

        # Set units for display and frequency calculations
        if del_val == 1:
            sunit = "pixel"
            funit = "cy/pixel"
        else:
            sunit = "mm"
            funit = "cy/mm"

        sinfo = {"sunit": sunit, "funit": funit}

        # Determine the maximum signal value based on image data type
        cname = atemp.dtype.name
        if cname.startswith("uint16"):
            smax = 2**16 - 1
        elif cname.startswith("uint8"):
            smax = 255
        else:
            smax = 1e10
        # Extract region of interest (ROI)
        home = os.getcwd()
        abs_diff_folder = os.path.join(home, "Absolute_Difference")
        a, roi = getroi(atemp)
        plt.close("all")
        a = a.astype(float)
        del atemp

        # Apply clipping to the image array

        nlow, nhigh, cstatus = clipping(a, 0, smax, 0.005)
        if cstatus != 1:
            print("Fraction low data")
            print(nlow)
            print("Fraction high data")
            print(nhigh)

        a = a.astype(float)
        samp = [0, 0, 0]
        samp[0] = nbin
        samp[1] = del_val  # Image sampling
        # If sampling is given in DPI, convert to pitch in mm
        if del_val > 1:
            del_val = 25.4 / del_val

    else:
        # io == 1: non-GUI with supplied image array
        status = 0
        samp = [0, 0, 0]
        samp[0] = nbin
        samp[1] = del_val
        if del_val > 1:
            del_val = 25.4 / del_val

    # Determine dimensions of the image array
    # For grayscale images, a.shape returns (nlin, npix)
    # For color images, a.shape returns (nlin, npix, ncol)
    nlin, npix = a.shape[0], a.shape[1]
    if a.ndim >= 3:
        ncol = a.shape[2]
    else:
        ncol = 1

    # --- Form luminance record if image is RGB ---
    if ncol == 3:
        # Ensure weight is a NumPy array
        weight_arr = np.array(weight)
        # Create a luminance record using the weight vector for red, green, blue.
        # Here, weight_arr is expected to be a column vector (3,1), so we use its flattened version.
        lum = (
            weight_arr.flatten()[0] * a[:, :, 0]
            + weight_arr.flatten()[1] * a[:, :, 1]
            + weight_arr.flatten()[2] * a[:, :, 2]
        )
        # Concatenate the original channels and the computed luminance into a new array.
        a = np.dstack((a[:, :, 0], a[:, :, 1], a[:, :, 2], lum))
        ncol = 4
    # --- Rotate horizontal edge to vertical ---
    rflag = 0
    a, nlin, npix, rflag = rotatev2(
        a
    )  # rotatev2 should return the rotated image, new dimensions, and a flag
    loc = np.zeros((ncol, nlin))

    lowhi = 0
    fil1 = np.array([0.5, -0.5])
    fil2 = np.array([0.5, 0, -0.5])

    if a.ndim == 2:
        a = a[:, :, np.newaxis]

    # Compute sums from left and right parts of the first channel
    tleft = np.sum(a[:, :5, 0])
    tright = np.sum(a[:, npix - 5 : npix, 0])  # last 5 columns (match MATLAB npix-5:npix 1-based)

    if tleft > tright:
        lowhi = 1
        fil1 = np.array([-0.5, 0.5])
        fil2 = np.array([-0.5, 0, 0.5])

    # Test for low contrast edge:
    test = abs((tleft - tright) / (tleft + tright))
    if test < 0.2:
        print(" ** WARNING: Edge contrast is less than 20%, this can")
        print("             lead to high error in the SFR measurement.")

    # Initialize arrays for edge fit coefficients and output
    # fitme: coefficients for the polynomial edge fit
    fitme = np.zeros((ncol, npol + 1))
    # fitme1: additional edge fit info (2 columns)
    fitme1 = np.zeros((ncol, 2))
    # slout: output array (one value per color channel)
    slout = np.zeros((ncol, 1))
    # --- Determine smoothing window for edge location estimation ---
    # Create a symmetric window for each line in ROI.
    if wflag != 0:

        win1 = ahamming(npix, (npix + 1) / 2)
        print("Hamming window used")
    else:
        win1 = tukey2(npix, alpha, (npix + 1) / 2)
        print("Tukey window used")
        # This step makes the edge finding more stable.
        win1 = 0.95 * win1 + 0.05

    # Loop for each color channel
    for color in range(ncol):
        if pflag == 1:
            if ncol != 1:
                pname = ["Red", "Green", "Blue", "Lum"]
            else:
                pname = [""]

            ht = 400
            rat = npix / nlin
            if rat <= 0.3:
                rat = 0.3
            wid = round(ht * rat)

            fig1 = plt.figure(1, figsize=(wid / 100, ht / 100))
            fig1.clf()

            try:
                mng = plt.get_current_fig_manager()
                mng.window.wm_geometry("+25+0")
            except Exception as e:
                print("Window geometry could not be set:", e)

            plt.imshow(a[:, :, color], cmap="gray", aspect="auto")
            plt.title(pname[color])
            plt.pause(0.001)

            fig2 = plt.figure()
            ax = fig2.add_subplot(111, projection="3d")

            X, Y = np.meshgrid(np.arange(npix), np.arange(nlin))
            ax.plot_surface(X, Y, a[:, :, color])
            ax.set_xlabel("pixel")
            ax.set_ylabel("line")
            ax.set_zlabel("value")
            plt.title(pname[color])
            plt.pause(0.001)

        # --- Compute 1-D derivative for this channel ---
        c = deriv1(a[:, :, color], nlin, npix, fil1)
        for n in range(nlin):
            # Python centroid is 0-based; MATLAB is 1-based. loc = centroid - 0.5 in MATLAB =>
            # Python loc = centroid_0based + 0.5 to match MATLAB scale (same as MATLAB centroid - 0.5).
            loc[color, n] = centroid(c[n, :npix] * win1) + 0.5
        # Polynomial fit to edge locations (index 0..nlin-1 vs loc).
        # Note: A few grayscale images can show fitme sign-flip vs MATLAB due to row-order convention.
        temp_fit, _, _ = findedge2(loc[color, :], nlin, npol)
        temp_fit = np.array(temp_fit, dtype=float).flatten()
        if temp_fit.size != (npol + 1):
            raise ValueError(
                f"findedge2 returned an array of size {temp_fit.size} but expected {npol + 1}"
            )

        fitme[color, :] = temp_fit
        place = np.zeros(nlin)

        if wflag != 0:
            for n in range(nlin):
                place[n] = np.polyval(fitme[color, :], n)
                win2 = ahamming(npix, place[n])
                loc[color, n] = centroid(c[n, :npix] * win2) + 0.5  # match MATLAB scale (0-based centroid)
        else:
            for n in range(nlin):
                place[n] = np.polyval(fitme[color, :], n)
                win2 = tukey2(npix, alpha, place[n])
                win2 = 0.95 * win2 + 0.05
                loc[color, n] = centroid(c[n, :npix] * win2) + 0.5  # match MATLAB scale

        # 5. Recompute the polynomial fit using the updated locations.
        temp_fit, _, _ = findedge2(loc[color, :], nlin, npol)
        temp_fit = np.array(temp_fit, dtype=float).flatten()
        if temp_fit.size != (npol + 1):
            raise ValueError(
                f"findedge2 returned an array of size {temp_fit.size} but expected {npol + 1}"
            )
        fitme[color, :] = temp_fit

        # For comparison with a linear edge fit:
        temp_fit_lin, _, _ = findedge2(loc[color, :], nlin, 1)
        temp_fit_lin = np.array(temp_fit_lin, dtype=float).flatten()
        if temp_fit_lin.size != 2:
            raise ValueError(
                f"findedge2 (order 1) returned an array of size {temp_fit_lin.size} but expected 2"
            )
        fitme1[color, :] = temp_fit_lin

        #     # If using higher-order fits, perform additional quality checks.
        if npol > 3:
            x_vals = np.arange(0, nlin)
            y_fit = np.polyval(fitme[color, :], x_vals)
            y_fit1 = np.polyval(fitme1[color, :], x_vals)
            r2, rmse, merror = rsquare(y_fit, loc[color, :])
            if rmse > 3:
                print("Warning: possible edge-fitting problem:")
                print(f"mean edge fitting error: {merror}")
                print(f"r2: {r2}  rmse: {rmse}")
        if pflag == 1:
            if ncol != 1:
                pname = ["Red", "Green", "Blue", "Lum"]
            else:
                pname = [""]
            x_vals = np.arange(0, nlin)
            y_fit = np.polyval(fitme[color, :], x_vals)
            y_fit1 = np.polyval(fitme1[color, :], x_vals)

            plt.imshow(a[:, :, color], cmap="gray")
            plt.axis("image")
            np_indices = np.arange(0, nlin, 8)
            plt.plot(loc[color, np_indices], np_indices, "ro", markersize=7)
            plt.plot(y_fit1, x_vals, "b--", linewidth=1)
            plt.plot(y_fit, x_vals, "r", linewidth=1)
            plt.title(pname[color])
            plt.xlabel("edge location")
            plt.ylabel("line")
            plt.show()

            print("Edge location, pixel")
            tdat = np.column_stack((np.arange(1, nlin + 1), loc[color, :]))

            # Recalculate the fitted edge and compute residuals.
            y_fit = np.polyval(fitme[color, :], x_vals)
            y_fit1 = np.polyval(fitme1[color, :], x_vals)
            r2, rmse, merror = rsquare(y_fit, loc[color, :])
            print(f"mean error: {merror}")
            print(f"r2: {r2}  rmse: {rmse}")
            diff = loc[color, :] - y_fit

            # Plot residuals.
            plt.figure()
            plt.plot(diff, x_vals, "*")
            plt.xlabel("Residual, pixel")
            plt.ylabel("line")
            plt.axvline(0, color="k", linestyle="--")
            plt.gca().invert_yaxis()
            plt.axis([-10, 10, 0, nlin])
            plt.show()

            # Plot a histogram of residuals.
            plt.figure()
            plt.hist(diff, bins=15, density=True)
            plt.xlabel("Residual, pixel")
            plt.ylabel("Frequency, prob.")
            plt.show()

    # Initialize summary and sinfo
    summary = ["Edge location, slope"]  # first element holds header info
    sinfo["edgelab"] = "Edge location, slope"

    # Initialize midloc as a 1D array with one entry per color channel.
    midloc = np.zeros(ncol)
    # slout already exists from previous code; ensure it is a 1D array.
    # (If not yet defined, you may define it earlier as: slout = np.zeros(ncol))
    for i in range(ncol):
        # Compute edge angle from the linear (order 1) fit.
        slout[i] = -fitme1[i, -2]
        slout[i] = 180 * np.arctan(slout[i]) / np.pi

        if rflag == 1:
            slout[i] = slout[i] + 90

        # Evaluate the edge location at the middle line ((nlin-1)/2)
        midloc[i] = np.polyval(fitme[i, :], (nlin - 1) / 2)
        # Append the result as a tuple to summary; note that summary is a list,
        # and later summary becomes a list of arrays.
        summary.append([midloc[i], slout[i]])
        sinfo["edgedat"] = [midloc[i], slout[i]]

    # If there are more than 2 color channels, compute misregistration relative to green (second record)
    if ncol > 2:
        summary[0] = (
            "Edge location, slope, misregistration (second record, G, is reference)"
        )
        sinfo["edgelab"] = (
            "Edge location, slope, misregistration (second record, G, is reference)"
        )
        misreg = np.zeros(ncol)
        temp11 = np.zeros((ncol, 3))
        for i in range(ncol):
            misreg[i] = (
                midloc[i] - midloc[1]
            )  # using second channel (index 1) as reference
            temp11[i, :] = [
                float(np.asarray(midloc[i]).flat[0]), 
                float(np.asarray(slout[i]).flat[0]), 
                float(np.asarray(misreg[i]).flat[0])
            ]
            summary[i + 1] = [midloc[i], slout[i], misreg[i]]
        sinfo["edgedat"] = temp11
        # If io equals 5, print misregistration values
        if io == 5:
            print("Misregistration, with green as reference (R, G, B, Lum) =")
            for i in range(ncol):
                print(f"{misreg[i]:10.4f}")

    # Limit number of lines as per ISO 12233
    temp = np.floor(nlin * np.abs(fitme1[-1, -2])) / np.abs(fitme1[-1, -2])
    nlin1 = matlab_round(float(temp))  # MATLAB round (half away from zero); np.round uses bankers
    # Restrict the image to the computed number of lines.
    a = a[:nlin1, :, :ncol]

    if npol > 3:
        print(f"Edge fit order = {npol}")

    # Compute luminance edge angle using the linear fit.
    vslope = -fitme1[-1, -2]
    slope_deg = 180 * np.arctan(vslope) / np.pi

    if rflag == 1:
        slope_deg = slope_deg + 90
    print(f"Edge angle: {slope_deg:.3f} degrees")

    # If the slope is very low, you could issue a warning.
    if slope_deg < 1:
        print("High slope warning ")

    delimage = del_val

    delfac = np.cos(np.arctan(vslope))
    del_val = del_val * delfac  # Adjust input sampling (normal to the edge)
    del2 = del_val / nbin  # Supersampling interval normal to edge

    # Update sampling array third element (samp already has [nbin, del_val] from earlier).
    samp[2] = del2

    # For color images, adjust misregistration to be normal to the edge.
    if ncol > 2:
        misreg = delfac * misreg

    # Append additional summary info
    summary.append([delimage, del2])
    sinfo["samp"] = [delimage, del_val, del2, nbin]

    # Compute parameters for the MTF calculation
    nn = int(np.ceil(npix * nbin))
    mtf = np.zeros((nn, ncol))
    nn2 = int(np.floor(nn / 2)) + 1

    # Correct for FIR filter response using a function fir2fix
    dcorr = fir2fix(nn2, 3)

    freqlim = 1
    if nbin == 1:
        freqlim = 2

    nn2out = int(np.floor(nn2 * freqlim / 2 + 0.5))
    nfreq = nn / (2 * delimage * nn)  # half-sampling frequency

    if wflag == 0:
        print(f"Tukey window    alpha = {alpha}")

    # --- Large SFR loop for each color record ---
    for color in range(ncol):
        # 6. Form super-sampled edge profile by shifting and binning
        esf_col, status = project2(a[:, :, color], fitme[color, :], nbin)
        esf_col = esf_col.flatten()
        # Replace zeros in ESF (e.g. from project2 zero-count bins) with linear interpolation
        # so the derivative and MTF are not distorted; can fix B-channel-only MTF failures
        esf_col = _interp_zeros_1d(esf_col)

        # 7. Compute 1-D derivative of the super-sampled edge data.
        # When len(esf_col) < nn, MATLAB deriv1 assigns conv(...,'same') (length L) into b(1,:) (length nn),
        # so we get [conv_same, zeros]. Use full conv then take central L elements so we match MATLAB when
        # L < len(fil2) (NumPy mode='same' returns max(L,len(fil2)), not L, so c_same[:L] would be wrong).
        len_esf = len(esf_col)
        if len_esf < nn:
            fil2_1d = np.asarray(fil2).flatten()
            full_conv = np.convolve(esf_col, fil2_1d, mode="full")
            nfil = len(fil2_1d)
            # MATLAB conv(.,'same') returns central len_esf elements of full conv
            start = (nfil - 1) // 2
            c_same_L = full_conv[start : start + len_esf]
            c = np.zeros(nn, dtype=np.float64)
            c[:len_esf] = c_same_L
            path_taken = "conv_same_pad"
        else:
            c = deriv1(esf_col[np.newaxis, :], 1, nn, fil2).flatten()
            path_taken = "deriv1"
        c = np.nan_to_num(c, nan=0.0)  # !!!!!!

        # Match MATLAB: fix at most one end (if first is 0 fix it; else if last is 0 fix last)
        if c[0] == 0:
            c[0] = c[1]
        elif c[-1] == 0:
            c[-1] = c[-2]

        c = np.array(c).flatten()
        nn_current = len(c)

        # Find indices where c is maximum and take their mean.
        mm_indices = np.where(c == np.max(c))[0]
        mm = np.mean(mm_indices + 1)

        c = cent(c, mm)  # Center the edge profile
        mm = nn_current/2

        # 8. Generate window based on flag.
        if wflag != 0:
            win = ahamming(nn_current, mm)
        else:
            win = tukey2(nn_current, alpha, mm)

        # Apply the window to the edge-derivative (line spread function, LSF)
        c = win * c

        if pflag == 1:
            plt.plot(c)
            plt.xlabel("n")
            plt.ylabel("PSF")
            plt.title("psf with window")
            plt.show()
            input(" ********* Hit any key to continue*************** ")

        # 9. Compute normalized modulus of the DFT of the windowed LSF.
        # Scale LSF to avoid FFT overflow (MTF = |FFT|/dc is scale-invariant)
        # c has length nn; use FFT size nn to match MATLAB.
        c_max = np.abs(c).max()
        if c_max > 0:
            c = c / c_max
        temp = np.abs(np.fft.fft(c, n=nn))
        dc = temp[0]  # DC component (sum of LSF); can be ~0 for poor edge fits -> RuntimeWarning
        if dc > 1e-15:
            mtf[0:nn2, color] = temp[0:nn2] / dc
        else:
            mtf[0:nn2, color] = 0.0  # DC ~0: avoid divide-by-zero; MTF undefined for this channel

        # 10. Correct e-SFR data for discrete derivative response.
        mtf[:nn2, color] *= dcorr

    # Truncate esf to nn rows
    esf = np.pad(esf_col, (0, nn - len(esf_col)), "constant")
    esf = esf[:nn]

    # Compute frequency values
    freq = np.zeros(nn)
    for n in range(nn):
        freq[n] = n / (del2 * nn)

    # Assemble dat: first column frequency, then columns for each color's MTF.
    dat = np.zeros((nn2out, ncol + 1))
    for i in range(nn2out):
        dat[i, :] = np.hstack((freq[i], mtf[i, :]))

    # Add color misregistration to the fitme matrix if there are more than 2 channels.
    if ncol > 2:
        # Extend fitme with an extra column for misregistration.
        temp1 = np.zeros((ncol, npol + 2))
        temp1[:, : npol + 1] = fitme
        temp1[:, -1] = misreg  # misreg computed earlier
        fitme = temp1

    # Append fitme to summary and update sinfo.
    summary.append(fitme)
    sinfo["fitme"] = fitme

    # Sampling efficiency
    # Use values 0.1 and 0.5 (10% and 50%)
    val = [0.1, 0.5]
    # sampeff is expected to return efficiency, frequency value, and a placeholder.
    e, freqval, _ = sampeff(dat, val, delimage, 0, 0)
    # MATLAB returns one sfr50 for RGB = first channel (R); match for comparison
    if ncol >= 4:
        sfr50 = np.asarray(freqval[1, 0], dtype=np.float64)  # first channel (R)
    else:
        sfr50 = freqval[1]  # Frequency where SFR = 50%
    summary.append(e)
    summary.append(freqval)
    summary.append(npol)
    summary.append(samp)
    sinfo["se"] = e
    sinfo["sfr1050"] = freqval
    sinfo["npol"] = npol

    if io == 1:
        return status, dat, e, sfr50, fitme, esf, nbin, del2

    # --- Plot SFRs on the same axes ---
    # Define plotting symbols (MATLAB 'sym') for each channel.
    if ncol > 1:
        sym = ["--r", "-g", "-.b", "*k"]
        ttext = filename
    else:
        sym = ["k"]
        ttext = filename

    # Compute a figure position using centerfig (assumed to return a position tuple).
    pos = centerfig(1, 0.6, 0.6)  # You may adapt this to your display system.

    # Create a new figure and plot each channel’s MTF curve.
    fig = plt.figure(figsize=(pos[2] / 100, pos[3] / 100))
    ax = fig.add_subplot(111)

    # Plot the first MTF curve
    ax.plot(freq[:nn2out], mtf[:nn2out, 0], sym[0])
    plt.title(ttext)
    plt.xlabel(f"     Frequency, {funit}")
    plt.ylabel("SFR")

    if ncol > 1:
        for n in range(1, ncol - 1):
            ax.plot(freq[:nn2out], mtf[:nn2out, n], sym[n])

        ndel = round(nn2out / 30)
        ax.plot(
            freq[::ndel][: nn2out // ndel],
            mtf[::ndel][: nn2out // ndel, ncol - 1],
            marker="o",
            linestyle="None",
            markerfacecolor="none",
            markeredgecolor="k",
        )

        ax.plot(
            freq[:nn2out],
            mtf[:nn2out, ncol - 1],
            color="k",
            linewidth=1,
        )

        ax.axvline(x=nfreq, ymin=0, ymax=0.05, color="k")

        h = ax.legend(
            [
                f"r   {e[0, 0]}%",
                f"g   {e[0, 1]}%",
                f"b   {e[0, 2]}%",
                f"L   {e[0, 3]}%",
            ],
            title="Sampling Efficiency",
            loc="upper right",  # Top right *inside* the axes
            frameon=True,
        )

    else:
        ax.axvline(x=nfreq, ymin=0, ymax=0.05, color="k")
        h = ax.legend([f"{e[0]}%"], title="Sampling Efficiency", loc="best")
        pos1 = h.get_window_extent().bounds
        h.set_bbox_to_anchor([0.97 * pos1[0], 0.93 * pos1[1], pos1[2], pos1[3]])

    ax.text(0.95 * nfreq, 0.08, "Half-sampling")

    maxfplot = max(freq[round(0.75 * nn2out)], 1.04 * nfreq)
    ax.set_xlim(0, maxfplot)
    # Replace NaNs and Infs with zeros
    safe_mtf = np.nan_to_num(mtf[:nn2out, :], nan=0.0, posinf=0.0, neginf=0.0)
    ax.set_ylim(0, np.max(safe_mtf))

    plt.tight_layout()
    plt.draw()
    plt.show()

    # --- Save results to an Excel file ---
    # Construct a default file name.
    defname = os.path.join(pathname, "*.xlsx")
    # Use a file dialog for output filename.

    root = tk.Tk()
    root.withdraw()  # Hide the main window
    outfile = filedialog.asksaveasfilename(
        initialdir=pathname,
        title="File name to save results (.xlsx will be added)",
        filetypes=[("Excel files", "*.xlsx")],
        defaultextension=".xlsx",
    )
    if not outfile:
        print("Saving results: Cancelled")
    else:
        # Call results5 to save results. Adjust the parameters as needed.
        results5(dat, filename, roi, oename, sinfo, outfile)

    # Return to the original working directory.
    os.chdir(home)

    # End of function; return results if needed.
    return status, dat, e, sfr50, fitme, esf, nbin, del2
