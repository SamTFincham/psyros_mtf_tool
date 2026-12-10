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
from typing import Tuple
from polyfit_convert import polyfit_convert

def findedge2(
    cent: np.ndarray, nlin: int, nn: int = 1
) -> Tuple[np.ndarray, dict, Tuple[float, float]]:
    """
    [p, s, mu] = findedge2(cent, nlin, nn)
    Fits a polynomial equation to edge (centroid) data.

    This function fits a polynomial of order `nn` to the centroid data representing edge positions.

    Note:
        This models the inverse relationship x = f(y), i.e., the pixel (x)
        location as a function of row number (y), which differs from the
        conventional cent(y) = int + slope*y form.

    Parameters:
        cent : np.ndarray
            Input array of centroid values.
        nlin : int
            Number of lines (length of the centroid array).
        nn : int
            Polynomial order (default = 1, linear fit).

    Returns:
        p : np.ndarray
            Unscaled polynomial coefficients (highest degree first).
        s : dict
            Statistics of the fit (residuals, rank, etc.).
        mu : tuple
            Scaling parameters (mean and std) used for index normalization.

    Original MATLAB Author: Peter Burns, 16 July 2019
    Python version preserves structure and logic of the original.
    """

    index = np.arange(nlin)  # Equivalent to 0:nlin-1

    # Compute mean and std for scaling x (line index)
    # Note: ddof=1 matches MATLAB's default std() behavior used by polyfit
    mu = (np.mean(index), np.std(index, ddof=1))

    # Avoid division by zero in standard deviation
    if mu[1] == 0:
        scaled_index = index - mu[0]
    else:
        scaled_index = (index - mu[0]) / mu[1]
    
    # Fit polynomial to scaled x (index) vs centroids
    p2, residuals, rank, singular_values, rcond = np.polyfit(
        scaled_index, cent, nn, full=True
    )
    s = {
        "residuals": residuals,
        "rank": rank,
        "singular_values": singular_values,
        "rcond": rcond,
    }

    # Convert coefficients from scaled to original x-space
    p_unscaled = polyfit_convert(p2, index)

    return p_unscaled, s, mu









# import numpy as np
# from numpy.polynomial import Polynomial
# from typing import Tuple
# from polyfit_convert import polyfit_convert


# def findedge2(
#     cent: np.ndarray, nlin: int, nn: int = 1
# ) -> Tuple[np.ndarray, dict, Tuple[float, float]]:
#     """
#     [p, s, mu] = findedge2(cent, nlin, nn)
#     Fits a polynomial equation to edge (centroid) data.

#     Uses numpy.polynomial.Polynomial.fit, which internally
#     centers and scales x to improve numerical stability —
#     matching MATLAB's polyfit(x, y, n) when it returns [p, s, mu].

#     Parameters
#     ----------
#     cent : np.ndarray
#         Array of centroid values (edge positions).
#     nlin : int
#         Number of lines (length of cent array).
#     nn : int
#         Polynomial order (default = 1, linear fit).

#     Returns
#     -------
#     p : np.ndarray
#         Unscaled polynomial coefficients (highest degree first).
#     s : dict
#         Statistics of the fit (residuals, rank, etc.).
#     mu : tuple
#         (mean, std) scaling parameters used internally.
#     """
#     # Line indices, equivalent to MATLAB's 0:nlin-1
#     index = np.arange(nlin)

#     # Fit polynomial using built-in normalization
#     p_fit = Polynomial.fit(index, cent, deg=nn)

#     # Convert to standard polynomial coefficients in original x-domain
#     p_unscaled = p_fit.convert().coef[::-1]  # Reverse order to match np.polyfit convention

#     # Extract normalization parameters (mu = mean, std)
#     domain = p_fit.domain
#     window = p_fit.window
#     mu_mean = np.mean(domain)
#     mu_std = (domain[1] - domain[0]) / (window[1] - window[0])
#     mu = (mu_mean, mu_std)

#     # Compute residuals manually (for consistency with MATLAB)
#     fitted = p_fit(index)
#     residuals = cent - fitted
#     s = {
#         "residuals": np.sum(residuals ** 2),
#         "rank": nn + 1,
#         "singular_values": None,
#         "rcond": None,
#         "rsquared": 1 - np.var(residuals) / np.var(cent),
#     }

#     # (Optional) Keep same polyfit_convert logic if required elsewhere
#     p_unscaled = polyfit_convert(p_unscaled, index)

#     return p_unscaled, s, mu


