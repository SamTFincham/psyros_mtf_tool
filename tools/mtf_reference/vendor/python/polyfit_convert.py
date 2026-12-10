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
import math

def polyfit_convert(p2, x):
    """
    retval = polyfit_convert(p2, x)
    Convert scaled polynomial fit vector to unscaled version.

    Converts polynomial coefficients obtained from numpy's
    scaled fitting (using mean and std of x) back to coefficients of
    the original unscaled x values.

    This is useful when a polynomial fit was done with normalization:
        [p2, S, mu] = polyfit(x, y, n)
    To use coefficients in unscaled x-space, apply:
        p_unscaled = polyfit_convert(p2, x)

    Parameters:
        p2 : array-like
            Polynomial coefficients from a scaled fit (highest power first).
        x : array-like
            Original x values used for scaling.

    Returns:
        retval : np.ndarray
            Unscaled polynomial coefficients.

    Based on a method by Wilburt van Hamm on Google Groups
    Original MATLAB Author: Peter Burns, 5 June 2019
    Python version preserves structure and logic of the original.
    """

    p2 = np.asarray(p2)
    n = p2.size - 1  # Polynomial order
    m = np.mean(x)   # Mean of original x
    s = np.std(x, ddof=1)  # Std deviation (sample std, matching MATLAB)

    retval = np.zeros_like(p2, dtype=float)

    # Apply the conversion formula to unscale the coefficients
    for i in range(n + 1):
        for j in range(i + 1):
            retval[n - j] += p2[n - i] * math.comb(i, j) * ((-m) ** (i - j)) / (s ** i)

    return retval


def poly_convert_reversed_index(p, nlin):
    """
    Convert polynomial p so that q(x) = p((nlin-1)-x).
    Used when edge locations were fit in reversed line order; converts back
    to standard index so polyval(q, n) = edge location at line n.

    Parameters:
        p : array-like
            Polynomial coefficients (highest power first), length npol+1.
        nlin : int
            Number of lines.

    Returns:
        q : np.ndarray
            Coefficients of q(x) = p((nlin-1)-x), same length as p.
    """
    p = np.asarray(p, dtype=float)
    deg = p.size - 1
    n = float(nlin - 1)
    # q_coeff[j] = coefficient of x^j in q(x) = p(n-x)
    q_coeff = np.zeros(deg + 1)
    for i in range(deg + 1):
        k = deg - i  # power of (n-x) in term p[i] * (n-x)^k
        for j in range(k + 1):
            q_coeff[j] += p[i] * math.comb(k, j) * (n ** (k - j)) * ((-1) ** j)
    # numpy order: highest power first
    return q_coeff[::-1].copy()
