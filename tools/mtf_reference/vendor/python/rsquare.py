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
import warnings
def rsquare(y, f, *args):
    """
    Compute the coefficient of determination (R-square), RMSE, and mean error
    between actual data y and model data f.

    Parameters:
        y (array-like): Actual data.
        f (array-like): Model fit data (must be the same shape as y).
        c (bool, optional): If True (default), compute traditional R²,
                            i.e., 1 - SS_res/SS_tot.
                            If False, compute alternative R² without a constant term:
                                R² = 1 - norm(y - f)^2 / norm(y)^2.
                            Warning: R² may be a questionable measure without a constant term.

    Returns:
        r2 (float): Coefficient of determination (R²), bounded below by 0.
        rmse (float): Root mean squared error.
        merror (float): Mean error (mean(f - y)).

    Notes:
        - NaN values in y or f are ignored.
        - y and f must have the same shape.

    Example:
        >>> x = np.arange(0, 10.1, 0.1)
        >>> y = 2 * x + 1 + np.random.randn(len(x))
        >>> p = np.polyfit(x, y, 1)
        >>> f = np.polyval(p, x)
        >>> r2, rmse, merror = rsquare(y, f)
        >>> print("R2 =", r2, "RMSE =", rmse)
    """
    if len(args) == 0:
        c = True
    elif len(args) == 1 and isinstance(args[0], bool):
        c = args[0]
    else:
        raise ValueError("Too many input arguments or c must be a boolean.")

    # Convert to arrays
    y = np.asarray(y)
    f = np.asarray(f)

    if y.shape != f.shape:
        raise ValueError("y and f must be the same shape")

    # Remove NaNs before flattening
    valid = ~(np.isnan(y) | np.isnan(f))
    y = y[valid]
    f = f[valid]

    # Now reshape column-major like MATLAB
    y = y.reshape(-1, order="F")
    f = f.reshape(-1, order="F")

    if len(y) <= 1:
        return 0.0, np.nan, np.nan

    if c:
        r2 = 1 - np.sum((y - f) ** 2) / np.sum((y - np.mean(y)) ** 2)
        r2 = max(0, r2)
    else:
        r2 = 1 - np.sum((y - f) ** 2) / np.sum(y**2)
        if r2 < 0:
            warnings.warn("Consider adding a constant term to your model", UserWarning)
            r2 = 0

    rmse = np.sqrt(np.mean((y - f) ** 2))
    merror = np.mean(f - y)

    return r2, rmse, merror
