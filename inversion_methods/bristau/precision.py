"""
Optional reduced (float32) precision for the observation operator H.

Why
---
On large runs the observation operator H (one row per observation, one
column per state) is by far the biggest array BRISTAU holds, and the two
most expensive steps of every Gibbs iteration work on it:

  * whitening       Hz_whitened = Hz - phi * prev_H   (tau_resid.py)
  * Gram reduction  G_t = H_t' R_t^-1 H_t             (bristau_filter_sampler.py)

Storing H as float32 halves the memory of every n x nz copy and makes both
steps roughly 2-3x faster. Benchmarked at the production problem size:

  * whitening is about 3.1x faster;
  * the Gram reduction is about 2.4x faster;
  * overall about 1.8x faster per iteration;
  * peak memory falls from about 117 GB to about 73 GB.

What stays float64
------------------
Only the big arrays with one row per observation drop to float32: H, its
whitened copy and the Gram products built from them. G and g are converted
back to float64 straight after they are formed, so everything that works
on the much smaller nz x nz matrices stays float64. That covers the
Gauss-Newton analysis, the Kalman filter, the backward sampler, the mean
correction and every hyperparameter update. Y, the error variances and
the residual vectors also stay float64.

The reference-state trick
-------------------------
The observations include a large background (around 2000 ppb for CH4)
that the boundary-condition part of H almost exactly cancels. Forming
g = H' R^-1 Y directly in float32 loses too many digits in that
cancellation: in tests it shifted posterior means by up to 0.04 posterior
standard deviations. So instead, with a fixed reference state z_ref (the
prior median), we use

    Y - H z_ref                (computed once, in float64)
    g = H' R^-1 (Y - H z_ref) + G z_ref

which is exact algebra. The float32 product now only has to resolve the
small departure from the reference state, not the background. The same
idea gives the model-data residuals in the backward sampler:

    Y - H z = (Y - H z_ref) - H (z - z_ref)

In a synthetic test with a 1900 ppb background (whitening on, same random
numbers in both runs), float32 samples differed from float64 ones by at
most about 2e-4 posterior standard deviations. Without the reference-state
trick the difference was about 5e-2.
"""

import numpy as np


# The values allowed for h_precision in the ini file, and the numpy type each
# one stores H as.
H_PRECISION_DTYPES = {
    "float64": np.float64,
    "float32": np.float32,
}

# When H is stored as float32, any element smaller than this (about 1e-31,
# in ppb per unit scaling factor -- physically zero) is set to exactly zero.
# Very small floats ("subnormal" numbers) make BLAS calls around 100x slower.
# Flushing at this level guarantees that neither H itself, nor phi * H in the
# whitening step (where phi is never below float32's machine epsilon -- see
# whiten_observations), can be subnormal.
FLOAT32_FLUSH_TO_ZERO_BELOW = np.finfo(np.float32).tiny / np.finfo(np.float32).eps


def check_h_precision(h_precision):
    """
    Check an h_precision setting and return it in its standard form,
    "float64" or "float32". Case and surrounding spaces are ignored.
    """
    if not isinstance(h_precision, str):
        raise TypeError(f"h_precision must be 'float64' or 'float32', not {h_precision!r}.")

    standard_form = h_precision.strip().lower()

    if standard_form not in H_PRECISION_DTYPES:
        raise ValueError(f"Unknown h_precision {h_precision!r}. Expected 'float64' (default) or 'float32'.")

    return standard_form


def store_at_h_precision(H, h_precision):
    """
    Return H stored at the requested precision.

    For "float64" (the default) a float64 H is returned as it is, with no
    copy, so the default setting changes nothing. For "float32" a float32
    copy is returned, with negligible values set to exactly zero (see
    FLOAT32_FLUSH_TO_ZERO_BELOW).
    """
    if check_h_precision(h_precision) == "float64":
        return np.asarray(H, dtype=np.float64)

    H_float32 = np.asarray(H).astype(np.float32)
    H_float32[np.abs(H_float32) < FLOAT32_FLUSH_TO_ZERO_BELOW] = 0.0

    return H_float32


def observations_minus_reference(Y_dic, H_dic, z_reference):
    """
    Y_t - H_t z_reference for every period, computed in float64.

    This is done once per chain, before the Gibbs loop. Each period's H is
    converted to float64 just for this product, so the large background
    cancels in full float64 precision (see the module docstring).
    """
    return {
        t: Y_dic[t] - H_dic[t].astype(np.float64) @ z_reference
        for t in Y_dic
    }
