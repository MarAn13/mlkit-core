import numpy as np
from numba import njit, prange


@njit(fastmath=True, parallel=True, cache=True)
def _numba_make_histogram(x_b, g, h, n_bins):
    """Make gradient, hessian, sample-in-bin count histograms.

    Computations are optimized using Numba.
    """
    n_samples, n_features = x_b.shape

    hist_g = np.zeros((n_features, n_bins), np.float64)
    hist_h = np.zeros((n_features, n_bins), np.float64)
    hist_count = np.zeros((n_features, n_bins), dtype=np.uint64)

    for feat_idx in prange(n_features):
        for i in range(n_samples):
            bin_idx = x_b[i, feat_idx]
            hist_g[feat_idx, bin_idx] += g[i]
            hist_h[feat_idx, bin_idx] += h[i]
            hist_count[feat_idx, bin_idx] += 1

    return hist_g, hist_h, hist_count
