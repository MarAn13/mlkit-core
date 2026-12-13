import numpy as np

from mlkit.metrics._pairwise import pairwise_distances
from mlkit.utils._typing import Float2D


def kernel_linear(x1: Float2D, x2: Float2D) -> Float2D:
    """Compute the linear kernel.

    Args:
        x1: Feature matrix of shape `(n_samples_1, n_features)`.
        x2: Feature matrix of shape `(n_samples_2, n_features)`.

    Returns:
        The Gram matrix of shape `(n_samples_1, n_samples_2)`.
    """
    return x1 @ x2.T


def kernel_poly(
    x1: Float2D, x2: Float2D, gamma: float, coef0: float, degree: int
) -> Float2D:
    """Compute the polynomial kernel.

    Args:
        x1: Feature matrix of shape `(n_samples_1, n_features)`.
        x2: Feature matrix of shape `(n_samples_2, n_features)`.
        gamma: Scaling parameter.
        coef0: Independent term (intercept/bias).
        degree: Integer degree of the polynomial.

    Returns:
        The Gram matrix of shape `(n_samples_1, n_samples_2)`.
    """
    return (gamma * x1 @ x2.T + coef0) ** degree


def kernel_rbf(x1: Float2D, x2: Float2D, gamma: float) -> Float2D:
    """Compute the Radial Basis Function (RBF / Gaussian) kernel.

    Args:
        x1: Feature matrix of shape `(n_samples_1, n_features)`.
        x2: Feature matrix of shape `(n_samples_2, n_features)`.
        gamma: Scaling parameter that controls the radius of influence.

    Returns:
        The Gram matrix of shape `(n_samples_1, n_samples_2)`.
    """
    dists_sq = pairwise_distances(x1, x2, metric="euclidean") ** 2
    rbf = np.exp(-gamma * dists_sq)
    return rbf


def kernel_sigmoid(x1: Float2D, x2: Float2D, gamma: float, coef0: float) -> Float2D:
    """Compute the sigmoid kernel.

    Args:
        x1: Feature matrix of shape `(n_samples_1, n_features)`.
        x2: Feature matrix of shape `(n_samples_2, n_features)`.
        gamma: Scaling parameter.
        coef0: Independent term (intercept/bias).

    Returns:
        The Gram matrix of shape `(n_samples_1, n_samples_2)`.
    """
    return np.tanh(gamma * x1 @ x2.T + coef0)
