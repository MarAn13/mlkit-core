import numpy as np
import scipy
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import ArpackNoConvergence, eigsh

from mlkit.decomposition._pca import PCA
from mlkit.utils._ops import NumericalConstants
from mlkit.utils._typing import Float2D, VerboseLevel


def init_random(n_samples: int, n_components: int, rng: np.random.Generator) -> Float2D:
    """Initialize low-dimensional coordinates using a scaled Student's t-distribution.

    Generates a tightly bounded initial point cloud by sampling from a Student's t-distribution and heavily scaling the coordinates.

    Args:
        n_samples: The number of data points (samples) to embed.
        n_components: The dimensionality of the target embedding space.
        rng: NumPy random number generator instance.

    Returns:
        Initial low-dimensional coordinates of shape `(n_samples, n_components)`.
    """
    eps = 1e-4
    # shrink the point cloud
    y = rng.standard_t(df=10, size=(n_samples, n_components)) * eps

    return y


def init_pca(x: Float2D, n_components: int, rng: np.random.Generator):
    """Initialize low-dimensional coordinates using PCA.

    Produces the initial point cloud via a linear dimensionality reduction algorithm.

    Args:
        x: Feature matrix in high-dimensional space of shape `(n_samples, n_features)`.
        n_components: The dimensionality of the target embedding space.
        rng: NumPy random number generator instance.

    Returns:
        Initial feature matrix in low-dimensional space of shape `(n_samples, n_components)`.
    """
    eps = 1e-4
    pca = PCA(
        n_components,
        whiten=True,
        verbose=VerboseLevel.SILENT,
    )
    y = pca.fit_transform(x)
    # add jitter to guard against identical points
    y += rng.normal(loc=0.0, scale=eps, size=y.shape)

    return y


def init_spectral(
    p_ij: Float2D, n_components: int, rng: np.random.Generator
) -> Float2D | None:
    """Initialize low-dimensional coordinates using spectral initialization for better local structure preservation.

    Optimized via a sparse solver to efficiently handle large datasets.

    Args:
        p_ij: Symmetrized high-dimensional joint probabilities of shape `(n_samples, n_samples)`.
        n_components: The dimensionality of the target embedding space.
        rng: NumPy random number generator instance.

    Returns:
        Initial low-dimensional coordinates of shape `(n_samples, n_components)`.

    References:
        - MetricGate. (n.d.). Laplacian Eigenmaps.
          [Article](https://metricgate.com/docs/laplacian-eigenmaps/)
    """
    n_samples = p_ij.shape[0]

    w_ij = p_ij.copy()
    # boost eigensolver performance
    w_ij[w_ij < NumericalConstants.JITTER_STRONG] = 0.0
    W_sparse = coo_matrix(w_ij).tocsr()

    I_sparse = scipy.sparse.eye(n_samples, format="csr")
    d = np.sum(w_ij, axis=1)
    d_safe = np.maximum(d, NumericalConstants.EPS_64)
    d_inv_sqrt = 1.0 / np.sqrt(d_safe)
    D_inv_sparse = scipy.sparse.diags(d_inv_sqrt)
    L_sparse = I_sparse - (D_inv_sparse @ W_sparse @ D_inv_sparse)

    k_eigen = n_components + 1

    try:
        eig_val, eig_vec = eigsh(
            L_sparse, k=k_eigen, which="SM", rng=rng, return_eigenvectors=True
        )
    except ArpackNoConvergence:
        # sparse method failed, try the dense one
        try:
            L_dense = L_sparse.toarray()
            eig_val, eig_vec = eigh(L_dense, eigvals_only=False)
        except Exception:
            return None

    eig_val = np.asarray(eig_val)
    eig_vec = np.asarray(eig_vec)
    idx = np.argsort(eig_val)

    eig_val = eig_val[idx]
    eig_vec = eig_vec[:, idx]

    # filter out trivial zero eigenvalues
    nonzero = eig_val > NumericalConstants.JITTER_STRONG
    if nonzero.sum() < n_components:
        return None

    y = eig_vec[:, nonzero][:, :n_components]

    # expansion to prevent small gradients
    expansion = 10.0
    max_val = np.max(np.abs(y))
    if max_val > NumericalConstants.EPS_64:
        y = (y / max_val) * expansion

    return y
