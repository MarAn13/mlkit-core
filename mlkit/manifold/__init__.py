"""Manifold learning.

Non-linear dimensionality reduction methods that embed high-dimensional data into low-dimensional spaces while preserving local and global structure.
"""

from ._tsne import TSNE
from ._umap import UMAP

__all__ = ["TSNE", "UMAP"]
