"""Dimensionality reduction.

Projection of high-dimensional features onto lower-dimensional components to remove noise and find latent structure.
"""

from ._factor_analysis import FactorAnalysis
from ._fast_ica import FastICA
from ._ica import ICA
from ._pca import PCA

__all__ = ["ICA", "PCA", "FactorAnalysis", "FastICA"]
