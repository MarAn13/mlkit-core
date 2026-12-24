"""Data preprocessing and feature transformation.

Utilities for scaling, discretizing, and converting raw numerical and text inputs into representations suitable for downstream estimators.
"""

from . import text
from ._binner import Binner
from ._min_max_scaler import MinMaxScaler
from ._standard_scaler import StandardScaler

__all__ = [
    "Binner",
    "StandardScaler",
    "MinMaxScaler",
    "text",
]
