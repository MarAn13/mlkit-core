"""Support vector machines.

Kernel-based supervised learning algorithms for classification and regression that construct optimal hyperplanes in high-dimensional feature spaces.
"""

from ._svc import SVC
from ._svr import SVR

__all__ = ["SVC", "SVR"]
