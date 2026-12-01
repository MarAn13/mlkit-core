from collections.abc import Callable
from enum import IntEnum, auto
from typing import Any, Literal

import numpy as np

type Int1D = np.ndarray[tuple[int], np.dtype[np.integer[Any]]]
type Int2D = np.ndarray[tuple[int, int], np.dtype[np.integer[Any]]]
type Int3D = np.ndarray[tuple[int, int, int], np.dtype[np.integer[Any]]]
type Float1D = np.ndarray[tuple[int], np.dtype[np.floating[Any]]]
type Float2D = np.ndarray[tuple[int, int], np.dtype[np.floating[Any]]]
type Float3D = np.ndarray[tuple[int, int, int], np.dtype[np.floating[Any]]]
type FloatND = np.ndarray[tuple[int, ...], np.dtype[np.floating[Any]]]
type Bool1D = np.ndarray[tuple[int], np.dtype[np.bool_]]
type Str1D = (
    np.ndarray[tuple[int], np.dtype[np.str_ | np.object_]]
    | np.ndarray[tuple[int], np.dtypes.StringDType]
)

type ClassLabels1D = Int1D | Bool1D | Str1D
type ClassLabelsLike = (
    ClassLabels1D
    | list[int]
    | list[bool]
    | list[str]
    | tuple[int, ...]
    | tuple[bool, ...]
    | tuple[str, ...]
)

type ClusterLabels1D = Int1D
type ClusterLabelsLike = ClusterLabels1D | list[int] | tuple[int, ...]


class VerboseLevel(IntEnum):
    SILENT = 0
    INFO = auto()
    DEBUG = auto()


type MetricType = (
    Literal["manhattan", "euclidean", "minkowski", "precomputed"]
    | Callable[[Float2D, Float2D | None], Float2D]
)
type RandomStateType = int | np.random.Generator | None
type VerboseType = VerboseLevel | Literal[0, 1, 2]
