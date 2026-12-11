from collections.abc import Callable
from enum import IntEnum, auto
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

type Shape1D = tuple[int]
type Shape2D = tuple[int, int]
type Shape3D = tuple[int, int, int]
type ShapeND = tuple[Any, ...]

type IntDType = np.integer[Any]
type FloatDType = np.floating[Any]

type Int1D = np.ndarray[Shape1D, np.dtype[IntDType]]
type Int2D = np.ndarray[Shape2D, np.dtype[IntDType]]
type Int3D = np.ndarray[Shape3D, np.dtype[IntDType]]
type IntND = npt.NDArray[IntDType]

type Float1D = np.ndarray[Shape1D, np.dtype[FloatDType]]
type Float2D = np.ndarray[Shape2D, np.dtype[FloatDType]]
type Float3D = np.ndarray[Shape3D, np.dtype[FloatDType]]
type FloatND = npt.NDArray[FloatDType]

type Bool1D = np.ndarray[Shape1D, np.dtype[np.bool]]

type Str1D = (
    np.ndarray[Shape1D, np.dtype[np.str_ | np.object_]]
    | np.ndarray[Shape1D, np.dtypes.StringDType]
)

type ClassLabels1D = Int1D | Bool1D | Str1D
type ClassLabel = int | bool | str | np.integer | np.bool | np.str_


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
