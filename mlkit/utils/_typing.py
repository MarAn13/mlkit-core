from collections.abc import Callable
from enum import IntEnum, auto
from typing import Annotated, Any, Literal

import numpy as np

type Int1D = np.ndarray[tuple[int], np.dtype[np.integer[Any]]]
type Int2D = np.ndarray[tuple[int, int], np.dtype[np.integer[Any]]]
type Int3D = np.ndarray[tuple[int, int, int], np.dtype[np.integer[Any]]]
type Float1D = np.ndarray[tuple[int], np.dtype[np.floating[Any]]]
type Float2D = np.ndarray[tuple[int, int], np.dtype[np.floating[Any]]]

type Samples1D = np.ndarray[tuple[int], np.dtype[np.floating[Any]]]
type Samples2D = np.ndarray[tuple[int, int], np.dtype[np.floating[Any]]]
type Features1D = np.ndarray[tuple[int], np.dtype[np.floating[Any]]]
type Features2D = np.ndarray[tuple[int, int], np.dtype[np.floating[Any]]]

type Features = np.ndarray[tuple[int, int], np.dtype[np.floating[Any]]]
type TargetLabels = np.ndarray[tuple[int], np.dtype[np.integer[Any]]]
type TargetValues = np.ndarray[tuple[int], np.dtype[np.floating[Any]]]

type ClusterLabels = TargetLabels
type ProjectedFeatures = Features

type Logits1D = np.ndarray[tuple[int], np.dtype[np.floating[Any]]]
type Logits2D = np.ndarray[tuple[int, int], np.dtype[np.floating[Any]]]

type Probs1D = np.ndarray[tuple[int], np.dtype[np.floating[Any]]]
type Probs2D = np.ndarray[tuple[int, int], np.dtype[np.floating[Any]]]

type Gradient1D = np.ndarray[tuple[int], np.dtype[np.floating[Any]]]
type Gradient2D = np.ndarray[tuple[int, int], np.dtype[np.floating[Any]]]


class VerboseLevel(IntEnum):
    SILENT = 0
    INFO = auto()
    DEBUG = auto()


type NonNegativeInt = Annotated[int, "Value must be >= 0"]
type NonNegativeFloat = Annotated[float, "Value must be >= 0.0"]
type PositiveInt = Annotated[int, "Value must be > 0"]
type PositiveFloat = Annotated[float, "Value must be > 0.0"]

type MetricType = (
    Literal["manhattan", "euclidean", "minkowski", "precomputed"] | Callable
)
type RandomStateType = NonNegativeInt | np.random.Generator | None
type VerboseType = VerboseLevel | Literal[0, 1, 2]
