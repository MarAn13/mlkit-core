import numpy as np

from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import Float1D, Float2D, RandomStateType
from mlkit.utils._validation import Interval, validate_params


@validate_params(
    {
        "n_samples": [Interval(int, 1, None, "left")],
        "n_features": [Interval(int, 1, None, "left")],
        "n_informative": [Interval(int, 0, None, "left")],
        "bias": [float],
        "noise": [Interval(float, 0.0, None, "left")],
        "shuffle": [bool],
        "random_state": [RandomStateType],
    }
)
def make_regression(
    n_samples: int = 100,
    n_features: int = 100,
    *,
    n_informative: int = 10,
    bias: float = 0.0,
    noise: float = 0.0,
    shuffle: bool = True,
    random_state: RandomStateType = None,
) -> tuple[Float2D, Float1D]:
    """Generate a random regression problem.

    Args:
        n_samples: Number of samples.
        n_features: Number of features.
        n_informative: Number of informative features, i.e. the number of features used to build the linear model used to generate the output.
        bias: The bias term in the underlying linear model.
        noise: The standard deviation of the gaussian noise applied to the output.
        shuffle: Shuffle the samples and the features.
        random_state: Determines random number generation for dataset creation.

    Returns:
        - Generated features of shape `(n_samples, n_features)`.
        - Generated floating-valued scalar target of shape `(n_samples,)`.
    """
    if n_features < n_informative:
        raise ValueError("n_informative must be less than or equal to n_features")

    rng = np.random.default_rng(random_state)

    x = rng.standard_normal(size=(n_samples, n_features))

    w = np.zeros(n_features, dtype=np.float64)
    w[:n_informative] = rng.standard_normal(size=n_informative)

    # shuffle without breaking the target dependency
    if shuffle:
        feature_indices = np.arange(n_features)
        rng.shuffle(feature_indices)
        x = x[:, feature_indices]
        w = w[feature_indices]

    y = x @ w + bias

    if noise > 0.0:
        y += rng.normal(scale=noise, size=y.shape)

    # shuffle rows
    if shuffle:
        sample_indices = np.arange(n_samples)
        rng.shuffle(sample_indices)
        x = x[sample_indices]
        y = y[sample_indices]

    return x, y


@validate_params(
    {
        "n_samples": [Interval(int, 1, None, "left")],
        "n_features": [Interval(int, 5, None, "left")],
        "noise": [Interval(float, 0.0, None, "left")],
        "random_state": [RandomStateType],
    }
)
def make_friedman1(
    n_samples: int = 100,
    n_features: int = 10,
    *,
    noise: float = 0.0,
    random_state: RandomStateType = None,
) -> tuple[Float2D, Float1D]:
    """Generate the "Friedman #1" regression problem.

    Inputs `x` are independent features uniformly distributed on the interval `[0, 1]`.
    The output `y` is created according to the formula:
    ```
    y = (
        10 * sin(pi * x[:, 0] * x[:, 1])
        + 20 * (x[:, 2] - 0.5) ** 2
        + 10 * x[:, 3]
        + 5 * x[:, 4]
        + noise * N(0, 1)
    )
    ```

    Out of the `n_features` features, only 5 are actually used to compute `y`.

    Args:
        n_samples: Number of samples.
        n_features: Number of features. Should be at least 5.
        noise: The standard deviation of the gaussian noise applied to the output.
        random_state: Determines random number generation for dataset creation.

    Returns:
        - Generated features of shape `(n_samples, n_features)`.
        - Generated floating-valued scalar target of shape `(n_samples,)`.
    """
    rng = np.random.default_rng(random_state)

    x = rng.uniform(0.0, 1.0, size=(n_samples, n_features))
    y = (
        10 * np.sin(np.pi * x[:, 0] * x[:, 1])
        + 20 * (x[:, 2] - 0.5) ** 2
        + 10 * x[:, 3]
        + 5 * x[:, 4]
    )

    if noise > 0.0:
        y += rng.normal(scale=noise, size=y.shape)

    return x, y


@validate_params(
    {
        "n_samples": [Interval(int, 1, None, "left")],
        "noise": [Interval(float, 0.0, None, "left")],
        "random_state": [RandomStateType],
    }
)
def make_friedman2(
    n_samples: int = 100,
    *,
    noise: float = 0.0,
    random_state: RandomStateType = None,
) -> tuple[Float2D, Float1D]:
    """Generate the "Friedman #2" regression problem.

    Inputs `x` are 4 independent features uniformly distributed on the intervals:
    ```
    (0 <= x[:, 0] <= 100,)
    (40 * pi <= x[:, 1] <= 560 * pi,)
    (0 <= x[:, 2] <= 1,)
    1 <= x[:, 3] <= 11.0
    ```

    The output `y` is created according to the formula:
    ```
    y = (
        x[:, 0] ** 2 + (x[:, 1] * x[:, 2] - 1 / (x[:, 1] * x[:, 3])) ** 2
    ) ** 0.5 + noise * N(0, 1)
    ```

    Args:
        n_samples: Number of samples.
        noise: The standard deviation of the gaussian noise applied to the output.
        random_state: Determines random number generation for dataset creation.

    Returns:
        - Generated features of shape `(n_samples, 4)`.
        - Generated floating-valued scalar target of shape `(n_samples,)`.
    """
    rng = np.random.default_rng(random_state)

    n_features = 4
    x = np.empty((n_samples, n_features), dtype=np.float64)
    x[:, 0] = rng.uniform(0, 100, size=n_samples)
    x[:, 1] = rng.uniform(40 * np.pi, 560 * np.pi, size=n_samples)
    x[:, 2] = rng.uniform(0, 1, size=n_samples)
    x[:, 3] = rng.uniform(1, 11, size=n_samples)

    y = (
        x[:, 0] ** 2 + (x[:, 1] * x[:, 2] - safe_divide(1, x[:, 1] * x[:, 3])) ** 2
    ) ** 0.5

    if noise > 0.0:
        y += rng.normal(scale=noise, size=y.shape)

    return x, y


@validate_params(
    {
        "n_samples": [Interval(int, 1, None, "left")],
        "noise": [Interval(float, 0.0, None, "left")],
        "random_state": [RandomStateType],
    }
)
def make_friedman3(
    n_samples: int = 100,
    *,
    noise: float = 0.0,
    random_state: RandomStateType = None,
) -> tuple[Float2D, Float1D]:
    """Generate the "Friedman #3" regression problem.

    Inputs `x` are 4 independent features uniformly distributed on the intervals:
    ```
    (0 <= x[:, 0] <= 100,)
    (40 * pi <= x[:, 1] <= 560 * pi,)
    (0 <= x[:, 2] <= 1,)
    1 <= x[:, 3] <= 11.0
    ```

    The output `y` is created according to the formula:
    ```
    y = arctan((x[:, 1] * x[:, 2] - 1 / (x[:, 1] * x[:, 3])) / x[:, 0]) + noise * N(
        0, 1
    )
    ```

    Args:
        n_samples: Number of samples.
        noise: The standard deviation of the gaussian noise applied to the output.
        random_state: Determines random number generation for dataset creation.

    Returns:
        - Generated features of shape `(n_samples, 4)`.
        - Generated floating-valued scalar target of shape `(n_samples,)`.
    """
    rng = np.random.default_rng(random_state)

    n_features = 4
    x = np.empty((n_samples, n_features), dtype=np.float64)
    x[:, 0] = rng.uniform(0, 100, size=n_samples)
    x[:, 1] = rng.uniform(40 * np.pi, 560 * np.pi, size=n_samples)
    x[:, 2] = rng.uniform(0, 1, size=n_samples)
    x[:, 3] = rng.uniform(1, 11, size=n_samples)

    y = np.arctan(
        safe_divide(x[:, 1] * x[:, 2] - safe_divide(1, x[:, 1] * x[:, 3]), x[:, 0])
    )

    if noise > 0.0:
        y += rng.normal(scale=noise, size=y.shape)

    return x, y
