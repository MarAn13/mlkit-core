import numpy as np

from mlkit.utils._typing import Float1D, Float2D, RandomStateType
from mlkit.utils._validation import Interval, validate_params


@validate_params(
    {
        "n_samples": (Interval(int, 1, None, "left"),),
        "n_features": (Interval(int, 1, None, "left"),),
        "n_informative": (Interval(int, 0, None, "left"),),
        "bias": (float,),
        "noise": (Interval(float, 0.0, None, "left"),),
        "shuffle": (bool,),
        "random_state": (RandomStateType,),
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
        Generated features of shape `(n_samples, n_features)`.
        Generated floating-valued scalar target.
    """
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
