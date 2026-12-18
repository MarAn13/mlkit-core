import numpy as np
from numpy.typing import ArrayLike

from mlkit.utils._typing import Float2D, Int1D, RandomStateType
from mlkit.utils._validation import Interval, _validate_array, validate_params


@validate_params(
    {
        "n_samples": [Interval(int, 1, None, "left"), ArrayLike],
        "n_features": [Interval(int, 1, None, "left")],
        "centers": [Interval(int, 1, None, "left"), ArrayLike, None],
        "cluster_std": [Interval(float, 0.0, None, "neither"), ArrayLike],
        "center_box": [tuple[float, float]],
        "shuffle": [bool],
        "random_state": [RandomStateType],
        "return_centers": [bool],
    }
)
def make_blobs(
    n_samples: int | ArrayLike = 100,
    n_features: int = 2,
    *,
    centers: int | ArrayLike | None = None,
    cluster_std: float | ArrayLike = 1.0,
    center_box: tuple[float, float] = (-10.0, 10.0),
    shuffle: bool = True,
    random_state: RandomStateType = None,
    return_centers: bool = False,
) -> tuple[Float2D, Int1D] | tuple[Float2D, Int1D, Float2D]:
    """Generate isotropic Gaussian blobs for clustering.

    Args:
        n_samples: The total number of samples, or the number of samples per cluster.
            - If `int`, it is the total number of points equally divided among clusters.
            - If array-like, each element of the sequence indicates the number of samples per cluster. Expected shape is `(n_clusters,)`.
        n_features: Number of features for each sample.
        centers: The number of centers to generate, or the fixed center locations.
            - If `n_samples` is an `int` and `centers` is `None`, 3 centers are generated.
            - If `n_samples` is integer-valued array-like, `centers` must be either `None` or a floating-valued array-like of length equal to `n_samples`.
            - In case of `centers` being a floating-valued array-like, the expected shape is `(n_centers, n_features)`.
        cluster_std: The standard deviation of the clusters. Expects a floating-valued scalar, or an array-like of shape `(n_clusters,)`.
        center_box: The bounding box for each cluster center when centers are generated at random. Expected a floating-valued 2-element tuple with format `(min,max)`.
        shuffle: Shuffle the samples.
        random_state: Determines random number generation for dataset creation.
        return_centers: If `True`, then return the centers of each cluster.

    Returns:
        - x: Generated features of shape `(n_samples, n_features)`.
        - y: Generated integer labels for cluster membership of each sample of shape `(n_samples,)`.
        - centers: The centers of each cluster of shape `(n_centers, n_features)`. Only returned if `return_centers=True`.
    """
    rng = np.random.default_rng(random_state)

    if center_box[0] > center_box[1]:
        raise ValueError("Expected center_box to have (min, max) format")

    match n_samples:
        case int():
            n_samples_arr = None
            n_samples_total = n_samples
        case _:
            n_samples_arr = _validate_array(
                n_samples, ndim=1, dtype=np.int64, allow_nan=False
            )

            if (n_samples_arr < 0).any():
                raise ValueError("Expected positive np.ndarray for n_samples")

            n_samples_total = n_samples_arr.sum()

    match centers:
        case None:
            if n_samples_arr is None:
                n_clusters = 3
                samples_per_cluster = np.full(
                    n_clusters, fill_value=n_samples_total // n_clusters, dtype=np.int64
                )

                samples_rem = n_samples_total - samples_per_cluster.sum()
                np.add.at(
                    samples_per_cluster, rng.choice(n_clusters, size=samples_rem), 1
                )
            else:
                n_clusters = n_samples_arr.size
                samples_per_cluster = n_samples_arr

            centers_arr = rng.uniform(*center_box, size=(n_clusters, n_features))

        case int():
            if n_samples_arr is not None:
                raise ValueError("Expected n_samples to be an integer-valued scalar")

            n_clusters = centers
            samples_per_cluster = np.full(
                n_clusters, fill_value=n_samples_total // n_clusters, dtype=np.int64
            )

            samples_rem = n_samples_total - samples_per_cluster.sum()
            np.add.at(samples_per_cluster, rng.choice(n_clusters, size=samples_rem), 1)

            centers_arr = rng.uniform(*center_box, size=(n_clusters, n_features))

        case _:
            centers_arr = _validate_array(
                centers, ndim=2, dtype=np.float64, allow_nan=False
            )
            if centers_arr.shape[1] != n_features:
                raise ValueError("Expected centers of shape (n_centers, n_features)")

            n_clusters = centers_arr.shape[0]

            if n_samples_arr is not None:
                if n_samples_arr.size != n_clusters:
                    raise ValueError(
                        "Expected n_samples and centers to have equal length"
                    )

                samples_per_cluster = n_samples_arr
            else:
                samples_per_cluster = np.full(
                    n_clusters, fill_value=n_samples_total // n_clusters, dtype=np.int64
                )

                samples_rem = n_samples_total - samples_per_cluster.sum()
                np.add.at(
                    samples_per_cluster, rng.choice(n_clusters, size=samples_rem), 1
                )

    match cluster_std:
        case float():
            cluster_std_ = np.full(n_clusters, fill_value=cluster_std, dtype=np.float64)
        case _:
            cluster_std_ = _validate_array(
                cluster_std, ndim=1, dtype=np.float64, allow_nan=False
            )

            if cluster_std_.size != n_clusters:
                raise ValueError("Expected cluster_std of shape (n_clusters,)")

    x = np.empty((n_samples_total, n_features), dtype=np.float64)
    index_k = 0
    for k in range(n_clusters):
        samples_k = samples_per_cluster[k]

        x[index_k : index_k + samples_k] = rng.normal(
            loc=centers_arr[k],
            scale=cluster_std_[k],
            size=(samples_k, n_features),
        )
        index_k += samples_k

    y = np.arange(n_clusters, dtype=np.int64).repeat(samples_per_cluster)

    if shuffle:
        indices = np.arange(n_samples_total)
        rng.shuffle(indices)
        x = x[indices]
        y = y[indices]

    if return_centers:
        return x, y, centers_arr

    return x, y


@validate_params(
    {
        "n_samples": [Interval(int, 1, None, "left"), ArrayLike],
        "n_circles": [Interval(int, 1, None, "left")],
        "factor": [Interval(float, 0.0, 1.0, "neither"), ArrayLike],
        "noise": [Interval(float, 0.0, None, "neither"), None],
        "shuffle": [bool],
        "random_state": [RandomStateType],
    }
)
def make_circles(
    n_samples: int | ArrayLike = 100,
    n_circles: int = 2,
    *,
    factor: float | ArrayLike = 0.8,
    noise: float | None = None,
    shuffle: bool = True,
    random_state: RandomStateType = None,
) -> tuple[Float2D, Int1D]:
    """Generate multiple nested circles in 2D.

    Args:
        n_samples: The total number of samples, or the number of samples per circle.
            - If `int`, it is the total number of points generated.
            - If array-like, each element of the sequence indicates the number of samples per circle, starting from the outermost one. Expected shape is `(n_circles,)`.
        n_circles: The number of circles to generate.
        factor: Scale factor between inner and outer circle in the range `(0, 1)`.
            - If `float`, each following circle in the sequence would have `factor * radius` where `radius` is the radius of the previous circle in the sequence.
            - If array-like, each element of the sequence indicates the radius factor of the `i`-th circle compared to the `i-1`-th one. For the first circle, the factor is against the base radius of 1.0. Expected shape is `(n_circles,)`.
        noise: Standard deviation of Gaussian noise added to the data.
        shuffle: Whether to shuffle the samples.
        random_state: Determines random number generation for dataset shuffling and noise.

    Returns:
        - x: Generated features of shape `(n_samples, 2)`.
        - y: Generated integer labels for class membership of each sample of shape `(n_samples,)`.
    """
    rng = np.random.default_rng(random_state)

    match n_samples:
        case int():
            n_samples_arr = None
            n_samples_total = n_samples

            samples_per_circle = np.full(
                n_circles, fill_value=n_samples_total // n_circles, dtype=np.int64
            )
            samples_rem = n_samples_total - samples_per_circle.sum()
            np.add.at(samples_per_circle, rng.choice(n_circles, size=samples_rem), 1)
        case _:
            n_samples_arr = _validate_array(
                n_samples, ndim=1, dtype=np.int64, allow_nan=False
            )
            n_samples_total = n_samples_arr.sum()

            if n_samples_arr.size != n_circles:
                raise ValueError("Expected n_samples length to be equal to n_circles")

            if (n_samples_arr <= 0).any():
                raise ValueError("Expected positive integer-valued np.ndarray")

            samples_per_circle = n_samples_arr

    match factor:
        case float():
            factor_ = np.full(n_circles, fill_value=factor, dtype=np.float64)
        case _:
            factor_ = _validate_array(factor, ndim=1, dtype=np.float64, allow_nan=False)

            if factor_.size != n_circles:
                raise ValueError("Expected factor length to be equal to n_circles")

            if (factor_ < 0.0).any():
                raise ValueError(
                    "Expected floating-valued np.ndarray in range (0.0, 1.0)"
                )

    x = np.empty((n_samples_total, 2), dtype=np.float64)
    cur_radius = 1.0
    index_i = 0
    for i in range(n_circles):
        cur_radius *= factor_[i]
        samples_i = samples_per_circle[i]
        index_end = index_i + samples_i

        angles = np.linspace(0.0, 2.0 * np.pi, samples_i, endpoint=False)
        x[index_i:index_end, 0] = cur_radius * np.cos(angles)
        x[index_i:index_end, 1] = cur_radius * np.sin(angles)

        index_i += samples_i

    # add noise
    if noise is not None:
        x += rng.normal(scale=noise, size=(n_samples_total, 2))

    y = np.arange(n_circles, dtype=np.int64).repeat(samples_per_circle)

    if shuffle:
        indices = np.arange(n_samples_total)
        rng.shuffle(indices)
        x = x[indices]
        y = y[indices]

    return x, y


@validate_params(
    {
        "n_samples": [Interval(int, 1, None, "left"), tuple[int, int]],
        "noise": [Interval(float, 0.0, None, "neither"), None],
        "shuffle": [bool],
        "random_state": [RandomStateType],
    }
)
def make_moons(
    n_samples: int | tuple[int, int] = 100,
    *,
    noise: float | None = None,
    shuffle: bool = True,
    random_state: RandomStateType = None,
) -> tuple[Float2D, Int1D]:
    """Generate two interleaving half circles in 2D.

    Args:
        n_samples: The total number of samples, or the number of samples per moon.
            - If `int`, it is the total number of points generated.
            - If integer-valued 2-element `tuple`, each element of the sequence indicates the number of samples per moon.
        noise: Standard deviation of Gaussian noise added to the data.
        shuffle: Whether to shuffle the samples.
        random_state: Determines random number generation for dataset shuffling and noise.

    Returns:
        - x: Generated features of shape `(n_samples, 2)`.
        - y: Generated integer labels `{0, 1}` for class membership of each sample of shape `(n_samples,)`.
    """
    rng = np.random.default_rng(random_state)
    n_moons = 2

    match n_samples:
        case int():
            n_samples_ = n_samples
            samples_per_moon = np.full(
                n_moons, fill_value=n_samples // n_moons, dtype=np.int64
            )
            samples_rem = n_samples - samples_per_moon.sum()
            np.add.at(samples_per_moon, rng.choice(n_moons, size=samples_rem), 1)
        case tuple():
            if (np.array(n_samples) < 0).any():
                raise ValueError("Expected positive integer-valued tuple")

            samples_per_moon = np.array(n_samples, dtype=np.int64)
            n_samples_ = samples_per_moon.sum()

    x = np.empty((n_samples_, 2), dtype=np.float64)
    radius = 1.0
    cur_angle = 0.0
    index_i = 0
    for i in range(n_moons):
        samples_i = samples_per_moon[i]
        index_end = index_i + samples_i
        shift_factor = 1 - 2 * i

        angles = np.linspace(cur_angle, cur_angle + np.pi, samples_i, endpoint=False)
        x[index_i:index_end, 0] = radius * np.cos(angles) - 0.5 * shift_factor
        x[index_i:index_end, 1] = radius * np.sin(angles) - 0.25 * shift_factor

        cur_angle += np.pi
        index_i += samples_i

    # add noise
    if noise is not None:
        x += rng.normal(scale=noise, size=(n_samples_, 2))

    y = np.arange(n_moons, dtype=np.int64).repeat(samples_per_moon)

    if shuffle:
        indices = np.arange(n_samples_)
        rng.shuffle(indices)
        x = x[indices]
        y = y[indices]

    return x, y
