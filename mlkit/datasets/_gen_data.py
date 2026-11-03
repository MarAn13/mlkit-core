import numpy as np

from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import Float1D, Float2D, Int1D, RandomStateType
from mlkit.utils._validation import Interval, validate_params


@validate_params(
    {
        "n_samples": (Interval(int, 1, None, "left"),),
        "n_features": (Interval(int, 1, None, "left"),),
        "n_informative": (Interval(int, 0, None, "left"),),
        "n_redundant": (Interval(int, 0, None, "left"),),
        "n_repeated": (Interval(int, 0, None, "left"),),
        "n_classes": (Interval(int, 1, None, "left"),),
        "n_clusters_per_class": (Interval(int, 1, None, "left"),),
        "weights": (Float1D, None),
        "flip_y": (Interval(float, 0.0, 1.0, "both"),),
        "class_sep": (Interval(float, 0.0, None, "neither"),),
        "shift": (float, Int1D, Float1D, None),
        "scale": (Interval(float, 0.0, None, "neither"), Int1D, Float1D, None),
        "shuffle": (bool,),
        "random_state": (RandomStateType,),
    }
)
def make_classification(
    n_samples: int = 100,
    n_features: int = 20,
    *,
    n_informative: int = 2,
    n_redundant: int = 2,
    n_repeated: int = 0,
    n_classes: int = 2,
    n_clusters_per_class: int = 2,
    weights: Float1D | None = None,
    flip_y: float = 0.01,
    class_sep: float = 1.0,
    shift: float | Int1D | Float1D | None = 0.0,
    scale: float | Int1D | Float1D | None = 1.0,
    shuffle: bool = True,
    random_state: RandomStateType = None,
) -> tuple[Float2D, Int1D]:
    """Generate a random classification problem.

    Args:
        n_samples: Number of samples.
        n_features: Total number of features. These comprise `n_informative` informative features, `n_redundant` redundant features, `n_repeated` duplicated features and `n_features-n_informative-n_redundant-n_repeated` useless features drawn at random.
        n_informative: Number of informative features. Each class is composed of a number of gaussian clusters each located around the vertices of a hypercube in a subspace of dimension `n_informative`. For each cluster, informative features are drawn independently from `N(0, 1)` and then randomly linearly combined within each cluster in order to add covariance. The clusters are then placed on the vertices of the hypercube.
        n_redundant: Number of redundant features. These features are generated as random linear combinations of the informative features.
        n_repeated: Number of duplicated features, drawn randomly from the informative and the redundant features.
        n_classes: Number of classes.
        n_clusters_per_class: Number of clusters per class.
        weights: The proportions of samples assigned to each class. If `None`, then classes are balanced. If floating-valued `np.ndarray` of shape `(n_classes,)`, then the weights are normalized to sum up to 1.0.
        flip_y: The fraction of samples whose class is assigned randomly. Larger values introduce noise in the labels and make the classification task harder.
        class_sep: The factor multiplying the hypercube size. Larger values spread out the clusters/classes and make the classification task easier.
        shift: Shift features by the specified value. If `None`, then features are shifted by a random value drawn in `[-class_sep, class_sep]`. Otherwise, a scalar or `(n_features,)` shape is expected.
        scale: Multiply features by the specified value. If `None`, then features are scaled by a random value drawn in `[1, 100]`. Otherwise, a scalar or `(n_features,)` shape is expected. Note that scaling happens after shifting.
        shuffle: Shuffle the samples and the features.
        random_state: Determines random number generation for dataset creation.

    Returns:
        Generated features of shape `(n_samples, n_features)`.
        Generated contiguous integer-valued labels of shape `(n_samples,)`.
    """
    n_clusters = n_classes * n_clusters_per_class
    if n_clusters > 2**n_informative:
        raise ValueError(
            "n_classes * n_clusters_per_class must be less than or equal to 2**n_informative (hypercube vertices constraint)"
        )

    n_useless = n_features - n_informative - n_redundant - n_repeated
    if n_useless < 0:
        raise ValueError(
            "Expected (n_features - n_informative - n_redundant - n_repeated) >= 0"
        )

    rng = np.random.default_rng(random_state)

    match weights:
        case None:
            weights_ = np.full(n_classes, fill_value=1.0 / n_classes)
        case np.ndarray():
            if weights.size != n_classes or (weights < 0.0).any():
                raise ValueError(
                    "Expected non-negative numeric np.ndarray for weights of shape (n_classes,)"
                )

            # normalize
            weights_ = weights / weights.sum()

    match shift:
        case None:
            shift_ = rng.uniform(low=-class_sep, high=class_sep + 1)

        case float():
            shift_ = shift

        case np.ndarray():
            if not np.issubdtype(shift, np.number) or shift.size != n_features:
                raise ValueError(
                    "Expected numeric np.ndarray for shift with shape (n_features,)"
                )

            shift_ = shift.astype(np.float64)

    match scale:
        case None:
            scale_ = rng.uniform(low=1, high=101)

        case float():
            scale_ = scale

        case np.ndarray():
            if scale.size != n_features or (scale < 0.0).any():
                raise ValueError(
                    "Expected positive numeric np.ndarray for scale with shape (n_features,)"
                )

            scale_ = scale.astype(np.float64)

    # sample vertices from hypercube
    # to be used as cluster centers
    sampled_vertices = np.empty((0, n_informative))
    while len(sampled_vertices) < n_clusters:
        n_vert_remaining = n_clusters - len(sampled_vertices)
        sampled = rng.choice([-1, 1], size=(n_vert_remaining * 2, n_informative))
        sampled_vertices = np.unique(np.vstack([sampled_vertices, sampled]), axis=0)

    sampled_vertices = sampled_vertices[:n_clusters] * class_sep

    samples_per_class = (n_samples * weights_).astype(np.int64)

    # add remaining samples (because of floor rounding)
    n_rem_samples = n_samples - samples_per_class.sum()
    if n_rem_samples > 0:
        np.add.at(samples_per_class, rng.choice(n_classes, size=n_rem_samples), 1)

    y = np.arange(n_classes, dtype=np.int64).repeat(samples_per_class)

    # make noisy labels
    n_samples_noise = int(flip_y * n_samples)
    noise_indices = rng.choice(n_samples, size=n_samples_noise, replace=False)
    noise_labels = rng.choice(n_classes, size=n_samples_noise)
    y[noise_indices] = noise_labels

    samples_per_cluster = np.empty(n_clusters, dtype=np.int64)
    for k in range(n_classes):
        n_samples_k = samples_per_class[k]
        n_samples_k_per_cluster = n_samples_k // n_clusters_per_class
        index_k_start = k * n_clusters_per_class
        index_k_end = (k + 1) * n_clusters_per_class

        samples_per_cluster[index_k_start:index_k_end] = np.full(
            n_clusters_per_class, fill_value=n_samples_k_per_cluster, dtype=np.int64
        )

        n_samples_k_rem = n_samples_k - n_samples_k_per_cluster * n_clusters_per_class
        if n_samples_k_rem > 0:
            np.add.at(
                samples_per_cluster,
                rng.choice(n_clusters_per_class, size=n_samples_k_rem) + index_k_start,
                1,
            )

    x_informative = np.empty((0, n_informative), dtype=np.float64)
    for vertex, n_vertex_samples in zip(sampled_vertices, samples_per_cluster):
        A = rng.uniform(-1.0, 1.0, size=(n_informative, n_informative))
        cluster_cov = A.T @ A
        cluster_samples = rng.multivariate_normal(
            mean=vertex, cov=cluster_cov, size=n_vertex_samples
        )
        x_informative = np.vstack([x_informative, cluster_samples])

    x_redundant = np.empty((n_samples, n_redundant), dtype=np.float64)
    for i in range(n_redundant):
        comb_scale = rng.normal(size=n_informative)
        comb_scale_norm = safe_divide(
            comb_scale - comb_scale.min(),
            comb_scale.max() - comb_scale.min(),
            fill_val=0.0,
        )
        x_redundant[:, i] = np.mean(x_informative * comb_scale_norm, axis=1)

    x = np.concatenate([x_informative, x_redundant], axis=1)
    x_repeated = x[:, rng.choice(x.shape[1], size=n_repeated)]
    x = np.concatenate([x, x_repeated], axis=1)

    if n_useless > 0:
        x_useless = rng.normal(size=(n_samples, n_useless))
        x = np.concatenate([x, x_useless], axis=1)

    x = (x + shift_) * scale_

    if shuffle:
        indices = np.arange(n_samples)
        rng.shuffle(indices)
        x = x[indices]
        y = y[indices]

        rng.shuffle(x, axis=1)

    return x, y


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


@validate_params(
    {
        "n_samples": (Interval(int, 1, None, "left"), Int1D),
        "n_features": (Interval(int, 1, None, "left"),),
        "centers": (Interval(int, 1, None, "left"), Float2D, None),
        "cluster_std": (Interval(float, 0.0, None, "neither"), Float1D),
        "center_box": (tuple[float, float],),
        "shuffle": (bool,),
        "random_state": (RandomStateType,),
        "return_centers": (bool,),
    }
)
def make_blobs(
    n_samples: int | Int1D = 100,
    n_features: int = 2,
    *,
    centers: int | Float2D | None = None,
    cluster_std: float | Float1D = 1.0,
    center_box: tuple[float, float] = (-10.0, 10.0),
    shuffle: bool = True,
    random_state: RandomStateType = None,
    return_centers: bool = False,
) -> tuple[Float2D, Int1D] | tuple[Float2D, Int1D, Float2D]:
    """Generate isotropic Gaussian blobs for clustering.

    Args:
        n_samples: The total number of samples, or the number of samples per cluster.
            - if `int`, it is the total number of points equally divided among clusters
            - if integer-valued `np.ndarray`, each element of the sequence indicates the number of samples per cluster. Expected shape is `(n_clusters,)`
        n_features: Number of features for each sample.
        centers: The number of centers to generate, or the fixed center locations. If `n_samples` is an `int` and `centers` is `None`, 3 centers are generated. If `n_samples` is integer-value `np.ndarray`, `centers` must be either `None` or a floating-valued `np.ndarray` of length equal to the length of `n_samples`. In case of `centers` being a floating-valued `np.ndarray`, the expected shape is `(n_centers, n_features)`.
        cluster_std: The standard deviation of the clusters. Expects a float scalar, or a floating-valued `np.ndarray` of shape `(n_clusters,)`.
        center_box: The bounding box for each cluster center when centers are generated at random. Expected a floating-valued 2-element tuple with format `(min,max)`.
        shuffle: Shuffle the samples.
        random_state: Determines random number generation for dataset creation.
        return_centers: If `True`, then return the centers of each cluster.

    Returns:
        x: Generated features of shape `(n_samples, n_features)`.
        y: Generated integer labels for cluster membership of each sample of shape `(n_samples,)`.
        centers: The centers of each cluster of shape `(n_centers, n_features)`. Only returned if `return_centers=True`.
    """
    rng = np.random.default_rng(random_state)

    if center_box[0] > center_box[1]:
        raise ValueError("Expected center_box to have (min, max) format")

    match n_samples:
        case int():
            n_samples_ = n_samples
        case np.ndarray():
            if (n_samples < 0).any():
                raise ValueError("Expected positive np.ndarray for n_samples")

            n_samples_ = n_samples.sum()

    match centers:
        case None:
            if isinstance(n_samples, np.ndarray):
                n_clusters = n_samples.size
                samples_per_cluster = n_samples
            else:
                n_clusters = 3
                samples_per_cluster = np.full(
                    n_clusters, fill_value=n_samples_ // n_clusters, dtype=np.int64
                )

                samples_rem = n_samples_ - samples_per_cluster.sum()
                np.add.at(
                    samples_per_cluster, rng.choice(n_clusters, size=samples_rem), 1
                )

            centers_ = rng.uniform(*center_box, size=(n_clusters, n_features))

        case int():
            if isinstance(n_samples, np.ndarray):
                raise ValueError("Expected n_samples to be a scalar integer")

            n_clusters = centers
            samples_per_cluster = np.full(
                n_clusters, fill_value=n_samples_ // n_clusters, dtype=np.int64
            )

            samples_rem = n_samples_ - samples_per_cluster.sum()
            np.add.at(samples_per_cluster, rng.choice(n_clusters, size=samples_rem), 1)

            centers_ = rng.uniform(*center_box, size=(n_clusters, n_features))

        case np.ndarray():
            if centers.shape[1] != n_features:
                raise ValueError("Expected centers of shape (n_centers, n_features)")

            n_clusters = centers.shape[0]

            if isinstance(n_samples, np.ndarray):
                if n_samples.size != n_clusters:
                    raise ValueError(
                        "Expected n_samples and centers to have equal length"
                    )

                samples_per_cluster = n_samples
            else:
                samples_per_cluster = np.full(
                    n_clusters, fill_value=n_samples_ // n_clusters, dtype=np.int64
                )

                samples_rem = n_samples_ - samples_per_cluster.sum()
                np.add.at(
                    samples_per_cluster, rng.choice(n_clusters, size=samples_rem), 1
                )

            centers_ = centers

    match cluster_std:
        case float():
            cluster_std_ = np.full(n_clusters, fill_value=cluster_std, dtype=np.float64)
        case np.ndarray():
            if cluster_std.size != n_clusters:
                raise ValueError("Expected cluster_std of shape (n_clusters,)")

            cluster_std_ = cluster_std

    x = np.empty((n_samples_, n_features), dtype=np.float64)
    index_k = 0
    for k in range(n_clusters):
        samples_k = samples_per_cluster[k]

        x[index_k : index_k + samples_k] = rng.normal(
            loc=centers_[k],
            scale=cluster_std_[k],
            size=(samples_k, n_features),
        )
        index_k += samples_k

    y = np.arange(n_clusters, dtype=np.int64).repeat(samples_per_cluster)

    if shuffle:
        indices = np.arange(n_samples_)
        rng.shuffle(indices)
        x = x[indices]
        y = y[indices]

    if return_centers:
        return x, y, centers_

    return x, y


@validate_params(
    {
        "n_samples": (Interval(int, 1, None, "left"), Int1D),
        "n_circles": (Interval(int, 1, None, "left"),),
        "factor": (Interval(float, 0.0, 1.0, "neither"), Float1D),
        "noise": (Interval(float, 0.0, None, "neither"), None),
        "shuffle": (bool,),
        "random_state": (RandomStateType,),
    }
)
def make_circle(
    n_samples: int | Int1D = 100,
    n_circles: int = 2,
    *,
    factor: float | Float1D = 0.8,
    noise: float | None = None,
    shuffle: bool = True,
    random_state: RandomStateType = None,
) -> tuple[Float2D, Int1D]:
    """Generate multiple nested circles in 2D.

    Args:
        n_samples: The total number of samples, or the number of samples per circle.
            - if `int`, it is the total number of points generated
            - if integer-valued `np.ndarray`, each element of the sequence indicates the number of samples per circle, starting from the outermost one. Expected shape is `(n_circles,)`
        n_circles: The number of circles to generate.
        factor: Scale factor between inner and outer circle in the range `(0, 1)`.
            - if `float`, each following circle in the sequence would have `factor * radius` where `radius` is the radius of the previous circle in the sequence
            - if floating-valued `np.ndarray`, each element of the sequence indicates the radius factor of the `i`-th circle compared to the `i-1`-th one. For the first circle, the factor is against the base radius of 1.0. Expected shape is `(n_circles,)`
        noise: Standard deviation of Gaussian noise added to the data.
        shuffle: Whether to shuffle the samples.
        random_state: Determines random number generation for dataset shuffling and noise.

    Returns:
        x: Generated features of shape `(n_samples, 2)`.
        y: Generated integer labels `{0, 1}` for class membership of each sample of shape `(n_samples,)`.
    """
    rng = np.random.default_rng(random_state)

    match n_samples:
        case int():
            n_samples_ = n_samples
            samples_per_circle = np.full(
                n_circles, fill_value=n_samples // n_circles, dtype=np.int64
            )
            samples_rem = n_samples - samples_per_circle.sum()
            np.add.at(samples_per_circle, rng.choice(n_circles, size=samples_rem), 1)
        case np.ndarray():
            if n_samples.size != n_circles:
                raise ValueError("Expected n_samples length to be equal to n_circles")

            if (n_samples < 0).any():
                raise ValueError("Expected positive integer-valued np.ndarray")

            n_samples_ = n_samples.sum()
            samples_per_circle = n_samples

    match factor:
        case float():
            factor_ = np.full(n_circles, fill_value=factor, dtype=np.float64)
        case np.ndarray():
            if factor.size != n_circles:
                raise ValueError("Expected factor length to be equal to n_circles")

            if (factor < 0.0).any():
                raise ValueError(
                    "Expected floating-valued np.ndarray in range [0.0, 1.0)"
                )

            factor_ = factor

    x = np.empty((n_samples_, 2), dtype=np.float64)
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
        x += rng.normal(scale=noise, size=(n_samples_, 2))

    y = np.arange(n_circles, dtype=np.int64).repeat(samples_per_circle)

    if shuffle:
        indices = np.arange(n_samples_)
        rng.shuffle(indices)
        x = x[indices]
        y = y[indices]

    return x, y


@validate_params(
    {
        "n_samples": (Interval(int, 1, None, "left"), tuple[int, int]),
        "noise": (Interval(float, 0.0, None, "neither"), None),
        "shuffle": (bool,),
        "random_state": (RandomStateType,),
    }
)
def make_moons(
    n_samples: int | tuple[int, int] = 100,
    *,
    noise: float | None = None,
    shuffle: bool = True,
    random_state: RandomStateType = None,
):
    """Generate two interleaving half circles in 2D.

    Args:
        n_samples: The total number of samples, or the number of samples per moon.
            - if `int`, it is the total number of points generated
            - if integer-valued 2-element `tuple`, each element of the sequence indicates the number of samples per moon.
        noise: Standard deviation of Gaussian noise added to the data.
        shuffle: Whether to shuffle the samples.
        random_state: Determines random number generation for dataset shuffling and noise.

    Returns:
        x: Generated features of shape `(n_samples, 2)`.
        y: Generated integer labels `{0, 1}` for class membership of each sample of shape `(n_samples,)`.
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


@validate_params(
    {
        "n_samples": (Interval(int, 1, None, "left"),),
        "n_rings": (Interval(int, 1, None, "left"),),
        "c": (int,),
        "a": (Interval(float, 0.0, None, "left"),),
        "b": (Interval(float, 0.0, None, "neither"),),
        "noise": (Interval(float, 0.0, None, "neither"), None),
        "random_state": (RandomStateType,),
    }
)
def make_spiral(
    n_samples: int = 100,
    n_rings: int = 3,
    *,
    c: int = 1,
    a: float = 0.0,
    b: float = 1.0,
    noise: float | None = None,
    random_state: RandomStateType = None,
):
    """Generate a general spiral in 3D.

    Args:
        n_samples: The total number of samples.
        n_rings: The number of full turns the spiral completes.
        c: The spiral classification parameter determining the radius growth rate. Common variants include:
            - `1`: Archimedean spiral
            - `2`: Fermat's spiral
            - `-1`: Hyperbolic spiral
            - `-2`: Lituus spiral
        a: The starting radius of the spiral. Acts as the radius of the core inner cylinder around which the spiral wraps.
        b: The spatial scaling factor. Dictates the overall dimension of the spiral and controls the distance between spiral turnings.
        noise: Standard deviation of Gaussian noise added to the data.
        random_state: Determines random number generation for dataset creation.

    Returns:
        x: Generated spiral of shape `(n_samples, 3)`.
        theta: Polar angles (in radians) used to position each sample along the manifold. Has shape `(n_samples,)`.

    References:
        - General Archimedean spiral. (2026). In Wikipedia.
          https://en.wikipedia.org/w/index.php?title=Archimedean_spiral&oldid=1373603399#General_Archimedean_spiral
        - Polar coordinate system. (2026). In Wikipedia.
          https://en.wikipedia.org/w/index.php?title=Polar_coordinate_system&oldid=1382008000#Cylindrical_coordinates
    """
    rng = np.random.default_rng(random_state)

    theta = rng.uniform(0.0, n_rings * 2.0 * np.pi, n_samples)
    r = a + b * theta ** safe_divide(1.0, c, fill_val=0.0)

    x = np.empty((n_samples, 3), dtype=np.float64)
    x[:, 0] = r * np.cos(theta)
    x[:, 1] = r * np.sin(theta)
    x[:, 2] = rng.uniform(0.0, 1.0, size=n_samples)

    # add noise
    if noise is not None:
        x += rng.normal(scale=noise, size=x.shape)

    return x, theta


@validate_params(
    {
        "n_samples": (Interval(int, 1, None, "left"),),
        "noise": (Interval(float, 0.0, None, "neither"), None),
        "hole": (bool,),
        "random_state": (RandomStateType,),
    }
)
def make_swiss_roll(
    n_samples: int = 100,
    *,
    noise: float | None = None,
    hole: bool = False,
    random_state: RandomStateType = None,
):
    """Generate a swiss roll dataset in 3D.

    Args:
        n_samples: The total number of samples.
        noise: Standard deviation of Gaussian noise added to the data.
        hole: If `True` generates the swiss roll with hole dataset.
        random_state: Determines random number generation for dataset creation.

    Returns:
        x: Generated swiss roll of shape `(n_samples, 3)`.
        theta: Polar angles (in radians) used to position each sample along the manifold. Has shape `(n_samples,)`.
    """
    rng = np.random.default_rng(random_state)

    x, theta = make_spiral(n_samples=n_samples, noise=noise, random_state=rng)

    if not hole:
        return x, theta

    th_min, th_max = theta.min(), theta.max()
    th_span = th_max - th_min

    # ensure that the hole is started at the first half of the roll
    th_hole_start = th_min + rng.uniform(th_span * 0.2, th_span * 0.5)
    # ensure that the hole is of sufficient size
    th_hole_end = rng.uniform(
        th_hole_start + th_span * 0.2, th_hole_start + th_span * 0.4
    )

    z_min, z_max = x[:, 2].min(), x[:, 2].max()
    z_span = z_max - z_min

    # apply similar logic to the z-axis
    z_hole_start = z_min + rng.uniform(z_span * 0.2, z_span * 0.5)
    z_hole_end = rng.uniform(z_hole_start + z_span * 0.2, z_hole_start + z_span * 0.4)

    def filter_points(x_cur, theta_cur):
        mask_hole = (
            (th_hole_start <= theta_cur)
            & (theta_cur <= th_hole_end)
            & (z_hole_start <= x_cur[:, 2])
            & (x_cur[:, 2] <= z_hole_end)
        )
        return x_cur[~mask_hole], theta_cur[~mask_hole]

    x, theta = filter_points(x, theta)

    while x.shape[0] < n_samples:
        samples_rem = n_samples - x.shape[0]
        x_rem, theta_rem = make_spiral(
            n_samples=samples_rem * 2, noise=noise, random_state=rng
        )
        x_rem, theta_rem = filter_points(x_rem, theta_rem)

        if x_rem.shape[0] > 0:
            x = np.concatenate([x, x_rem], axis=0)
            theta = np.concatenate([theta, theta_rem], axis=0)

    return x[:n_samples], theta[:n_samples]


@validate_params(
    {
        "n_samples": (Interval(int, 1, None, "left"),),
        "noise": (Interval(float, 0.0, None, "neither"), None),
        "random_state": (RandomStateType,),
    }
)
def make_s_curve(
    n_samples: int = 100,
    *,
    noise: float | None = None,
    random_state: RandomStateType = None,
):
    """Generate an S curve in 3D.

    Args:
        n_samples: The total number of samples.
        noise: Standard deviation of Gaussian noise added to the data.
        random_state: Determines random number generation for dataset creation.

    Returns:
        x: Generated S curve of shape `(n_samples, 3)`.
        t: The univariate position of the sample according to the main dimension of the points in the manifold. Has shape `(n_samples,)`.

    References:
        - Polar coordinate system. (2026). In Wikipedia.
          https://en.wikipedia.org/w/index.php?title=Polar_coordinate_system&oldid=1382008000#Cylindrical_coordinates
    """
    rng = np.random.default_rng(random_state)

    t = 3 * np.pi * (rng.uniform(size=n_samples) - 0.5)

    x = np.empty(shape=(n_samples, 3), dtype=np.float64)
    x[:, 0] = np.sin(t)
    x[:, 1] = np.sign(t) * (np.cos(t) - 1.0)
    x[:, 2] = rng.uniform(0.0, 1.0, size=n_samples)

    # add noise
    if noise is not None:
        x += rng.normal(scale=noise, size=x.shape)

    t = np.squeeze(t)

    return x, t
