import numpy as np

from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import Float1D, Float2D, RandomStateType
from mlkit.utils._validation import Interval, validate_params


@validate_params(
    {
        "n_samples": [Interval(int, 1, None, "left")],
        "n_rings": [Interval(int, 1, None, "left")],
        "c": [int],
        "a": [Interval(float, 0.0, None, "left")],
        "b": [Interval(float, 0.0, None, "neither")],
        "noise": [Interval(float, 0.0, None, "neither"), None],
        "random_state": [RandomStateType],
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
) -> tuple[Float2D, Float1D]:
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
        - x: Generated spiral of shape `(n_samples, 3)`.
        - theta: Polar angles (in radians) used to position each sample along the manifold. Has shape `(n_samples,)`.

    References:
        - General Archimedean spiral. (2026). In Wikipedia.
          [Wikipedia](https://en.wikipedia.org/w/index.php?title=Archimedean_spiral&oldid=1373603399#General_Archimedean_spiral)
        - Polar coordinate system. (2026). In Wikipedia.
          [Wikipedia](https://en.wikipedia.org/w/index.php?title=Polar_coordinate_system&oldid=1382008000#Cylindrical_coordinates)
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
        "n_samples": [Interval(int, 1, None, "left")],
        "noise": [Interval(float, 0.0, None, "neither"), None],
        "hole": [bool],
        "random_state": [RandomStateType],
    }
)
def make_swiss_roll(
    n_samples: int = 100,
    *,
    noise: float | None = None,
    hole: bool = False,
    random_state: RandomStateType = None,
) -> tuple[Float2D, Float1D]:
    """Generate a swiss roll dataset in 3D.

    Args:
        n_samples: The total number of samples.
        noise: Standard deviation of Gaussian noise added to the data.
        hole: If `True` generates the swiss roll with hole dataset.
        random_state: Determines random number generation for dataset creation.

    Returns:
        - x: Generated swiss roll of shape `(n_samples, 3)`.
        - theta: Polar angles (in radians) used to position each sample along the manifold. Has shape `(n_samples,)`.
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
        "n_samples": [Interval(int, 1, None, "left")],
        "noise": [Interval(float, 0.0, None, "neither"), None],
        "random_state": [RandomStateType],
    }
)
def make_s_curve(
    n_samples: int = 100,
    *,
    noise: float | None = None,
    random_state: RandomStateType = None,
) -> tuple[Float2D, Float1D]:
    """Generate an S curve in 3D.

    Args:
        n_samples: The total number of samples.
        noise: Standard deviation of Gaussian noise added to the data.
        random_state: Determines random number generation for dataset creation.

    Returns:
        - x: Generated S curve of shape `(n_samples, 3)`.
        - t: The univariate position of the sample according to the main dimension of the points in the manifold. Has shape `(n_samples,)`.

    References:
        - Polar coordinate system. (2026). In Wikipedia.
          [Wikipedia](https://en.wikipedia.org/w/index.php?title=Polar_coordinate_system&oldid=1382008000#Cylindrical_coordinates)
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

    return x, t
