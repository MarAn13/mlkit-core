import matplotlib.pyplot as plt
import numpy as np

from mlkit.datasets import make_blobs, make_circles, make_moons

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
rng_seed = 42

x_blobs, y_blobs = make_blobs(
    n_samples=200,
    n_features=2,
    centers=3,
    cluster_std=0.2,
    center_box=(-1.0, 1.0),
    shuffle=True,
    random_state=rng_seed,
)
ax1.scatter(x_blobs[:, 0], x_blobs[:, 1], c=y_blobs)
ax1.set_title("make_blobs")

x_moons, y_moons = make_moons(
    n_samples=200,
    noise=0.01,
    shuffle=True,
    random_state=rng_seed,
)
ax2.scatter(x_moons[:, 0], x_moons[:, 1], c=y_moons)
ax2.set_title("make_moons")

x_circles, y_circles = make_circles(
    n_samples=200,
    n_circles=5,
    factor=np.array([0.8, 0.5, 0.8, 0.8, 0.2]),
    noise=0.01,
    shuffle=True,
    random_state=rng_seed,
)
ax3.scatter(x_circles[:, 0], x_circles[:, 1], c=y_circles)
ax3.set_title("make_circle")

plt.tight_layout()
plt.show()
