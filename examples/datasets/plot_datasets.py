# %% [markdown]
# # Synthetic Datasets
#
# Generate and visualize synthetic datasets for classification, clustering, regression, and 3D manifold learning using `mlkit.datasets`.

# %%
import matplotlib.pyplot as plt

from mlkit.datasets import (
    make_blobs,
    make_circles,
    make_classification,
    make_moons,
    make_regression,
    make_s_curve,
    make_spiral,
    make_swiss_roll,
)

# %% [markdown]
# ## Classification
#
# Generate a noisy binary classification problem with informative features and controllable class separation using [`make_classification`][mlkit.datasets.make_classification].

# %%
x, y = make_classification(
    n_samples=200,
    n_features=2,
    n_informative=2,
    n_repeated=0,
    n_redundant=0,
    n_classes=2,
    n_clusters_per_class=1,
    weights=[0.5, 0.5],
    flip_y=0.1,
    class_sep=1.0,
    shuffle=False,
    random_state=42,
)

fig, ax = plt.subplots()
ax.scatter(x[:, 0], x[:, 1], c=y)
ax.set_title("make_classification")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Clustering
#
# Compare isotropic Gaussian clusters ([`make_blobs`][mlkit.datasets.make_blobs]),
# interleaving half-circles ([`make_moons`][mlkit.datasets.make_moons]), and
# concentric rings ([`make_circles`][mlkit.datasets.make_circles]).

# %%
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
    factor=[0.8, 0.5, 0.8, 0.8, 0.2],
    noise=0.01,
    shuffle=True,
    random_state=rng_seed,
)
ax3.scatter(x_circles[:, 0], x_circles[:, 1], c=y_circles)
ax3.set_title("make_circles")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Regression
#
# Generate a 1D linear regression target with additive Gaussian noise using
# [`make_regression`][mlkit.datasets.make_regression].

# %%
x, y = make_regression(
    n_samples=200,
    n_features=1,
    n_informative=1,
    bias=0.0,
    noise=0.2,
    shuffle=False,
    random_state=42,
)

fig, ax = plt.subplots()
ax.scatter(x, y)
ax.set_title("make_regression")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3D Manifolds
#
# Non-linear 3D surfaces parameterized by a 1D or 2D coordinate,
# useful for benchmarking manifold learning and dimensionality reduction.
#
# ### S-Curve
#
# Sample points along a 3D S-shaped sheet colored by their univariate position
# along the curve using [`make_s_curve`][mlkit.datasets.make_s_curve].

# %%
x, t = make_s_curve(
    n_samples=4000,
    noise=None,
    random_state=42,
)

fig = plt.figure(figsize=(18, 6))
ax = fig.add_subplot(projection="3d")
ax.scatter(x[:, 0], x[:, 1], x[:, 2], c=t)
ax.set_title("make_s_curve")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### Spiral
#
# Vary `n_rings` in [`make_spiral`][mlkit.datasets.make_spiral] to control the
# number of turns around the central axis.

# %%
n_rings = [1, 5, 10]

fig = plt.figure(figsize=(18, 6))
for i, rings in enumerate(n_rings):
    x, theta = make_spiral(
        n_samples=4000,
        n_rings=rings,
        c=1,
        a=0.0,
        b=1.0,
        noise=None,
        random_state=42,
    )

    ax = fig.add_subplot(131 + i, projection="3d")
    ax.scatter(x[:, 0], x[:, 1], x[:, 2], c=theta)
    ax.set_title(f"n_rings={rings}")
    ax.view_init(elev=90, azim=0)

plt.tight_layout()
plt.show()

# %% [markdown]
# ### Swiss Roll
#
# Generate a rolled 2D plane with a rectangular hole (`hole=True`) using
# [`make_swiss_roll`][mlkit.datasets.make_swiss_roll], shown in 3D space (top)
# and unrolled intrinsic coordinates (bottom).

# %%
fig = plt.figure(figsize=(12, 8))

x, theta = make_swiss_roll(
    n_samples=6000,
    noise=None,
    hole=True,
    random_state=46,
)

ax1 = fig.add_subplot(211, projection="3d")
ax1.scatter(x[:, 0], x[:, 1], x[:, 2], c=theta)
ax1.set_title("make_swiss_roll (3D)")
ax1.set_xlabel("X")
ax1.set_ylabel("Y")
ax1.set_zlabel("Z")
ax1.view_init(elev=20, azim=-320)

ax2 = fig.add_subplot(212)
ax2.scatter(theta, x[:, 2], c=theta)
ax2.set_title("Unrolled Coordinates")
ax2.set_xlabel("theta")
ax2.set_ylabel("Z")

plt.tight_layout()
plt.show()
