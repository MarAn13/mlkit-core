import matplotlib.pyplot as plt

from mlkit.datasets import make_spiral

n_rings = [1, 5, 10]

fig = plt.figure(figsize=(18, 6))
for i in range(3):
    x, theta = make_spiral(
        n_samples=4000,
        n_rings=n_rings[i],
        c=1,
        a=0.0,
        b=1.0,
        noise=None,
        random_state=42,
    )

    ax = fig.add_subplot(131 + i, projection="3d")
    ax.scatter(x[:, 0], x[:, 1], x[:, 2], c=theta)
    ax.view_init(elev=90, azim=0)

plt.tight_layout()
plt.show()
