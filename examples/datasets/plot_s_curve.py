import matplotlib.pyplot as plt

from mlkit.datasets import make_s_curve

x, t = make_s_curve(
    n_samples=4000,
    noise=None,
    random_state=42,
)

fig = plt.figure(figsize=(18, 6))
ax = fig.add_subplot(projection="3d")
ax.scatter(x[:, 0], x[:, 1], x[:, 2], c=t)

plt.tight_layout()
plt.show()
