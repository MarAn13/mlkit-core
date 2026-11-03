import matplotlib.pyplot as plt

from mlkit.datasets import make_swiss_roll

fig = plt.figure(figsize=(12, 8))

x, theta = make_swiss_roll(
    n_samples=6000,
    noise=None,
    hole=True,
    random_state=46,
)

ax1 = fig.add_subplot(211, projection="3d")
ax1.scatter(x[:, 0], x[:, 1], x[:, 2], c=theta)
ax1.set_xlabel("X")
ax1.set_ylabel("Y")
ax1.set_zlabel("Z")
ax1.view_init(elev=20, azim=-320)

ax2 = fig.add_subplot(212)
ax2.scatter(theta, x[:, 2], c=theta)

plt.tight_layout()
plt.show()
