import matplotlib.pyplot as plt

from mlkit.datasets import make_regression

x, y = make_regression(
    n_samples=200,
    n_features=1,
    n_informative=1,
    bias=0.0,
    noise=0.2,
    shuffle=False,
    random_state=42,
)
plt.scatter(x, y)

plt.tight_layout()
plt.show()
