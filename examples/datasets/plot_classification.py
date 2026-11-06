import matplotlib.pyplot as plt
import numpy as np
from mlkit.datasets._gen_data import make_classification

x, y = make_classification(
    n_samples=200,
    n_features=2,
    n_informative=2,
    n_repeated=0,
    n_redundant=0,
    n_classes=2,
    n_clusters_per_class=1,
    weights=np.array([0.5, 0.5]),
    flip_y=0.1,
    class_sep=1.0,
    shuffle=False,
    random_state=42,
)
plt.scatter(x[:, 0], x[:, 1], c=y)

plt.tight_layout()
plt.show()
