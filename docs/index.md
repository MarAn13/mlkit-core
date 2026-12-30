# mlkit

`mlkit` is a lightweight, modular machine learning framework built from scratch in Python 3.14+ and NumPy 2.5+. Following an estimator API inspired by `scikit-learn`, it implements classic algorithms from Andrew Ng's CS229 course and beyond.

!!! warning "Educational & Research Use Only"
    `mlkit` is designed for learning, experimentation, and transparent algorithm study - **not** for large-scale production workloads. Its internals rely on pure Python, NumPy, and selective Numba JIT acceleration rather than low-level C++/Rust backends, so training and inference will not scale to massive datasets like production libraries.

## Installation

### From package distribution

=== ":simple-python: pip"

    ```bash
    pip install mlkit-core
    ```

=== ":material-shimmer: Pixi"

    ```bash
    pixi add --pypi mlkit-core
    ```

### From source

Clone the repository and set up the development environment with [Pixi](https://pixi.sh):

```bash
git clone https://github.com/MarAn13/mlkit-core.git
cd mlkit-core
pixi install
```

## Quickstart

`mlkit` estimators follow the `scikit-learn` API loosely. The workflow is similar, though exact parameters, functions, or classes may differ.

```python
import numpy as np

from mlkit.linear_model import LinearRegression
from mlkit.metrics import regression_report
from mlkit.preprocessing import StandardScaler

x = [[1.0], [2.0], [3.0], [4.0]]
y = [2.5, 5.0, 7.5, 10.0]

rng = np.random.default_rng(42)
noise_scale = 0.02

scaler = StandardScaler()

x = x + rng.normal(scale=noise_scale, size=(len(x), 1))
x_scale = scaler.fit_transform(x)

model = LinearRegression(C=1.5).fit(x_scale, y)

x_test = [[5.0], [6.0]]
y_test = [12.5, 15.0]

x_test = x_test + rng.normal(scale=noise_scale, size=(len(x_test), 1))
x_test_scale = scaler.transform(x_test)

print(regression_report(y_test, model.predict(x_test_scale)))
```

```text { .no-copy .no-select title="Output" }
       MAE       MSE      RMSE      MAPE        R2   support

      0.15      0.02      0.15      0.01      0.99         2
```