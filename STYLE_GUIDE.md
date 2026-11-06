# Code and Documentation Style Guide

This guide outlines the architectural design, coding standards, and documentation requirements for contributing to this framework.

---

## API design

All custom estimators must integrate seamlessly into pipelines. Meaning inheriting from either the `BaseClassifier`, `BaseRegressor`, `BaseClusterer`, `BaseProjection`. Extension mixins are provided in the `mlkit/base.py` submodule.

- Estimator state flag: By default, the `_is_fitted` flag is used to track the estimator's training state. If the `fit` method is redefined manually in a subclass, `self._is_fitted` must be set to `True` at the very end of the `fit()` method.

### Attribute naming convention

- Public parameters: Stored exactly as passed in `__init__` (e.g. `self.alpha`).
- Estimated attributes: Attributes computed during `fit()` must end with a single trailing underscore (e.g. `self.classes_`).
- Private attributes: Internal states not meant for the end-user must start with a single leading underscore (e.g. `self._rng`).

### `__init__` rules

- No logic: The `__init__` method must only accept parameters and assign them directly to `self`. Never validate, transform, or modify inputs inside `__init__`.

### Type hints

- Known class attributes: All estimated class/instance attributes must be pre-defined as class attributes (e.g. `n_classes_: int`).
- Function/method description: All functions/methods must provide type hints to the parameters and return signatures.

---

## Docstring standard

Every public class, method, and standalone function must be documented thoroughly so it can be parsed by automated documentation builders. 

We use the **Google documentation style** and adhere to the DRY (Don't Repeat Yourself) principle to never duplicate explicit Python types in the docstring text if they are already present in the code's type hints. Instead, focus on semantic behavior and tensor shapes.

- Backticks: Wrap shapes, variables, values, method mentions with the backticks (e.g. \`fit\`).
- Period (`.`) usage: Place a period at the end of each sentence, except for single-line bulleted items.
- Math: Wrap short math expressions with backticks and long ones with Latex blocks `$$`.

### Code & Documentation blueprint

```python
from numpy.typing import ArrayLike

from mlkit.base import BaseRegressor
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval


class CustomLinearModel(BaseRegressor):
    """Custom linear model implementation.

    Longer description detailing the mathematical implementation or specific algorithmic nuances goes here.

    Args:
        eta: The learning rate.
        fit_intercept: Whether to fit the intercept or not.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        intercept_: The coefficient that controls the intercept with the y-axis. Is a scalar.
        theta_: The coefficients that control the scaling in each feature dimension. Has shape (n_features,).
    """

    _parameter_constraints = {
        "eta": [Interval(float, 0.0, None, "neither")],
        "fit_intercept": [bool],
        "random_state": [RandomStateType],
        "verbose": [VerboseType],
    }

    intercept_: float
    theta_: Float1D

    def __init__(
        self,
        eta: float,
        fit_intercept: bool = True,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        self.eta = eta
        self.fit_intercept = fit_intercept
        self.random_state = random_state
        self.verbose = verbose

    def predict_with_variance(self, x: ArrayLike) -> tuple[Float1D, Float1D]:
        """Predict regression target and return the prediction variance for each sample.

        Args:
            x: Features of shape (n_samples, n_features).

        Returns:
            Predicted target values of shape (n_samples,).
            Estimated prediction variance of shape (n_samples,).
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._predict_with_variance(x_arr)

    def _predict_with_variance(self, x: Float2D) -> tuple[Float1D, Float1D]: ...
```

---

## Validation

Never trust raw inputs inside public operational routines. All public methods must validate their inputs and parameters at the very beginning of their execution.

### Input validation

- Public methods: Use framework validation utilities (e.g. `_check_array`, `_check_x_y` or internal `self._validate_data`) at the absolute beginning of `fit`, `predict`, `transform`, and similar operational methods.
- State check: Always invoke `self._check_is_fitted()` at the start of any method that requires a pre-trained estimator (such as `predict` or `transform`).

### Parameters validation

We use automatic parameter validation via constraints and decorators to catch configuration errors early.

- Class parameters: Define a `_parameter_constraints` dictionary as a class attribute. Apply the default `@_fit_context` decorator **only** to the `fit` method to trigger this validation automatically.
- Method-specific parameters: For public methods that accept configuration arguments other than raw data inputs (i.e. parameters distinct from `x` and `y`), pass explicit constraint directly to the `@validate_params`.

```python
# example of method-specific parameter validation
@validate_params({"precision": [Interval(float, 0.0, None, "neither")]})
def predict_with_precision(self, x: ArrayLike, precision: float = 0.01):
    self._check_is_fitted()
    x_arr, _, _ = self._validate_data(x)
    ...
```

---

## Automation & Tooling

To minimize code-review friction, the following tools are encouraged for usage:

1. **Linting & Formatting:** We use `ruff` as the main linting and code formatting tool.