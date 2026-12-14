# Code and Documentation Style Guide

This guide outlines the architectural design, coding standards, and documentation requirements for contributing to `mlkit`.

---

## API design

All custom estimators must integrate seamlessly by inheriting from composed base estimators (e.g. `BaseClassifier`) or `BaseEstimator` itself when it's not possible. Extension mixins (e.g. `TransformerMixin`) are provided in `mlkit/base.py`.

- **Estimator state flag:** By default, `_is_fitted` tracks the estimator's training state. If `fit` is overridden manually in a subclass, `self._is_fitted = True` must be set at the very end of `fit()`.
- **Method return conventions:** `fit()` must always return `self` (`-> typing.Self`).

### Attribute naming convention

- **Public parameters:** Stored on `self` with the exact same name as passed in `__init__` (e.g. `self.alpha`).
- **Estimated attributes:** Attributes computed during `fit()` must end with a single trailing underscore (e.g. `self.classes_`, `self.theta_`).
- **Private attributes:** Internal states not meant for the end-user must start with a single leading underscore (e.g. `self._rng`).

### `__init__` rules

- **No logic:** `__init__` must only call `super().__init__()`, accept parameters with default values, and assign them directly to `self`. Never validate, transform, or modify inputs inside `__init__`.

### Type hints

- **Known class attributes:** All estimated attributes must be pre-declared as class annotations (e.g. `n_classes_: int`).
- **Complete signatures:** Every function and method must annotate all parameters and its return type.

---

## Docstring standard

Every public class, method, and standalone function must be documented so it can be parsed cleanly by **Zensical**.

We follow the **Google docstring style** and adhere to the DRY (Don't Repeat Yourself) principle: **never duplicate Python types in docstring prose** when they are already present in the function signature. Instead, focus on semantic behavior, edge cases, and array shapes.

- **Backticks:** Wrap all array shapes, parameter names, variable names, literal values, and method references in single backticks (e.g. `` `(n_samples, n_features)` ``, `` `None` ``, `` `fit` ``).
- **Sentence punctuation:** End every description in summaries, `Args:`, `Returns:`, and `Attributes:` with a period (`.`). For nested bullet lists, if any bullet contains a complete sentence (has a verb) or multiple sentences, end all bullets in that list with a period; omit periods only if every bullet is a short noun-phrase label.
- **Math formatting:** Use single dollar signs (`$ ... $`) for inline LaTeX math and double dollar signs (`$$ ... $$`) for standalone display equations so MathJax renders them cleanly in Zensical.
- **`Returns:` formatting:**
    - **Single values:** Describe the returned object and its shape in one concise sentence ending with a period (e.g. ``Predicted class labels of shape `(n_samples,)`.``).
    - **Tuples:** List each unpacked element as a bullet point with its name in backticks, meaning, and shape (e.g. ``- `y_pred`: Predicted target values of shape `(n_samples,)`.``).
- **Line wrapping:** Keep code at 88 characters. Wrap long docstring prose on demand.
- **Raw docstrings:** Use raw triple-quoted strings (`r"""`) whenever a docstring contains LaTeX or backslashes.

### Code & Documentation blueprint

```python
from typing import Self

from numpy.typing import ArrayLike

from mlkit.base import BaseRegressor
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, validate_params


class CustomLinearModel(BaseRegressor):
    r"""Custom linear model implementation.

    Longer description detailing the mathematical formulation or algorithmic nuances 
    goes here. For example, minimizes the objective:

    $$
    L(\theta) = \frac{1}{2n} \lVert x\theta - y \rVert_2^2
    $$

    Args:
        eta: Learning rate for gradient updates.
        fit_intercept: Whether to calculate the intercept for this model.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level during training.

    Attributes:
        intercept_: Bias term representing the y-axis intercept.
        theta_: Learned feature weights of shape `(n_features,)`.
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
        eta: float = 0.01,
        fit_intercept: bool = True,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__()
        self.eta = eta
        self.fit_intercept = fit_intercept
        self.random_state = random_state
        self.verbose = verbose

    def _fit(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None: ...

    def _predict(self, x: Float2D) -> Float1D: ...

    def predict_with_variance(self, x: ArrayLike) -> tuple[Float1D, Float1D]:
        """Predict target values and estimate prediction variance for `x`.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.

        Returns:
            - `y_pred`: Predicted target values of shape `(n_samples,)`.
            - `y_var`: Estimated prediction variances of shape `(n_samples,)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)
        return self._predict_with_variance(x_arr)

    def _predict_with_variance(self, x: Float2D) -> tuple[Float1D, Float1D]: ...
```

---

## Validation

Never trust raw inputs inside public operational methods. All public methods must validate state, parameters, and input arrays at the very beginning of execution.

### Input & State Validation

- **State check:** Always invoke `self._check_is_fitted()` at the start of any method that requires a trained estimator (e.g. `predict`).
- **Array validation:** Use `self._validate_data(...)` (or framework utilities like `_validate_array`, `_check_class_labels`, `_check_sample_weight`, etc.) immediately after the state check. Set `reset=True` only inside `fit()`.

### Parameter Validation

We use declarative constraint dictionaries and decorators to catch invalid hyperparameters early:

- **Class hyperparameters:** Define `_parameter_constraints` as a class attribute and decorate `fit` with `@_fit_context` to trigger automatic validation.
- **Function-specific parameters:** For public methods or independent functions accepting configuration arguments beyond raw data arrays (`x`, `y`, `sample_weight`), validate them with `@validate_params`.

```python
@validate_params({"precision": [Interval(float, 0.0, None, "neither")]})
def predict_with_precision(
    self, x: ArrayLike, precision: float = 0.01
) -> Float1D:
    """Predict target values rounded to the specified `precision`.

    Args:
        x: Feature matrix of shape `(n_samples, n_features)`.
        precision: Positive rounding step size.

    Returns:
        Quantized target predictions of shape `(n_samples,)`.
    """
    self._check_is_fitted()
    x_arr, _, _ = self._validate_data(x, copy_x=False)
    ...
```

---

## Automation & Tooling

All environment, testing, and documentation tasks are managed through **Pixi** (`pyproject.toml`):

1. **Linting & Formatting (`ruff`):**
   
    - Enforces an 88-character line limit on Python code and formats embedded doctest blocks.
    - Enforces Google-style docstring structure, while ignoring `E501` on prose so Markdown tables, URLs, and LaTeX blocks remain intact.
    - Run `ruff` (or rely on Ruff in VS Code) to format according to the style guide.

2. **Static Type Checking (`pyright`):**
   
    - Run `pyright` (or rely on Pylance in VS Code) to verify strict attribute and signature annotations across `mlkit`.

3. **Testing (`pytest`):**
    - Run `pixi run test-pytest` to execute `pytest` suites.
    - Run `pixi run test-ruff` to execute Ruff lint and format checks.
    - Run `pixi run test` to execute all the checks relevant before committing.

4. **Documentation (`zensical`):**
    - Run `pixi run docs-serve` to preview live API documentation locally.
    - Run `pixi run docs-build` to verify a strict, warning-free build.