# Style Guide

This guide defines the patterns, standards and requirements for contributing to `mlkit`.

## Architectural Design

Custom estimators must integrate seamlessly into the `mlkit` ecosystem by inheriting from composed base estimators (`BaseClassifier`, `BaseRegressor`, etc.) or `BaseEstimator` when custom logic doesn't fit standard task constraints.

- **Base abstractions:** Protocols, composed estimators and mixins are provided in `mlkit/base.py`.
- **Utilities:** Helper functions (logging, validation, loss, processing, type aliases) are provided in `mlkit.utils`.

### Lifecycle

- **`__init__` purity:** `__init__` must not perform data validation or computation. It may only assign passed parameters to instance attributes or forward them via inheritance mechanisms.
- **Fitted state:** All fitted estimators must expose a boolean fitted state. If `fit` is overridden manually, set `self._is_fitted = True` as the final step. 
- **Interface-Helper pipeline:** Public methods act strictly as guards. Must check fitted state, validate inputs, and delegate computation to a private helper (commonly named with a leading underscore).

### Logging

Trace pipeline execution strictly inside `mlkit`.

- `@log_estimator_scope`: Wrap methods belonging to `BaseEstimator` subclasses.
- `ScopeLogger`: Use as a decorator or context manager inside standalone functions.

### Validation

Never trust raw inputs passed to public interfaces. Validate estimator state, parameters, and input data at the very beginning of execution.

#### State & Parameters

- `self._check_is_fitted()`: Invoke trained state check at the start of any method that requires a trained estimator.
- `@_fit_context`: Wrap around `fit` in `BaseEstimator` subclasses to validate `__init__` arguments against the required `_parameter_constraints` class dictionary. Imported from `mlkit.base`.
- `@validate_params(...)`: Wrap standalone functions to enforce parameter constraints.

#### Input

- `self._validate_data(...)`: High-level validator for `x`, `y` and `sample_weight` tailored to standard tasks (classification, regression, clustering, projection).
- `_validate_array(...)`: High-level interface for numeric array-like validation.
- `_check_sample_weight(...)`: Sample weight validation.
- `_check_1d_sequence(...)`: 1D sequence validation.
- `_check_class_labels(...)`: Classification target validation.
- `_check_cluster_labels(...)`: Clustering label validation.

## Code

### Naming Conventions

- **Public attributes:** Store with the exact name passed to `__init__` (e.g. `self.alpha`).
- **Private attributes:** Internal states not meant for the end-user must start with a single leading underscore (e.g. `self._rng`).
- **Estimated attributes:** Attributes assigned during `fit` must end with a single trailing underscore (e.g. `self.classes_`).

### Type Hints

All functions, methods and classes (including private ones) must be fully type-annotated: 

- **Public interfaces:** Accept wide input types (e.g. `ArrayLike`).
- **Private helpers:** Accept narrow, post-validated internal types (e.g. `Float2D`).
- **Estimated attributes:** Pre-declare expected types at the class level (e.g. `n_classes_: int`).
- **Return types:** `fit` methods must return `typing.Self`.

## Documentation

### Docstrings

`mlkit` follows Google docstring style combined with DRY (Don't Repeat Yourself) principles: never repeat type annotations in docstring prose when they are already present in the function signature. Instead, focus on semantic behavior, edge cases, and array shapes.

**General structure:**

1. Summary: Concise one-line description.
2. Extended description: Detailed explanation of behavior or algorithms (optional).
3. `Args`: Bulleted list formatted as `param: Description.`
4. `Attributes`: Bulleted list formatted as `attribute: Description.` (Class docstrings only)
5. `Returns`: Bulleted list formatted as `value_name: Description.` (or a plain description for a single unnamed return value).
6. `Raises`: Bulleted list of exception types and trigger conditions.
7. `References`: Bulleted list of external sources (APA style recommended).

#### Syntax

- **Punctuation:** End all descriptions with a period. In nested lists, if any item is a complete sentence (contains a verb), end every item in that list with a period; omit periods only if all items are short noun phrases.
- **Backticks:** Wrap array shapes, parameter names, variable names, literal values, and symbol references in single backticks.
- **Line length:** Wrap docstring lines at 88 characters.

#### Math

- **Inline equations:** Use single backticks or single dollar signs (`$ ... $`).
- **Block equations:** Use double dollar signs (`$$ ... $$`) surrounded by blank lines before and after so site-documentation renders cleanly.
- **Raw strings:** Prefix docstrings containing LaTeX with `r`.

### Documentation Site

All public classes, methods, and functions must be documented for parsing by [Zensical](https://github.com/zensical/zensical) (configured in `docs/`).

- **Auto-overviews:** Every package `__init__.py` and standalone module (e.g. `mlkit/base.py`) must begin with a module-level docstring and explicitly define `__all__`.
- **Custom overviews:** Place hand-crafted module guides in `docs/_overviews/` to automatically override auto-generated pages.

## Development

The workspace is split into four environments, which Pixi resolves automatically when running pre-configured tasks:

- `default`: Core framework environment.
- `test`: Environment for running the `pytest` suite.
- `notebook`: Environment for running interactive Jupyter notebooks.
- `docs`: Environment for building and serving documentation.

All pre-configured project workflows can be executed via:

```bash
pixi run <task>
```

### Testing

- `test-pytest`: Run the `pytest` unit test suite.
- `test-ruff`: Run `ruff` linting and formatting checks.
- `test`: Run the full verification pipeline (`pytest` + `ruff`).

### Documentation

- `docs-serve`: Preview the documentation locally with live reload.
- `docs-build`: Run a strict build check of the static documentation site.