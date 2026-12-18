# mlkit

`mlkit` is a lightweight, modular machine learning framework built from scratch in Python 3.14+ and NumPy 2.5+. Following an estimator API inspired by `scikit-learn`, it implements classic algorithms from Andrew Ng's CS229 course and beyond.

!!! warning "Educational & Research Use Only"
    `mlkit` is designed for learning, experimentation, and transparent algorithm study - **not** for large-scale production workloads. Its internals rely on pure Python, NumPy and selective Numba JIT acceleration rather than low-level C++/Rust backends, so training and inference will not scale to massive datasets like production libraries.

## Installation

### From package distribution

...

### From source

=== ":material-creation: pixi"

    Clone the repository and set the workspace environment:

    ```bash
    git clone https://github.com/MarAn13/ml-algorithms.git
    cd ml-algorithms
    pixi install
    ```

=== ":fontawesome-brands-python: pip"

    Clone the repository and install the package in editable mode into any Python 3.14+ environment:

    ```bash
    git clone https://github.com/MarAn13/ml-algorithms.git
    cd ml-algorithms
    pip install -e .
    ```

## Development

To contribute, install the project from source. In general, all pre-configured tasks can be run using:

```bash
pixi run <task>
```

Testing workflows:

- `test-pytest`: Run the `pytest` unit test suite.
- `test-ruff`: Run `ruff` linting and format checks. 
- `test`: Run the full test pipeline (`pytest` + `ruff`).

Documentation workflows:

- `docs-serve`: Preview the documentation locally with live reload.
- `docs-build`: Run the documentation building pipeline and check whether it runs correctly.