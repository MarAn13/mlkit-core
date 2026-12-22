# mlkit

`mlkit` is a lightweight, modular machine learning framework built from scratch in Python 3.14+ and NumPy 2.5+. Following an estimator API inspired by `scikit-learn`, it implements classic algorithms from Andrew Ng's CS229 course and beyond.

!!! warning "Educational & Research Use Only"
    `mlkit` is designed for learning, experimentation, and transparent algorithm study - **not** for large-scale production workloads. Its internals rely on pure Python, NumPy and selective Numba JIT acceleration rather than low-level C++/Rust backends, so training and inference will not scale to massive datasets like production libraries.

## Installation

### From package distribution

...

### From source

Clone the repository and set up the development environment with [Pixi](https://pixi.sh):

```bash
git clone https://github.com/MarAn13/ml-algorithms.git
cd ml-algorithms
pixi install
```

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