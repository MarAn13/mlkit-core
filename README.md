# mlkit

`mlkit` is a lightweight, modular machine learning framework built from scratch in Python 3.14+ and NumPy 2.5+. Following an estimator API inspired by `scikit-learn`, it implements classic algorithms from Andrew Ng's CS229 course and beyond.

> [!WARNING]
> **Educational & Research Use Only**
> `mlkit` is designed for learning, experimentation, and transparent algorithm study - **not** for large-scale production workloads. Its internals rely on pure Python, NumPy and selective Numba JIT acceleration rather than low-level C++/Rust backends, so training and inference will not scale to massive datasets like production libraries.

---

## Project structure

The repository is organized into four main components:

- `mlkit`: Core framework.
- `notebooks`: interactive showcase for the framework:
    - `datasets.ipynb`: Dataset exploration and EDA
    - `estimators.ipynb`: Estimators exploration
    - `benchmark.ipynb`: Framework comparison against `scikit-learn`
- `tests`: `pytest` test suite for `mlkit`.
- `docs`: Zensical documentation source files.

---

## Get started

For detailed guide consider following [documentation](https://maran13.github.io/ml-algorithms/).

## Contributing & License

Contributions, bug reports, and algorithm additions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting a pull request.

This project is licensed under the terms of the [LICENSE](LICENSE) file.