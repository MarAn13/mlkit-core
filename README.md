<div align="center">
    <p>
        <img src="docs/assets/logo.svg" alt="mlkit logo" width="350">
    </p>
    <p>
        <a href="https://python.org"><img src="https://img.shields.io/badge/python-3.14+-3776AB?logo=python&logoColor=white" alt="Python 3.14+"></a>
        <a href="https://numpy.org"><img src="https://img.shields.io/badge/numpy-2.5+-013243?logo=numpy&logoColor=white" alt="NumPy 2.5+"></a>
        <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black" alt="Code style: Ruff"></a>
        <a href="https://maran13.github.io/ml-algorithms/"><img src="https://img.shields.io/badge/docs-zensical-4051B5?logo=materialformkdocs&logoColor=white" alt="Docs: Zensical"></a>
        <a href="LICENSE"><img src="https://shields.io/github/license/MarAn13/ml-algorithms" alt="LICENSE"></a>
    </p>
</div>

`mlkit` is a lightweight, modular machine learning framework built from scratch in Python 3.14+ and NumPy 2.5+. Following an estimator API inspired by `scikit-learn`, it implements classic algorithms from Andrew Ng's CS229 course and beyond.

> [!WARNING] 
> `mlkit` is designed for learning, experimentation, and transparent algorithm study - **not** for large-scale production workloads. Its internals rely on pure Python, NumPy and selective Numba JIT acceleration rather than low-level C++/Rust backends, so training and inference will not scale to massive datasets like production libraries.

## Motivation

`mlkit` bridges the gap between mathematical theory and readable code. Production libraries like `scikit-learn` hide core math behind layers of Cython, C++ bindings, and defensive abstractions - making them fast, but difficult to read.

This project strives to strip away those abstractions while preserving best practices in algorithm design and architecture.

## Project Structure

The repository is organized into five main components:
- `mlkit`: Core machine learning framework.
- `tests`: Automated `pytest` test suite.
- `docs`: Zensical documentation source files powering the project's technical reference and guides.
- `notebooks`: Interactive showcase for the framework.
- `examples`: Executable Python scripts demonstrating API usage patterns.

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

The workspace is split into four environments:
- `default`: Core framework environment.
- `test`: Environment for running the `pytest` suite.
- `notebook`: Environment for running interactive Jupyter notebooks.
- `docs`: Environment for building and serving documentation.

## Documentation

For a detailed API reference, framework exploration, and code snippets, check out the [documentation](https://maran13.github.io/ml-algorithms/).

## License & Feedback

This is primarily a personal learning project, though constructive feedback, bug reports, and ideas are always welcome via [Issues](https://github.com/MarAn13/ml-algorithms/issues) or [CONTRIBUTING.md](CONTRIBUTING.md).


Distributed under the MIT License. See [LICENSE](LICENSE) for more information.