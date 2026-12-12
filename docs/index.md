# mlkit

`mlkit` is a lightweight, modular machine learning framework built from scratch in Python 3.14+ and NumPy 2.5+. Following an estimator API inspired by `scikit-learn`, it implements classic algorithms from Andrew Ng's CS229 course and beyond.

!!! warning "Educational & Research Use Only"
    `mlkit` is designed for learning, experimentation, and transparent algorithm study - **not** for large-scale production workloads. Its internals rely on pure Python, NumPy and selective Numba JIT acceleration rather than low-level C++/Rust backends, so training and inference will not scale to massive datasets like production libraries.

---

## Installation

### Using Pixi (recommended)

Clone the repository and set  the workspace environment:

```bash
git clone https://github.com/MarAn13/ml-algorithms.git
cd ml-algorithms
pixi install
```

### Using pip

Clone the repository and install the package in editable mode into any Python 3.14+ environment:

```bash
git clone https://github.com/MarAn13/ml-algorithms.git
cd ml-algorithms
pip install -e .
```

---

## Development & Testing

Run the test suite and linter with Pixi:

```bash
pixi run -e test test-pytest
```