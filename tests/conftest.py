import importlib
import itertools
from typing import Literal

import numpy as np
import pytest

from mlkit.datasets import (
    make_blobs,
    make_circles,
    make_classification,
    make_friedman1,
    make_moons,
    make_regression,
    make_swiss_roll,
)

_ESTIMATORS_SPECS = {
    "REGRESSION": [
        "mlkit.dummy:DummyRegressor",
        "mlkit.linear_model:LinearRegression",
        "mlkit.linear_model:LWLR",
        "mlkit.svm:SVR",
        "mlkit.tree:DecisionTreeRegressor",
        "mlkit.ensemble:AdaBoostRegressor",
        "mlkit.ensemble:BaggingRegressor",
        "mlkit.ensemble:GradientBoostingRegressor",
        "mlkit.ensemble:HistGradientBoostingRegressor",
    ],
    "CLASSIFICATION_BINARY": [
        "mlkit.dummy:DummyClassifier",
        "mlkit.linear_model:LogisticRegression",
        "mlkit.discriminant_analysis:LDA",
        "mlkit.discriminant_analysis:QDA",
        "mlkit.naive_bayes:BernoulliNB",
        "mlkit.naive_bayes:MultinomialNB",
        "mlkit.naive_bayes:GaussianNB",
        "mlkit.svm:SVC",
        "mlkit.tree:DecisionTreeClassifier",
        "mlkit.ensemble:BaggingClassifier",
        "mlkit.ensemble:AdaBoostClassifier",
        "mlkit.ensemble:GradientBoostingClassifier",
        "mlkit.ensemble:HistGradientBoostingClassifier",
    ],
    "CLASSIFICATION_MULTICLASS": [
        "mlkit.dummy:DummyClassifier",
        "mlkit.linear_model:LogisticRegression",
        "mlkit.discriminant_analysis:LDA",
        "mlkit.discriminant_analysis:QDA",
        "mlkit.naive_bayes:BernoulliNB",
        "mlkit.naive_bayes:MultinomialNB",
        "mlkit.naive_bayes:GaussianNB",
        "mlkit.svm:SVC",
        "mlkit.tree:DecisionTreeClassifier",
        "mlkit.ensemble:BaggingClassifier",
        "mlkit.ensemble:AdaBoostClassifier",
        "mlkit.ensemble:GradientBoostingClassifier",
        "mlkit.ensemble:HistGradientBoostingClassifier",
    ],
    "CLUSTER": [
        "mlkit.cluster:KMeans",
        "mlkit.cluster:GaussianMixture",
        "mlkit.cluster:DBSCAN",
    ],
    "DIMENSIONALITY_REDUCTION": [
        "mlkit.decomposition:FactorAnalysis",
        "mlkit.decomposition:PCA",
        "mlkit.decomposition:ICA",
        "mlkit.decomposition:FastICA",
        "mlkit.manifold:TSNE",
        "mlkit.manifold:UMAP",
    ],
}


def _load_cls(spec: str):
    """Lazy estimator class import."""
    module_path, cls_name = spec.split(":")
    return getattr(importlib.import_module(module_path), cls_name)


def _base_data_generator(
    problem: Literal["regression", "classification", "clustering", "projection"],
    **kwargs,
) -> dict:
    """Generate linear and nonlinear datasets for selected task."""
    n_samples = kwargs.get("n_samples", 200)
    random_state = kwargs.get("random_state", 42)
    rng = np.random.default_rng(random_state)

    results = {}
    results["linear"] = {}
    results["nonlinear"] = {}

    match problem:
        case "regression":
            x_lin, y_lin = make_regression(
                n_samples=n_samples,
                n_features=1,
                n_informative=1,
                bias=0.0,
                noise=0.1,
                random_state=rng,
            )

            x_nlin, y_nlin = make_friedman1(
                n_samples=n_samples, noise=0.1, random_state=rng
            )

        case "classification":
            n_classes = kwargs.get("n_classes", 2)
            results["linear"]["n_classes"] = n_classes
            results["nonlinear"]["n_classes"] = n_classes

            x_lin, y_lin = make_classification(
                n_samples=n_samples,
                n_features=4,
                n_informative=3,
                n_repeated=0,
                n_redundant=0,
                n_classes=n_classes,
                n_clusters_per_class=1,
                shuffle=True,
                random_state=rng,
            )

            results["linear"]["classes"] = np.unique(y_lin)

            factors = rng.uniform(0.5, 1.0 - 1e-15, size=n_classes)

            x_nlin, y_nlin = make_circles(
                n_samples=n_samples,
                n_circles=n_classes,
                factor=factors,
                noise=0.01,
                shuffle=True,
                random_state=rng,
            )

            results["nonlinear"]["classes"] = np.unique(y_nlin)

        case "clustering":
            x_lin, y_lin = make_blobs(
                n_samples=n_samples,
                n_features=2,
                centers=3,
                cluster_std=0.2,
                center_box=(-1.0, 1.0),
                shuffle=True,
                random_state=rng,
            )

            x_nlin, y_nlin = make_moons(
                n_samples=n_samples,
                noise=0.07,
                shuffle=True,
                random_state=rng,
            )

        case "projection":
            x_lin, y_lin = make_blobs(
                n_samples=n_samples,
                n_features=3,
                centers=3,
                cluster_std=0.2,
                center_box=(-2.0, 2.0),
                return_centers=False,
                shuffle=True,
                random_state=rng,
            )

            x_nlin, y_nlin = make_swiss_roll(
                n_samples=n_samples,
                noise=0.02,
                hole=True,
                random_state=rng,
            )

    results["linear"]["data"] = x_lin, y_lin
    results["nonlinear"]["data"] = x_nlin, y_nlin

    return results


@pytest.fixture(
    scope="module",
    params=list(
        dict.fromkeys(itertools.chain.from_iterable(_ESTIMATORS_SPECS.values()))
    ),
    ids=lambda spec: spec.split(":")[1],
)
def estimator_cls(request):
    return _load_cls(request.param)


# ==========================
# CLASSIFICATION
# ==========================


@pytest.fixture(
    scope="module",
    params=_ESTIMATORS_SPECS["CLASSIFICATION_BINARY"],
    ids=lambda spec: spec.split(":")[1],
)
def classifier_binary_cls(request):
    return _load_cls(request.param)


@pytest.fixture(
    scope="module",
    params=_ESTIMATORS_SPECS["CLASSIFICATION_MULTICLASS"],
    ids=lambda spec: spec.split(":")[1],
)
def classifier_multiclass_cls(request):
    return _load_cls(request.param)


@pytest.fixture(scope="session")
def data_classification_binary():
    return _base_data_generator(
        problem="classification",
        n_samples=200,
        n_classes=2,
    )


@pytest.fixture(scope="session")
def data_classification_multiclass():
    return _base_data_generator(
        problem="classification",
        n_samples=200,
        n_classes=5,
    )


# ==========================
# REGRESSION
# ==========================


@pytest.fixture(
    scope="module",
    params=_ESTIMATORS_SPECS["REGRESSION"],
    ids=lambda spec: spec.split(":")[1],
)
def regression_cls(request):
    return _load_cls(request.param)


@pytest.fixture(scope="session")
def data_regression():
    return _base_data_generator(
        problem="regression",
        n_samples=200,
    )


# ==========================
# CLUSTERING
# ==========================


@pytest.fixture(
    scope="module",
    params=_ESTIMATORS_SPECS["CLUSTER"],
    ids=lambda spec: spec.split(":")[1],
)
def clustering_cls(request: pytest.FixtureRequest):
    return _load_cls(request.param)


@pytest.fixture(scope="session")
def data_clustering():
    return _base_data_generator(
        problem="clustering",
        n_samples=200,
    )


# ==========================
# PROJECTION
# ==========================


@pytest.fixture(
    scope="module",
    params=_ESTIMATORS_SPECS["DIMENSIONALITY_REDUCTION"],
    ids=lambda spec: spec.split(":")[1],
)
def projection_cls(request):
    return _load_cls(request.param)


@pytest.fixture(scope="session")
def data_projection():
    return _base_data_generator(
        problem="projection",
        n_samples=200,
    )
