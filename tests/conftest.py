from typing import Literal

import pytest

from mlkit import (
    cluster as mk_cluster,
)
from mlkit import (
    decomposition as mk_decomposition,
)
from mlkit import (
    discriminant_analysis as mk_da,
)
from mlkit import (
    dummy as mk_dummy,
)
from mlkit import (
    ensemble as mk_ensemble,
)
from mlkit import (
    linear_model as mk_lm,
)
from mlkit import (
    manifold as mk_manifold,
)
from mlkit import (
    svm as mk_svm,
)
from mlkit import (
    tree as mk_tree,
)
from mlkit.data import gen_data

_MODELS = {
    "REGRESSION": [
        mk_dummy.DummyRegressor,
        mk_lm.LinearRegression,
        mk_lm.LWLR,
        mk_svm.SVR,
        mk_tree.DecisionTreeRegressor,
        mk_ensemble.AdaBoostRegressor,
        mk_ensemble.BaggingRegressor,
        mk_ensemble.GradientBoostingRegressor,
        mk_ensemble.HistGradientBoostingRegressor,
    ],
    "CLASSIFICATION_BINARY": [
        mk_dummy.DummyClassifier,
        mk_lm.LogisticRegression,
        mk_da.LDA,
        mk_da.QDA,
        mk_svm.SVC,
        mk_tree.DecisionTreeClassifier,
        mk_ensemble.BaggingClassifier,
        mk_ensemble.AdaBoostClassifier,
        mk_ensemble.GradientBoostingClassifier,
        mk_ensemble.HistGradientBoostingClassifier,
    ],
    "CLASSIFICATION_MULTICLASS": [
        mk_dummy.DummyClassifier,
        mk_lm.LogisticRegression,
        mk_da.LDA,
        mk_da.QDA,
        mk_svm.SVC,
        mk_tree.DecisionTreeClassifier,
        mk_ensemble.BaggingClassifier,
        mk_ensemble.AdaBoostClassifier,
        mk_ensemble.GradientBoostingClassifier,
        mk_ensemble.HistGradientBoostingClassifier,
    ],
    "CLUSTER": [
        mk_cluster.KMeans,
        mk_cluster.GaussianMixture,
        mk_cluster.DBSCAN,
    ],
    "DIMENSIONALITY_REDUCTION": [
        mk_decomposition.FactorAnalysis,
        mk_decomposition.PCA,
        mk_decomposition.ICA,
        mk_decomposition.FastICA,
        mk_manifold.TSNE,
        mk_manifold.UMAP,
    ],
}


def _base_data_generator(
    problem: Literal["regression", "classification", "clustering", "projection"],
    **kwargs,
) -> dict:
    """Generate linear and nonlinear datasets for selected task."""
    n_samples = kwargs.get("n_samples", 200)
    n_classes = kwargs.get("n_classes", 2)
    random_state = kwargs.get("random_state", 42)

    x_lin, y_lin = gen_data(
        problem=problem,
        norm=True,
        linear=True,
        n_samples=n_samples,
        n_classes=n_classes,
        random_state=random_state,
    )

    x_nlin, y_nlin = gen_data(
        problem=problem,
        norm=True,
        linear=False,
        n_samples=n_samples,
        n_classes=n_classes,
        random_state=random_state,
    )

    return {
        "linear": (x_lin, y_lin),
        "nonlinear": (x_nlin, y_nlin),
        "n_classes": n_classes,
    }


# ==========================
# CLASSIFICATION
# ==========================


@pytest.fixture(params=_MODELS["CLASSIFICATION_BINARY"], ids=lambda cls: cls.__name__)
def classifier_binary_cls(request):
    return request.param


@pytest.fixture(
    params=_MODELS["CLASSIFICATION_MULTICLASS"], ids=lambda cls: cls.__name__
)
def classifier_multiclass_cls(request):
    return request.param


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


@pytest.fixture(params=_MODELS["REGRESSION"], ids=lambda cls: cls.__name__)
def regression_cls(request):
    return request.param


@pytest.fixture(scope="session")
def data_regression():
    return _base_data_generator(
        problem="regression",
        n_samples=200,
    )


# ==========================
# CLUSTERING
# ==========================


@pytest.fixture(params=_MODELS["CLUSTER"], ids=lambda cls: cls.__name__)
def clustering_cls(request: pytest.FixtureRequest):
    return request.param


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
    params=_MODELS["DIMENSIONALITY_REDUCTION"], ids=lambda cls: cls.__name__
)
def projection_cls(request):
    return request.param


@pytest.fixture(scope="session")
def data_projection():
    return _base_data_generator(
        problem="projection",
        n_samples=200,
        n_classes=3,
    )
