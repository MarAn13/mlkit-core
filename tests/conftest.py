from typing import Literal

import pytest

from mlkit.cluster import DBSCAN, GaussianMixture, KMeans
from mlkit.data import gen_data
from mlkit.decomposition import ICA, PCA, FactorAnalysis, FastICA
from mlkit.discriminant_analysis import LDA, QDA
from mlkit.dummy import DummyClassifier, DummyRegressor
from mlkit.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from mlkit.linear_model import LWLR, LinearRegression, LogisticRegression
from mlkit.manifold import TSNE, UMAP
from mlkit.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from mlkit.svm import SVC, SVR
from mlkit.tree import DecisionTreeClassifier, DecisionTreeRegressor

_MODELS = {
    "REGRESSION": [
        DummyRegressor,
        LinearRegression,
        LWLR,
        SVR,
        DecisionTreeRegressor,
        AdaBoostRegressor,
        BaggingRegressor,
        GradientBoostingRegressor,
        HistGradientBoostingRegressor,
    ],
    "CLASSIFICATION_BINARY": [
        DummyClassifier,
        LogisticRegression,
        LDA,
        QDA,
        BernoulliNB,
        MultinomialNB,
        GaussianNB,
        SVC,
        DecisionTreeClassifier,
        BaggingClassifier,
        AdaBoostClassifier,
        GradientBoostingClassifier,
        HistGradientBoostingClassifier,
    ],
    "CLASSIFICATION_MULTICLASS": [
        DummyClassifier,
        LogisticRegression,
        LDA,
        QDA,
        BernoulliNB,
        MultinomialNB,
        GaussianNB,
        SVC,
        DecisionTreeClassifier,
        BaggingClassifier,
        AdaBoostClassifier,
        GradientBoostingClassifier,
        HistGradientBoostingClassifier,
    ],
    "CLUSTER": [
        KMeans,
        GaussianMixture,
        DBSCAN,
    ],
    "DIMENSIONALITY_REDUCTION": [
        FactorAnalysis,
        PCA,
        ICA,
        FastICA,
        TSNE,
        UMAP,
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
