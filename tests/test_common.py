from __future__ import annotations

import inspect
from typing import Self

import numpy as np

from mlkit.base import BaseEstimator


class DummyEstimator(BaseEstimator):
    def __init__(self, alpha: float = 1.0, weights: list[float] | None = None) -> None:
        super().__init__()
        self.alpha = alpha
        self.weights = weights if weights is not None else [0.5, 0.5]

    def fit(self, x: np.ndarray, y: np.ndarray | None = None) -> Self:
        self.n_features_in_ = x.shape[1]
        self.coef_ = np.ones(x.shape[1]) * self.alpha
        self._is_fitted = True
        return self


class DummyMetaEstimator(BaseEstimator):
    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        estimators: list[BaseEstimator] | tuple[BaseEstimator, ...] = (),
    ) -> None:
        super().__init__()
        self.estimator = estimator if estimator is not None else DummyEstimator()
        self.estimators = estimators


def test_get_params():
    est = DummyEstimator(alpha=0.25)
    est.fit(np.ones((5, 2)))

    assert est.get_params() == {"alpha": 0.25, "weights": [0.5, 0.5]}


def test_set_params():
    est = DummyEstimator(alpha=1.0)
    est_new = est.set_params(alpha=0.05)

    assert est_new is est
    assert est.alpha == 0.05


def test_clone():
    est = DummyEstimator(alpha=3.5, weights=[0.2, 0.8]).fit(np.ones((5, 2)))
    est_clone = est.clone()

    assert est_clone is not est
    assert est_clone.get_params() == est.get_params()
    assert est_clone._is_fitted is False
    assert not hasattr(est_clone, "coef_")

    est_clone.weights.append(0.1)
    assert est.weights == [0.2, 0.8]

    x = np.ones((5, 2))
    est_single = DummyEstimator(alpha=0.1).fit(x)
    est_list = [DummyEstimator(alpha=0.2).fit(x), DummyEstimator(alpha=0.3).fit(x)]

    meta_est = DummyMetaEstimator(estimator=est_single, estimators=est_list)
    meta_est_clone = meta_est.clone()

    assert meta_est_clone.estimator is not est_single
    assert meta_est_clone.estimator.alpha == 0.1
    assert meta_est_clone.estimator._is_fitted is False

    for orig, est_clone in zip(est_list, meta_est_clone.estimators, strict=True):
        assert est_clone is not orig
        assert est_clone.alpha == orig.alpha
        assert est_clone._is_fitted is False


def test_readonly_and_immutability(estimator_cls):
    rng = np.random.default_rng(42)
    x = rng.uniform(0.1, 5.0, size=(100, 5))
    n_samples = len(x)

    estimator_type = getattr(estimator_cls, "_estimator_type", None)
    match estimator_type:
        case "classifier":
            y = rng.integers(0, 5, size=n_samples)
        case "regressor":
            y = rng.standard_normal(size=n_samples)
        case "clusterer":
            y = rng.integers(0, 5, size=n_samples)
        case _:
            y = None

    sw = rng.uniform(0.0, 1.5, size=n_samples)

    x_orig = x.copy()
    y_orig = y.copy() if y is not None else None
    sw_orig = sw.copy()

    # make inputs strictly read-only
    x.flags.writeable = False
    if y is not None:
        y.flags.writeable = False
    sw.flags.writeable = False

    est = estimator_cls()
    fit_params = inspect.signature(est.fit).parameters

    fit_kwargs = {}
    if "y" in fit_params:
        fit_kwargs["y"] = y
    if "sample_weight" in fit_params:
        fit_kwargs["sample_weight"] = sw

    est.fit(x, **fit_kwargs)

    for method_name in (
        "predict",
        "predict_proba",
        "predict_log_proba",
        "predict_joint_log_proba",
        "transform",
    ):
        if hasattr(est, method_name):
            getattr(est, method_name)(x)

    if hasattr(est, "score"):
        score_params = inspect.signature(est.score).parameters
        score_kwargs = {}
        if "y" in score_params:
            score_kwargs["y"] = y
        if "sample_weight" in score_params:
            score_kwargs["sample_weight"] = sw

        est.score(x, **score_kwargs)

    np.testing.assert_array_equal(x, x_orig)
    np.testing.assert_array_equal(sw, sw_orig)
    if y is not None:
        np.testing.assert_array_equal(y, y_orig)
