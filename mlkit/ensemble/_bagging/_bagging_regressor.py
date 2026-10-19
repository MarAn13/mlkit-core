from typing import ClassVar, Self

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import ArrayLike

from mlkit.base import BaseRegressor
from mlkit.metrics import coefficient_of_determination
from mlkit.tree import DecisionTreeRegressor
from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import _validate_params

from ._base import BaseBagging


class BaggingRegressor(BaseRegressor, BaseBagging):
    """Bagging wrapper around regressors.

    An ensemble technique that fits independent base learners in parallel on random subsets of samples and features.

    Args:
        estimator: The base estimator to fit on random subsets of the dataset. If `None`, then the base estimator is a `DecisionTreeRegressor`.
        n_estimators: The number of base estimators in the ensemble.
        max_samples: The number of samples to draw from `x` to train each base estimator.
            - if `None`, then draw `x.shape[0]` samples irrespective of `sample_weight`
            - if `int`, then draw `max_samples` samples
            - if `float`, then draw `max_samples * x.shape[0]` unweighted samples or `max_samples * sample_weight.sum()` weighted samples
        max_features: The number of features to draw from `x` to train each base estimator.
            - if `int`, then draw `max_features` features
            - if `float`, then draw `max(1, int(max_features * n_features_in_))` features
        bootstrap: Whether samples are drawn with replacement. If `False`, sampling without replacement is performed. If fitting with `sample_weight`, it is strongly recommended to choose `True`, as only drawing with replacement will ensure the expected frequency semantics of `sample_weight`.
        bootstrap_features: Whether features are drawn with replacement.
        oob_score: Whether to use out-of-bag samples to estimate the generalization error. Only available if `bootstrap=True`.
        warm_start: When set to `True`, reuse the solution of the previous call to `fit` and add more estimators to the ensemble, otherwise, just fit a whole new ensemble.
        n_jobs: The number of jobs to run in parallel for both `fit` and `predict`. `None` means `1` unless in a `joblib.parallel_backend` context. `-1` means using all processors.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        estimator_: The base estimator from which the ensemble is grown.
        estimators_: The collection of fitted sub-estimators. List with length `n_estimators`.
        estimators_samples_: The subset of drawn samples for each base estimator. List of arrays with length `n_estimators`.
        estimators_features_: The subset of drawn features for each base estimator. List of arrays with length `n_estimators`.
        oob_score_: Score of the training dataset obtained using an out-of-bag estimate. This attribute exists only when `oob_score` is `True`.
        oob_prediction_: Prediction computed with out-of-bag estimate on the training set. If `n_estimators` is small it might be possible that a data point was never left out during the bootstrap. In this case, `oob_prediction_` might contain `NaN`. This attribute exists only when `oob_score` is `True`.
        max_samples_: Effective number of `max_samples`.
        max_features_: Effective number of `max_features`.
        n_jobs_: Effective number of jobs to run in parallel.
    """

    _parameter_constraints: ClassVar[dict] = {
        **BaseBagging._parameter_constraints,
        "estimator": (BaseRegressor, None),
    }

    estimator_: BaseRegressor
    estimators_: list[BaseRegressor]
    oob_prediction_: Float1D

    def __init__(
        self,
        estimator: BaseRegressor | None = None,
        n_estimators: int = 10,
        max_samples: int | float | None = None,
        max_features: int | float = 1.0,
        bootstrap: bool = True,
        bootstrap_features: bool = False,
        oob_score: bool = False,
        warm_start: bool = False,
        n_jobs: int | None = None,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        BaseRegressor.__init__(self, random_state=random_state, verbose=verbose)
        BaseBagging.__init__(
            self,
            n_estimators=n_estimators,
            max_samples=max_samples,
            max_features=max_features,
            bootstrap=bootstrap,
            bootstrap_features=bootstrap_features,
            oob_score=oob_score,
            warm_start=warm_start,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
        )

        self.estimator = estimator

    @_validate_params
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        is_warm_start = self._is_fitted and self.warm_start
        if not is_warm_start:
            return super().fit(x, y, sample_weight)

        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight, reset=False)
        if sw_arr is None:
            sw_arr = np.ones(x_arr.shape[0], dtype=np.float64)

        self._fit(x_arr, y_arr, sw_arr)

        return self

    def _fit(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        if self.estimator is None:
            self.estimator_ = DecisionTreeRegressor(verbose=VerboseLevel.SILENT)
        else:
            self.estimator_ = self.estimator

        self._init_parameters(x)
        self._fit_ensemble(x, y, sample_weight)

    def _compute_oob_score(self, x: Float2D, y: Float1D) -> None:
        """Compute the out-of-bag (OOB) score and prediction.

        Args:
            x: Features of shape `(n_samples, n_features)`.
            y: Targets of shape `(n_samples,)`.
        """
        n_samples = x.shape[0]

        scores = np.zeros(n_samples, dtype=np.float64)
        votes = np.zeros(n_samples, dtype=np.int64)

        for i in range(self.n_estimators):
            base_est = self.estimators_[i]
            est_samples = self.estimators_samples_[i]
            est_features = self.estimators_features_[i]

            oob_mask = np.zeros(n_samples, dtype=bool)
            oob_mask[est_samples] = True
            oob_mask = ~oob_mask

            oob_preds = base_est.predict(x[oob_mask][:, est_features])
            scores[oob_mask] += oob_preds
            votes[oob_mask] += 1

        preds = safe_divide(scores, votes, fill_val=np.nan)
        nonnan_mask = ~np.isnan(preds)

        self.oob_score_ = coefficient_of_determination(
            y[nonnan_mask], preds[nonnan_mask]
        )
        self.oob_prediction_ = preds

    def _predict(self, x: Float2D) -> Float1D:
        preds_all = Parallel(n_jobs=self.n_jobs_)(
            delayed(self.estimators_[i].predict)(x[:, self.estimators_features_[i]])
            for i in range(self.n_estimators)
        )

        return np.mean(preds_all, axis=0)
