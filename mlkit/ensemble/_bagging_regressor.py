import copy
from typing import ClassVar, Self

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import ArrayLike
from tqdm.auto import tqdm

from mlkit.base import BaseRegressor
from mlkit.metrics import coefficient_of_determination
from mlkit.tree import DecisionTreeRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params


class BaggingRegressor(BaseRegressor):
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
    """

    _parameter_constraints: ClassVar[dict] = {
        "estimator": (BaseRegressor, None),
        "n_estimators": (Interval(int, 1, None, "left"),),
        "max_samples": (
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
            None,
        ),
        "max_features": (
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ),
        "bootstrap": (bool,),
        "bootstrap_features": (bool,),
        "oob_score": (bool,),
        "warm_start": (bool,),
        "n_jobs": (Interval(int, -1, None, "left"), None),
        "random_state": (RandomStateType,),
        "verbose": (VerboseType,),
    }

    estimator_: BaseRegressor
    estimators_: list[BaseRegressor]
    estimators_samples_: list[Int1D]
    estimators_features_: list[Int1D]
    oob_score_: float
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
        super().__init__(random_state=random_state, verbose=verbose)

        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        self.oob_score = oob_score
        self.warm_start = warm_start
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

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
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples, n_features = x.shape

            if not self.warm_start or not hasattr(self, "estimators_"):
                self.estimators_ = []
                self.estimators_samples_ = []
                self.estimators_features_ = []

            n_estimators_trained = len(self.estimators_)

            if self.warm_start:
                if self.n_estimators < n_estimators_trained:
                    raise ValueError(
                        f"The number of currently fitted estimators ({n_estimators_trained}) is exceeds the specified 'n_estimators' ({self.n_estimators})"
                    )
                elif self.n_estimators == n_estimators_trained:
                    scope_logger.warning(
                        f"The number of currently fitted estimators ({n_estimators_trained}) is equal to the specified 'n_estimators' ({self.n_estimators}). Skip training..."
                    )
                    return

            if self.estimator is None:
                self.estimator_ = DecisionTreeRegressor(verbose=VerboseLevel.SILENT)
            else:
                self.estimator_ = self.estimator

            match self.max_samples:
                case None:
                    max_samples = n_samples
                case int():
                    max_samples = self.max_samples
                case float():
                    max_samples = max(1, int(n_samples * self.max_samples))

            match self.max_features:
                case int():
                    max_features = self.max_features
                case float():
                    max_features = max(1, int(n_features * self.max_features))

            match self.n_jobs:
                case None:
                    n_jobs = 1
                case int():
                    n_jobs = self.n_jobs

            indices_samples = np.arange(n_samples)
            indices_features = np.arange(n_features)

            p_weight = sample_weight / sample_weight.sum()

            # effective number of new estimators to train
            n_estimators_new = (
                self.n_estimators - n_estimators_trained
                if self.warm_start
                else self.n_estimators
            )

            child_states = self._rng.bit_generator.seed_seq.spawn(n_estimators_new)
            rngs = [np.random.default_rng(state) for state in child_states]

            with Parallel(n_jobs=n_jobs) as parallel:
                results = parallel(
                    delayed(_parallel_fit_estimator)(
                        estimator=self.estimator_,
                        x=x,
                        y=y,
                        sample_weight=sample_weight,
                        p_weight=p_weight,
                        indices_samples=indices_samples,
                        indices_features=indices_features,
                        bootstrap=self.bootstrap,
                        bootstrap_features=self.bootstrap_features,
                        max_samples=max_samples,
                        max_features=max_features,
                        rng=rngs[i],
                    )
                    for i in tqdm(
                        range(n_estimators_new),
                        desc="Training base regressors...",
                        mininterval=0.5,
                        disable=self._verbose == VerboseLevel.SILENT,
                    )
                )

            for base_est, est_indices_samples, est_indices_features in results:
                self.estimators_.append(base_est)
                self.estimators_samples_.append(est_indices_samples)
                self.estimators_features_.append(est_indices_features)

            if self.oob_score:
                self._compute_oob_score(x, y)

    def _compute_oob_score(self, x: Float2D, y: Float1D) -> None:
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
        n_samples = x.shape[0]
        preds = np.zeros(n_samples, dtype=np.float64)

        for i in range(self.n_estimators):
            base_est = self.estimators_[i]
            est_features = self.estimators_features_[i]

            preds += base_est.predict(x[:, est_features])

        preds /= self.n_estimators
        return preds


def _parallel_fit_estimator(
    estimator: BaseRegressor,
    x: Float2D,
    y: Float1D,
    sample_weight: Float1D,
    p_weight: Float1D,
    indices_samples: Int1D,
    indices_features: Int1D,
    bootstrap: bool,
    bootstrap_features: bool,
    max_samples: int,
    max_features: int,
    rng: np.random.Generator,
) -> tuple[BaseRegressor, Int1D, Int1D]:
    base_est = copy.deepcopy(estimator)

    est_indices_samples = rng.choice(
        indices_samples,
        replace=bootstrap,
        p=p_weight if bootstrap else None,
        size=max_samples,
    )
    est_indices_features = rng.choice(
        indices_features,
        replace=bootstrap_features,
        size=max_features,
    )

    base_est.fit(
        x[est_indices_samples][:, est_indices_features],
        y[est_indices_samples],
        sample_weight[est_indices_samples] if not bootstrap else None,
    )

    return base_est, est_indices_samples, est_indices_features
