import copy
from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from mlkit.base import (
    BaseClassifier,
    BaseRegressor,
    _EstimatorProtocol,
)
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval


class BaseBagging[T: (BaseRegressor, BaseClassifier), YType: (Float1D, Int1D)](
    ABC, _EstimatorProtocol
):
    """Abstract class for bagging wrappers.

    An ensemble technique that fits independent base learners in parallel on random subsets of samples and features.

    Args:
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
        max_samples_: Effective number of `max_samples`.
        max_features_: Effective number of `max_features`.
        n_jobs_: Effective number of jobs to run in parallel.
    """

    _parameter_constraints: ClassVar[dict] = {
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

    estimator_: T
    estimators_samples_: list[Int1D]
    estimators_features_: list[Int1D]
    max_samples_: int
    max_features_: int
    n_jobs_: int
    oob_score_: float

    def __init__(
        self,
        n_estimators: int,
        max_samples: int | float | None,
        max_features: int | float,
        bootstrap: bool,
        bootstrap_features: bool,
        oob_score: bool,
        warm_start: bool,
        n_jobs: int | None,
        random_state: RandomStateType,
        verbose: VerboseType,
    ):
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

    def _init_parameters(self, x: Float2D) -> None:
        """Initialize shared Bagging parameters."""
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
                        f"The number of currently fitted estimators ({n_estimators_trained}) exceeds the specified n_estimators ({self.n_estimators})"
                    )
                elif self.n_estimators == n_estimators_trained:
                    scope_logger.warning(
                        f"The number of currently fitted estimators ({n_estimators_trained}) is equal to the specified n_estimators ({self.n_estimators}). Skip training..."
                    )
                    return

            if self.oob_score and not self.bootstrap:
                raise ValueError(
                    "Out-of-bag estimation is only available if bootstrap=True"
                )

            match self.max_samples:
                case None:
                    self.max_samples_ = n_samples
                case int():
                    self.max_samples_ = self.max_samples
                case float():
                    self.max_samples_ = max(1, int(n_samples * self.max_samples))

            if not self.bootstrap and self.max_samples_ > n_samples:
                raise ValueError(
                    f"Resolved max_samples ({self.max_samples_}) can't be greater than n_samples ({n_samples}) when bootstrap=False"
                )

            match self.max_features:
                case int():
                    self.max_features_ = self.max_features
                case float():
                    self.max_features_ = max(1, int(n_features * self.max_features))

            if not self.bootstrap_features and self.max_features_ > n_features:
                raise ValueError(
                    f"Resolved max_features ({self.max_features_}) can't be greater than n_features ({n_features}) when bootstrap_features=False"
                )

            match self.n_jobs:
                case None:
                    self.n_jobs_ = 1
                case int():
                    self.n_jobs_ = self.n_jobs

    def _fit_ensemble(self, x: Float2D, y: YType, sample_weight: Float1D) -> None:
        n_samples, n_features = x.shape

        n_estimators_trained = len(self.estimators_)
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

        with Parallel(n_jobs=self.n_jobs_) as parallel:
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
                    max_samples=self.max_samples_,
                    max_features=self.max_features_,
                    rng=rngs[i],
                )
                for i in tqdm(
                    range(n_estimators_new),
                    desc="Training base learners...",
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

    @abstractmethod
    def _compute_oob_score(self, x: Float2D, y: YType) -> None: ...


def _parallel_fit_estimator(
    estimator: BaseRegressor | BaseClassifier,
    x: Float2D,
    y: Float1D | Int1D,
    sample_weight: Float1D,
    p_weight: Float1D,
    indices_samples: Int1D,
    indices_features: Int1D,
    bootstrap: bool,
    bootstrap_features: bool,
    max_samples: int,
    max_features: int,
    rng: np.random.Generator,
) -> tuple[BaseRegressor | BaseClassifier, Int1D, Int1D]:
    """Fit a single base estimator in parallel.

    This function is executed concurrently via `joblib.Parallel`.
    """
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
