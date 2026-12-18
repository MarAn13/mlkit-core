from typing import Any, ClassVar, Self

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import ArrayLike

from mlkit.base import (
    BaseClassifier,
    DecisionFunctionMixin,
    ProbabilityMixin,
    _fit_context,
    _RandomStateMixin,
    _VerboseMixin,
)
from mlkit.metrics import accuracy
from mlkit.tree import DecisionTreeClassifier
from mlkit.utils._ops import NumericalConstants, encode_class_labels, safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    Int2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import _available_if

from ._base import BaseBagging


class BaggingClassifier(
    BaseClassifier,
    ProbabilityMixin,
    DecisionFunctionMixin,
    BaseBagging[BaseClassifier, Int1D],
    _RandomStateMixin,
    _VerboseMixin,
):
    """Bagging wrapper around classifiers.

    An ensemble technique that fits independent base learners in parallel on random subsets of samples and features.

    Args:
        estimator: The base estimator to fit on random subsets of the dataset. If `None`, then the base estimator is a `DecisionTreeClassifier`.
        n_estimators: The number of base estimators in the ensemble.
        max_samples: The number of samples to draw from `x` to train each base estimator.
            - If `None`, then draw `x.shape[0]` samples irrespective of `sample_weight`.
            - If `int`, then draw `max_samples` samples.
            - If `float`, then draw `max_samples * x.shape[0]` unweighted samples or `max_samples * sample_weight.sum()` weighted samples.
        max_features: The number of features to draw from `x` to train each base estimator.
            - If `int`, then draw `max_features` features.
            - If `float`, then draw `max(1, int(max_features * n_features_in_))` features.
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
        oob_decision_function_: Decision function computed with out-of-bag estimate on the training set. If `n_estimators` is small it might be possible that a data point was never left out during the bootstrap. In this case, `oob_decision_function_` might contain `NaN`. This attribute exists only when `oob_score` is `True`. Has shape `(n_samples, n_classes)`.
        max_samples_: Effective number of `max_samples`.
        max_features_: Effective number of `max_features`.
        n_jobs_: Effective number of jobs to run in parallel.
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        **BaseBagging._parameter_constraints,
        "estimator": [BaseClassifier, None],
    }

    estimators_: list[BaseClassifier]
    oob_decision_function_: Float2D

    def __init__(
        self,
        estimator: BaseClassifier | None = None,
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
        BaseClassifier.__init__(self)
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

    @_fit_context
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        is_warm_start = self._is_fitted and self.warm_start
        if not is_warm_start:
            return super().fit(x, y, sample_weight)

        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight, reset=False)
        warm_classes, warm_n_classes, y_enc = encode_class_labels(y_arr)

        if warm_n_classes != self.n_classes_:
            raise ValueError(
                f"Expected target with the same number of classes ({self.n_classes_}) after warm start run, got {warm_n_classes}"
            )

        if (warm_classes != self.classes_).any():
            raise ValueError(
                f"Expected target with the same classes ({self.classes_!r}) after warm start run, got {warm_classes!r}"
            )

        self._fit(x_arr, y_enc, sw_arr)

        return self

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        if self.estimator is None:
            self.estimator_ = DecisionTreeClassifier(verbose=VerboseLevel.SILENT)
        else:
            self.estimator_ = self.estimator

        self._init_parameters(x)
        self._fit_ensemble(x, y, sample_weight)

    def _compute_oob_score(self, x: Float2D, y: Int1D) -> None:
        """Compute the out-of-bag (OOB) score and decision function.

        Predictions are aggregated using a sequential fallback cascade based on the capabilities of the base estimator: `decision_function` -> `predict_proba` -> `predict` (voting frequencies).

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Encoded class labels of shape `(n_samples,)`.
        """
        n_samples = x.shape[0]
        indices = np.arange(n_samples)

        scores = np.zeros((n_samples, self.n_classes_), dtype=np.float64)
        scores_votes = np.zeros(n_samples, dtype=np.int64)

        # used when estimator supports confidence scores
        def _decision_as_scores(est: BaseClassifier, x_sub: Float2D) -> Float2D:
            return getattr(est, "decision_function")(x_sub)

        # used when estimator doesnt support confidence scores but supports probability estimation
        def _proba_as_scores(est: BaseClassifier, x_sub: Float2D) -> Float2D:
            return getattr(est, "predict_proba")(x_sub)

        # used when estimator has only predict method
        def _predict_as_scores(est: BaseClassifier, x_sub: Float2D) -> Float2D:
            preds = est.predict(x_sub)
            pred_idx = np.searchsorted(est.classes_, preds)
            one_hot = np.zeros((len(x_sub), len(est.classes_)), dtype=np.float64)
            one_hot[np.arange(len(x_sub)), pred_idx] = 1.0
            return one_hot

        if hasattr(self.estimator_, "decision_function"):
            score_fn = _decision_as_scores
        elif hasattr(self.estimator_, "predict_proba"):
            score_fn = _proba_as_scores
        else:
            score_fn = _predict_as_scores

        for i in range(self.n_estimators):
            base_est = self.estimators_[i]
            est_samples = self.estimators_samples_[i]
            est_features = self.estimators_features_[i]

            oob_mask = np.ones(n_samples, dtype=bool)
            oob_mask[est_samples] = False
            oob_indices = indices[oob_mask]

            if len(oob_indices) == 0:
                continue

            oob_scores = score_fn(base_est, x[oob_mask][:, est_features])
            class_idx = np.searchsorted(self.classes_, base_est.classes_)
            scores[oob_indices[:, np.newaxis], class_idx] += oob_scores
            scores_votes[oob_mask] += 1

        self.oob_decision_function_ = safe_divide(
            scores, scores_votes[:, np.newaxis], fill_val=np.nan
        )

        has_oob_votes = scores_votes > 0
        preds = self.oob_decision_function_.argmax(axis=-1)
        self.oob_score_ = accuracy(y[has_oob_votes], preds[has_oob_votes])

    def _check_decision_function(self) -> bool:
        """Decides whether to make `decision_function` available or not."""
        if hasattr(self, "estimator_") and self.estimator_:
            return hasattr(self.estimator_, "decision_function")

        return False

    @_available_if(_check_decision_function)
    def decision_function(self, x: ArrayLike) -> Float2D:
        """Evaluate the decision function for the samples in `x`.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.

        Returns:
            Scores of shape `(n_samples, n_classes)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)

        return self._decision_function(x_arr)

    @_available_if(_check_decision_function)
    def _decision_function(self, x: Float2D) -> Float2D:
        scores_all = Parallel(n_jobs=self.n_jobs_)(
            delayed(getattr(est, "decision_function"))(x[:, features])
            for est, features in zip(
                self.estimators_, self.estimators_features_, strict=True
            )
        )

        return np.mean(scores_all, axis=0)

    def _predict(self, x: Float2D) -> Int1D:
        votes = self._get_votes(x)
        return votes.argmax(axis=-1)

    def _get_votes(self, x: Float2D) -> Int2D:
        """Computes votes using all estimators.

        Returns:
            Votes of shape `(n_samples, n_classes)`.
        """
        n_samples = x.shape[0]

        preds_all = Parallel(n_jobs=self.n_jobs_)(
            delayed(self.estimators_[i].predict)(x[:, self.estimators_features_[i]])
            for i in range(self.n_estimators)
        )

        indices = np.arange(n_samples)
        votes = np.zeros((n_samples, self.n_classes_), dtype=np.int64)
        for est_preds in preds_all:
            votes[indices, est_preds] += 1

        return votes

    def _predict_proba(self, x: Float2D) -> Float2D:
        if hasattr(self.estimator_, "predict_proba"):
            proba_all = Parallel(n_jobs=self.n_jobs_)(
                delayed(getattr(est, "predict_proba"))(x[:, features])
                for est, features in zip(
                    self.estimators_, self.estimators_features_, strict=True
                )
            )

            proba = np.mean(proba_all, axis=0)
        else:
            votes = self._get_votes(x)
            proba = votes / votes.sum(axis=-1, keepdims=True)

        return proba

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        proba = self._predict_proba(x)
        proba_clip = np.clip(proba, NumericalConstants.EPS_64, None)
        return np.log(proba_clip)
