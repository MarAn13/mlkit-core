import copy
from collections.abc import Callable
from typing import ClassVar, Literal

import numpy as np
import scipy.optimize as opt
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from tqdm.auto import tqdm

from mlkit.base import (
    BaseClassifier,
    ProbabilityMixin,
    _RandomStateMixin,
    _VerboseMixin,
)
from mlkit.linear_model import LogisticRegression
from mlkit.utils._ops import NumericalConstants, expit, safe_divide, softmax
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval


class CalibratedClassifier(
    BaseClassifier, ProbabilityMixin, _RandomStateMixin, _VerboseMixin
):
    """A classifier wrapper that calibrates raw estimator scores into well-calibrated probabilities.

    This class adjusts the output probabilities of a base classifier, mitigating underconfident and overconfident predictions.
    It also enables probability estimation for classifiers that do not natively support it.

    Args:
        estimator: The classifier whose output needs to be calibrated to provide more accurate `predict_proba` outputs.
        method: The method to use for calibration.
            - `"sigmoid"`: Platt's scaling. Fits an independent binary logistic regression model for each class using one-vs-rest strategy
            - `"temperature"`: Temperature scaling. Optimizes a single scalar temperature `T` to scale logits globally via Softmax
        cv: The number of splits used by KFold cross-validation.
        n_jobs: Number of jobs to run in parallel. `None` means 1 unless in a joblib.parallel_backend context. `-1` means using all processors. Base estimator clones are fitted in parallel across cross-validation iterations.
        ensemble: Determines the prediction architecture after fitting.
            - if `True`, preserves all cross-validation fold sub-models and averages their calibrated predictions at inference
            - if `False`, discards the fold sub-models after finding the optimal calibration parameters and trains a single final estimator on 100% of the input data
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        estimators_: Collection of base estimators used to predict raw uncalibrated probabilities. When `ensemble=True`, contains sub-models trained on cross-validation folds. When `ensemble=False`, contains a single estimator trained on the whole dataset.
        calibrators_: Collection of trained calibration components. When `method="sigmoid"`, it is a list of length `n_classes_` containing `LogisticRegression` instances. When `method="temperature"`, it is a list containing a single lambda function which accepts raw logits and computes calibrated probabilities.
        n_jobs_: Effective number of jobs to run in parallel.
    """

    _parameter_constraints: ClassVar[dict] = {
        "estimator": (BaseClassifier,),
        "method": ("sigmoid", "temperature"),
        "cv": (Interval(int, 2, None, "left"),),
        "n_jobs": (-1, Interval(int, 1, None, "left"), None),
        "ensemble": (bool,),
        "verbose": (VerboseType,),
        "random_state": (RandomStateType,),
    }

    estimators_: list[BaseClassifier]
    calibrators_: list[LogisticRegression | Callable[[Float2D], Float2D]]
    n_jobs_: int

    def __init__(
        self,
        estimator: BaseClassifier,
        method: Literal["sigmoid", "temperature"],
        cv: int = 5,
        n_jobs: int | None = None,
        ensemble: bool = False,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__()

        self.estimator = estimator
        self.method = method
        self.cv = cv
        self.n_jobs = n_jobs
        self.ensemble = ensemble
        self.random_state = random_state
        self.verbose = verbose

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        n_samples = x.shape[0]

        if self.n_jobs is None:
            self.n_jobs_ = 1
        else:
            self.n_jobs_ = self.n_jobs

        sklearn_seed = self._rng.integers(0, np.iinfo(np.int32).max, endpoint=True)
        kfold = KFold(n_splits=self.cv, shuffle=True, random_state=sklearn_seed)

        # out-of-fold uncalibrated probabilities
        proba_raw = np.zeros((n_samples, self.n_classes_), dtype=np.float64)

        with Parallel(n_jobs=self.n_jobs_) as parallel:
            results = parallel(
                delayed(_fit_and_predict_fold)(
                    base_estimator=self.estimator,
                    x=x,
                    y=y,
                    sample_weight=sample_weight,
                    train_indices=train_indices,
                    test_indices=test_indices,
                    classes=self.classes_,
                    n_classes=self.n_classes_,
                    ensemble=self.ensemble,
                )
                for train_indices, test_indices in tqdm(
                    kfold.split(x),
                    desc="Training base estimators...",
                    mininterval=0.5,
                    disable=self._verbose == VerboseLevel.SILENT,
                )
            )

        self.estimators_ = []
        for test_indices, fold_proba, estimator in results:
            proba_raw[test_indices, :] = fold_proba

            if self.ensemble:
                self.estimators_.append(estimator)

        self.estimators_ = []
        for train_indices, test_indices in kfold.split(x):
            estimator = copy.deepcopy(self.estimator)
            estimator.fit(
                x[train_indices], y[train_indices], sample_weight[train_indices]
            )

            proba_raw[test_indices, :] = _predict_proba_uncalibrated(
                estimator=estimator,
                x=x[test_indices],
                classes=self.classes_,
                n_classes=self.n_classes_,
            )

            if self.ensemble:
                self.estimators_.append(estimator)

        if not self.ensemble:
            estimator = copy.deepcopy(self.estimator)
            estimator.fit(x, y, sample_weight)
            self.estimators_ = [estimator]

        self.calibrators_ = []
        match self.method:
            case "sigmoid":
                for c1 in range(self.n_classes_):
                    mask_c = y == c1
                    y_c = np.zeros(n_samples, dtype=np.int64)
                    y_c[mask_c] = 1

                    calibrator = LogisticRegression(verbose=VerboseLevel.SILENT)
                    calibrator.fit(proba_raw[:, c1].reshape(-1, 1), y_c)
                    self.calibrators_.append(calibrator)

            case "temperature":
                temperature = self._optimize_temperature(y, proba_raw)
                self.calibrators_.append(
                    lambda logits: softmax(
                        safe_divide(logits, temperature, fill_val=0.0)
                    )
                )

    def _optimize_temperature(self, y: Int1D, proba_raw: Float2D) -> float:
        """Optimizes the temperature `T` by minimizing Negative Log-Likelihood (NLL).

        Args:
            y: Targets of shape `(n_samples,)`.
            proba_raw: Uncalibrated predicted probabilities from the base estimators obtained via out-of-fold CV. Has shape `(n_samples, n_classes)`.

        Returns:
            Optimized scalar temperature value `T`.
        """
        proba_raw_clip = np.clip(proba_raw, NumericalConstants.EPS_64, None)
        logits = np.log(proba_raw_clip)

        _, y_indices = np.where(y[:, np.newaxis] == self.classes_)
        n_samples = len(y)
        indices = np.arange(n_samples)

        def nll_loss(t):
            scaled_logits = logits / t[0]

            proba = softmax(scaled_logits, axis=-1)
            proba = proba[indices, y_indices]

            # to avoid log(0)
            proba_clip = np.clip(proba, NumericalConstants.EPS_64, None)
            return -np.log(proba_clip).mean()

        # optimize T starting from 1.0
        res = opt.minimize(nll_loss, x0=[1.0], bounds=[(1e-2, 10.0)], method="L-BFGS-B")
        return float(res.x.item())

    def _predict(self, x: Float2D) -> Int1D:
        proba = self._predict_proba(x)
        class_idx = np.argmax(proba, axis=-1)
        return self.classes_[class_idx]

    def _predict_proba(self, x: Float2D) -> Float2D:
        n_samples = x.shape[0]
        proba = np.zeros((n_samples, self.n_classes_), dtype=np.float64)

        for estimator in self.estimators_:
            proba_raw = _predict_proba_uncalibrated(
                estimator=estimator,
                x=x,
                classes=self.classes_,
                n_classes=self.n_classes_,
            )

            match self.method:
                case "sigmoid":
                    proba_calibrated = np.zeros(
                        (n_samples, self.n_classes_), dtype=np.float64
                    )
                    for k, calibrator in enumerate(self.calibrators_):
                        proba_calibrated[:, k] += calibrator.predict_proba(
                            proba_raw[:, k].reshape(-1, 1)
                        )[:, 1]

                    # normalize as calibrators were trained independently
                    proba_calibrated = safe_divide(
                        proba_calibrated,
                        proba_calibrated.sum(axis=-1, keepdims=True),
                        fill_val=0.0,
                    )
                    proba += proba_calibrated

                case "temperature":
                    func = self.calibrators_[0]
                    proba_raw_clip = np.clip(proba_raw, NumericalConstants.EPS_64, None)
                    logits_raw = np.log(proba_raw_clip)
                    proba += func(logits_raw)

        # normalize
        proba /= len(self.estimators_)

        return proba

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        proba = self._predict_proba(x)
        proba_clip = np.clip(proba, NumericalConstants.EPS_64, None)
        return np.log(proba_clip)


def _predict_proba_uncalibrated(
    estimator: BaseClassifier, x: Float2D, classes: Int1D, n_classes: int
) -> Float2D:
    """Predicts uncalibrated probabilities using an estimator.

    Args:
        estimator: Base estimator instance.
        x: Features of shape `(n_samples, n_features)`.
        classes: Sorted classes of shape `(n_classes,)`.
        n_classes: Number of classes.

    Returns:
        Uncalibrated probabilities of shape `(n_samples, n_classes)`.
    """
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(x)

    elif hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(x)

        if scores.ndim == 1:
            # binary
            proba_pos = expit(scores)
            return np.stack([1.0 - proba_pos, proba_pos], axis=1)
        else:
            # multiclass
            return softmax(scores)

    else:
        est_preds = estimator.predict(x)
        class_idx = np.searchsorted(classes, est_preds)

        n_samples = x.shape[0]
        proba_hard = np.zeros((n_samples, n_classes), dtype=np.float64)
        proba_hard[np.arange(n_samples), class_idx] = 1.0
        return proba_hard


def _fit_and_predict_fold(
    base_estimator: BaseClassifier,
    x: Float2D,
    y: Int1D,
    sample_weight: Float1D,
    train_indices: Int1D,
    test_indices: Int1D,
    classes: Int1D,
    n_classes: int,
    ensemble: bool,
):
    """Fit a single base estimator in parallel.

    This function is executed concurrently via `joblib.Parallel`.
    """
    estimator = copy.deepcopy(base_estimator)
    estimator.fit(x[train_indices], y[train_indices], sample_weight[train_indices])

    fold_proba = _predict_proba_uncalibrated(
        estimator=estimator, x=x[test_indices], classes=classes, n_classes=n_classes
    )

    return test_indices, fold_proba, (estimator if ensemble else None)
