import copy
from typing import Literal

import numpy as np
import scipy.optimize as opt
from sklearn.model_selection import KFold

from .base import BaseClassifier, ProbabilityMixin
from .linear_model import LogisticRegression
from .utils._ops import EPS, softmax
from .utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from .utils._validation import Interval


class CalibratedClassifier(BaseClassifier, ProbabilityMixin):
    """Classifier calibrator model implementation.

    Supports both binary (Platt) and multi-class (Temperature).

    Args:
        model: The underlying classifier instance whose raw output margins need to be calibrated to provide reliable `predict_proba` outputs.
        method: The calibration technique to apply. Platt's scaling for binary and Temperature for multi-class.
        cv: The number of splits used by KFold cross-validation.
        ensemble: Determines the prediction architecture after fitting.
            If `True`, preserves all cv sub-models trained on cross-validation folds.
            If `False`, discards the cross-validation fold sub-models after finding the optimal calibration weights. A single final model is instead cloned and fully trained on 100% of the input data.
        verbose: Verbosity level.
        random_state: Random state.
    """

    _parameter_constraints = {
        "model": [BaseClassifier],
        "method": ["sigmoid", "temperature"],
        "cv": [Interval(int, 2, None, "left")],
        "ensemble": [bool],
        "verbose": [VerboseType],
        "random_state": [RandomStateType],
    }

    logistic_: LogisticRegression | None
    temperature_: float | None
    models_: list[BaseClassifier]

    def __init__(
        self,
        model: BaseClassifier,
        method: Literal["sigmoid", "temperature"],
        cv: int = 5,
        ensemble: bool = False,
        verbose: VerboseType = VerboseLevel.SILENT,
        random_state: RandomStateType = None,
    ) -> None:
        super().__init__(random_state=random_state, verbose=verbose)

        self.model = model
        self.method = method
        self.cv = cv
        self.ensemble = ensemble
        self.verbose = verbose
        self.random_state = random_state

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        n_samples = x.shape[0]
        is_multiclass = self.n_classes_ > 2

        if (is_multiclass and self.method == "sigmoid") or (
            not is_multiclass and self.method == "temperature"
        ):
            msg = f"Expected {'multiclass' if is_multiclass else 'binary'} as {self.method!r} was specified, got 'y' with {self.n_classes_} classes"
            raise RuntimeError(msg)

        n_models = (
            int(self.n_classes_ * (self.n_classes_ - 1) / 2) if is_multiclass else 1
        )
        self.models_ = []
        sklearn_seed = self._rng.integers(0, np.iinfo(np.int32).max, endpoint=True)
        kfold = KFold(n_splits=self.cv, shuffle=True, random_state=sklearn_seed)

        # out-of-fold scores
        scores = np.zeros((n_samples, n_models), dtype=np.float64)
        fold_models = []
        for train_index, test_index in kfold.split(x):
            model = copy.deepcopy(self.model)
            weights = sample_weight[train_index] if sample_weight is not None else None
            model.fit(x[train_index], y[train_index], weights)

            fold_scores = self._get_scores(model, x[test_index])
            if fold_scores.ndim == 1:
                scores[test_index, 0] = fold_scores
            else:
                scores[test_index, :] = fold_scores

            fold_models.append(model)

        if is_multiclass:
            self.logistic_ = None
            self.temperature_ = self._optimize_temperature(scores, y)
        else:
            self.logistic_ = LogisticRegression(verbose=VerboseLevel.SILENT)
            self.logistic_.fit(scores[:, 0:1], y, sample_weight)
            self.temperature_ = None

        if self.ensemble:
            self.models_ = fold_models
        else:
            model = copy.deepcopy(self.model)
            model.fit(x, y, sample_weight)
            self.models_ = [model]

    def _optimize_temperature(self, scores: Float2D, y: Int1D) -> float:
        """Optimizes the temperature T by minimizing Negative Log-Likelihood (NLL)."""
        logits = self._convert_ovo_to_logits(scores)
        _, y_indices = np.where(y[:, np.newaxis] == self.classes_)

        def nll_loss(t):
            scaled_logits = logits / t[0]
            proba = softmax(scaled_logits, axis=-1)
            # to avoid log(0)
            true_proba = proba[np.arange(len(y)), y_indices]
            true_proba = np.clip(true_proba, EPS.SMOOTH, 1.0 - EPS.SMOOTH)
            return -np.log(true_proba).mean()

        # optimize T starting from 1.0
        res = opt.minimize(nll_loss, x0=[1.0], bounds=[(1e-2, 10.0)], method="L-BFGS-B")
        return float(res.x.item())

    def _convert_ovo_to_logits(self, scores: Float2D) -> Float2D:
        """Aggregates One-vs-One decision scores into a logit-like matrix for Softmax.

        Each OvO score (i vs j) contributes positively to class i and negatively to class j.
        """
        n_samples = scores.shape[0]
        n_classes = len(self.classes_)

        logits = np.zeros((n_samples, n_classes))
        col_idx = 0
        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                # boundary for class i vs class j
                boundary_scores = scores[:, col_idx]
                logits[:, i] -= boundary_scores
                logits[:, j] += boundary_scores
                col_idx += 1
        return logits

    def _predict(self, x: Float2D) -> Int1D:
        proba = self._predict_proba(x)
        return self.classes_[np.argmax(proba, axis=-1)]

    def _predict_proba(self, x: Float2D) -> Float2D:
        if self.ensemble:
            scores = np.mean(
                [self._get_scores(model, x) for model in self.models_], axis=0
            )
        else:
            scores = self._get_scores(self.models_[0], x)

        if scores.ndim == 1:
            scores = scores[:, np.newaxis]

        if len(self.classes_) > 2:
            logits = self._convert_ovo_to_logits(scores)
            return softmax(logits / self.temperature_)
        else:
            return self.logistic_.predict_proba(scores[:, 0:1])

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        proba = self._predict_proba(x)
        proba = np.log(np.clip(proba, EPS.SMOOTH, 1.0 - EPS.SMOOTH))
        return proba

    def _get_scores(
        self, model: BaseClassifier, x: Float2D, ensure_2d=False
    ) -> Float1D | Float2D:
        if hasattr(model, "decision_function"):
            scores = model.decision_function(x)
        else:
            scores = model.predict_proba(x)

        return scores
