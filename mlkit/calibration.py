import copy
from typing import Literal, Self

import numpy as np
import scipy.optimize as opt
from sklearn.model_selection import KFold

from .base import BaseClassifier
from .linear_model import LogisticRegressionBinary
from .utils._logging import scope_logger_level
from .utils._typing import (
    Features,
    Logits1D,
    PositiveInt,
    Probs2D,
    Samples1D,
    TargetLabels,
    VerboseLevel,
)
from .utils._validation import Interval, _validate_params


class CalibratedClassifier(BaseClassifier):
    """
    Model calibration implementation supporting both binary (Platt) and multi-class (Temperature).

    Args:
        model: The underlying classifier instance whose raw output margins need to be calibrated to provide reliable 'predict_proba' outputs.
        method: The calibration technique to apply. Platt's scaling for binary and Temperature for multi-class
        cv: The number of splits used by KFold cross-validation
        ensemble: Determines the prediction architecture after fitting.
            If True, preserves all 'cv' sub-models trained on cross-validation folds.
            If False, discards the cross-validation fold sub-models after finding the optimal calibration weights. A single final model is instead cloned and fully trained on 100% of the input data.
    """

    _parameter_constraints = {
        "model": [BaseClassifier],
        "method": ["sigmoid", "temperature"],
        "cv": [Interval(int, 2, None, "left")],
        "ensemble": [bool],
    }

    def __init__(
        self,
        model: BaseClassifier,
        method: Literal["sigmoid", "temperature"],
        cv: PositiveInt = 5,
        ensemble: bool = False,
    ) -> None:
        super().__init__(verbose=VerboseLevel.SILENT)
        # ui
        self.model = model
        self.method = method
        self.cv = cv
        self.ensemble = ensemble
        # internal
        self.logistic_ = None
        self.temperature_ = 1.0
        self.models_ = None
        self.classes_ = None

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)

        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples = x.shape[0]
            self.classes_ = np.unique(y)
            n_classes = len(self.classes_)
            is_multiclass = n_classes > 2

            if (is_multiclass and self.method == "sigmoid") or (
                not is_multiclass and self.method == "temperature"
            ):
                msg = f"'{self.method}' was specified, but y with {n_classes} classes was passed."
                scope_logger.critical(msg)
                raise RuntimeError(msg)

            n_models = int(n_classes * (n_classes - 1) / 2) if is_multiclass else 1
            self.models_ = []
            kfold = KFold(n_splits=self.cv, shuffle=True)

            # out-of-fold scores
            scores = np.zeros((n_samples, n_models))
            fold_models = []
            for train_index, test_index in kfold.split(x):
                model = copy.deepcopy(self.model)
                if hasattr(model, "probability"):
                    model.probability = False

                weights = (
                    sample_weight[train_index] if sample_weight is not None else None
                )
                model.fit(x[train_index], y[train_index], weights)

                fold_scores = model.decision_function(x[test_index])
                if fold_scores.ndim == 1:
                    scores[test_index, 0] = fold_scores
                else:
                    scores[test_index, :] = fold_scores

                fold_models.append(model)

            if is_multiclass:
                self.temperature_ = self._optimize_temperature(scores, y)
            else:
                self.logistic_ = LogisticRegressionBinary(verbose=VerboseLevel.SILENT)
                self.logistic_.fit(scores[:, 0:1], y, sample_weight)

            if self.ensemble:
                self.models_ = fold_models
            else:
                model = copy.deepcopy(self.model)
                if hasattr(model, "probability"):
                    model.probability = False

                model.fit(x, y, sample_weight)
                self.models_ = [model]

            self.is_fitted_ = True
            return self

    def _optimize_temperature(self, scores: np.ndarray, y: np.ndarray) -> float:
        """
        Optimizes the temperature T by minimizing Negative Log-Likelihood (NLL).
        """
        logits = self._convert_ovo_to_logits(scores)
        _, y_indices = np.where(y[:, np.newaxis] == self.classes_)

        def nll_loss(t):
            scaled_logits = logits / t[0]
            proba = self._softmax(scaled_logits)
            # to avoid log(0)
            true_proba = proba[np.arange(len(y)), y_indices]
            true_proba = np.clip(true_proba, 1e-15, 1.0 - 1e-15)
            return -np.log(true_proba).mean()

        # optimize T starting from 1.0
        res = opt.minimize(nll_loss, x0=[1.0], bounds=[(1e-2, 10.0)], method="L-BFGS-B")
        return float(res.x.item())

    def _softmax(self, z: Logits1D) -> Probs2D:
        """
        Numerically stable softmax function to prevent overflow.
        """
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        proba = exp_z / exp_z.sum(axis=1, keepdims=True)
        return proba

    def _convert_ovo_to_logits(self, scores: np.ndarray) -> np.ndarray:
        """
        Aggregates One-vs-One decision scores into a logit-like matrix for Softmax.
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

    def _decision_function(self, x: Features) -> Samples1D:
        """
        Returns the average decision function across all CV folds.
        """
        if self.ensemble:
            return np.mean(
                [model.decision_function(x) for model in self.models_], axis=0
            )
        else:
            return self.models_[0].decision_function(x)

    def _predict(self, x: Features) -> TargetLabels:
        proba = self._predict_proba(x)
        return self.classes_[np.argmax(proba, axis=-1)]

    def _predict_proba(self, x: Features) -> Probs2D:
        scores = self._decision_function(x)

        if len(self.classes_) > 2:
            logits = self._convert_ovo_to_logits(scores)
            return self._softmax(logits / self.temperature_)
        else:
            if scores.ndim == 1:
                scores = scores[:, np.newaxis]
            return self.logistic_.predict_proba(scores[:, 0:1])

    def _predict_log_proba(self, x: Features) -> Probs2D:
        proba = self._predict_proba(x)
        proba = np.log(np.clip(proba, 1e-15, 1.0 - 1e-15))
        return proba
