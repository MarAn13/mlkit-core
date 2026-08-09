from typing import Self

import numpy as np

from .base import BaseClassifier
from .utils._logging import scope_logger_level
from .utils._typing import (
    Features,
    PositiveFloat,
    Probs1D,
    Probs2D,
    Samples1D,
    TargetLabels,
    VerboseLevel,
    VerboseType,
)
from .utils._validation import Interval, _validate_params


class MultinomialNB(BaseClassifier):
    """
    MultinomialNB implementation adhering to sklearn's interface.

    Args:
        alpha: smoothing parameter
        force_alpha: force minimal bound on alpha
        fit_prior: uniform or data-adjusted
        class_prior: user-provided prior
        verbose: verbosity level
    """

    _parameter_constraints = {
        "alpha": [Interval(float, 0.0, None, "neither")],
        "force_alpha": [bool],
        "fit_prior": [bool],
        "class_prior": [Probs1D, None],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        alpha: PositiveFloat = 1.0,
        force_alpha: bool = True,
        fit_prior: bool = True,
        class_prior: Probs1D | None = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        # internally created
        self.classes_ = None
        self.n_classes_ = None
        self.class_count_ = None
        self.class_log_prior_ = None
        self.feature_count_ = None
        self.feature_log_prob_ = None
        # ui
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior

    def _predict(self, x: Features) -> TargetLabels:
        log_joint = self._predict_joint_log_proba(x)
        class_indices = np.argmax(log_joint, axis=1)
        preds = self.classes_[class_indices]
        return preds

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Computes class probabilities of shape (n_samples, n_classes).
        Warning: NB is known to be a bad estimator,
          so the probability outputs should not to be taken too seriously.
        """
        log_joint = self._predict_joint_log_proba(x)
        # numerical stability
        z = log_joint - log_joint.max(axis=1, keepdims=True)
        joint = np.exp(z)
        joint_sum = joint.sum(axis=1)
        # assigns uniform probs as fallback
        # if all joint probs are zero (underflow or data sparsity)
        mask_zero = joint_sum == 0
        if mask_zero.any():
            joint[mask_zero, :] = 1 / self.n_classes_
            joint_sum[mask_zero] = 1
        proba = joint / joint_sum[:, np.newaxis]
        return proba

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Computes class log-probabilities of shape (n_samples, n_classes).
        Warning: NB is known to be a bad estimator,
          so the probability outputs should not to be taken too seriously.
        """
        proba = self._predict_proba(x)
        # to avoid log(0)
        proba = np.clip(proba, 1e-15, None)
        log_proba = np.log(proba)
        return log_proba

    def predict_joint_log_proba(self, x: Features) -> Probs2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._predict_joint_log_proba(x)

    def _predict_joint_log_proba(self, x: Features) -> Probs2D:
        """
        Computes joint probability p(x,y) of shape (n_samples, n_classes).
        """
        # original equation for the joint probability is as follows:
        #   for i in range(self.n_classes_):
        #     likelihood_c = np.prod(self.thetas[i] ** x, axis=1)
        #     joint[:, i] = likelihood_c * self.priors[i]
        # to prevent underflow/overflow the logs were used
        log_likelihood = x @ self.feature_log_prob_.T
        log_joint = log_likelihood + self.class_log_prior_[np.newaxis, :]
        return log_joint

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Setting prior statistics.")
            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.size
            if not self.force_alpha:
                self.alpha = np.clip(self.alpha, 1e-10, None)

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        if sample_weight is None:
            sample_weight = np.ones(x.shape[0], dtype=np.float64)

        n_features = x.shape[1]

        prior = None
        if self.fit_prior:
            prior = np.zeros((self.n_classes_))
            for i, c in enumerate(self.classes_):
                mask_c = y == c
                prior[i] = sample_weight[mask_c].sum()
            prior /= prior.sum()
        elif self.class_prior is not None:
            prior = self.class_prior
        else:
            prior = np.full((self.n_classes_), 1 / self.n_classes_)

        self.class_count_ = np.zeros((self.n_classes_), dtype=np.float64)
        self.feature_count_ = np.zeros((self.n_classes_, n_features), dtype=np.float64)
        theta = np.zeros((self.n_classes_, n_features))
        for i, c in enumerate(self.classes_):
            mask_c = y == c
            self.class_count_[i] = sample_weight[mask_c].sum()
            N_c = (x[mask_c] * sample_weight[mask_c][:, np.newaxis]).sum(axis=0)
            self.feature_count_[i] = N_c
            theta[i] = (N_c + self.alpha) / (N_c.sum() + self.alpha * n_features)

        # numerical stability (avoid zeros in log)
        prior = np.clip(prior, 1e-15, None)
        self.class_log_prior_, self.feature_log_prob_ = np.log(prior), np.log(theta)
