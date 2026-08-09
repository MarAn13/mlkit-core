from typing import Self

import numpy as np

from .base import BaseClassifier
from .utils._logging import scope_logger_level
from .utils._ops import safe_divide
from .utils._typing import (
    Features,
    Probs2D,
    Samples1D,
    TargetLabels,
    VerboseLevel,
    VerboseType,
)
from .utils._validation import _validate_params


class GDA(BaseClassifier):
    """
    GDA implementation.

    Args:
        is_cov_shared: set True for LDA and False for QDA
        verbose: verbosity level
    """

    _parameter_constraints = {
        "is_cov_shared": [bool],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        is_cov_shared: bool = True,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        self.prior_ = None
        self.mean_ = None
        self.log_det_ = None
        self.cov_inv_ = None
        self.is_cov_shared = is_cov_shared

    def _predict(self, x: Features) -> TargetLabels:
        proba = self._predict_proba(x)
        labels = proba.argmax(axis=1)
        return labels

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        log_p_xy = self._log_gaussian(x)
        log_likelihood = log_p_xy + np.log(self.prior_)[:, np.newaxis]

        # log-sum-exp trick (with max for stability)
        max_ll = log_likelihood.max(axis=0, keepdims=True)
        likelihood = np.exp(log_likelihood - max_ll)

        p_x = likelihood.sum(axis=0, keepdims=True)
        proba = safe_divide(likelihood, p_x, fill_val=1.0 / self.prior_.shape[0])
        return proba.T

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns log-probabilities of shape (n_samples, n_classes)
        """
        log_p_xy = self._log_gaussian(x)
        log_likelihood = log_p_xy + np.log(self.prior_)[:, np.newaxis]

        # log-sum-exp trick (with max for stability)
        max_ll = log_likelihood.max(axis=0, keepdims=True)
        log_p_x = max_ll + np.log(
            np.exp(log_likelihood - max_ll).sum(axis=0, keepdims=True)
        )
        log_proba = log_likelihood - log_p_x
        return log_proba.T

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Setting prior statistics.")
            self._set_stats(x, y, sample_weight)
            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _set_stats(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        if sample_weight is None:
            sample_weight = np.ones(x.shape[0], dtype=np.float64)

        classes = np.unique(y)
        self.mean_ = np.array(
            [
                np.average(x[y == c], axis=0, weights=sample_weight[y == c])
                for c in classes
            ]
        )
        cov_ = None
        if self.is_cov_shared:
            cov = np.cov(x.T, aweights=sample_weight, ddof=0)
            cov_ = np.array([cov] * len(classes))
        else:
            cov_ = np.array(
                [
                    np.cov(x[y == c].T, aweights=sample_weight[y == c], ddof=0)
                    for c in classes
                ]
            )
        self.cov_inv_ = np.linalg.pinv(cov_)

        self.prior_ = np.array(
            [sample_weight[y == c].sum() / sample_weight.sum() for c in classes]
        )

        # Using to avoid np.linalg.det error (when singular matrix is encountered)
        # Returns determinants of shape (n_classes,)
        self.log_det_ = np.zeros(cov_.shape[0])
        epsilon = 1e-10
        for i in range(cov_.shape[0]):
            # cov is a full symmetric matrix
            s = np.linalg.svd(
                cov_[i], full_matrices=True, compute_uv=False, hermitian=True
            )
            valid_s = s[s > epsilon]
            # use log for stability on high-dimensional datasets
            self.log_det_[i] = np.log(valid_s).sum()

    def _log_gaussian(self, x: Features):
        """
        Returns log-probabilities of shape (n_classes, n_samples)
        Logarithm is used to prevent overflow for high-dimensional datasets.
        """
        n_features = x.shape[1]
        log_coef = -n_features / 2.0 * np.log(2 * np.pi) - 0.5 * self.log_det_

        x_centered = x[np.newaxis, :, :] - self.mean_[:, np.newaxis, :]
        # optimized Mahalanobis computation
        log_exp = -0.5 * np.sum((x_centered @ self.cov_inv_) * x_centered, axis=-1)
        gaussian = log_coef[:, np.newaxis] + log_exp
        return gaussian
