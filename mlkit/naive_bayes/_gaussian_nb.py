from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike

from mlkit.utils._ops import NumericalConstants, safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
)
from mlkit.utils._validation import Interval, _validate_array

from ._base import BaseNB


class GaussianNB(BaseNB):
    """Gaussian Naive Bayes (Gaussian NB) implementation.

    Gaussian NB classifier is suitable for classification with continuous features.
    Warning: NB is known to be a bad estimator, so the probability outputs should not to be taken too seriously.

    Args:
        class_prior: Prior probabilities of the classes. If specified, the priors are not adjusted according to the data. Expected to be of shape `(n_classes,)` and to sum up to 1.0.
        var_smoothing: Portion of the largest variance of all features that is added to variances for calculation stability.

    Attributes:
        mean_: Mean of each feature per class of shape `(n_classes, n_features)`.
        var_: Variance of each feature per class of shape `(n_classes, n_features)`.
        class_count_: Number of samples encountered for each class during fitting. This value is weighted by the sample weight when provided. Has shape `(n_classes,)`.
        class_log_prior_: Smoothed empirical log probability for each class. Has shape `(n_classes,)`.

    References:
        - Mitchell, T. M. (2020). Machine learning (additional chapter Generative and Discriminative Classifiers: Naive Bayes and Logistic Regression, pp. 3–7). McGraw Hill.
          [PDF](https://www.cs.cmu.edu/~tom/mlbook/NBayesLogReg.pdf)
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        **BaseNB._parameter_constraints,
        "var_smoothing": [Interval(float, 0.0, None, "left")],
    }

    mean_: Float2D
    var_: Float2D

    def __init__(
        self, class_prior: ArrayLike | None = None, var_smoothing: float = 1e-9
    ) -> None:
        super().__init__(class_prior=class_prior)

        self.var_smoothing = var_smoothing

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        n_features = x.shape[1]

        if self.class_prior is not None:
            prior = _validate_array(
                self.class_prior, ndim=1, dtype=np.float64, allow_nan=False
            )
            if prior.shape != (self.n_classes_,):
                raise ValueError(
                    f"Expected class_prior of shape (n_classes,), got {prior.shape}"
                )
            if not np.isclose(prior.sum(), 1.0):
                raise ValueError(
                    f"Expected class_prior to sum up to 1.0, got {prior.sum()}"
                )
        else:
            prior = np.empty(self.n_classes_, dtype=np.float64)
            for k in range(self.n_classes_):
                mask_k = y == k
                prior[k] = sample_weight[mask_k].sum()

            prior /= prior.sum()

        self.class_count_ = np.zeros(self.n_classes_, dtype=np.float64)
        self.mean_ = np.empty((self.n_classes_, n_features), dtype=np.float64)
        self.var_ = np.empty((self.n_classes_, n_features), dtype=np.float64)
        for k in range(self.n_classes_):
            mask_k = y == k
            self.class_count_[k] = sample_weight[mask_k].sum()

            self.mean_[k] = np.average(x[mask_k], weights=sample_weight[mask_k], axis=0)
            self.var_[k] = np.average(
                (x[mask_k] - self.mean_[k]) ** 2, weights=sample_weight[mask_k], axis=0
            )

        # variance smoothing
        max_var = np.var(x, axis=0).max()
        self.var_ += max_var * self.var_smoothing

        # numerical stability
        prior = np.clip(prior, NumericalConstants.EPS_64, None)
        self.class_log_prior_ = np.log(prior)

    def _predict_joint_log_proba(self, x: Float2D) -> Float2D:
        # numerical stability
        var_safe = np.clip(self.var_, NumericalConstants.EPS_64, None)
        log_coef = -0.5 * np.log(2.0 * np.pi * var_safe)
        log_exp = safe_divide(
            -((x[:, np.newaxis, :] - self.mean_) ** 2), 2.0 * var_safe
        )
        log_ll = (log_coef + log_exp).sum(axis=-1)

        log_joint = log_ll + self.class_log_prior_[np.newaxis, :]
        return log_joint
