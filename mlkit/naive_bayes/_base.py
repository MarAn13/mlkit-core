from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import BaseClassifier, ProbabilityMixin
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
)


class BaseNB(BaseClassifier, ProbabilityMixin, ABC):
    """Abstract Naive Bayes (NB) implementation.

    Args:
        class_prior: Prior probabilities of the classes. If specified, the priors are not adjusted according to the data. Expected to be of shape `(n_classes,)` and to sum up to 1.0.

    Attributes:
        class_count_: Number of samples encountered for each class during fitting. This value is weighted by the sample weight when provided. Has shape `(n_classes,)`.
        class_log_prior_: Smoothed empirical log probability for each class. Has shape `(n_classes,)`.

    References:
        - Mitchell, T. M. (2020). Machine learning (additional chapter Generative and Discriminative Classifiers: Naive Bayes and Logistic Regression, pp. 3–7). McGraw Hill.
          https://www.cs.cmu.edu/~tom/mlbook/NBayesLogReg.pdf
    """

    _parameter_constraints: ClassVar[dict] = {
        "class_prior": (Float1D, None),
    }

    class_count_: Float1D
    class_log_prior_: Float1D

    def __init__(
        self,
        class_prior: Float1D | None = None,
    ) -> None:
        super().__init__()

        self.class_prior = class_prior

    def _predict(self, x: Float2D) -> Int1D:
        log_joint = self._predict_joint_log_proba(x)
        class_idx = np.argmax(log_joint, axis=1)
        return self.classes_[class_idx]

    def _predict_proba(self, x: Float2D) -> Float2D:
        log_joint = self._predict_joint_log_proba(x)
        # numerical stability
        z = log_joint - log_joint.max(axis=1, keepdims=True)
        joint = np.exp(z)
        joint_sum = joint.sum(axis=1)

        # if all joint probs are zero (underflow or data sparsity)
        # assign uniform probs as fallback
        mask_zero = np.isclose(joint_sum, 0.0)
        if mask_zero.any():
            joint[mask_zero, :] = 1.0 / self.n_classes_
            joint_sum[mask_zero] = 1.0

        proba = joint / joint_sum[:, np.newaxis]
        return proba

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        log_joint = self._predict_joint_log_proba(x)
        log_max = log_joint.max(axis=1, keepdims=True)
        log_sum_exp = log_max + np.log(
            np.exp(log_joint - log_max).sum(axis=1, keepdims=True)
        )
        return log_joint - log_sum_exp

    def predict_joint_log_proba(self, x: ArrayLike) -> Float2D:
        """Joint log-probability estimates for each class.

        Args:
            x: Features of shape `(n_samples, n_features)`.

        Returns:
            Joint log-probabilities of shape `(n_samples, n_classes)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)

        return self._predict_joint_log_proba(x_arr)

    @abstractmethod
    def _predict_joint_log_proba(self, x: Float2D) -> Float2D: ...
