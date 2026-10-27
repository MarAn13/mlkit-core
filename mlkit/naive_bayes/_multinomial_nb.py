from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import BaseClassifier, ProbabilityMixin
from mlkit.utils._ops import EPS
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
)
from mlkit.utils._validation import Interval


class MultinomialNB(BaseClassifier, ProbabilityMixin):
    """Multinomial Naive Bayes (Multinomial NB) implementation.

    Multinomial NB classifier is suitable for classification with discrete features.
    Either integer- or floating-valued features can be passed, but all must be non-negative.
    Warning: NB is known to be a bad estimator, so the probability outputs should not to be taken too seriously.

    Args:
        alpha: Additive smoothing parameter. Set `alpha=0` and `force_alpha=True` for no smoothing.
        force_alpha: If `False` and `alpha` is less than 1e-10, it will set `alpha` to 1e-10. If `True`, `alpha` will remain unchanged. This may cause numerical errors if `alpha` is too close to 0.
        fit_prior: Whether to learn class prior probabilities or not. If `False`, a uniform prior will be used.
        class_prior: Prior probabilities of the classes. If specified, the priors are not adjusted according to the data.

    Attributes:
        alpha_: Effective `alpha` of shape `(n_features,)`. When scalar `alpha` is passed, the array is filled with it.
        class_count_: Number of samples encountered for each class during fitting. This value is weighted by the sample weight when provided. Has shape `(n_classes,)`.
        class_log_prior_: Smoothed empirical log probability for each class. Has shape `(n_classes,)`.
        feature_count_: Number of samples encountered for each (class, feature) during fitting. This value is weighted by the sample weight when provided. Has shape `(n_classes, n_features)`.
        feature_log_prob_: Empirical log probability of features given a class, `P(x_i|y)`. Has shape `(n_classes, n_features)`.
    """

    _parameter_constraints: ClassVar[dict] = {
        "alpha": (Interval(float, 0.0, None, "neither"), Float1D),
        "force_alpha": (bool,),
        "fit_prior": (bool,),
        "class_prior": (Float1D, None),
    }

    alpha_: Float1D
    class_count_: Float1D
    class_log_prior_: Float1D
    feature_count_: Float2D
    feature_log_prob_: Float2D

    def __init__(
        self,
        alpha: float | Float1D = 1.0,
        force_alpha: bool = True,
        fit_prior: bool = True,
        class_prior: Float1D | None = None,
    ) -> None:
        super().__init__()

        self.alpha = alpha
        self.force_alpha = force_alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        if (x < 0.0).any():
            raise ValueError("Expected non-negative values in x")

        n_features = x.shape[1]

        match self.alpha:
            case float():
                self.alpha_ = np.full(
                    n_features, fill_value=self.alpha, dtype=np.float64
                )
            case np.ndarray():
                if self.alpha.size != n_features:
                    raise ValueError(
                        f"Expected floating-point alpha or alpha of shape (n_features,), got {self.alpha.shape} shape"
                    )

                self.alpha_ = self.alpha

        if not self.force_alpha:
            self.alpha_ = np.clip(self.alpha_, 1e-10, None)

        prior = np.empty(self.n_classes_, dtype=np.float64)
        if self.class_prior is not None:
            if self.class_prior.size != self.n_classes_:
                raise ValueError(
                    f"Expected class_prior of shape (n_classes,), got {self.class_prior.shape} shape"
                )
            if not np.isclose(self.class_prior.sum(), 1.0):
                raise ValueError(
                    f"Expected class_prior to sum up to 1.0, got {self.class_prior.sum()}"
                )

            prior[:] = self.class_prior
        else:
            if self.fit_prior:
                for k in range(self.n_classes_):
                    mask_k = y == k
                    prior[k] = sample_weight[mask_k].sum()

                prior /= prior.sum()
            else:
                prior.fill(1.0 / self.n_classes_)

        self.class_count_ = np.zeros(self.n_classes_, dtype=np.float64)
        self.feature_count_ = np.zeros((self.n_classes_, n_features), dtype=np.float64)
        theta = np.zeros((self.n_classes_, n_features), dtype=np.float64)
        for k in range(self.n_classes_):
            mask_k = y == k
            self.class_count_[k] = sample_weight[mask_k].sum()
            N_k = (x[mask_k] * sample_weight[mask_k][:, np.newaxis]).sum(axis=0)
            self.feature_count_[k] = N_k
            theta[k] = (N_k + self.alpha_) / (N_k.sum() + self.alpha_.sum())

        # numerical stability
        prior = np.clip(prior, EPS.SMOOTH, None)
        self.class_log_prior_ = np.log(prior)
        self.feature_log_prob_ = np.log(theta)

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
        proba = self._predict_proba(x)
        # to avoid log(0)
        proba = np.clip(proba, EPS.SMOOTH, None)
        log_proba = np.log(proba)
        return log_proba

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

    def _predict_joint_log_proba(self, x: Float2D) -> Float2D:
        log_likelihood = x @ self.feature_log_prob_.T
        log_joint = log_likelihood + self.class_log_prior_[np.newaxis, :]
        return log_joint
