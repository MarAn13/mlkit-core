from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike

from mlkit.utils._ops import NumericalConstants
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
)
from mlkit.utils._validation import Interval, _validate_array

from ._base import BaseNB


class BernoulliNB(BaseNB):
    """Bernoulli Naive Bayes (Bernoulli NB) implementation.

    Bernoulli NB classifier is suitable for classification with binary features.

    Either integer- or floating-valued features can be passed. If they are not binary, they will be mapped to boolean values according to the `binarize` parameter.
    If `binarize=None`, the input data is presumed to already consist of binary vectors.

    Warning: NB is known to be a bad estimator, so the probability outputs should not to be taken too seriously.

    Args:
        alpha: Additive smoothing parameter. Set `alpha=0` and `force_alpha=True` for no smoothing. Can also be passed as an array-like of shape `(n_features,)`.
        force_alpha: If `False` and `alpha` is less than 1e-10, it will set `alpha` to 1e-10. If `True`, `alpha` will remain unchanged. This may cause numerical errors if `alpha` is too close to 0.
        binarize: Threshold for binarizing (mapping to booleans) of sample features. If `None`, input is presumed to already consist of binary vectors.
        fit_prior: Whether to learn class prior probabilities or not. If `False`, a uniform prior will be used.
        class_prior: Prior probabilities of the classes. If specified, the priors are not adjusted according to the data. Expected to be of shape `(n_classes,)` and to sum up to 1.0.

    Attributes:
        alpha_: Effective `alpha` of shape `(n_features,)`. When scalar `alpha` is passed, the array is filled with it.
        class_count_: Number of samples encountered for each class during fitting. This value is weighted by the sample weight when provided. Has shape `(n_classes,)`.
        class_log_prior_: Smoothed empirical log probability for each class. Has shape `(n_classes,)`.
        feature_count_: Number of samples encountered for each (class, feature) during fitting. This value is weighted by the sample weight when provided. Has shape `(n_classes, n_features)`.
        feature_log_prob_: Empirical log probability of features given a class, `P(x_i|y)`. Has shape `(n_classes, n_features)`.

    References:
        - Mitchell, T. M. (2020). Machine learning (additional chapter Generative and Discriminative Classifiers: Naive Bayes and Logistic Regression, pp. 3-7). McGraw Hill.
          [PDF](https://www.cs.cmu.edu/~tom/mlbook/NBayesLogReg.pdf)
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        **BaseNB._parameter_constraints,
        "alpha": [Interval(float, 0.0, None, "neither"), ArrayLike],
        "force_alpha": [bool],
        "binarize": [float, None],
        "fit_prior": [bool],
    }

    alpha_: Float1D
    feature_count_: Float2D
    feature_log_prob_: Float2D

    def __init__(
        self,
        alpha: float | ArrayLike = 1.0,
        force_alpha: bool = True,
        binarize: float | None = 0.0,
        fit_prior: bool = True,
        class_prior: ArrayLike | None = None,
    ) -> None:
        super().__init__(class_prior=class_prior)

        self.alpha = alpha
        self.force_alpha = force_alpha
        self.binarize = binarize
        self.fit_prior = fit_prior

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        if (x < 0.0).any():
            raise ValueError("Expected non-negative values in x")

        n_features = x.shape[1]

        if self.binarize is None:
            has_more_than_two = any(
                np.unique_values(x[:, i]).size > 2 for i in range(n_features)
            )
            if has_more_than_two:
                raise ValueError("Expected boolean features when binarize=None")

        x = self._binarize(x)

        match self.alpha:
            case float():
                self.alpha_ = np.full(
                    n_features, fill_value=self.alpha, dtype=np.float64
                )
            case _:
                alpha_ = _validate_array(
                    self.alpha, ndim=1, dtype=np.float64, allow_nan=False
                )
                if alpha_.shape != (n_features,):
                    raise ValueError(
                        f"Expected alpha of shape (n_features,), got {alpha_.shape}"
                    )
                if alpha_ > NumericalConstants.EPS_64:
                    raise ValueError("Expected positive alpha")

        if not self.force_alpha:
            self.alpha_ = np.clip(self.alpha_, 1e-10, None)

        if self.class_prior is not None:
            prior = _validate_array(
                self.class_prior, ndim=1, dtype=np.float64, allow_nan=False
            )
            if prior.size != self.n_classes_:
                raise ValueError(
                    f"Expected class_prior of shape (n_classes,), got {prior.shape}"
                )
            if not np.isclose(prior.sum(), 1.0):
                raise ValueError(
                    f"Expected class_prior to sum up to 1.0, got {prior.sum()}"
                )
        else:
            prior = np.empty(self.n_classes_, dtype=np.float64)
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
            theta[k] = (N_k + self.alpha_) / (self.class_count_[k] + 2.0 * self.alpha_)

        # numerical stability
        prior = np.clip(prior, NumericalConstants.EPS_64, None)
        self.class_log_prior_ = np.log(prior)
        self.feature_log_prob_ = np.log(theta)

    def _binarize(self, x: Float2D) -> Float2D:
        if self.binarize is None:
            return x
        else:
            return np.where(x > self.binarize, 1, 0)

    def _predict_joint_log_proba(self, x: Float2D) -> Float2D:
        x = self._binarize(x)
        log_likelihood = (
            x @ self.feature_log_prob_.T
            + (1.0 - x) @ np.log1p(-np.exp(self.feature_log_prob_)).T
        )
        log_joint = log_likelihood + self.class_log_prior_[np.newaxis, :]
        return log_joint
