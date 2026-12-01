from typing import ClassVar, Literal

import numpy as np

from mlkit.base import BaseClassifier, ProbabilityMixin, _RandomStateMixin
from mlkit.utils._ops import NumericalConstants
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
)


class DummyClassifier(BaseClassifier, ProbabilityMixin, _RandomStateMixin):
    """A dummy classifier that makes predictions using simple baseline strategies.

    This classifier is useful as a simple baseline to compare with other, more complex classifiers.

    Args:
        strategy: Strategy to use to generate predictions.
            - `"most_frequent"`: The predict method always returns the most frequent class label in the observed `y` argument passed to `fit`. The `predict_proba` method returns the matching one-hot encoded vector.
            - `"prior"`: The `predict` method always returns the most frequent class label in the observed `y` argument passed to `fit` (like `"most_frequent"`). `predict_proba` always returns the empirical class distribution of `y` also known as the empirical class prior distribution.
            - `"stratified"`: The `predict_proba` method randomly samples one-hot vectors from a multinomial distribution parametrized by the empirical class prior probabilities. The `predict` method returns the class label which got probability one in the one-hot vector of `predict_proba`. Each sampled row of both methods is therefore independent and identically distributed.
            - `"uniform"`: Generates predictions uniformly at random from the list of unique classes observed in `y`, i.e. each class has equal probability.
            - `"constant"`: Always predicts a constant label that is provided by the user. This is useful for metrics that evaluate a non-majority class.
        constant: The explicit constant as predicted by the `"constant"` strategy. This parameter is useful only for the `"constant"` strategy.
        random_state: Controls the randomness to generate the predictions when `strategy="stratified"` or `strategy="uniform"`.

    Attributes:
        class_prior_: Frequency of each class observed in `y` of shape `(n_classes,)`.
    """

    _parameter_constraints: ClassVar[dict] = {
        "strategy": ("most_frequent", "prior", "stratified", "uniform", "constant"),
        "constant": (int, float, None),
        "random_state": (RandomStateType,),
    }

    class_prior_: Float1D

    def __init__(
        self,
        strategy: Literal[
            "most_frequent", "prior", "stratified", "uniform", "constant"
        ] = "prior",
        constant: int | float | None = None,
        random_state: RandomStateType = None,
    ) -> None:
        super().__init__()

        self.strategy = strategy
        self.constant = constant
        self.random_state = random_state

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        cls_counts = np.zeros(self.n_classes_, dtype=np.float64)
        for cls_idx, cls_name in enumerate(self.classes_):
            mask = y == cls_name
            cls_counts[cls_idx] = sample_weight[mask].sum()

        if self.strategy == "constant":
            if self.constant is None:
                raise ValueError(
                    "Strategy 'constant' was specified but the constant was not provided"
                )
            if self.constant not in self.classes_:
                raise ValueError(
                    "Strategy 'constant' was specified but the provided constant does not appear in class labels"
                )

        self.class_prior_ = cls_counts / cls_counts.sum()

    def _predict(self, x: Float2D) -> Int1D:
        proba = self._predict_proba(x)
        preds = np.argmax(proba, axis=1)
        return self.classes_[preds]

    def _predict_proba(self, x: Float2D) -> Float2D:
        n_samples = x.shape[0]
        match self.strategy:
            case "most_frequent":
                cls_idx = np.argmax(self.class_prior_)
                proba = np.zeros((n_samples, self.n_classes_), dtype=np.float64)
                proba[:, cls_idx] = 1.0

            case "prior":
                proba = self.class_prior_ / self.class_prior_.sum()
                proba = np.tile(proba, (n_samples, 1))

            case "stratified":
                p = self.class_prior_ / self.class_prior_.sum()
                proba = self._rng.multinomial(1, p, size=n_samples).astype(np.float64)

            case "uniform":
                cls_indices = self._rng.integers(0, self.n_classes_, size=n_samples)
                proba = np.zeros((n_samples, self.n_classes_), dtype=np.float64)
                proba[np.arange(n_samples), cls_indices] = 1.0

            case "constant":
                proba = self.classes_ == self.constant
                proba = np.tile(proba, (n_samples, 1)).astype(np.float64)

        return proba

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        proba = self.predict_proba(x)
        proba_clip = np.clip(proba, NumericalConstants.EPS_64, None)
        return np.log(proba_clip)
