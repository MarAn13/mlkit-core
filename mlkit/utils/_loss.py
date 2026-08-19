from abc import ABC, abstractmethod

import numpy as np

from ._ops import EPS, expit, logit, safe_divide, softmax
from ._typing import (
    Float1D,
    Float2D,
    Gradient1D,
    Gradient2D,
    Int2D,
    NonNegativeFloat,
    PositiveInt,
    Probs2D,
    Samples1D,
)
from ._validation import Interval


class BaseLink(ABC):
    """Abstract base class for differentiable, invertible link functions."""

    is_multiclass = False
    interval_y_pred = Interval(float, -np.inf, np.inf, "neither")

    @abstractmethod
    def link(self, y_pred: Samples1D) -> Samples1D:
        """Compute the link function g(y_pred).

        The link function maps (predicted) target values to raw predictions,
        i.e. `g(y_pred) = raw_prediction`.
        """
        ...

    @abstractmethod
    def inverse(self, raw_prediction: Samples1D) -> Samples1D:
        """Compute the inverse link function h(raw_prediction).

        The inverse link function maps raw predictions to predicted target
        values, i.e. `h(raw_prediction) = y_pred`.
        """
        ...


class IdentityLink(BaseLink):
    """The identity link function g(x)=x."""

    def link(self, y_pred: Samples1D) -> Samples1D:
        return y_pred

    inverse = link


class LogLink(BaseLink):
    """The log link function g(x)=log(x)."""

    interval_y_pred = Interval(float, 0.0, np.inf, "neither")

    def link(self, y_pred: Samples1D) -> Samples1D:
        return np.log(y_pred)

    def inverse(self, raw_prediction: Samples1D) -> Samples1D:
        return np.exp(raw_prediction)


class LogitLink(BaseLink):
    """The logit link function g(x)=logit(x)."""

    interval_y_pred = Interval(float, 0.0, 1.0, "neither")

    def link(self, y_pred: Samples1D) -> Samples1D:
        return logit(y_pred)

    def inverse(self, raw_prediction: Samples1D) -> Samples1D:
        return expit(raw_prediction)


class HalfLogitLink(BaseLink):
    """Half the logit link function g(x)=0.5 * logit(x)."""

    interval_y_pred = Interval(float, 0.0, 1.0, "both")

    def link(self, y_pred: Samples1D) -> Samples1D:
        return 0.5 * logit(y_pred)

    def inverse(self, raw_prediction: Samples1D) -> Samples1D:
        return expit(2 * raw_prediction)


class MultinomialLogit(BaseLink):
    """The multinomial logit function g(x)=multilogit(x)."""

    is_multiclass = True
    interval_y_pred = Interval(float, 0.0, 1.0, "neither")

    def link(self, y_pred: Probs2D) -> Float2D:
        y_pred_clip = np.clip(y_pred, EPS.SMOOTH, 1.0 - EPS.SMOOTH)
        # geometric mean using exp(mean(log(.))) trick
        log_gm = np.mean(np.log(y_pred_clip), axis=-1, keepdims=True)
        return np.log(y_pred_clip) - log_gm

    def inverse(self, raw_prediction: Float2D) -> Probs2D:
        return softmax(raw_prediction)


_LINKS = {
    "identity": IdentityLink,
    "log": LogLink,
    "logit": LogitLink,
    "half_logit": HalfLogitLink,
    "multinomial_logit": MultinomialLogit,
}


class BaseLoss(ABC):
    """Base class for a loss function of 1-dimensional targets.

    Args:
        link: the link function
        n_classes: the number of classes for classification, else None
    """

    differentiable = True
    is_multiclass = False

    def __init__(self, link: BaseLink, n_classes: PositiveInt | None = None) -> None:
        self.link = link
        self.n_classes = n_classes

    def loss(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D | Int2D,
        loss_out: Samples1D | None = None,
    ) -> Samples1D:
        """Compute the pointwise loss value for each input.

        Args:
            y_true: true target values of shape (n_samples,)
            raw_prediction: raw prediction values (in link space) of shape (n_samples,) or (n_samples, n_classes)
            loss_out: ndarray to store the loss of shape (n_samples,)

        Returns:
            Loss of shape (n_samples,)
        """
        if loss_out is None:
            loss_out = np.empty_like(y_true, dtype=np.float64)

        if raw_prediction.ndim == 2 and raw_prediction.shape[1] == 1:
            raw_prediction = raw_prediction.squeeze(1)

        return self._loss(y_true, raw_prediction, loss_out)

    @abstractmethod
    def _loss(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D | Int2D,
        loss_out: Samples1D,
    ) -> Samples1D:
        """Internal loss calculation that is implemented in inheritors."""
        ...

    def loss_gradient(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D | Int2D,
        loss_out: Samples1D | None = None,
        gradient_out: Samples1D | None = None,
    ) -> tuple[Samples1D, Gradient1D]:
        """Compute the pointwise loss and gradient value for each input.

        Args:
            y_true: true target values of shape (n_samples,)
            raw_prediction: raw prediction values (in link space) of shape (n_samples,) or (n_samples, n_classes)
            loss_out: ndarray to store the loss of shape (n_samples,)
            gradient_out: ndarray to store the gradient of shape (n_samples,)

        Returns:
            Loss of shape (n_samples,)
            Gradient of shape (n_samples,)
        """
        loss_out = self.loss(y_true, raw_prediction, loss_out)
        gradient_out = self.gradient(y_true, raw_prediction, gradient_out)
        return loss_out, gradient_out

    def gradient(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D | Int2D,
        gradient_out: Gradient1D | Gradient2D | None = None,
    ) -> Gradient1D:
        """Compute the pointwise gradient value for each input.

        Args:
            y_true: true target values of shape (n_samples,)
            raw_prediction: raw prediction values (in link space) of shape (n_samples,) or (n_samples, n_classes)
            gradient_out: ndarray to store the gradient of shape (n_samples,)

        Returns:
            Gradient of shape (n_samples,)
        """
        if gradient_out is None:
            if self.n_classes is not None:
                # classification case
                if self.n_classes == 2:
                    gradient_out = np.empty_like(y_true, dtype=np.float64)
                else:
                    gradient_out = np.empty((len(y_true), self.n_classes))
            else:
                # regression case
                gradient_out = np.empty_like(y_true, dtype=np.float64)

        if raw_prediction.ndim == 2 and raw_prediction.shape[1] == 1:
            raw_prediction = raw_prediction.squeeze(1)

        self._gradient(y_true, raw_prediction, gradient_out)
        return gradient_out

    @abstractmethod
    def _gradient(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D | Int2D,
        gradient_out: Gradient1D | Gradient2D,
    ) -> Gradient1D:
        """Internal gradient calculation that is implemented in inheritors."""
        ...

    def gradient_hessian(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D | Int2D,
        gradient_out: Samples1D | None = None,
        hessian_out: Samples1D | None = None,
    ) -> tuple[Gradient1D, Float1D]:
        """Compute the pointwise gradient and hessian values for each input.

        Args:
            y_true: true target values of shape (n_samples,)
            raw_prediction: raw prediction values (in link space) of shape (n_samples,) or (n_samples, n_classes)
            gradient_out: ndarray to store the gradient of shape (n_samples,)
            hessian_out: ndarray to store the hessian of shape (n_samples,)

        Returns:
            Gradient of shape (n_samples,)
            Hessian of shape (n_samples,)
        """
        gradient_out = self.gradient(y_true, raw_prediction, gradient_out)
        hessian_out = self.hessian(y_true, raw_prediction, hessian_out)
        return gradient_out, hessian_out

    def hessian(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D | Int2D,
        hessian_out: Float1D | Float2D | None = None,
    ) -> Float1D:
        """Compute the pointwise gradient value for each input.

        Args:
            y_true: true target values of shape (n_samples,)
            raw_prediction: raw prediction values (in link space) of shape (n_samples,) or (n_samples, n_classes)
            hessian_out: ndarray to store the hessian of shape (n_samples,)

        Returns:
            Hessian of shape (n_samples,)
        """
        if hessian_out is None:
            if self.n_classes is not None:
                # classification case
                if self.n_classes == 2:
                    hessian_out = np.empty_like(y_true, dtype=np.float64)
                else:
                    hessian_out = np.empty((len(y_true), self.n_classes))
            else:
                # regression case
                hessian_out = np.empty_like(y_true, dtype=np.float64)

        if raw_prediction.ndim == 2 and raw_prediction.shape[1] == 1:
            raw_prediction = raw_prediction.squeeze(1)

        self._hessian(y_true, raw_prediction, hessian_out)
        return hessian_out

    @abstractmethod
    def _hessian(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D | Int2D,
        hessian_out: Float1D | Float2D,
    ) -> Float1D:
        """Internal hessian calculation that is implemented in inheritors."""
        ...

    def __call__(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D | Int2D,
        sample_weight: Samples1D | None = None,
    ) -> float:
        """Compute the weighted average loss.

        Args:
            y_true: true target values of shape (n_samples,)
            raw_prediction: raw prediction values (in link space) of shape (n_samples,) or (n_samples, n_classes)
            sample_weight: ndarray of weights for each sample of shape (n_samples,)

        Returns:
            Weighted average loss
        """
        return np.average(
            self.loss(
                y_true=y_true,
                raw_prediction=raw_prediction,
            ),
            weights=sample_weight,
        )


class HalfSquaredError(BaseLoss):
    """Half squared error with identity link, for regression.

    Domain:
    y_true and y_pred all real numbers

    Link:
    y_pred = raw_prediction

    For a given sample x_i, half squared error is defined as:
        loss(x_i) = 0.5 * (y_true_i - raw_prediction_i)**2
    """

    def __init__(self) -> None:
        super().__init__(link=IdentityLink())

    def _loss(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        loss_out: Samples1D,
    ) -> Samples1D:
        y_pred = self.link.inverse(raw_prediction)
        loss_out[:] = 0.5 * (y_true - y_pred) ** 2
        return loss_out

    def _gradient(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        gradient_out: Samples1D,
    ) -> Gradient1D:
        y_pred = self.link.inverse(raw_prediction)
        gradient_out[:] = y_pred - y_true
        return gradient_out

    def _hessian(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        hessian_out: Samples1D,
    ) -> Float1D:
        hessian_out.fill(1.0)
        return hessian_out


class AbsoluteError(BaseLoss):
    """Absolute error with identity link, for regression.

    Domain:
    y_true and y_pred all real numbers

    Link:
    y_pred = raw_prediction

    For a given sample x_i, the absolute error is defined as:
        loss(x_i) = |y_true_i - raw_prediction_i|

    Note that the exact hessian = 0 almost everywhere (except at one point, therefore
    differentiable = False). Optimization routines like in HGBT, however, need a
    hessian > 0. Therefore, we assign 1.
    """

    differentiable = False

    def __init__(self) -> None:
        super().__init__(link=IdentityLink())

    def _loss(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        loss_out: Samples1D,
    ) -> Samples1D:
        y_pred = self.link.inverse(raw_prediction)
        loss_out[:] = np.abs(y_true - y_pred)
        return loss_out

    def _gradient(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        gradient_out: Samples1D,
    ) -> Gradient1D:
        y_pred = self.link.inverse(raw_prediction)
        gradient_out[:] = -np.sign(y_true - y_pred)
        return gradient_out

    def _hessian(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        hessian_out: Samples1D,
    ) -> Float1D:
        # hessian is 0, but some optimization routines need a hessian > 0, so we assign 1
        hessian_out.fill(1.0)
        return hessian_out


class HuberLoss(BaseLoss):
    """Huber loss, for regression.

    Domain:
    y_true and y_pred all real numbers
    quantile in (0, 1)

    Link:
    y_pred = raw_prediction

    For a given sample x_i, the Huber loss is defined as::
        loss(x_i) = 1/2 * abserr**2            if abserr <= delta
                    delta * (abserr - delta/2) if abserr > delta

        abserr = |y_true_i - raw_prediction_i|
        delta = quantile(abserr, self.quantile)

    Note: HuberLoss(quantile=1) equals HalfSquaredError and HuberLoss(quantile=0)
    equals delta * (AbsoluteError() - delta/2).
    """

    differentiable = False

    def __init__(self, quantile: NonNegativeFloat = 0.9) -> None:
        super().__init__(link=IdentityLink())
        self.quantile = quantile

    def _loss(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        loss_out: Samples1D,
    ) -> Samples1D:
        y_pred = self.link.inverse(raw_prediction)
        abserr, delta, mask_mse, mask_mae = self._get_params(y_true, y_pred)

        loss_out[mask_mse] = 0.5 * abserr[mask_mse] ** 2
        loss_out[mask_mae] = delta * (abserr[mask_mae] - 0.5 * delta)
        return loss_out

    def _gradient(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        gradient_out: Samples1D,
    ) -> Gradient1D:
        y_pred = self.link.inverse(raw_prediction)
        _, delta, mask_mse, mask_mae = self._get_params(y_true, y_pred)

        gradient_out[mask_mse] = y_pred[mask_mse] - y_true[mask_mse]
        gradient_out[mask_mae] = delta * np.sign(y_pred[mask_mae] - y_true[mask_mae])
        return gradient_out

    def _hessian(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        hessian_out: Samples1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        _, _, mask_mse, mask_mae = self._get_params(y_true, y_pred)

        hessian_out[mask_mse] = 1.0
        # assign 1.0 instead of 0.0 for compatibility with optimization techniques
        hessian_out[mask_mae] = 1.0
        return hessian_out

    def _get_delta(self, abserr: Samples1D) -> float:
        return np.quantile(abserr, self.quantile)

    def _get_params(
        self, y_true: Samples1D, y_pred: Samples1D
    ) -> tuple[Samples1D, float, Samples1D, Samples1D]:
        abserr = np.abs(y_true - y_pred)
        delta = self._get_delta(abserr)
        mask_mse = abserr <= delta
        mask_mae = ~mask_mse
        return abserr, delta, mask_mse, mask_mae


class HalfGammaLoss(BaseLoss):
    """Half Gamma loss with log-link, for regression.

    Domain:
    y_true and y_pred all positive real numbers

    Link:
    y_pred = exp(raw_prediction)

    For a given sample x_i, half Gamma deviance loss is defined as:
        loss(x_i) = log(exp(raw_prediction_i)/y_true_i)
                    + y_true/exp(raw_prediction_i) - 1
    """

    def __init__(self) -> None:
        super().__init__(link=LogLink())

    def _loss(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        loss_out: Samples1D,
    ) -> Samples1D:
        y_pred = self.link.inverse(raw_prediction)
        loss_out[:] = (
            np.log(y_pred) - np.log(y_true) + safe_divide(y_true, y_pred) - 1.0
        )
        return loss_out

    def _gradient(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        gradient_out: Samples1D,
    ) -> Gradient1D:
        y_pred = self.link.inverse(raw_prediction)
        gradient_out[:] = 1.0 - safe_divide(y_true, y_pred)
        return gradient_out

    def _hessian(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        hessian_out: Samples1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        hessian_out[:] = safe_divide(y_true, y_pred)
        return hessian_out


class HalfPoissonLoss(BaseLoss):
    """Half Poisson loss with log-link, for regression.

    Domain:
    y_true in non-negative real numbers
    y_pred in positive real numbers

    Link:
    y_pred = exp(raw_prediction)

    For a given sample x_i, half the Poisson deviance is defined as:
        loss(x_i) = y_true_i * log(y_true_i/exp(raw_prediction_i))
                    - y_true_i + exp(raw_prediction_i)
    """

    def __init__(self) -> None:
        super().__init__(link=LogLink())

    def _loss(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        loss_out: Samples1D,
    ) -> Samples1D:
        y_pred = self.link.inverse(raw_prediction)
        loss_out[:] = (
            np.where(y_true > 0, y_true * np.log(safe_divide(y_true, y_pred)), 0.0)
            - y_true
            + y_pred
        )
        return loss_out

    def _gradient(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        gradient_out: Samples1D,
    ) -> Gradient1D:
        y_pred = self.link.inverse(raw_prediction)
        gradient_out[:] = -y_true + y_pred
        return gradient_out

    def _hessian(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        hessian_out: Samples1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        hessian_out[:] = y_pred
        return hessian_out


class BCELoss(BaseLoss):
    """Binary cross-entropy loss (equivalent to half Binomial deviance), for binary classification.

    Domain:
    y_true in [0, 1]
    y_pred in (0, 1)

    Link:
    y_pred = expit(raw_prediction)

    For a given sample x_i, BCE loss is defined as:
        loss(x_i) = -(y_true_i * log(expit(raw_prediction_i)) + (1.0 - y_true_i) * log(1.0 - expit(raw_prediction_i)))
    """

    is_multiclass = False

    def __init__(self) -> None:
        super().__init__(link=LogitLink(), n_classes=2)

    def predict_proba(self, raw_prediction: Samples1D | Float2D) -> Probs2D:
        """Compute class probabilities from raw predictions.

        Args:
            raw_prediction: raw prediction values (in link space) of shape (n_samples,) or (n_samples, 1)

        Returns:
            Element-wise class probabilities of shape (n_samples, 2)
        """
        if raw_prediction.ndim == 2 and raw_prediction.shape[1] == 1:
            raw_prediction = raw_prediction.squeeze(1)

        proba_pos = self.link.inverse(raw_prediction)
        return np.stack([1.0 - proba_pos, proba_pos], axis=1)

    def gradient_proba(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        gradient_out: Float1D | None = None,
        proba_out: Float2D | None = None,
    ) -> tuple[Gradient1D, Probs2D]:
        """Compute gradient and class probabilities fow raw_prediction.

        Args:
            y_true: true target values of shape (n_samples,)
            raw_prediction: raw prediction values (in link space) of shape (n_samples,)
            gradient_out: ndarray to store the gradients of shape (n_samples,)
            proba_out: ndarray to store the probabilities of shape (n_samples, 2)

        Returns:
            Gradient of shape (n_samples,)
            Probabilities of shape (n_samples, 2)
        """
        gradient_out = self.gradient(y_true, raw_prediction, gradient_out)
        if proba_out is None:
            proba_out = np.empty((len(raw_prediction), 2))
        proba_out = self.predict_proba(raw_prediction)
        return gradient_out, proba_out

    def _loss(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        loss_out: Samples1D,
    ) -> Samples1D:
        y_pred = self.link.inverse(raw_prediction)
        y_pred_clip = np.clip(y_pred, EPS.SMOOTH, 1.0 - EPS.SMOOTH)
        loss_out[:] = -(
            y_true * np.log(y_pred_clip) + (1.0 - y_true) * np.log(1.0 - y_pred_clip)
        )
        return loss_out

    def _gradient(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        gradient_out: Samples1D,
    ) -> Gradient1D:
        y_pred = self.link.inverse(raw_prediction)
        gradient_out[:] = y_pred - y_true
        return gradient_out

    def _hessian(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        hessian_out: Samples1D,
    ):
        y_pred = self.link.inverse(raw_prediction)
        hessian_out[:] = y_pred * (1.0 - y_pred) + EPS.REG
        return hessian_out


class CrossEntropyLoss(BaseLoss):
    """Categorical cross-entropy loss (equivalent to half Multinomial deviance), for multiclass classification.

    Domain:
    y_true in {0, 1, 2, 3, .., n_classes - 1}
    y_pred has n_classes elements, each element in (0, 1)

    Link:
    y_pred = softmax(raw_prediction)

    For a given sample x_i, cross-entropy loss is defined as:
        loss(x_i) = -sum(y_true_i_k * log(softmax(raw_prediction_i_k)))
    """

    is_multiclass = True

    def __init__(self, n_classes: PositiveInt = 3) -> None:
        super().__init__(link=MultinomialLogit(), n_classes=n_classes)

    def predict_proba(self, raw_prediction: Float2D) -> Probs2D:
        """Predict probabilities.

        Args:
            raw_prediction: raw prediction values (in link space) of shape (n_samples, n_classes)

        Returns:
            Element-wise class probabilities of shape (n_samples, n_classes)
        """
        return self.link.inverse(raw_prediction)

    def gradient_proba(
        self,
        y_true: Samples1D,
        raw_prediction: Float2D,
        gradient_out: Gradient2D | None = None,
        proba_out: Probs2D | None = None,
    ) -> tuple[Gradient2D, Probs2D]:
        """Compute gradient and class probabilities fow raw_prediction.

        Args:
            y_true: true target values of shape (n_samples,)
            raw_prediction: raw prediction values (in link space) of shape (n_samples, n_classes)
            gradient_out: ndarray to store the gradients of shape (n_samples, n_classes)
            proba_out: ndarray to store the probabilities of shape (n_samples, n_classes)

        Returns:
            Gradient of shape (n_samples, n_classes)
            Probabilities of shape (n_samples, n_classes)
        """
        gradient_out = self.gradient(y_true, raw_prediction, gradient_out)
        if proba_out is None:
            proba_out = np.empty_like(raw_prediction)
        proba_out[:] = self.predict_proba(raw_prediction)
        return gradient_out, proba_out

    def _loss(
        self,
        y_true: Samples1D,
        raw_prediction: Float2D,
        loss_out: Samples1D,
    ) -> Samples1D:
        y_pred = self.link.inverse(raw_prediction)
        y_pred_clip = np.clip(y_pred, EPS.SMOOTH, 1.0 - EPS.SMOOTH)
        y_true_proba = y_pred_clip[np.arange(len(y_true)), y_true]
        loss_out[:] = -np.log(y_true_proba)
        return loss_out

    def _gradient(
        self,
        y_true: Samples1D,
        raw_prediction: Float2D,
        gradient_out: Gradient2D,
    ) -> Gradient2D:
        y_pred = self.link.inverse(raw_prediction)
        gradient_out[:] = y_pred
        gradient_out[np.arange(len(y_true)), y_true] -= 1.0
        return gradient_out

    def _hessian(
        self,
        y_true: Samples1D,
        raw_prediction: Float2D,
        hessian_out: Float2D,
    ) -> Float2D:
        y_pred = self.link.inverse(raw_prediction)
        hessian_out[:] = y_pred * (1.0 - y_pred) + EPS.REG
        return hessian_out


class ExponentialLoss(BaseLoss):
    """Exponential loss with half logit link, for binary classification.

    Domain:
    y_true in [0, 1] or {0, 1}
    y_pred in (0, 1)

    Link:
    y_pred = expit(2 * raw_prediction)

    For a given sample x_i, the exponential loss is defined as:
        loss(x_i) = y_true_i * exp(-raw_prediction_i) + (1.0 - y_true_i) * exp(raw_prediction_i)
    """

    is_multiclass = False

    def __init__(self) -> None:
        super().__init__(link=HalfLogitLink(), n_classes=2)

    def predict_proba(self, raw_prediction: Samples1D | Float2D) -> Probs2D:
        """Compute class probabilities from raw predictions.

        Args:
            raw_prediction: raw prediction values (in link space) of shape (n_samples,) or (n_samples, 1)

        Returns:
            Element-wise class probabilities of shape (n_samples, 2)
        """
        if raw_prediction.ndim == 2 and raw_prediction.shape[1] == 1:
            raw_prediction = raw_prediction.squeeze(1)

        proba_pos = self.link.inverse(raw_prediction)
        return np.stack([1.0 - proba_pos, proba_pos], axis=1)

    def gradient_proba(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        gradient_out: Float1D | None = None,
        proba_out: Float2D | None = None,
    ) -> tuple[Gradient1D, Probs2D]:
        """Compute gradient and class probabilities fow raw_prediction.

        Args:
            y_true: true target values of shape (n_samples,)
            raw_prediction: raw prediction values (in link space) of shape (n_samples,)
            gradient_out: ndarray to store the gradients of shape (n_samples,)
            proba_out: ndarray to store the probabilities of shape (n_samples, 2)

        Returns:
            Gradient of shape (n_samples,)
            Probabilities of shape (n_samples, 2)
        """
        gradient_out = self.gradient(y_true, raw_prediction, gradient_out)
        if proba_out is None:
            proba_out = np.empty((len(raw_prediction), 2))
        proba_out = self.predict_proba(raw_prediction)
        return gradient_out, proba_out

    def _loss(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        loss_out: Samples1D,
    ) -> Samples1D:
        """loss(x_i) = y_true_i * exp(-raw_prediction_i) + (1.0 - y_true_i) * exp(raw_prediction_i)"""
        raw_pred_clip = np.clip(raw_prediction, EPS.EXP_MIN, EPS.EXP_MAX)
        loss_out[:] = y_true * np.exp(-raw_pred_clip) + (1.0 - y_true) * np.exp(
            raw_pred_clip
        )
        return loss_out

    def _gradient(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        gradient_out: Samples1D,
    ) -> Gradient1D:
        raw_pred_clip = np.clip(raw_prediction, EPS.EXP_MIN, EPS.EXP_MAX)
        gradient_out[:] = -y_true * np.exp(-raw_pred_clip) + (1.0 - y_true) * np.exp(
            raw_pred_clip
        )
        return gradient_out

    def _hessian(
        self,
        y_true: Samples1D,
        raw_prediction: Samples1D,
        hessian_out: Samples1D,
    ):
        raw_pred_clip = np.clip(raw_prediction, EPS.EXP_MIN, EPS.EXP_MAX)
        hessian_out[:] = y_true * np.exp(-raw_pred_clip) + (1.0 - y_true) * np.exp(
            raw_pred_clip
        )
        return hessian_out


_LOSSES = {
    "squared_error": HalfSquaredError,
    "absolute_error": AbsoluteError,
    "huber": HuberLoss,
    "poisson": HalfPoissonLoss,
    "gamma": HalfGammaLoss,
    "bce": BCELoss,
    "categorical_crossentropy": CrossEntropyLoss,
    "exponential": ExponentialLoss,
}
