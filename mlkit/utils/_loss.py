from abc import ABC, abstractmethod

import numpy as np

from ._ops import NumericalConstants, expit, logit, safe_divide, softmax
from ._typing import (
    Bool1D,
    Float1D,
    Float2D,
    FloatND,
)
from ._validation import Interval


class BaseLink(ABC):
    """Abstract base class for differentiable, invertible link functions."""

    is_multiclass = False
    interval_y_pred = Interval(float, -np.inf, np.inf, "neither")

    @abstractmethod
    def link(self, y_pred: FloatND) -> FloatND:
        """Compute the link function `g(y_pred)`.

        The link function maps (predicted) target values to raw predictions, i.e. `g(y_pred) = raw_prediction`.
        """
        ...

    @abstractmethod
    def inverse(self, raw_prediction: FloatND) -> FloatND:
        """Compute the inverse link function `h(raw_prediction)`.

        The inverse link function maps raw predictions to predicted target values, i.e. `h(raw_prediction) = y_pred`.
        """
        ...


class IdentityLink(BaseLink):
    """The identity link function `g(x)=x`."""

    def link(self, y_pred: FloatND) -> FloatND:
        return y_pred

    def inverse(self, raw_prediction: FloatND) -> FloatND:
        return raw_prediction


class LogLink(BaseLink):
    """The log link function `g(x)=log(x)`."""

    interval_y_pred = Interval(float, 0.0, np.inf, "neither")

    def link(self, y_pred: FloatND) -> FloatND:
        return np.log(y_pred)

    def inverse(self, raw_prediction: FloatND) -> FloatND:
        return np.exp(raw_prediction)


class LogitLink(BaseLink):
    """The logit link function `g(x)=logit(x)`."""

    interval_y_pred = Interval(float, 0.0, 1.0, "neither")

    def link(self, y_pred: FloatND) -> FloatND:
        return logit(y_pred)

    def inverse(self, raw_prediction: FloatND) -> FloatND:
        return expit(raw_prediction)


class HalfLogitLink(BaseLink):
    """Half the logit link function `g(x)=0.5 * logit(x)`."""

    interval_y_pred = Interval(float, 0.0, 1.0, "neither")

    def link(self, y_pred: FloatND) -> FloatND:
        return 0.5 * logit(y_pred)

    def inverse(self, raw_prediction: FloatND) -> FloatND:
        return expit(2 * raw_prediction)


class MultinomialLogit(BaseLink):
    """The multinomial logit function `g(x)=multilogit(x)`."""

    is_multiclass = True
    interval_y_pred = Interval(float, 0.0, 1.0, "neither")

    def link(self, y_pred: FloatND) -> FloatND:
        y_pred_nd = np.atleast_2d(y_pred)
        y_pred_clip = np.clip(
            y_pred_nd, NumericalConstants.EPS_64, 1.0 - NumericalConstants.EPS_64
        )
        # geometric mean using exp(mean(log(.))) trick
        log_gm = np.mean(np.log(y_pred_clip), axis=-1, keepdims=True)
        return np.log(y_pred_clip) - log_gm

    def inverse(self, raw_prediction: FloatND) -> FloatND:
        raw_prediction_nd = np.atleast_2d(raw_prediction)
        return softmax(raw_prediction_nd)


_LINKS = {
    "identity": IdentityLink,
    "log": LogLink,
    "logit": LogitLink,
    "half_logit": HalfLogitLink,
    "multinomial_logit": MultinomialLogit,
}


class BaseLoss[ArrayT: Float1D | Float2D](ABC):
    """Base class for a loss function of 1-dimensional targets.

    For better generalization, `y_true` is assumed to be cast to a floating dtype before entering any loss calculations.

    Args:
        link: The link function.
        n_classes: The number of classes for classification, else `None`.

    Attributes:
        differentiable: Whether the loss function is twice-differentiable w.r.t. `raw_prediction` (i.e. supports exact analytical `gradient` and `hessian`).
        is_multiclass: Whether the loss expects 2D multi-class `raw_prediction` of shape `(n_samples, n_classes)` rather than 1D of shape `(n_samples,)`.
    """

    differentiable = True
    is_multiclass = False

    def __init__(self, link: BaseLink, n_classes: int | None = None) -> None:
        self.link = link
        self.n_classes = n_classes

    def loss(
        self,
        y_true: Float1D,
        raw_prediction: ArrayT,
        sample_weight: Float1D | None = None,
        loss_out: Float1D | None = None,
    ) -> Float1D:
        """Compute the pointwise loss value for each input.

        Args:
            y_true: True target values of shape `(n_samples,)`.
            raw_prediction: Raw prediction values (in link space) of shape `(n_samples,)` or `(n_samples, 1)` or `(n_samples, n_classes)`.
            sample_weight: Sample weights of shape `(n_samples,)`.
            loss_out: Container to store the loss of shape `(n_samples,)`.

        Returns:
            Loss of shape `(n_samples,)`.
        """
        if loss_out is None:
            loss_out = np.empty_like(y_true, dtype=np.float64)

        if raw_prediction.ndim == 2 and raw_prediction.shape[1] == 1:
            raw_prediction = raw_prediction.squeeze(1)

        if sample_weight is None:
            sample_weight = np.ones(len(y_true), dtype=np.float64)

        return self._loss(y_true, raw_prediction, sample_weight, loss_out)

    @abstractmethod
    def _loss(
        self,
        y_true: Float1D,
        raw_prediction: ArrayT,
        sample_weight: Float1D,
        loss_out: Float1D,
    ) -> Float1D:
        """Internal loss calculation that is implemented in inheritors."""
        ...

    def gradient(
        self,
        y_true: Float1D,
        raw_prediction: ArrayT,
        sample_weight: Float1D | None = None,
        gradient_out: ArrayT | None = None,
    ) -> ArrayT:
        """Compute the pointwise gradient value for each input.

        Args:
            y_true: True target values of shape `(n_samples,)`.
            raw_prediction: Raw prediction values (in link space) of shape `(n_samples,)` or `(n_samples, 1)` or `(n_samples, n_classes)`.
            sample_weight: Sample weights of shape `(n_samples,)`.
            gradient_out: Container to store the gradient of shape `(n_samples,)` or `(n_samples, n_classes)`.

        Returns:
            Gradient of shape `(n_samples,)`.
        """
        if gradient_out is None:
            if self.is_multiclass and self.n_classes is not None:
                # multiclass
                gradient_out = np.empty((len(y_true), self.n_classes), dtype=np.float64)
            else:
                # binary, regression
                gradient_out = np.empty(len(y_true), dtype=np.float64)

        if raw_prediction.ndim == 2 and raw_prediction.shape[1] == 1:
            raw_prediction = raw_prediction.squeeze(1)

        if sample_weight is None:
            sample_weight = np.ones(len(y_true), dtype=np.float64)

        return self._gradient(y_true, raw_prediction, sample_weight, gradient_out)

    @abstractmethod
    def _gradient(
        self,
        y_true: Float1D,
        raw_prediction: ArrayT,
        sample_weight: Float1D,
        gradient_out: ArrayT,
    ) -> ArrayT:
        """Internal gradient calculation that is implemented in inheritors."""
        ...

    def loss_gradient(
        self,
        y_true: Float1D,
        raw_prediction: ArrayT,
        sample_weight: Float1D | None = None,
        loss_out: Float1D | None = None,
        gradient_out: ArrayT | None = None,
    ) -> tuple[Float1D, ArrayT]:
        """Compute the pointwise loss and gradient value for each input.

        Args:
            y_true: True target values of shape `(n_samples,)`.
            raw_prediction: Raw prediction values (in link space) of shape `(n_samples,)` or `(n_samples, 1)` or `(n_samples, n_classes)`.
            loss_out: Container to store the loss of shape `(n_samples,)`.
            sample_weight: Sample weights of shape `(n_samples,)`.
            gradient_out: Container to store the gradient of shape `(n_samples,)` or `(n_samples, n_classes)`.

        Returns:
            - Loss of shape `(n_samples,)`.
            - Gradient of shape `(n_samples,)` or `(n_samples, n_classes)`.
        """
        loss_out = self.loss(y_true, raw_prediction, sample_weight, loss_out)
        gradient_out = self.gradient(
            y_true, raw_prediction, sample_weight, gradient_out
        )
        return loss_out, gradient_out

    def hessian(
        self,
        y_true: Float1D,
        raw_prediction: ArrayT,
        sample_weight: Float1D | None = None,
        hessian_out: ArrayT | None = None,
    ) -> ArrayT:
        """Compute the pointwise hessian value for each input.

        Args:
            y_true: True target values of shape `(n_samples,)`.
            raw_prediction: Raw prediction values (in link space) of shape `(n_samples,)` or `(n_samples, 1)` or `(n_samples, n_classes)`.
            sample_weight: Sample weights of shape `(n_samples,)`.
            hessian_out: Container to store the hessian of shape `(n_samples,)` or `(n_samples, n_classes)`.

        Returns:
            Hessian of shape `(n_samples,)` or `(n_samples, n_classes)`.
        """
        if hessian_out is None:
            if self.is_multiclass and self.n_classes is not None:
                # multiclass
                hessian_out = np.empty((len(y_true), self.n_classes), dtype=np.float64)
            else:
                hessian_out = np.empty(len(y_true), dtype=np.float64)

        if raw_prediction.ndim == 2 and raw_prediction.shape[1] == 1:
            raw_prediction = raw_prediction.squeeze(1)

        if sample_weight is None:
            sample_weight = np.ones(len(y_true), dtype=np.float64)

        return self._hessian(y_true, raw_prediction, sample_weight, hessian_out)

    @abstractmethod
    def _hessian(
        self,
        y_true: Float1D,
        raw_prediction: ArrayT,
        sample_weight: Float1D,
        hessian_out: ArrayT,
    ) -> ArrayT:
        """Internal hessian calculation that is implemented in inheritors."""
        ...

    def gradient_hessian(
        self,
        y_true: Float1D,
        raw_prediction: ArrayT,
        sample_weight: Float1D | None = None,
        gradient_out: ArrayT | None = None,
        hessian_out: ArrayT | None = None,
    ) -> tuple[ArrayT, ArrayT]:
        """Compute the pointwise gradient and hessian values for each input.

        Args:
            y_true: True target values of shape `(n_samples,)`.
            raw_prediction: Raw prediction values (in link space) of shape `(n_samples,)` or `(n_samples, 1)` or `(n_samples, n_classes)`.
            sample_weight: Sample weights of shape `(n_samples,)`.
            gradient_out: Container to store the gradient of shape `(n_samples,)` or `(n_samples, n_classes)`.
            hessian_out: Container to store the hessian of shape `(n_samples,)` or `(n_samples, n_classes)`.

        Returns:
            - Gradient of shape `(n_samples,)` or `(n_samples, n_classes)`.
            - Hessian of shape `(n_samples,)` or `(n_samples, n_classes)`.
        """
        gradient_out = self.gradient(
            y_true, raw_prediction, sample_weight, gradient_out
        )
        hessian_out = self.hessian(y_true, raw_prediction, sample_weight, hessian_out)
        return gradient_out, hessian_out

    def __call__(
        self,
        y_true: Float1D,
        raw_prediction: ArrayT,
        sample_weight: Float1D | None = None,
    ) -> float:
        """Compute the weighted average loss.

        Args:
            y_true: True target values of shape `(n_samples,)`.
            raw_prediction: Raw prediction values (in link space) of shape `(n_samples,)` or `(n_samples, 1)` or `(n_samples, n_classes)`.
            sample_weight: Sample weights of shape `(n_samples,)`.

        Returns:
            Weighted average loss.
        """
        return float(
            np.average(
                self.loss(
                    y_true=y_true,
                    raw_prediction=raw_prediction,
                ),
                weights=sample_weight,
            )
        )


class HalfSquaredError(BaseLoss[Float1D]):
    r"""Half squared error with identity link, for regression.

    Domain:
        `y_true` and `y_pred` all real numbers

    Link:
        `y_pred = raw_prediction`

    For a given sample $x_i$, half squared error is defined as:

    $$
    \operatorname{loss}(x_i) = 0.5 \cdot (\text{y\_true}_i - \text{raw\_prediction}_i)^2
    $$
    """

    def __init__(self) -> None:
        super().__init__(link=IdentityLink())

    def _loss(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        loss_out: Float1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        loss_out[:] = 0.5 * (y_true - y_pred) ** 2
        loss_out *= sample_weight
        return loss_out

    def _gradient(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        gradient_out: Float1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        gradient_out[:] = y_pred - y_true
        gradient_out *= sample_weight
        return gradient_out

    def _hessian(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        hessian_out: Float1D,
    ) -> Float1D:
        hessian_out.fill(1.0)
        hessian_out *= sample_weight
        return hessian_out


class AbsoluteError(BaseLoss[Float1D]):
    r"""Absolute error with identity link, for regression.

    Domain:
        `y_true` and `y_pred` all real numbers

    Link:
        `y_pred = raw_prediction`

    For a given sample $x_i$, the absolute error is defined as:

    $$
    \operatorname{loss}(x_i) = \lvert \text{y\_true}_i - \text{raw\_prediction}_i \rvert
    $$

    Note that the exact hessian = 0 almost everywhere (except at one point, therefore `differentiable = False`). Optimization routines like in HGBT, however, need a `hessian > 0`. Therefore, we assign 1.
    """

    differentiable = False

    def __init__(self) -> None:
        super().__init__(link=IdentityLink())

    def _loss(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        loss_out: Float1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        loss_out[:] = np.abs(y_true - y_pred)
        loss_out *= sample_weight
        return loss_out

    def _gradient(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        gradient_out: Float1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        gradient_out[:] = np.sign(y_pred - y_true)
        gradient_out *= sample_weight
        return gradient_out

    def _hessian(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        hessian_out: Float1D,
    ) -> Float1D:
        # hessian is 0, but some optimization routines need a hessian > 0, so we assign 1
        hessian_out.fill(1.0)
        hessian_out *= sample_weight
        return hessian_out


class HuberLoss(BaseLoss[Float1D]):
    r"""Huber loss, for regression.

    Domain:
        `y_true` and `y_pred` all real numbers
        `quantile` in `(0, 1)`

    Link:
        `y_pred = raw_prediction`

    For a given sample $x_i$, the Huber loss is defined as:

    $$
    \begin{array}{l}
    \operatorname{loss}(x_i) = \left\{ \begin{array}{ll} 
    0.5 \cdot \text{abserr}^2 & \text{if abserr} \le \text{delta} \\
    \text{delta} \cdot (\text{abserr} - 0.5 \cdot \text{delta}) & \text{if abserr} > \text{delta}
    \end{array} \right. \\\\
    \text{abserr} = \lvert \text{y\_true}_i - \text{raw\_prediction}_i \rvert \\
    \text{delta} = \operatorname{quantile}(\text{abserr}, \text{self.quantile})
    \end{array}
    $$

    Note: `HuberLoss(quantile=1)` equals `HalfSquaredError` and `HuberLoss(quantile=0)` equals `delta * (AbsoluteError() - delta/2)`.
    """

    differentiable = False

    def __init__(self, quantile: float = 0.9) -> None:
        super().__init__(link=IdentityLink())
        self.quantile = quantile

    def _loss(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        loss_out: Float1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        abserr, delta, mask_mse, mask_mae = self._get_params(y_true, y_pred)

        loss_out[mask_mse] = 0.5 * abserr[mask_mse] ** 2
        loss_out[mask_mae] = delta * (abserr[mask_mae] - 0.5 * delta)
        loss_out *= sample_weight
        return loss_out

    def _gradient(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        gradient_out: Float1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        _, delta, mask_mse, mask_mae = self._get_params(y_true, y_pred)

        gradient_out[mask_mse] = y_pred[mask_mse] - y_true[mask_mse]
        gradient_out[mask_mae] = delta * np.sign(y_pred[mask_mae] - y_true[mask_mae])
        gradient_out *= sample_weight
        return gradient_out

    def _hessian(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        hessian_out: Float1D,
    ) -> Float1D:
        # assign 1.0 for mae instead of 0.0 for compatibility with optimization techniques
        hessian_out.fill(1.0)
        hessian_out *= sample_weight
        return hessian_out

    def _get_delta(self, abserr: Float1D) -> float:
        return float(np.quantile(abserr, self.quantile))

    def _get_params(
        self, y_true: Float1D, y_pred: Float1D
    ) -> tuple[Float1D, float, Bool1D, Bool1D]:
        abserr = np.abs(y_true - y_pred)
        delta = self._get_delta(abserr)
        mask_mse = abserr <= delta
        mask_mae = ~mask_mse
        return abserr, delta, mask_mse, mask_mae


class HalfGammaLoss(BaseLoss[Float1D]):
    r"""Half Gamma loss with log-link, for regression.

    Domain:
        `y_true` and `y_pred` all positive real numbers

    Link:
        `y_pred = exp(raw_prediction)`

    For a given sample $x_i$, half Gamma deviance loss is defined as:

    $$
    \operatorname{loss}(x_i) = \log(\frac{\exp(\text{raw\_prediction}_i)}{\text{y\_true}_i}) + \frac{\text{y\_true}}{\exp(\text{raw\_prediction}_i)} - 1
    $$
    """

    def __init__(self) -> None:
        super().__init__(link=LogLink())

    def _loss(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        loss_out: Float1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        loss_out[:] = (
            np.log(y_pred) - np.log(y_true) + safe_divide(y_true, y_pred) - 1.0
        )
        loss_out *= sample_weight
        return loss_out

    def _gradient(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        gradient_out: Float1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        gradient_out[:] = 1.0 - safe_divide(y_true, y_pred)
        gradient_out *= sample_weight
        return gradient_out

    def _hessian(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        hessian_out: Float1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        hessian_out[:] = safe_divide(y_true, y_pred)
        hessian_out *= sample_weight
        return hessian_out


class HalfPoissonLoss(BaseLoss[Float1D]):
    r"""Half Poisson loss with log-link, for regression.

    Domain:
        `y_true` in non-negative real numbers
        `y_pred` in positive real numbers

    Link:
        `y_pred = exp(raw_prediction)`

    For a given sample $x_i$, half the Poisson deviance is defined as:

    $$
    \operatorname{loss}(x_i) = \text{y\_true}_i \cdot \log(\frac{\text{y\_true}_i}{\exp(\text{raw\_prediction}_i)}) - \text{y\_true}_i + \exp(\text{raw\_prediction}_i)
    $$
    """

    def __init__(self) -> None:
        super().__init__(link=LogLink())

    def _loss(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        loss_out: Float1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        loss_out[:] = (
            np.where(y_true > 0, y_true * np.log(safe_divide(y_true, y_pred)), 0.0)
            - y_true
            + y_pred
        )
        loss_out *= sample_weight
        return loss_out

    def _gradient(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        gradient_out: Float1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        gradient_out[:] = -y_true + y_pred
        gradient_out *= sample_weight
        return gradient_out

    def _hessian(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        hessian_out: Float1D,
    ) -> Float1D:
        y_pred = self.link.inverse(raw_prediction)
        hessian_out[:] = y_pred
        hessian_out *= sample_weight
        return hessian_out


class BCELoss(BaseLoss[Float1D]):
    r"""Binary cross-entropy loss (equivalent to half Binomial deviance), for binary classification.

    Domain:
        `y_true` in `[0, 1]`
        `y_pred` in `(0, 1)`

    Link:
        `y_pred = expit(raw_prediction)`

    For a given sample $x_i$, BCE loss is defined as:

    $$
    \operatorname{loss}(x_i) = -(\text{y\_true}_i \cdot \log(\operatorname{expit}(\text{raw\_prediction}_i)) + (1.0 - \text{y_true}_i) \cdot \log(1.0 - \operatorname{expit}(\text{raw_prediction}_i)))
    $$
    """

    is_multiclass = False

    def __init__(self) -> None:
        super().__init__(link=LogitLink(), n_classes=2)

    def predict_proba(self, raw_prediction: Float1D | Float2D) -> Float2D:
        """Compute class probabilities from raw predictions.

        Args:
            raw_prediction: Raw prediction values (in link space) of shape `(n_samples,)` or `(n_samples, 1)`.

        Returns:
            Element-wise class probabilities of shape `(n_samples, 2)`.
        """
        if raw_prediction.ndim == 2 and raw_prediction.shape[1] == 1:
            raw_prediction = raw_prediction.squeeze(1)

        proba_pos = self.link.inverse(raw_prediction)
        return np.stack([1.0 - proba_pos, proba_pos], axis=1)

    def gradient_proba(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D | None = None,
        gradient_out: Float1D | None = None,
        proba_out: Float2D | None = None,
    ) -> tuple[Float1D, Float2D]:
        """Compute gradient and class probabilities fow `raw_prediction`.

        Args:
            y_true: True target values of shape `(n_samples,)`.
            raw_prediction: Raw prediction values (in link space) of shape `(n_samples,)`.
            sample_weight: Sample weights of shape `(n_samples,)`.
            gradient_out: Container to store the gradients of shape `(n_samples,)`.
            proba_out: Container to store the probabilities of shape `(n_samples, 2)`.

        Returns:
            - Gradient of shape `(n_samples,)`.
            - Probabilities of shape `(n_samples, 2)`.
        """
        gradient_out = self.gradient(
            y_true, raw_prediction, sample_weight, gradient_out
        )

        if proba_out is None:
            proba_out = np.empty((len(raw_prediction), 2))
        proba_out[:] = self.predict_proba(raw_prediction)

        return gradient_out, proba_out

    def _loss(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        loss_out: Float1D,
    ) -> Float1D:
        y_proba = self.link.inverse(raw_prediction)
        y_proba_clip = np.clip(
            y_proba, NumericalConstants.EPS_64, 1.0 - NumericalConstants.EPS_64
        )
        loss_out[:] = -(
            y_true * np.log(y_proba_clip) + (1.0 - y_true) * np.log(1.0 - y_proba_clip)
        )
        loss_out *= sample_weight
        return loss_out

    def _gradient(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        gradient_out: Float1D,
    ) -> Float1D:
        y_proba = self.link.inverse(raw_prediction)
        gradient_out[:] = y_proba - y_true
        gradient_out *= sample_weight
        return gradient_out

    def _hessian(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        hessian_out: Float1D,
    ) -> Float1D:
        y_proba = self.link.inverse(raw_prediction)
        hessian_out[:] = y_proba * (1.0 - y_proba) * sample_weight
        np.maximum(hessian_out, NumericalConstants.EPS_64, out=hessian_out)
        return hessian_out


class CrossEntropyLoss(BaseLoss[Float2D]):
    r"""Categorical cross-entropy loss (equivalent to half Multinomial deviance), for multiclass classification.

    Domain:
        `y_true` in `{0, 1, 2, 3, ..., n_classes - 1}`
        `y_pred` has `n_classes` elements, each element in `(0, 1)`

    Link:
        `y_pred = softmax(raw_prediction)`

    For a given sample $x_i$, cross-entropy loss is defined as:

    $$
    \operatorname{loss}(x_i) = -\sum_{k=1}^{\text{n\_classes}} (\text{y\_true}_{ik} \cdot \log(\operatorname{softmax}(\text{raw\_prediction}_{ik})))
    $$
    """

    is_multiclass = True

    def __init__(self, n_classes: int) -> None:
        super().__init__(link=MultinomialLogit(), n_classes=n_classes)

    def predict_proba(self, raw_prediction: Float2D) -> Float2D:
        """Compute class probabilities from raw predictions.

        Args:
            raw_prediction: Raw prediction values (in link space) of shape `(n_samples, n_classes)`.

        Returns:
            Element-wise class probabilities of shape `(n_samples, n_classes)`.
        """
        return self.link.inverse(raw_prediction)

    def gradient_proba(
        self,
        y_true: Float1D,
        raw_prediction: Float2D,
        sample_weight: Float1D | None = None,
        gradient_out: Float2D | None = None,
        proba_out: Float2D | None = None,
    ) -> tuple[Float2D, Float2D]:
        """Compute gradient and class probabilities fow `raw_prediction`.

        Args:
            y_true: True target values of shape `(n_samples,)`.
            raw_prediction: Raw prediction values (in link space) of shape `(n_samples, n_classes)`.
            sample_weight: Sample weights of shape `(n_samples,)`.
            gradient_out: Container to store the gradients of shape `(n_samples, n_classes)`.
            proba_out: Container to store the probabilities of shape `(n_samples, n_classes)`.

        Returns:
            - Gradient of shape `(n_samples, n_classes)`.
            - Probabilities of shape `(n_samples, n_classes)`.
        """
        gradient_out = self.gradient(
            y_true, raw_prediction, sample_weight, gradient_out
        )

        if proba_out is None:
            proba_out = np.empty_like(raw_prediction)
        proba_out[:] = self.predict_proba(raw_prediction)

        return gradient_out, proba_out

    def _loss(
        self,
        y_true: Float1D,
        raw_prediction: Float2D,
        sample_weight: Float1D,
        loss_out: Float1D,
    ) -> Float1D:
        y_proba = self.link.inverse(raw_prediction)
        y_proba_clip = np.clip(
            y_proba, NumericalConstants.EPS_64, 1.0 - NumericalConstants.EPS_64
        )

        y_true_int = y_true.astype(np.intp, copy=False)
        y_true_proba = y_proba_clip[np.arange(len(y_true_int)), y_true_int]
        loss_out[:] = -np.log(y_true_proba)
        loss_out *= sample_weight
        return loss_out

    def _gradient(
        self,
        y_true: Float1D,
        raw_prediction: Float2D,
        sample_weight: Float1D,
        gradient_out: Float2D,
    ) -> Float2D:
        y_proba = self.link.inverse(raw_prediction)
        gradient_out[:] = y_proba

        y_true_int = y_true.astype(np.intp, copy=False)
        gradient_out[np.arange(len(y_true_int)), y_true_int] -= 1.0
        gradient_out *= sample_weight[:, np.newaxis]
        return gradient_out

    def _hessian(
        self,
        y_true: Float1D,
        raw_prediction: Float2D,
        sample_weight: Float1D,
        hessian_out: Float2D,
    ) -> Float2D:
        y_proba = self.link.inverse(raw_prediction)
        hessian_out[:] = y_proba * (1.0 - y_proba) * sample_weight[:, np.newaxis]
        np.maximum(hessian_out, NumericalConstants.EPS_64, out=hessian_out)
        return hessian_out


class ExponentialLoss(BaseLoss[Float1D]):
    r"""Exponential loss with half logit link, for binary classification.

    Domain:
        `y_true` in `[0, 1]` or `{0, 1}`
        `y_pred` in `(0, 1)`

    Link:
        `y_pred = expit(2 * raw_prediction)`

    For a given sample $x_i$, the exponential loss is defined as:
    
    $$
    \operatorname{loss}(x_i) = \text{y\_true}_i \cdot \exp(-\text{raw\_prediction}_i) + (1.0 - \text{y\_true}_i) \cdot \exp(\text{raw\_prediction}_i)
    $$
    """

    is_multiclass = False

    def __init__(self) -> None:
        super().__init__(link=HalfLogitLink(), n_classes=2)

    def predict_proba(self, raw_prediction: Float1D | Float2D) -> Float2D:
        """Compute class probabilities from raw predictions.

        Args:
            raw_prediction: Raw prediction values (in link space) of shape `(n_samples,)` or `(n_samples, 1)`.

        Returns:
            Element-wise class probabilities of shape `(n_samples, 2)`.
        """
        if raw_prediction.ndim == 2 and raw_prediction.shape[1] == 1:
            raw_prediction = raw_prediction.squeeze(1)

        proba_pos = self.link.inverse(raw_prediction)
        return np.stack([1.0 - proba_pos, proba_pos], axis=1)

    def gradient_proba(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D | None = None,
        gradient_out: Float1D | None = None,
        proba_out: Float2D | None = None,
    ) -> tuple[Float1D, Float2D]:
        """Compute gradient and class probabilities fow `raw_prediction`.

        Args:
            y_true: True target values of shape `(n_samples,)`.
            raw_prediction: Raw prediction values (in link space) of shape `(n_samples,)`.
            sample_weight: Sample weights of shape `(n_samples,)`.
            gradient_out: Container to store the gradients of shape `(n_samples,)`.
            proba_out: Container to store the probabilities of shape `(n_samples, 2)`.

        Returns:
            - Gradient of shape `(n_samples,)`.
            - Probabilities of shape `(n_samples, 2)`.
        """
        gradient_out = self.gradient(
            y_true, raw_prediction, sample_weight, gradient_out
        )

        if proba_out is None:
            proba_out = np.empty((len(raw_prediction), 2))
        proba_out[:] = self.predict_proba(raw_prediction)

        return gradient_out, proba_out

    def _loss(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        loss_out: Float1D,
    ) -> Float1D:
        raw_prediction_clip = np.clip(
            raw_prediction, NumericalConstants.EXP_MIN_64, NumericalConstants.EXP_MAX_64
        )
        loss_out[:] = y_true * np.exp(-raw_prediction_clip) + (1.0 - y_true) * np.exp(
            raw_prediction_clip
        )
        loss_out *= sample_weight
        return loss_out

    def _gradient(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        gradient_out: Float1D,
    ) -> Float1D:
        raw_prediction_clip = np.clip(
            raw_prediction, NumericalConstants.EXP_MIN_64, NumericalConstants.EXP_MAX_64
        )
        gradient_out[:] = -y_true * np.exp(-raw_prediction_clip) + (
            1.0 - y_true
        ) * np.exp(raw_prediction_clip)
        gradient_out *= sample_weight
        return gradient_out

    def _hessian(
        self,
        y_true: Float1D,
        raw_prediction: Float1D,
        sample_weight: Float1D,
        hessian_out: Float1D,
    ) -> Float1D:
        raw_prediction_clip = np.clip(
            raw_prediction, NumericalConstants.EXP_MIN_64, NumericalConstants.EXP_MAX_64
        )
        hessian_out[:] = y_true * np.exp(-raw_prediction_clip) + (
            1.0 - y_true
        ) * np.exp(raw_prediction_clip)
        hessian_out *= sample_weight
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
