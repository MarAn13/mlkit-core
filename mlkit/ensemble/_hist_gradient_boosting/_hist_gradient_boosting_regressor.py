from typing import ClassVar, Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import BaseRegressor, _fit_context
from mlkit.dummy import DummyRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._loss import _LOSSES
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)

from ._base import BaseHistGradientBoosting


class HistGradientBoostingRegressor(BaseRegressor, BaseHistGradientBoosting):
    """Histogram Gradient Boosting Regressor implementation.

    Args:
        loss: The loss function to use in the boosting process. Note that the `"squared error"`, `"gamma"` and `"poisson"` losses actually implement "half least squares loss", "half gamma deviance" and "half poisson deviance" to simplify the computation of the gradient. Furthermore, `"gamma"` and `"poisson"` losses internally use a log-link.
        learning_rate: The learning rate, also known as shrinkage. This is used as a multiplicative factor for the leaves values. Use `1` for no shrinkage.
        max_iter: The maximum number of iterations of the boosting process, i.e. the maximum number of trees.
        max_depth: The maximum depth of each tree. The depth of a tree is the number of edges to go from the root to the deepest leaf. Depth isn't constrained by default.
        min_samples_leaf: The minimum number of samples per leaf. For small datasets with less than a few hundred samples, it is recommended to lower this value since only very shallow trees would be built.
        l2_regularization: The L2 regularization parameter penalizing leaves with small hessians. Use `0` for no regularization.
        max_features: Proportion of randomly chosen features in each and every node split. This is a form of regularization, smaller values make the trees weaker learners and might prevent overfitting.
        max_bins: The maximum number of bins to use for non-missing values. Before training, each feature of the input array `x` is binned into integer-valued bins, which allows for a much faster training stage. Features with a small number of unique values may use less than `max_bins` bins.
        warm_start: When set to `True`, reuse the solution of the previous call to `fit` and add more estimators to the ensemble. For results to be valid, the estimator should be re-trained on the same data only.
        early_stopping:
            - if `"auto"`, early stopping is enabled if the sample size is larger than `10000` or if `x_val` and `y_val` are passed to `fit`
            - if `True`, early stopping is enabled
            - if `False`, early stopping is disabled
        validation_fraction: Proportion (or absolute size) of training data to set aside as validation data for early stopping. If `None`, early stopping is done on the training data. The value is ignored if either early stopping is not performed, e.g. `early_stopping=False`, or if `x_val` and `y_val` are passed to `fit`.
        n_iter_no_change: Used to determine when to "early stop". The fitting process is stopped when none of the last `n_iter_no_change` scores are better than the `n_iter_no_change - 1` -th-to-last one, up to some tolerance. Only used if early stopping is performed.
        tol: The absolute tolerance to use when comparing scores during early stopping. The higher the tolerance, the more likely we are to early stop: higher tolerance means that it will be harder for subsequent iterations to be considered an improvement upon the reference score.
        verbose: Verbosity level.
        random_state: Controls the randomness of the estimator.

    Attributes:
        estimators_: Collection of fitted ensemble trees. Outer list has length `n_iter_`; inner list has length `n_trees_per_iteration_`.
        loss_: Effective loss class.
        init_: Initial predictor.
        binner_: Binner instance that cuts continuous data into multiple distinct buckets or intervals.
        n_iter_: Number of iterations of the boosting process.
        n_trees_per_iteration_: The number of tree that are built at each iteration.
        do_early_stopping_: Indicates whether early stopping is used during training.
        train_score_: The scores at each iteration on the training data. The first entry is the score of the ensemble before the first iteration. Empty if no early stopping.
        validation_score_: The scores at each iteration on the validation data. The first entry is the score of the ensemble before the first iteration. Empty if no early stopping or `validation_fraction` is `None`.
    """

    _parameter_constraints: ClassVar[dict] = {
        **BaseHistGradientBoosting._parameter_constraints,
        "loss": ("squared_error", "absolute_error", "gamma", "poisson"),
    }

    init_: DummyRegressor

    def __init__(
        self,
        loss: Literal[
            "squared_error", "absolute_error", "gamma", "poisson"
        ] = "squared_error",
        learning_rate: float = 0.1,
        max_iter: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        max_features: float = 1.0,
        max_bins: int = 255,
        warm_start: bool = False,
        early_stopping: Literal["auto"] | bool = "auto",
        validation_fraction: int | float | None = 0.1,
        n_iter_no_change: int = 10,
        tol: float = 1e-7,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        BaseRegressor.__init__(self, random_state=random_state, verbose=verbose)
        BaseHistGradientBoosting.__init__(
            self,
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            max_features=max_features,
            max_bins=max_bins,
            warm_start=warm_start,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
            random_state=random_state,
            verbose=verbose,
        )

        self.loss = loss

    @_fit_context
    def fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        *,
        x_val: ArrayLike | None = None,
        y_val: ArrayLike | None = None,
        sample_weight_val: ArrayLike | None = None,
    ) -> Self:
        is_warm_start = self._is_fitted and self.warm_start

        if is_warm_start and self.n_iter_ >= self.max_iter:
            with scope_logger_level(
                self.__class__.__name__, self._verbose
            ) as scope_logger:
                scope_logger.warning(
                    f"The number of currently fitted estimators ({self.n_iter_}) is equal or exceeds the specified max_iter ({self.max_iter}). Skip training..."
                )
            return self

        x_arr, y_arr, sw_arr = self._validate_data(
            x, y, sample_weight, reset=not is_warm_start
        )
        if sw_arr is None:
            sw_arr = np.ones(x_arr.shape[0], dtype=np.float64)

        if x_val is not None or y_val is not None or sample_weight is not None:
            if x_val is None or y_val is None:
                raise ValueError(
                    "Both x_val and y_val are expected to be passed for early stopping validation"
                )

            x_val_arr, y_val_arr, sw_val_arr = self._validate_data(
                x_val, y_val, sample_weight_val
            )

            if sw_val_arr is None:
                sw_val_arr = np.ones(x_val_arr.shape[0], dtype=np.float64)
        else:
            x_val_arr, y_val_arr, sw_val_arr = None, None, None

        self._fit(
            x_arr,
            y_arr,
            sw_arr,
            x_val=x_val_arr,
            y_val=y_val_arr,
            sample_weight_val=sw_val_arr,
        )
        self._is_fitted = True

        return self

    def _fit(
        self,
        x: Float2D,
        y: Float1D,
        sample_weight: Float1D,
        *,
        x_val: Float2D | None = None,
        y_val: Float1D | None = None,
        sample_weight_val: Float1D | None = None,
    ) -> None:
        is_warm_start = self._is_fitted and self.warm_start

        if not is_warm_start:
            self._init_parameters(x, x_val)

            self.loss_ = _LOSSES[self.loss]()

            match self.loss:
                case "squared_error" | "gamma" | "poisson":
                    self.init_ = DummyRegressor("mean")
                case "absolute_error":
                    self.init_ = DummyRegressor("median")

            self.n_trees_per_iteration_ = 1

        self._fit_ensemble(
            x,
            y,
            sample_weight,
            x_val=x_val,
            y_val=y_val,
            sample_weight_val=sample_weight_val,
        )

    def _get_init_prediction(
        self,
        x: Float2D,
        y: Float1D | None = None,
        sample_weight: Float1D | None = None,
        fit: bool = True,
    ) -> Float1D:
        """Compute the initial baseline raw predictions for the ensemble."""
        if fit:
            self.init_.fit(x, y, sample_weight)

        return self.init_.predict(x)

    def _get_warm_start_prediction(self, x: Float2D) -> Float1D:
        return self._predict(x)

    def _predict(self, x: Float2D) -> Float1D:
        preds = self.init_.predict(x)
        # ensure np.log for gamma/poisson losses
        preds = self.loss_.link.link(preds)

        x_binned = self.binner_.transform(x)
        for i in range(self.n_iter_):
            x_node_id, _ = self.estimators_[i][0].traverse(x_binned)
            stage_preds = np.array(
                [self.estimators_[i][0].node_value_[node_id] for node_id in x_node_id],
                dtype=np.float64,
            )
            preds += self.learning_rate * stage_preds

        preds = self.loss_.link.inverse(preds)
        return preds

    def fit_predict(
        self,
        x: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        *,
        x_val: ArrayLike | None = None,
        y_val: ArrayLike | None = None,
        sample_weight_val: ArrayLike | None = None,
    ) -> Float1D:
        self.fit(
            x,
            y,
            sample_weight,
            x_val=x_val,
            y_val=y_val,
            sample_weight_val=sample_weight_val,
        )
        return self.predict(x)
