import logging
from collections.abc import Callable
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import (
    BaseProjection,
    InverseTransformerMixin,
    TransformerMixin,
    _RandomStateMixin,
    _VerboseMixin,
)
from mlkit.utils._logging import log_estimator_scope
from mlkit.utils._ops import NumericalConstants, safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_array

logger = logging.getLogger(__name__)


class FastICA(
    BaseProjection,
    TransformerMixin[Float2D],
    InverseTransformerMixin,
    _RandomStateMixin,
    _VerboseMixin,
):
    """FastICA (fixed point) implementation according to A. Hyvärinen and E. Oja paper.

    Args:
        n_components: The number of components to keep; if `None`, `n_components` is set to the `min(n_samples, n_features)`.
        algorithm: Specify which algorithm to use for FastICA.
            - `"parallel"`: Independent components are estimated simultaneously at each iteration. This prevents any single component from accumulating errors from others (as in sequential case) making it robust to component ordering. Use for blind source separation (e.g. splitting mixed audio tracks).
            - `"deflation"`: Components are estimated one by one (sequentially). Each new component is orthogonalized against all previously extracted ones. Ensures the maximum non-Gaussianity for the first few components, but causes later components to accumulate residual numerical noise. Use for extracting few top signals or specific artifacts (e.g. EEG).
        whiten: Specify the whitening strategy to use.
            If `"arbitrary-variance"`, a whitening with variance arbitrary is used.
            If `"unit-variance"`, the whitening matrix is rescaled to ensure that each recovered source has unit variance.
            If `False`, the data is already considered to be whitened, and no whitening is performed.
        fun: The functional form of the `G` function used in the negentropy approximation. Custom functions provided must:
            Accept two arguments: the transposed estimated independent components (shape `(n_components, n_samples)` for `"parallel"`, or `(n_samples,)` for `"deflation"`) and a dictionary of arguments `fun_args`.
            Return a tuple containing its first and second derivatives, matching the shape of the input (`(n_components, n_samples)` for `"parallel"`, or `(n_samples,)` for `"deflation"`).
        fun_args: Arguments to send to the functional form. Must be a dictionary with `arg: value` format.
        max_iter: The maximum number of iterations during `fit`.
        tol: A positive scalar giving the tolerance at which the unmixing matrix is considered to have converged.
        w_init: Initial unmixing array; if `w_init=None`, then an array of values drawn from a normal distribution is used of shape `(n_components, n_components)`.
        whiten_solver: The solver to use for whitening.
            - `"svd"`: Is more stable numerically if the problem is degenerate, and often faster when `n_samples <= n_features`
            - `"eigh"`: Is generally more memory efficient when `n_samples >= n_features`, and can be faster when `n_samples >= 50 * n_features`
        random_state: Used to initialize `w_init` when not specified, with a normal distribution.
        verbose: Verbosity level.

    Attributes:
        n_components_: Effective number of independent components to compute.
        mean_: Feature-wise mean used for processing the data of shape `(n_features,)`.
        components_: The linear operator to apply to the data to get the independent sources. This is equal to the unmixing matrix when whiten is `False`, and equal to `unmixing_matrix @ self.whitening_` when whitening is used. Has shape `(n_components, n_features)`.
        mixing_: The pseudo-inverse of `components_` of shape `(n_features, n_components)`. It is the linear operator that maps independent sources to the data.
        n_iter_: If the algorithm is `"deflation"`, `n_iter` is the maximum number of iterations run across all components. Else they are just the number of iterations taken to converge.
        whitening_: This is the pre-whitening matrix that projects data onto the first `n_components` principal components. When `whiten=False` this matrix is equivalent to the orthogonal projection onto component space. Has shape `(n_components, n_features)`.
        fun_: Effective functional form of the `G` function.
        fun_args_: Effective dictionary of arguments to send to the functional form `fun_`.
        w_init_: Effective initial unmixing array of shape `(n_components, n_components)`.

    References:
        - Hyvärinen, A., & Oja, E. (2000). Independent component analysis: Algorithms and applications. Neural Networks, 13(45), 411-430.
          [NNRC](https://www.cs.helsinki.fi/u/ahyvarin/papers/NN00new.pdf)
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        "n_components": [Interval(int, 1, None, "left"), None],
        "algorithm": ["parallel", "deflation"],
        "whiten": ["arbitrary-variance", "unit-variance", False],
        "fun": [
            "logcosh",
            "exp",
            "cube",
            Callable[
                [Float1D | Float2D, dict], tuple[Float1D | Float2D, Float1D | Float2D]
            ],
        ],
        "fun_args": [dict[str, Any], None],
        "max_iter": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "left")],
        "w_init": [ArrayLike, None],
        "whiten_solver": ["eigh", "svd"],
        "random_state": [RandomStateType],
        "verbose": [VerboseType],
    }

    n_components_: int
    mean_: Float1D
    components_: Float2D
    mixing_: Float2D
    n_iter_: int
    whitening_: Float2D
    fun_: Callable
    fun_args_: dict[str, int | float]
    w_init_: Float2D

    def __init__(
        self,
        n_components: int | None = None,
        algorithm: Literal["parallel", "deflation"] = "parallel",
        whiten: Literal["arbitrary-variance", "unit-variance", False] = "unit-variance",
        fun: Literal["logcosh", "exp", "cube"]
        | Callable[
            [Float1D | Float2D, dict], tuple[Float1D | Float2D, Float1D | Float2D]
        ] = "logcosh",
        fun_args: dict[str, Any] | None = None,
        max_iter: int = 200,
        tol: float = 0.0001,
        w_init: ArrayLike | None = None,
        whiten_solver: Literal["eigh", "svd"] = "svd",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__()

        self.n_components = n_components
        self.algorithm = algorithm
        self.whiten = whiten
        self.fun = fun
        self.fun_args = fun_args
        self.max_iter = max_iter
        self.tol = tol
        self.w_init = w_init
        self.whiten_solver = whiten_solver
        self.random_state = random_state
        self.verbose = verbose

    def _fit(self, x: Float2D) -> None:
        n_samples, n_features = x.shape

        match self.n_components:
            case None:
                self.n_components_ = min(n_samples, n_features)
            case int():
                if self.n_components > min(n_samples, n_features):
                    raise ValueError(
                        f"n_components={self.n_components} cannot be greater than min(n_samples, n_features)={min(n_samples, n_features)}"
                    )

                self.n_components_ = self.n_components

        match self.fun:
            case "logcosh":
                self.fun_ = self._fun_logcosh
            case "exp":
                self.fun_ = self._fun_exp
            case "cube":
                self.fun_ = self._fun_cube
            case _ if callable(self.fun):
                self.fun_ = self.fun

        if self.fun_args is None:
            self.fun_args_ = {}
        else:
            self.fun_args_ = self.fun_args

        if self.w_init is not None:
            self.w_init_ = _validate_array(
                self.w_init, ndim=2, dtype=np.float64, allow_nan=False
            )
            if self.w_init_.shape != (self.n_components_, self.n_components_):
                raise ValueError(
                    "Expected w_init of shape (n_components, n_components)"
                )
        else:
            self.w_init_ = self._rng.normal(
                size=(self.n_components_, self.n_components_)
            )

        self.mean_ = x.mean(axis=0)

        self.whitening_ = np.eye(self.n_components_, n_features)
        if self.whiten:
            x_centered = x - self.mean_
            EVec, EVal = self._get_eigen(x_centered, method=self.whiten_solver)
            EVec_q, EVal_q = EVec[: self.n_components_], EVal[: self.n_components_]
            if self.whiten == "unit-variance":
                # inverse of diagonal
                scale = safe_divide(1.0, np.sqrt(EVal_q))
                self.whitening_[:] = EVec_q * scale[:, np.newaxis]
            else:
                self.whitening_[:] = EVec_q

        # process and project data onto whitening space
        x = (x - self.mean_) @ self.whitening_.T

        W = self.w_init_
        match self.algorithm:
            case "parallel":
                W, n_iter = self._cu_parallel(x, W)
            case "deflation":
                W, n_iter = self._cu_deflation(x, W)

        # identity expression when whiten=False
        self.components_ = W @ self.whitening_
        self.mixing_ = np.linalg.pinv(self.components_)
        self.n_iter_ = n_iter

    def _get_eigen(
        self, x: Float2D, method: Literal["svd", "eigh"], use_cov: bool = True
    ) -> tuple[Float2D, Float1D]:
        """Computes eigenvectors and eigenvalues.

        Args:
            x: Input matrix to decompose. Can be features of shape `(n_samples, n_features)` during whitening, or a symmetric weight-related matrix of shape `(n_components, n_components)`.
            method: Which method to use to find the eigenvectors and eigenvalues.
                - `"svd"`: Using SVD decomposition
                - `"eigh"`: Using eigen decomposition
            use_cov: Use covariance instead when computing via `method="eigh"`.

        Returns:
            - Eigenvectors in row-wise format of shape `(n_features, n_features)` if `x` is the feature matrix, or `(n_components, n_components)` if `x` is the weight matrix.
            - Eigenvalues of shape `(n_features,)` if `x` is the feature matrix, or `(n_components,)` if `x` is the weight matrix.
        """
        n_samples = x.shape[0]

        match method:
            case "svd":
                _, S, Vt = np.linalg.svd(x, full_matrices=False)
                EVec = Vt
                EVal = S**2 / (n_samples - 1)  # bias correction
            case "eigh":
                if use_cov:
                    cov_emp = np.cov(x, rowvar=False)
                    EVal, EVec = np.linalg.eigh(cov_emp)
                else:
                    EVal, EVec = np.linalg.eigh(x)

                # ensure large-small ordering
                EVal = EVal[::-1]
                EVec = EVec[:, ::-1].T

        return EVec, EVal

    @log_estimator_scope
    def _cu_parallel(self, x: Float2D, W: Float2D) -> tuple[Float2D, int]:
        """Compute "units" in parallel using symmetric decorrelation.

        Args:
            x: Whitened features of shape `(n_samples, n_components)`.
            W: Initial unmixing matrix of shape `(n_components, n_components)`.

        Returns:
            - Unmixing matrix of shape `(n_components, n_components)`.
            - The number of iterations.
        """
        n_samples = x.shape[0]
        W = self._decorr_sym(W)

        converged = False
        for i in range(self.max_iter):
            W_old = W.copy()

            # negentropy approximation
            # G is objective, g and g' are the 1-st and 2-nd derivatives
            g, g_prime = self.fun_((W @ x.T), self.fun_args_)
            W = x.T @ g.T / n_samples - np.mean(g_prime, axis=1, keepdims=True) * W

            # decorrelation
            W = self._decorr_sym(W)

            # convergence check
            if max(abs(abs(np.sum(W * W_old, axis=1)) - 1)) < self.tol:
                converged = True
                break

        if not converged:
            logger.warning(
                f"{self.algorithm!r} algorithm did not converge. Consider increasing max_iter or/and tol"
            )

        return W, i + 1

    @log_estimator_scope
    def _cu_deflation(self, x: Float2D, W: Float2D) -> tuple[Float2D, int]:
        """Compute "units" sequentially using deflation decorrelation.

        Args:
            x: Whitened features of shape `(n_samples, n_components)`.
            W: Initial unmixing matrix of shape `(n_components, n_components)`.

        Returns:
            - Unmixing matrix of shape `(n_components, n_components)`.
            - The maximum number of iterations.
        """
        n_samples = x.shape[0]
        n_iter = np.zeros(self.n_components_, dtype=np.int64)
        converged = np.zeros(self.n_components_, dtype=bool)
        for i in range(self.n_components_):
            w = W[i].copy()
            # normalize
            w /= np.sqrt(w.T @ w)

            # compute a unit
            for j in range(self.max_iter):
                w_old = w.copy()

                # negentropy approximation
                # G is objective, g and g' are the 1-st and 2-nd derivatives
                g, g_prime = self.fun_((w @ x.T), self.fun_args_)
                w = x.T @ g / n_samples - np.mean(g_prime) * w
                w /= np.linalg.norm(w, ord=2)

                # decorrelation
                w -= w @ W[:i].T @ W[:i]
                # normalize
                w /= np.sqrt(w.T @ w)

                # convergence check
                if abs(abs(np.dot(w, w_old)) - 1) < self.tol:
                    converged[i] = True
                    break

            W[i] = w
            n_iter[i] = j + 1

        if not converged.all():
            logger.warning(
                f"{self.algorithm!r} algorithm did not converge fully ({converged.sum()}/{len(converged)} units converged). Consider increasing max_iter or/and tol"
            )

        return W, int(n_iter.max())

    def _decorr_sym(self, W: Float2D) -> Float2D:
        """Symmetric decorrelation, in which no vectors are priveleged over others.

        Used to prevent different vectors (components) from converging to the same maxima.

        Args:
            W: Unmixing matrix of shape `(n_components, n_components)`.

        Returns:
            Decorrelated unmixing matrix of shape `(n_components, n_components)`.
        """
        EVec, EVal = self._get_eigen(W @ W.T, method="eigh", use_cov=False)
        EVal_safe = np.clip(EVal, NumericalConstants.EPS_64, None)
        # inverse of diagonal
        scale = safe_divide(1.0, np.sqrt(EVal_safe))
        W = (EVec * scale[:, np.newaxis] @ EVec.T) @ W

        return W

    def _fun_logcosh(
        self, x: Float1D | Float2D, fun_args: dict
    ) -> tuple[Float1D | Float2D, Float1D | Float2D]:
        r"""Function used in negentropy approximation expression.

        $$
        G = np.log(np.cosh(alpha * x)) / alpha
        $$

        Args:
            x: Transposed estimated independent components of shape `(n_components, n_samples)` in `"parallel"` and `(n_samples,)` in `"deflation"` case.
            fun_args: Arguments passed to the function. `logcosh` accepts only `"alpha"`.

        Returns:
            - First derivative of `G` of shape `(n_components, n_samples)` in `"parallel"` and `(n_samples,)` in `"deflation"` case.
            - Second derivative of `G` of shape `(n_components, n_samples)` in `"parallel"` and `(n_samples,)` in `"deflation"` case.
        """
        alpha = fun_args.get("alpha", 1.0)

        fn_prime = np.tanh(alpha * x)
        fn_prime_prime = (1 - fn_prime**2) * alpha

        return fn_prime, fn_prime_prime

    def _fun_exp(
        self, x: Float1D | Float2D, fun_args: dict
    ) -> tuple[Float1D | Float2D, Float1D | Float2D]:
        r"""Function used in negentropy approximation expression.

        $$
        G = -np.exp(-x**2 / 2)
        $$

        Args:
            x: Transposed estimated independent components of shape `(n_components, n_samples)` in `"parallel"` and `(n_samples,)` in `"deflation"` case.
            fun_args: Arguments passed to the function. Ignored in this function.

        Returns:
            - First derivative of `G` of shape `(n_components, n_samples)` in `"parallel"` and `(n_samples,)` in `"deflation"` case.
            - Second derivative of `G` of shape `(n_components, n_samples)` in `"parallel"` and `(n_samples,)` in `"deflation"` case.
        """
        exp = np.exp(-(x**2) / 2)
        fn_prime = x * exp
        fn_prime_prime = (1 - x**2) * exp

        return fn_prime, fn_prime_prime

    def _fun_cube(
        self, x: Float1D | Float2D, fun_args: dict
    ) -> tuple[Float1D | Float2D, Float1D | Float2D]:
        r"""Function used in negentropy approximation expression.

        $$
        G = 0.25 * x**4
        $$

        Args:
            x: Transposed estimated independent components of shape `(n_components, n_samples)` in `"parallel"` and `(n_samples,)` in `"deflation"` case.
            fun_args: Arguments passed to the function. Ignored in this function.

        Returns:
            - First derivative of `G` of shape `(n_components, n_samples)` in `"parallel"` and `(n_samples,)` in `"deflation"` case.
            - Second derivative of `G` of shape `(n_components, n_samples)` in `"parallel"` and `(n_samples,)` in `"deflation"` case.
        """
        fn_prime = x**3
        fn_prime_prime = 3 * x**2

        return fn_prime, fn_prime_prime

    def _transform(self, x: Float2D) -> Float2D:
        """Recover the sources from `x` (apply the unmixing matrix).

        Args:
            x: Features of shape `(n_samples, n_features)`.

        Returns:
            Estimated sources obtained by transforming the data with the estimated unmixing matrix, of shape `(n_samples, n_components)`.
        """
        if self.whiten:
            x = x - self.mean_

        return x @ self.components_.T

    def _inverse_transform(self, x: Float2D) -> Float2D:
        """Transform the sources back to the mixed data (apply mixing matrix).

        Args:
            x: Estimated independent sources of shape `(n_samples, n_components)`.

        Returns:
            Reconstructed data obtained with the mixing matrix, of shape `(n_samples, n_features)`.
        """
        if x.shape[1] != self.n_components_:
            raise ValueError(
                f"Expected independent sources 2D array of shape (n_samples, {self.n_components_}), got {x.shape}"
            )

        x_original = x @ self.mixing_.T

        if self.whiten:
            x_original += self.mean_

        return x_original

    def fit_transform(self, x: ArrayLike, y: None = None) -> Float2D:
        self.fit(x)
        return self.transform(x)
