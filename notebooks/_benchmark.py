from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import pandas as pd
from _data import _DATASET_CONFIGS, DatasetName, load_pipelines
from _eval import _compute_classification_metrics, _compute_regression_metrics
from scipy import sparse
from sklearn import discriminant_analysis as sk_da
from sklearn import dummy as sk_dummy
from sklearn import ensemble as sk_ensemble
from sklearn import linear_model as sk_lm
from sklearn import naive_bayes as sk_nb
from sklearn import svm as sk_svm
from sklearn import tree as sk_tree
from sklearn.base import BaseEstimator as sk_BaseEstimator
from sklearn.kernel_ridge import KernelRidge as sk_KernelRidge
from tqdm.auto import tqdm

from mlkit import discriminant_analysis as mk_da
from mlkit import dummy as mk_dummy
from mlkit import ensemble as mk_ensemble
from mlkit import linear_model as mk_lm
from mlkit import naive_bayes as mk_nb
from mlkit import svm as mk_svm
from mlkit import tree as mk_tree
from mlkit.base import BaseEstimator as mk_BaseEstimator


def _build_benchmark_estimators(
    dataset: DatasetName,
) -> list[tuple[Literal["mlkit", "sklearn"], mk_BaseEstimator | sk_BaseEstimator]]:
    """Return paired (library, estimator) benchmark candidates."""
    # TODO: remove hard constraint when TreeGrower._split is rewritten iteratively
    # cap tree-based max_depth to avoid exceeding Python's recursion depth
    match dataset:
        case "car-price":
            mlkit_ests = [
                mk_dummy.DummyRegressor(),
                mk_lm.LinearRegression(penalty=None, random_state=42),
                mk_lm.LinearRegression(penalty="l1", C=1.0, random_state=42),
                mk_lm.LinearRegression(penalty="l2", C=1.0, random_state=42),
                mk_lm.LWLR(tau=0.05, alpha=1e-4),
                mk_svm.SVR(kernel="rbf", C=1.0, random_state=42),
                mk_tree.DecisionTreeRegressor(max_depth=20, random_state=42),
                mk_ensemble.BaggingRegressor(
                    estimator=mk_tree.DecisionTreeRegressor(
                        max_depth=20, random_state=42
                    ),
                    random_state=42,
                ),
                mk_ensemble.AdaBoostRegressor(random_state=42),
                mk_ensemble.GradientBoostingRegressor(
                    n_iter_no_change=5, random_state=42
                ),
                mk_ensemble.HistGradientBoostingRegressor(
                    n_iter_no_change=5, random_state=42
                ),
            ]
            sklearn_ests = [
                sk_dummy.DummyRegressor(),
                sk_lm.LinearRegression(),
                sk_lm.Lasso(alpha=1.0, random_state=42),
                sk_lm.Ridge(alpha=1.0, random_state=42),
                sk_KernelRidge(kernel="rbf", alpha=1e-4, gamma=1.0 / (2 * 0.05**2)),
                sk_svm.SVR(kernel="rbf", C=1.0),
                sk_tree.DecisionTreeRegressor(max_depth=20, random_state=42),
                sk_ensemble.BaggingRegressor(
                    estimator=sk_tree.DecisionTreeRegressor(
                        max_depth=20, random_state=42
                    ),
                    random_state=42,
                ),
                sk_ensemble.AdaBoostRegressor(random_state=42),
                sk_ensemble.GradientBoostingRegressor(
                    n_iter_no_change=5, random_state=42
                ),
                sk_ensemble.HistGradientBoostingRegressor(
                    n_iter_no_change=5, random_state=42
                ),
            ]

        case "titanic" | "spam" | "obesity":
            mlkit_ests = [
                mk_dummy.DummyClassifier(random_state=42),
                mk_lm.LogisticRegression(penalty=None, random_state=42),
                mk_lm.LogisticRegression(penalty="l1", C=1.0, random_state=42),
                mk_lm.LogisticRegression(penalty="l2", C=1.0, random_state=42),
                mk_da.LDA(),
                # SMS Spam has fewer samples per class than TF-IDF features, and
                # Obesity has collinearity, both causing singular class covariance matrices
                mk_da.QDA(shrinkage=0.9) if dataset != "titanic" else mk_da.QDA(),
                mk_svm.SVC(kernel="rbf", C=1.0, random_state=42),
                mk_nb.GaussianNB(),
                mk_tree.DecisionTreeClassifier(max_depth=20, random_state=42),
                mk_ensemble.BaggingClassifier(
                    estimator=mk_tree.DecisionTreeClassifier(
                        max_depth=20, random_state=42
                    ),
                    random_state=42,
                ),
                mk_ensemble.AdaBoostClassifier(random_state=42),
                mk_ensemble.GradientBoostingClassifier(
                    n_iter_no_change=5, random_state=42
                ),
                mk_ensemble.HistGradientBoostingClassifier(
                    n_iter_no_change=5, random_state=42
                ),
            ]
            sklearn_ests = [
                sk_dummy.DummyClassifier(random_state=42),
                sk_lm.LogisticRegression(C=np.inf, random_state=42),
                sk_lm.LogisticRegression(
                    l1_ratio=1, C=1.0, solver="saga", random_state=42
                ),
                sk_lm.LogisticRegression(l1_ratio=0, C=1.0, random_state=42),
                sk_da.LinearDiscriminantAnalysis(),
                # SMS Spam has fewer samples per class than TF-IDF features, and
                # Obesity has collinearity, both causing singular class covariance matrices
                sk_da.QuadraticDiscriminantAnalysis(solver="eigen", shrinkage=0.9)
                if dataset != "titanic"
                else sk_da.QuadraticDiscriminantAnalysis(),
                sk_svm.SVC(kernel="rbf", C=1.0, random_state=42),
                sk_nb.GaussianNB(),
                sk_tree.DecisionTreeClassifier(max_depth=20, random_state=42),
                sk_ensemble.BaggingClassifier(
                    estimator=sk_tree.DecisionTreeClassifier(
                        max_depth=20, random_state=42
                    ),
                    random_state=42,
                ),
                sk_ensemble.AdaBoostClassifier(random_state=42),
                sk_ensemble.GradientBoostingClassifier(
                    n_iter_no_change=5, random_state=42
                ),
                sk_ensemble.HistGradientBoostingClassifier(
                    n_iter_no_change=5, random_state=42
                ),
            ]

    return [("mlkit", est) for est in mlkit_ests] + [
        ("sklearn", est) for est in sklearn_ests
    ]


def _get_display_name(estimator: mk_BaseEstimator | sk_BaseEstimator) -> str:
    match estimator.__class__.__name__:
        case "LinearDiscriminantAnalysis":
            return "LDA"
        case "QuadraticDiscriminantAnalysis":
            return "QDA"
        case "LinearRegression":
            match getattr(estimator, "penalty", None):
                case "l1":
                    return "Lasso"
                case "l2":
                    return "Ridge"
                case _:
                    return "LinearRegression"
        case "KernelRidge":
            return "LWLR"
        case "LogisticRegression":
            if (
                np.isinf(getattr(estimator, "C", 1.0))
                or getattr(estimator, "penalty", "l2") is None
            ):
                return "LogisticRegression"
            if (
                getattr(estimator, "penalty", None) == "l1"
                or getattr(estimator, "l1_ratio", 0) == 1
            ):
                return "LogisticRegression (L1)"
            return "LogisticRegression (L2)"
        case name:
            return name


def _to_dense_2d(data: pd.DataFrame | np.ndarray | sparse.csc_matrix) -> np.ndarray:
    return data.toarray() if sparse.issparse(data) else np.asarray(data)


def run_benchmark(
    dataset: DatasetName,
    x: tuple[pd.DataFrame, pd.DataFrame] | list[pd.DataFrame],
    y: tuple[pd.Series, pd.Series] | list[pd.Series],
    pipelines_dir: str | Path = "pipelines",
) -> pd.DataFrame:
    """Benchmark custom `mlkit` estimators against `scikit-learn` baselines."""
    if dataset not in _DATASET_CONFIGS:
        raise ValueError(
            f"Expected one of {list(_DATASET_CONFIGS.keys())!r}, got {dataset!r}"
        )

    x_train_raw, x_test_raw = x
    y_train_raw, y_test_raw = y

    pipe_feats, pipe_target = load_pipelines(dataset, pipelines_dir=pipelines_dir)

    x_train = _to_dense_2d(pipe_feats.transform(x_train_raw))
    x_test = _to_dense_2d(pipe_feats.transform(x_test_raw))

    y_train = np.asarray(pipe_target.transform(y_train_raw)).ravel()
    y_test = np.asarray(pipe_target.transform(y_test_raw)).ravel()

    candidates = _build_benchmark_estimators(dataset)
    frames = {}

    with tqdm(candidates, desc=f"Benchmarking [{dataset}]", mininterval=0.5) as pbar:
        for library, estimator in pbar:
            model_name = _get_display_name(estimator)
            pbar.set_description(f"[{dataset}] {model_name} ({library})")

            t0 = perf_counter()
            estimator.fit(x_train, y_train)
            y_pred = estimator.predict(x_test)
            elapsed = round(perf_counter() - t0, 4)

            key = (model_name, library, elapsed)
            match dataset:
                case "car-price":
                    frames[key] = _compute_regression_metrics(
                        y_test, y_pred, n_features=x_test.shape[1]
                    )
                case "titanic" | "spam" | "obesity":
                    frames[key] = _compute_classification_metrics(y_test, y_pred)

    df = pd.concat(frames, names=["Model", "Library", "Time(s)"]).unstack(level=-1)

    model_order = list(dict.fromkeys(name for name, _, _ in frames))
    metric_order = list(next(iter(frames.values())).index)

    return df.reindex(index=model_order, level="Model").reindex(columns=metric_order)
