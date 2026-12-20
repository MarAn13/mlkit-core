import copy
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.inspection import DecisionBoundaryDisplay

from mlkit import metrics
from mlkit.base import BaseEstimator

ProblemType = Literal["regression", "classification", "clustering", "projection"]
DatasetMap = dict[str, tuple[ArrayLike, ArrayLike]]


@dataclass(slots=True)
class FitResult:
    model: BaseEstimator
    y_pred: ArrayLike
    y_proba: ArrayLike | None = None


def _fit_one(
    model: BaseEstimator,
    problem: ProblemType,
    x: ArrayLike,
    y: ArrayLike,
) -> FitResult:
    m = copy.deepcopy(model)

    match problem:
        case "regression":
            m.fit(x, y)
            return FitResult(m, m.predict(x))
        case "classification":
            m.fit(x, y)
            proba = m.predict_proba(x) if hasattr(m, "predict_proba") else None
            return FitResult(m, m.predict(x), proba)
        case "clustering":
            y_pred = (
                m.fit_predict(x) if hasattr(m, "fit_predict") else m.fit(x).predict(x)
            )
            return FitResult(m, y_pred)
        case "projection":
            y_pred = (
                m.fit_transform(x)
                if hasattr(m, "fit_transform")
                else m.fit(x).transform(x)
            )
            return FitResult(m, y_pred)


# --- Plotting ---


def _plot_raw(
    ax: plt.Axes,
    fig: plt.Figure,
    problem: ProblemType,
    x: ArrayLike,
    y: ArrayLike,
    cmap: plt.Colormap,
    class_names: list[str] | None = None,
) -> None:
    match problem:
        case "regression":
            ax.scatter(x.ravel(), y, color="dimgray", alpha=0.7, label="Data")
            ax.legend()
        case "classification" | "clustering":
            _scatter_classes(ax, x, y, cmap, class_names)
        case "projection":
            sc = ax.scatter(x[:, 0], x[:, 1], x[:, 2], c=y, cmap="viridis", s=45)
            fig.colorbar(sc, ax=ax, pad=0.1, shrink=0.6)
            for spine in (ax.xaxis, ax.yaxis, ax.zaxis):
                spine.set_pane_color((1.0, 1.0, 1.0, 0.0))


def _scatter_classes(
    ax: plt.Axes,
    x: ArrayLike,
    y: ArrayLike,
    cmap: plt.Colormap,
    class_names: list[str] | None = None,
) -> None:
    classes = np.unique(y)
    names = class_names or [str(c) for c in classes]
    n = max(1, len(names) - 1) if len(names) > 1 else 1

    for i, (c, name) in enumerate(zip(classes, names)):
        ax.scatter(
            x[y == c, 0],
            x[y == c, 1],
            color=cmap(i / n),
            label=name,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )
    ax.legend()


def _scatter_clusters(
    ax: plt.Axes,
    x: ArrayLike,
    labels: ArrayLike,
    cmap: plt.Colormap,
) -> None:
    unique_clusters = np.unique(labels)
    non_noise = [c for c in unique_clusters if c != -1]
    denom = max(1, len(non_noise) - 1)

    color_idx = 0
    for cluster_id in unique_clusters:
        mask = labels == cluster_id
        is_noise = cluster_id == -1
        ax.scatter(
            x[mask, 0],
            x[mask, 1],
            color="dimgray" if is_noise else cmap(color_idx / denom),
            label="Noise" if is_noise else f"Cluster {cluster_id}",
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )
        if not is_noise:
            color_idx += 1

    ax.legend()


def _plot_boundary(
    ax: plt.Axes,
    model: BaseEstimator,
    x: ArrayLike,
    response_method: Literal["predict", "predict_proba"],
    plot_method: Literal["pcolormesh", "contourf", "contour"],
    kw: dict[str, Any],
) -> None:
    if response_method == "predict_proba" and not hasattr(model, "predict_proba"):
        warnings.warn(
            f"{type(model).__name__} does not implement 'predict_proba'; falling back to 'predict'",
            UserWarning,
            stacklevel=2,
        )
        response_method = "predict"

    if not hasattr(model, response_method):
        raise ValueError(
            f"{type(model).__name__} has neither 'predict_proba' nor 'predict'"
        )

    x_arr = np.asarray(x)
    x0_min, x0_max = x_arr[:, 0].min() - 1.0, x_arr[:, 0].max() + 1.0
    x1_min, x1_max = x_arr[:, 1].min() - 1.0, x_arr[:, 1].max() + 1.0

    xx0, xx1 = np.meshgrid(
        np.linspace(x0_min, x0_max, 100),
        np.linspace(x1_min, x1_max, 100),
    )
    grid = np.column_stack((xx0.ravel(), xx1.ravel()))

    match response_method:
        case "predict":
            response = model.predict(grid)
            classes = getattr(model, "classes_", None)
            n_classes = (
                len(classes) if classes is not None else int(np.unique(response).size)
            )
            disp_response = response.reshape(xx0.shape)
        case "predict_proba":
            proba = model.predict_proba(grid)
            n_classes = proba.shape[1]
            if n_classes == 2:
                disp_response = proba[:, 1].reshape(xx0.shape)
            else:
                disp_response = proba.reshape(*xx0.shape, n_classes)

    disp = DecisionBoundaryDisplay(
        xx0=xx0,
        xx1=xx1,
        n_classes=max(n_classes, 2),  # prevent color normalization when n_classes=1
        response=disp_response,
    )
    disp.plot(ax=ax, plot_method=plot_method, **kw)


# --- Performance ---


def _compute_regression_metrics(
    y_true: ArrayLike, y_pred: ArrayLike, n_features: int
) -> pd.Series:
    return pd.Series(
        {
            "MSE": metrics.mean_squared_error(y_true, y_pred),
            "RMSE": metrics.root_mean_squared_error(y_true, y_pred),
            "MAE": metrics.mean_absolute_error(y_true, y_pred),
            "MAPE": metrics.mean_absolute_percentage_error(y_true, y_pred),
            "R2": metrics.coefficient_of_determination(y_true, y_pred),
            "R2 adj": metrics.coefficient_of_determination_adjusted(
                y_true, y_pred, n_features=n_features
            ),
        }
    )


def _compute_classification_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> pd.Series:
    p_macro = metrics.precision(y_true, y_pred, average="macro")
    r_macro = metrics.recall(y_true, y_pred, average="macro")
    f1_macro = metrics.fbeta_score(y_true, y_pred, beta=1, average="macro")

    p_weighted = metrics.precision(y_true, y_pred, average="weighted")
    r_weighted = metrics.recall(y_true, y_pred, average="weighted")
    f1_weighted = metrics.fbeta_score(y_true, y_pred, beta=1, average="weighted")

    return pd.Series(
        {
            "Accuracy": metrics.accuracy(y_true, y_pred),
            "Balanced accuracy": metrics.balanced_accuracy(y_true, y_pred),
            "Precision (macro)": p_macro,
            "Recall (macro)": r_macro,
            "F1 (macro)": f1_macro,
            "Precision (weighted)": p_weighted,
            "Recall (weighted)": r_weighted,
            "F1 (weighted)": f1_weighted,
        }
    )


def _compute_clustering_metrics(
    x: ArrayLike, labels_true: ArrayLike, labels_pred: ArrayLike
) -> pd.Series:
    return pd.Series(
        {
            "RI": metrics.rand_index(labels_true, labels_pred),
            "ARI": metrics.adjusted_rand_index(labels_true, labels_pred),
            "MI": metrics.mutual_information(labels_true, labels_pred),
            "AMI": metrics.adjusted_mutual_information(labels_true, labels_pred),
            "Silhouette": metrics.silhouette_score(x, labels_pred),
            "Geodesic Silhouette ": metrics.geodesic_silhouette_score(x, labels_pred),
        }
    )


def _compute_projection_metrics(x: ArrayLike, x_emb: ArrayLike) -> pd.Series:
    return pd.Series(
        {
            "Continuity": metrics.continuity(x, x_emb),
            "Shepard Correlation": metrics.shepard_correlation(x, x_emb),
            "Stress": metrics.stress(x, x_emb, scale=True),
            "Trustworthiness": metrics.trustworthiness(x, x_emb),
        }
    )


# --- High-Level Functions


def get_results(
    problem: ProblemType,
    datasets: DatasetMap,
    models: list[BaseEstimator],
) -> dict[str, dict[str, FitResult]]:
    names = [type(m).__name__ for m in models]
    return {
        name: {
            ds_name: _fit_one(model, problem, x, y)
            for ds_name, (x, y) in datasets.items()
        }
        for model, name in zip(models, names, strict=True)
    }


def plot_performance(
    problem: ProblemType,
    datasets: DatasetMap,
    results: dict[str, dict[str, FitResult]] | None = None,
    class_names: list[str] | None = None,
    response_method: Literal["predict", "predict_proba"] = "predict",
    plot_method: Literal["pcolormesh", "contourf", "contour"] = "pcolormesh",
    plot_kwargs: dict[str, Any] | None = None,
) -> None:
    kw = {"alpha": 0.25} | (plot_kwargs or {})
    ds_items = list(datasets.items())
    n_cols = len(ds_items)
    n_rows = 1 if (results is None or problem == "regression") else len(results)

    subplot_kw = (
        {"projection": "3d"} if (problem == "projection" and results is None) else None
    )
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(7 * n_cols, 6 * n_rows),
        squeeze=False,
        subplot_kw=subplot_kw,
    )
    cmap = plt.colormaps["plasma"]

    for col, (ds_name, (x, y)) in enumerate(ds_items):
        # raw data only
        if results is None:
            ax = axes[0, col]
            _plot_raw(ax, fig, problem, x, y, cmap, class_names)
            ax.set_title(ds_name)
            ax.grid(True, alpha=0.5)
            continue

        # fitted models
        for row, (model_name, ds_results) in enumerate(results.items()):
            ax = axes[0, col] if problem == "regression" else axes[row, col]
            res = ds_results[ds_name]

            match problem:
                case "regression":
                    if row == 0:
                        ax.scatter(x, y, color="dimgray", alpha=0.6, label="Data")
                    grid = np.linspace(x.min(), x.max(), 100)[:, np.newaxis]
                    ax.plot(
                        grid, res.model.predict(grid), linewidth=2.5, label=model_name
                    )
                    ax.legend()

                case "classification":
                    _plot_boundary(ax, res.model, x, response_method, plot_method, kw)
                    _scatter_classes(ax, x, y, cmap, class_names)

                case "clustering":
                    _scatter_clusters(ax, x, res.y_pred, cmap)

                case "projection":
                    sc = ax.scatter(
                        res.y_pred[:, 0], res.y_pred[:, 1], c=y, cmap="viridis", s=35
                    )
                    fig.colorbar(sc, ax=ax, pad=0.05, shrink=0.7)

            prefix = "Regression" if problem == "regression" else model_name
            ax.set_title(f"{prefix} | {ds_name}")
            ax.grid(True, alpha=0.5)

    plt.tight_layout()
    plt.show()
    plt.close(fig)


def get_performance_report(
    problem: ProblemType,
    datasets: DatasetMap,
    results: dict[str, dict[str, FitResult]],
) -> pd.DataFrame:
    frames = {}

    for model_name, ds_results in results.items():
        for ds_name, (x, y) in datasets.items():
            y_pred = ds_results[ds_name].y_pred

            match problem:
                case "regression":
                    frames[(model_name, ds_name)] = _compute_regression_metrics(
                        y, y_pred, n_features=x.shape[1]
                    )
                case "classification":
                    frames[(model_name, ds_name)] = _compute_classification_metrics(
                        y, y_pred
                    )
                case "clustering":
                    frames[(model_name, ds_name)] = _compute_clustering_metrics(
                        x, y, y_pred
                    )
                case "projection":
                    frames[(model_name, ds_name)] = _compute_projection_metrics(
                        x, y_pred
                    )

    combined = pd.concat(frames, names=["Model", "Dataset"])
    df = combined.unstack(level=[1, 2])

    # preserve exact insertion order for Models, Datasets, and Metrics
    model_order = list(results.keys())
    ds_order = list(datasets.keys())
    metric_order = list(next(iter(frames.values())).index)
    col_order = pd.MultiIndex.from_product(
        [ds_order, metric_order], names=["Dataset", None]
    )

    return df.reindex(index=model_order, columns=col_order)
