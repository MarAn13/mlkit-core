from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _eval import (
    DatasetMap,
    FitResult,
    ProblemType,
    _compute_classification_metrics,
    _compute_clustering_metrics,
    _compute_projection_metrics,
    _compute_regression_metrics,
    _fit_one,
    _plot_boundary,
    _plot_raw,
    _scatter_classes,
    _scatter_clusters,
)

from mlkit.base import BaseEstimator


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
                    _plot_boundary(
                        ax, res.model, x, "predict", plot_method, kw | {"zorder": 1}
                    )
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
                        x, y, y_pred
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
