from typing import Literal
from typing_utils import (
    Features,
    Target,
    TargetLabels,
    TargetValues,
    Samples1D,
    NonNegativeInt,
    VerboseLevel,
    Probs2D,
)
from metrics import regression_report, classification_report, clustering_report
from models import BaseModel, BaseClassifier, LogisticRegressionBinary

from sklearn.model_selection import KFold

import copy
import pandas as pd
import numpy as np
from numpy import typing as npt
import matplotlib.pyplot as plt


def get_results(
    problem: Literal["regression", "classification", "clustering", "projection"],
    arr_x: list[Features],
    arr_y: list[Target],
    models: list[BaseModel],
    model_names: list[str] | None = None,
) -> dict:
    if model_names is None:
        model_names = [m.__class__.__name__ for m in models]
    titles = ["Linear", "Non-Linear"]
    results = {name: {} for name in model_names}
    for i, (x, y) in enumerate(zip(arr_x, arr_y)):
        for model, model_name in zip(models, model_names):
            model_ = copy.deepcopy(model)
            match problem:
                case "regression":
                    x_ = x[:, np.newaxis] if x.ndim == 1 else x
                    model_.fit(x_, y)
                    y_pred = model_.predict(x_)
                    results[model_name][titles[i]] = {"y_pred": y_pred, "model": model_}
                case "classification" | "clustering":
                    model_.fit(x, y)
                    y_pred = model_.predict(x)
                    res_dict = {"y_pred": y_pred}
                    if hasattr(model_, "predict_proba"):
                        res_dict["y_proba"] = model_.predict_proba(x)
                    res_dict["model"] = model_
                    results[model_name][titles[i]] = res_dict
                case "projection":
                    if hasattr(model_, "transform"):
                        model_.fit(x)
                    results[model_name][titles[i]] = {"model": model_}

    return results


def plot_performance(
    problem: Literal["regression", "classification", "clustering", "projection"],
    arr_x: list[Features],
    arr_y: list[Target],
    results: dict | None = None,
    class_names: list[str] | None = None,
    response_method: Literal["predict", "predict_proba"] = "predict",
    plot_method: Literal["pcolormesh", "contourf", "contour"] = "pcolormesh",
    kwargs: dict = {"alpha": 0.25},
) -> None:
    model_names = list(results.keys()) if results is not None else []
    titles = ["Linear", "Non-Linear"]
    is_fig_3d = problem == "projection" and results is None

    if results is None or problem == "regression":
        fig, ax = plt.subplots(
            1,
            2,
            figsize=(12, 5),
            squeeze=False,
            subplot_kw={"projection": "3d"} if is_fig_3d else None,
        )
    else:
        fig, ax = plt.subplots(
            max(1, len(model_names)),
            2,
            figsize=(12, 5 * max(1, len(model_names))),
            squeeze=False,
        )

    cmap = plt.colormaps.get_cmap("plasma")
    if problem in ("classification", "clustering"):
        classes = np.unique(np.concatenate(arr_y, axis=None))
        if class_names is None:
            class_names = [str(c) for c in classes]

    for i, (x, y) in enumerate(zip(arr_x, arr_y)):
        ax_ = ax.ravel()[i]
        # plot raw data
        if results is None:
            match problem:
                case "regression":
                    ax_.scatter(x, y, color="dimgray", alpha=0.7, label="Data")
                    ax_.legend()
                case "classification" | "clustering":
                    for c, [cls, class_name] in enumerate(zip(classes, class_names)):
                        ax_.scatter(
                            x[:, 0][y == cls],
                            x[:, 1][y == cls],
                            color=cmap(c / len(class_names)),
                            label=class_name,
                            edgecolors="white",
                            linewidths=0.5,
                        )
                    ax_.legend()
                case "projection":
                    # 3D with gradient
                    scatter = ax_.scatter(
                        x[:, 0],
                        x[:, 1],
                        x[:, 2],
                        c=y,
                        cmap="viridis",
                        s=45,
                        edgecolors="none",
                        linewidths=0.3,
                        alpha=1.0,
                    )
                    fig.colorbar(scatter, ax=ax_, pad=0.1, shrink=0.6)
                    ax_.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
                    ax_.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
                    ax_.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

            ax_.set_title(f"{titles[i]}")
            ax_.grid(True, alpha=0.5)
            continue

        # plot raw data + model boundaries
        if problem == "regression":
            ax_.scatter(x, y, color="dimgray", alpha=0.6, label="data")
            domain = np.linspace(x.min(), x.max(), num=100)

        for idx, model_name in enumerate(model_names):
            ax_ = ax_ if problem == "regression" else ax[idx, i]
            model_data = results[model_name][titles[i]]
            model_ = model_data["model"]

            match problem:
                case "regression":
                    domain_ = domain[:, np.newaxis] if domain.ndim == 1 else domain
                    y_domain = model_.predict(domain_)
                    ax_.plot(domain, y_domain, linewidth=2.5, label=model_name)
                    ax_.legend()
                case "classification" | "clustering":
                    for c, [cls, class_name] in enumerate(zip(classes, class_names)):
                        ax_.scatter(
                            x[:, 0][y == cls],
                            x[:, 1][y == cls],
                            color=cmap(c / len(class_names)),
                            label=class_name,
                            edgecolors="white",
                            linewidths=0.5,
                        )

                    eps = 1.0
                    grid_resolution = 100
                    xx_1, xx_2 = np.meshgrid(
                        np.linspace(
                            x[:, 0].min() - eps, x[:, 0].max() + eps, grid_resolution
                        ),
                        np.linspace(
                            x[:, 1].min() - eps, x[:, 1].max() + eps, grid_resolution
                        ),
                    )
                    grid = np.c_[xx_1.ravel(), xx_2.ravel()]

                    if response_method == "predict_proba" and hasattr(
                        model_, "predict_proba"
                    ):
                        proba = model_.predict_proba(grid)
                        z = np.argmax(proba, axis=1).reshape(xx_1.shape)
                    else:
                        z = model_.predict(grid).reshape(xx_1.shape)

                    if plot_method == "pcolormesh":
                        ax_.pcolormesh(xx_1, xx_2, z, **kwargs)
                    elif plot_method == "contourf":
                        ax_.contourf(xx_1, xx_2, z, **kwargs)
                    elif plot_method == "contour":
                        ax_.contour(xx_1, xx_2, z, **kwargs)

                    ax_.legend()
                case "projection":
                    x_transformed = (
                        model_.transform(x)
                        if hasattr(model_, "transform")
                        else model_.fit_transform(x)
                    )

                    scatter = ax_.scatter(
                        x_transformed[:, 0],
                        x_transformed[:, 1],
                        c=y,
                        cmap="viridis",
                        s=35,
                        edgecolors="none",
                        alpha=1.0,
                    )
                    fig.colorbar(scatter, ax=ax_, pad=0.05, shrink=0.7)

            ax_.set_title(
                f"Regression | {titles[i]}"
                if problem == "regression"
                else f"{model_name} | {titles[i]}"
            )
            ax_.grid(True, alpha=0.5)

    plt.tight_layout()
    plt.show()
    plt.close()


def get_performance_report(
    problem: Literal["regression", "classification", "clustering"],
    arr_x: list[Features],
    arr_y: list[Target],
    results: dict,
) -> pd.DataFrame:
    titles = ["Linear", "Non-Linear"]
    model_names = list(results.keys())
    flat_data = []
    for i, (x, y) in enumerate(zip(arr_x, arr_y)):
        for model_name in model_names:
            model_data = results[model_name][titles[i]]
            y_pred = model_data["y_pred"]

            match problem:
                case "regression":
                    x_ = x[:, np.newaxis] if x.ndim == 1 else x
                    report_df = regression_report(y, y_pred, x_, return_dataframe=True)

                    for metric_name, score in report_df["Value"].items():
                        flat_data.append(
                            {
                                "Model": model_name,
                                "Dataset": titles[i],
                                "Metric": metric_name,
                                "Value": score,
                            }
                        )

                case "classification":
                    report_df = classification_report(y, y_pred, return_dataframe=True)
                    non_global_metrics = [
                        "precision",
                        "recall",
                        "f1.0-score",
                        "support",
                    ]
                    global_metrics = list(
                        filter(
                            lambda col: col not in non_global_metrics,
                            report_df.columns.tolist(),
                        )
                    )

                    for row in report_df.index:
                        for col in report_df.columns:
                            score = report_df.loc[row, col]
                            if pd.isna(score):
                                continue

                            class_name = "global" if col in global_metrics else row

                            flat_data.append(
                                {
                                    "Model": model_name,
                                    "Dataset": titles[i],
                                    "Class": str(class_name),
                                    "Metric": str(col),
                                    "Value": score,
                                }
                            )
                case "clustering":
                    report_df = clustering_report(y_pred, y, x, return_dataframe=True)

                    for metric_name, score in report_df["Value"].items():
                        flat_data.append(
                            {
                                "Model": model_name,
                                "Dataset": titles[i],
                                "Metric": metric_name,
                                "Value": score,
                            }
                        )

    df_flat = pd.DataFrame(flat_data)
    # keep the order of passed models
    df_flat["Model"] = pd.Categorical(
        df_flat["Model"], categories=model_names, ordered=True
    )

    match problem:
        case "regression":
            reg_metrics = ["MSE", "RMSE", "MAE", "MAPE", "R2", "R2 adj"]
            df_flat["Metric"] = pd.Categorical(
                df_flat["Metric"], categories=reg_metrics, ordered=True
            )
            pivot_cols = ["Dataset", "Metric"]
        case "clustering":
            cluster_metrics = report_df.index.tolist()
            df_flat["Metric"] = pd.Categorical(
                df_flat["Metric"], categories=cluster_metrics, ordered=True
            )
            pivot_cols = ["Dataset", "Metric"]
        case "classification":
            unique_classes = [c for c in df_flat["Class"].unique() if c != "global"] + [
                "global"
            ]
            df_flat["Class"] = pd.Categorical(
                df_flat["Class"], categories=unique_classes, ordered=True
            )
            full_metric_order = [
                m for m in non_global_metrics if m in report_df.columns
            ] + global_metrics
            df_flat["Metric"] = pd.Categorical(
                df_flat["Metric"], categories=full_metric_order, ordered=True
            )
            pivot_cols = ["Dataset", "Class", "Metric"]

    perf = df_flat.pivot_table(
        index="Model", columns=pivot_cols, values="Value", aggfunc="first"
    )
    perf.sort_index(axis=1, inplace=True)
    perf.sort_index(axis=0, inplace=True)
    perf.index.name = None

    return perf
