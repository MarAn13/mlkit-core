import copy
import logging
import zipfile
from pathlib import Path
from typing import Literal, Self

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.model_selection import KFold
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)

from mlkit import data
from mlkit.base import BaseEstimator
from mlkit.metrics import (
    classification_report,
    clustering_report,
    projection_report,
    regression_report,
)
from mlkit.utils._typing import Float1D, Float2D, Int1D

logger = logging.getLogger(__name__)


def _fit_and_predict(
    model: BaseEstimator,
    problem: Literal["regression", "classification", "clustering", "projection"],
    x: np.ndarray,
    y: np.ndarray | None = None,
    predict_grid: np.ndarray | None = None,
    response_method: Literal["predict", "predict_proba"] = "predict",
) -> dict:
    """
    Handles all model fitting, prediction, and grid evaluation logic safely.
    """
    m = copy.deepcopy(model)
    res = {"model": m}

    x_fit = x[:, np.newaxis] if problem == "regression" and x.ndim == 1 else x

    x_pred = x_fit if predict_grid is None else predict_grid
    if problem == "regression" and predict_grid is not None and predict_grid.ndim == 1:
        x_pred = predict_grid[:, np.newaxis]

    match problem:
        case "regression":
            m.fit(x_fit, y)
            res["y_pred"] = m.predict(x_pred)

        case "classification":
            m.fit(x_fit, y)
            res["y_pred"] = m.predict(x_pred)
            if hasattr(m, "predict_proba"):
                res["y_proba"] = m.predict_proba(x_pred)

        case "clustering":
            if predict_grid is not None:
                if hasattr(m, "predict"):
                    m.fit(x_fit)
                    res["y_pred"] = m.predict(x_pred)
                else:
                    m.fit(x_fit) if hasattr(m, "fit") else getattr(m, "fit_predict")(
                        x_fit
                    )
                    res["y_pred"] = np.full(x_pred.shape[0], fill_value=-1)
            else:
                if hasattr(m, "predict"):
                    m.fit(x_fit)
                    res["y_pred"] = m.predict(x_fit)
                elif hasattr(m, "fit_predict"):
                    res["y_pred"] = m.fit_predict(x_fit)
                else:
                    m.fit(x_fit)
                    res["y_pred"] = m.labels_

        case "projection":
            if hasattr(m, "fit_transform"):
                res["y_pred"] = m.fit_transform(x_fit)
            elif hasattr(m, "transform"):
                m.fit(x_fit)
                res["y_pred"] = m.transform(x_fit)

    # extraction for grid-plotting meshes
    if predict_grid is not None:
        if "grid_z" not in res:
            if response_method == "predict_proba" and "y_proba" in res:
                res["grid_z"] = np.argmax(res["y_proba"], axis=1)
            else:
                res["grid_z"] = res["y_pred"]

    return res


def get_results(
    problem: Literal["regression", "classification", "clustering", "projection"],
    arr_x: list[Float2D],
    arr_y: list[Int1D | Float1D],
    models: list[BaseEstimator],
    model_names: list[str] | None = None,
) -> dict:
    if model_names is None:
        model_names = [m.__class__.__name__ for m in models]

    titles = ["Linear", "Non-Linear"]
    results = {name: {} for name in model_names}

    for i, (x, y) in enumerate(zip(arr_x, arr_y)):
        for model, name in zip(models, model_names):
            results[name][titles[i]] = _fit_and_predict(model, problem, x, y)

    return results


def plot_performance(
    problem: Literal["regression", "classification", "clustering", "projection"],
    arr_x: list[Float2D],
    arr_y: list[Int1D | Float1D],
    results: dict | None = None,
    class_names: list[str] | None = None,
    response_method: Literal["predict", "predict_proba"] = "predict",
    plot_method: Literal["pcolormesh", "contourf", "contour"] = "pcolormesh",
    kwargs: dict = {"alpha": 0.25},
) -> None:
    model_names = list(results.keys()) if results is not None else []
    titles = ["Linear", "Non-Linear"]
    is_fig_3d = problem == "projection" and results is None

    # figure setup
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
        class_names = [str(c) for c in classes] if class_names is None else class_names

    # plotting across datasets
    for i, (x, y) in enumerate(zip(arr_x, arr_y)):
        ax_ = ax.ravel()[i]

        # plot raw data
        if results is None:
            match problem:
                case "regression":
                    ax_.scatter(x, y, color="dimgray", alpha=0.7, label="Data")
                    ax_.legend()
                case "classification" | "clustering":
                    for c, (cls, c_name) in enumerate(zip(classes, class_names)):
                        ax_.scatter(
                            x[y == cls, 0],
                            x[y == cls, 1],
                            color=cmap(c / len(class_names)),
                            label=c_name,
                            edgecolors="white",
                            linewidths=0.5,
                        )
                    ax_.legend()
                case "projection":
                    scatter = ax_.scatter(
                        x[:, 0],
                        x[:, 1],
                        x[:, 2],
                        c=y,
                        cmap="viridis",
                        s=45,
                        edgecolors="none",
                        alpha=1.0,
                    )
                    fig.colorbar(scatter, ax=ax_, pad=0.1, shrink=0.6)
                    for spine in [ax_.xaxis, ax_.yaxis, ax_.zaxis]:
                        spine.set_pane_color((1.0, 1.0, 1.0, 0.0))

            ax_.set_title(titles[i])
            ax_.grid(True, alpha=0.5)
            continue

        # plot raw data + model boundaries
        for idx, model_name in enumerate(model_names):
            ax_target = ax_ if problem == "regression" else ax[idx, i]
            model_ = results[model_name][titles[i]]["model"]

            match problem:
                case "regression":
                    # plot raw data
                    if idx == 0:
                        ax_target.scatter(
                            x, y, color="dimgray", alpha=0.6, label="data"
                        )

                    domain = np.linspace(x.min(), x.max(), num=100)

                    pred_res = _fit_and_predict(
                        model_, problem, x, y, predict_grid=domain
                    )
                    ax_target.plot(
                        domain, pred_res["y_pred"], linewidth=2.5, label=model_name
                    )
                    ax_target.legend()

                case "classification":
                    for c, (cls, c_name) in enumerate(zip(classes, class_names)):
                        ax_target.scatter(
                            x[y == cls, 0],
                            x[y == cls, 1],
                            color=cmap(c / len(class_names)),
                            label=c_name,
                            edgecolors="white",
                            linewidths=0.5,
                        )

                    eps = 1.0
                    xx_1, xx_2 = np.meshgrid(
                        np.linspace(x[:, 0].min() - eps, x[:, 0].max() + eps, 100),
                        np.linspace(x[:, 1].min() - eps, x[:, 1].max() + eps, 100),
                    )
                    grid = np.c_[xx_1.ravel(), xx_2.ravel()]

                    pred_res = _fit_and_predict(
                        model_,
                        problem,
                        x,
                        y,
                        predict_grid=grid,
                        response_method=response_method,
                    )
                    z = pred_res["grid_z"].reshape(xx_1.shape)
                    getattr(ax_target, plot_method)(xx_1, xx_2, z, **kwargs)
                    ax_target.legend()

                case "clustering":
                    eps_grid = 1.0
                    xx_1, xx_2 = np.meshgrid(
                        np.linspace(
                            x[:, 0].min() - eps_grid, x[:, 0].max() + eps_grid, 100
                        ),
                        np.linspace(
                            x[:, 1].min() - eps_grid, x[:, 1].max() + eps_grid, 100
                        ),
                    )
                    grid = np.c_[xx_1.ravel(), xx_2.ravel()]

                    pred_res = _fit_and_predict(
                        model_,
                        problem,
                        x,
                        y,
                        predict_grid=grid,
                        response_method=response_method,
                    )

                    if hasattr(model_, "predict"):
                        z = pred_res["grid_z"].reshape(xx_1.shape)
                        getattr(ax_target, plot_method)(
                            xx_1, xx_2, z, zorder=1, **kwargs
                        )

                    cluster_labels = results[model_name][titles[i]]["y_pred"]
                    unique_clusters = np.unique(cluster_labels)

                    for c, cluster_id in enumerate(unique_clusters):
                        mask = cluster_labels == cluster_id

                        if cluster_id == -1:
                            color = "dimgray"
                            label_name = "Noise"
                        else:
                            color = cmap(c / max(1, len(unique_clusters) - 1))
                            label_name = f"Cluster {cluster_id}"

                        ax_target.scatter(
                            x[mask, 0],
                            x[mask, 1],
                            color=color,
                            label=label_name,
                            edgecolors="white",
                            linewidths=0.5,
                            zorder=3,
                        )
                    ax_target.legend()

                case "projection":
                    model_data = results[model_name][titles[i]]
                    x_proj = model_data.get("y_pred", x)

                    scatter = ax_target.scatter(
                        x_proj[:, 0],
                        x_proj[:, 1],
                        c=y,
                        cmap="viridis",
                        s=35,
                        edgecolors="none",
                        alpha=1.0,
                    )
                    fig.colorbar(scatter, ax=ax_target, pad=0.05, shrink=0.7)

            title_prefix = "Regression" if problem == "regression" else model_name
            ax_target.set_title(f"{title_prefix} | {titles[i]}")
            ax_target.grid(True, alpha=0.5)

    plt.tight_layout()
    plt.show()
    plt.close()


def get_performance_report(
    problem: Literal["regression", "classification", "clustering", "projection"],
    arr_x: list[Float2D],
    arr_y: list[Int1D | Float1D],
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

                case "projection":
                    report_df = projection_report(x, y_pred, return_dataframe=True)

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
        case "clustering":
            cluster_metrics = report_df.index.tolist()
            df_flat["Metric"] = pd.Categorical(
                df_flat["Metric"], categories=cluster_metrics, ordered=True
            )
            pivot_cols = ["Dataset", "Metric"]
        case "projection":
            metrics = report_df.index.tolist()
            df_flat["Metric"] = pd.Categorical(
                df_flat["Metric"], categories=metrics, ordered=True
            )
            pivot_cols = ["Dataset", "Metric"]

    perf = df_flat.pivot_table(
        index="Model", columns=pivot_cols, values="Value", aggfunc="first"
    )
    perf.sort_index(axis=1, inplace=True)
    perf.sort_index(axis=0, inplace=True)
    perf.index.name = None

    return perf


class TitanicFeatureProcessor(BaseEstimator, TransformerMixin):
    """
    Custom transformer for Titanic dataset features preprocessing.
    Adheres to sklearn API for compatibility with Pipeline.
    """

    def __init__(self, n_neighbors=17):
        self.n_neighbors = n_neighbors

        self.imputer_ = None
        self.encoder_ = None
        self.scaler_ = None
        self.final_columns_ = None
        self.feature_names_out_ = None

    def _stateless_preprocess(self, x: pd.DataFrame) -> pd.DataFrame:
        x_clean = x.copy()

        cols_to_drop = ["PassengerId", "Name", "Ticket", "Embarked", "Cabin"]
        x_clean.drop(cols_to_drop, errors="ignore", inplace=True, axis=1)

        # revert SES proxy for better interpretability
        if "Pclass" in x_clean.columns:
            x_clean["Pclass"] = x_clean["Pclass"].replace({3: 1, 1: 3})

        num_cols = [col for col in x_clean.columns if col != "Sex"]
        x_clean[num_cols] = x_clean[num_cols].astype(np.float64)

        return x_clean

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> Self:
        x_clean = self._stateless_preprocess(x)

        self.encoder_ = OneHotEncoder(drop="if_binary", sparse_output=False)
        encoded_sex = self.encoder_.fit_transform(x_clean[["Sex"]])
        x_clean.drop("Sex", axis=1, inplace=True)
        x_clean["Sex_male"] = encoded_sex.ravel()

        x_clean = x_clean.astype(np.float64)

        self.final_columns_ = x_clean.columns.tolist()
        self.feature_names_out_ = np.array(self.final_columns_)

        self.imputer_ = KNNImputer(n_neighbors=self.n_neighbors)
        imputed_arr = self.imputer_.fit_transform(x_clean)

        self.scaler_ = StandardScaler()
        self.scaler_.fit(imputed_arr)

        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        x_clean = self._stateless_preprocess(x)

        encoded_sex = self.encoder_.transform(x_clean[["Sex"]])
        x_clean.drop("Sex", axis=1, inplace=True)
        x_clean["Sex_male"] = encoded_sex.ravel()

        x_clean = x_clean.astype(np.float64)

        imputed_arr = self.imputer_.transform(x_clean)
        scaled_arr = self.scaler_.transform(imputed_arr)

        return pd.DataFrame(scaled_arr, columns=self.final_columns_, index=x.index)

    def get_feature_names_out(
        self, input_features=None
    ) -> np.ndarray[tuple[int], np.dtype[np.str_]]:
        return self.feature_names_out_


class TitanicTargetProcessor(BaseEstimator, TransformerMixin):
    """
    Custom transformer for Titanic dataset target preprocessing.
    Adheres to sklearn API for compatibility with Pipeline.
    """

    def fit(self, y: pd.Series, x=None) -> Self:
        return self

    def transform(self, y: pd.Series) -> pd.Series:
        return y.astype(np.int64)

    def inverse_transform(self, y: pd.Series) -> pd.Series:
        return y.copy()


class SMSFeatureProcessor(BaseEstimator, TransformerMixin):
    """
    Custom transfromer for SMS dataset features preprocessing.
    Adheres to sklearn API for compatibility with Pipeline.
    """

    def __init__(
        self,
        tokenizer_type: Literal["classic", "modern"] = "modern",
        max_len: int = 12,
    ) -> None:
        self.tokenizer_type = tokenizer_type
        self.max_len = max_len

        self.tokenizer_ = None
        self.embedder_ = None
        self.scaler_ = None
        self.final_columns_ = None
        self.feature_names_out_ = None

    def fit(self, x: pd.DataFrame, y=None) -> Self:
        x_clean = x[["v2"]].rename(columns={"v2": "email"})

        self.tokenizer_ = data.Tokenizer(
            tokenizer_type=self.tokenizer_type, max_len=self.max_len
        )
        x_clean = self.tokenizer_.fit_transform(x_clean)

        self.embedder_ = data.TFIDFVectorizer(max_features=1000)
        x_clean = self.embedder_.fit_transform(x_clean)

        if hasattr(self.embedder_, "get_feature_names_out"):
            self.final_columns_ = list(self.embedder_.get_feature_names_out())
        else:
            self.final_columns_ = [f"token_{i}" for i in range(x_clean.shape[1])]

        self.feature_names_out_ = np.array(self.final_columns_)

        self.scaler_ = StandardScaler()
        self.scaler_.fit(x_clean)

        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        x_clean = x[["v2"]].rename(columns={"v2": "email"})
        x_clean = self.tokenizer_.transform(x_clean)
        x_clean = self.embedder_.transform(x_clean)
        x_clean = self.scaler_.transform(x_clean)
        return pd.DataFrame(x_clean, columns=self.final_columns_, index=x.index)

    def get_feature_names_out(
        self, input_features=None
    ) -> np.ndarray[tuple[int], np.dtype[np.str_]]:
        return self.feature_names_out_


class SMSTargetProcessor(BaseEstimator, TransformerMixin):
    """
    Custom transformer for SMS dataset target preprocessing.
    Adheres to sklearn API for compatibility with Pipeline.
    """

    def __init__(self) -> None:
        self.encoder_ = None

    def fit(self, y: pd.Series, x=None) -> Self:
        y_2d = np.asarray(y).reshape(-1, 1)

        self.encoder_ = OneHotEncoder(drop="if_binary", sparse_output=False)
        self.encoder_.fit(y_2d)

        return self

    def transform(self, y: pd.Series) -> pd.Series:
        y_2d = np.asarray(y).reshape(-1, 1)
        y_clean = self.encoder_.transform(y_2d)
        return y_clean.ravel().astype(np.int64)


class ObesityFeatureProcessor(BaseEstimator, TransformerMixin):
    """
    Custom transformer for Obesity Levels dataset features preprocessing.
    Adheres to sklearn API for compatibility with Pipeline.
    """

    def __init__(self, n_neighbors=17):
        self.n_neighbors = n_neighbors

        self.onehot_cols_ = [
            "Gender",
            "family_history_with_overweight",
            "FAVC",
            "CAEC",
            "SMOKE",
            "SCC",
            "CALC",
            "MTRANS",
        ]
        self.onehot_encoder_ = None
        self.scaler_ = None
        self.final_columns_ = None
        self.feature_names_out_ = None

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> Self:
        x_clean = x.copy()

        self.onehot_encoder_ = []
        for col in self.onehot_cols_:
            onehot = OneHotEncoder(drop="if_binary", sparse_output=False)
            encoded_cols = onehot.fit_transform(x_clean[[col]])
            self.onehot_encoder_.append(onehot)

            x_clean.drop(col, axis=1, inplace=True)
            x_clean[onehot.get_feature_names_out([col])] = encoded_cols

        x_clean = x_clean.astype(np.float64)

        self.final_columns_ = x_clean.columns.tolist()
        self.feature_names_out_ = np.array(self.final_columns_)

        self.scaler_ = StandardScaler()
        self.scaler_.fit(x_clean)

        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        x_clean = x.copy()

        for i, col in enumerate(self.onehot_cols_):
            encoded_cols = self.onehot_encoder_[i].transform(x_clean[[col]])
            x_clean.drop(col, axis=1, inplace=True)
            x_clean[self.onehot_encoder_[i].get_feature_names_out([col])] = encoded_cols

        x_clean = x_clean.astype(np.float64)

        scaled_arr = self.scaler_.transform(x_clean)

        return pd.DataFrame(scaled_arr, columns=self.final_columns_, index=x.index)

    def get_feature_names_out(
        self, input_features=None
    ) -> np.ndarray[tuple[int], np.dtype[np.str_]]:
        return self.feature_names_out_


class ObesityTargetProcessor(BaseEstimator, TransformerMixin):
    """
    Custom transformer for Obesity Levels dataset target preprocessing.
    Adheres to sklearn API for compatibility with Pipeline.
    """

    def __init__(self) -> None:
        super().__init__()
        self.label_encoder_ = None

    def fit(self, y: pd.Series, x=None) -> Self:
        self.label_encoder_ = LabelEncoder()
        self.label_encoder_.fit(y)

        return self

    def transform(self, y: pd.Series) -> pd.Series:
        y_clean_arr = self.label_encoder_.transform(y)
        y_clean = pd.Series(y_clean_arr, index=y.index, name=y.name)
        return y_clean.astype(np.int64)

    def inverse_transform(self, y: pd.Series) -> pd.Series:
        y_clean_arr = self.label_encoder_.inverse_transform(y)
        y_clean = pd.Series(y_clean_arr, index=y.index, name=y.name)
        return y_clean


class VehicleFeatureProcessor(BaseEstimator, TransformerMixin):
    """
    Custom transfromer for Vehicle dataset features preprocessing.
    Adheres to sklearn API for compatibility with Pipeline.
    """

    def __init__(self, top_k: int = 20, n_neighbors: int = 17) -> None:
        super().__init__()
        self.top_k = top_k
        self.n_neighbors = n_neighbors

        self.top_categories_ = {}
        self.target_encoders_ = {}
        self.ordinal_encoders_ = {}
        self.onehot_encoders_ = {}
        self.imputer_ = None
        self.scaler_ = None
        self.final_columns_ = None
        self.feature_names_out_ = None
        self.x_fitted_ = None

    def fit(self, x: pd.DataFrame, y: pd.Series) -> Self:
        x_clean = x.copy()
        y_clean = y.copy()

        x_clean["Engine"] = x_clean["Engine"].map(
            lambda el: el.replace("cc", "").strip(), na_action="ignore"
        )
        x_clean["Engine"] = pd.to_numeric(x_clean["Engine"], errors="coerce")

        for col in ["Max Power", "Max Torque"]:
            # extract the first matching number (for bhp/Nm)
            x_clean[col] = (
                x_clean[col].astype(str).str.extract(r"(\d+\.?\d*)").astype(float)
            )

        # target encoding (top-k)
        enc_target_cols = [
            "Make",
            "Model",
            "Location",
            "Color",
        ]
        for col in enc_target_cols:
            if col in x_clean.columns:
                # top-k
                max_index = min(self.top_k, x_clean[col].nunique())
                vals = x_clean[col].value_counts().index[:max_index]
                self.top_categories_[col] = set(vals)

                x_clean[col] = x_clean[col].map(
                    lambda el: el if el in self.top_categories_[col] else "Other"
                )

                cv = KFold(n_splits=5, shuffle=True, random_state=42)
                enc = TargetEncoder(target_type="continuous", cv=cv)
                x_clean[col] = enc.fit_transform(x_clean[[col]], y_clean)
                self.target_encoders_[col] = enc

        # ordinal encoding
        enc_ord = {
            "Owner": [
                "4 or More",
                "Fourth",
                "Third",
                "Second",
                "First",
                "UnRegistered Car",
            ],
            "Drivetrain": ["FWD", "AWD", "RWD"],
        }
        for col, cats in enc_ord.items():
            if col in x_clean.columns:
                enc = OrdinalEncoder(
                    categories=[cats],
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                )
                x_clean[col] = enc.fit_transform(x_clean[[col]])
                self.ordinal_encoders_[col] = enc

        # one hot encoding
        enc_hot_cols = ["Transmission", "Fuel Type", "Seller Type"]
        for col in enc_hot_cols:
            if col in x_clean.columns:
                if col == "Transmission":
                    enc = OneHotEncoder(
                        categories=[["Manual", "Automatic"]],
                        drop="if_binary",
                        sparse_output=False,
                    )
                else:
                    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

                enc.set_output(transform="pandas")
                enc.fit(x_clean[[col]])
                self.onehot_encoders_[col] = enc

                enc_col = enc.transform(x_clean[[col]])
                x_clean.drop(col, axis=1, inplace=True)
                x_clean = pd.concat([x_clean, enc_col], axis=1)

        x_clean = x_clean.astype(np.float64)

        self.imputer_ = KNNImputer(n_neighbors=self.n_neighbors)
        x_imputed_arr = self.imputer_.fit_transform(x_clean)

        self.scaler_ = StandardScaler()
        x_imputed_arr = self.scaler_.fit_transform(x_imputed_arr)

        self.final_columns_ = x_clean.columns.tolist()
        self.feature_names_out_ = np.array(self.final_columns_)

        self.x_fitted_ = pd.DataFrame(
            x_imputed_arr, columns=self.final_columns_, index=x.index
        )

        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        x_clean = x.copy()

        if "Engine" in x_clean.columns:
            x_clean["Engine"] = x_clean["Engine"].map(
                lambda el: el.replace("cc", "").strip(), na_action="ignore"
            )
            x_clean["Engine"] = pd.to_numeric(x_clean["Engine"], errors="coerce")

        for col in ["Max Power", "Max Torque"]:
            if col in x_clean.columns:
                x_clean[col] = (
                    x_clean[col].astype(str).str.extract(r"(\d+\.?\d*)").astype(float)
                )

        for col, enc in self.target_encoders_.items():
            if col in x_clean.columns:
                x_clean[col] = x_clean[col].map(
                    lambda el: el if el in self.top_categories_[col] else "Other"
                )
                x_clean[col] = enc.transform(x_clean[[col]])

        for col, enc in self.ordinal_encoders_.items():
            if col in x_clean.columns:
                x_clean[col] = enc.transform(x_clean[[col]])

        for col, enc in self.onehot_encoders_.items():
            if col in x_clean.columns:
                enc_col = enc.transform(x_clean[[col]])
                x_clean.drop(col, axis=1, inplace=True)
                x_clean = pd.concat([x_clean, enc_col], axis=1)

        # fill missing columns
        for col in self.final_columns_:
            if col not in x_clean.columns:
                x_clean[col] = 0.0

        x_clean = x_clean[self.final_columns_]

        x_clean = x_clean.astype(np.float64)

        x_imputed_arr = self.imputer_.transform(x_clean)
        x_imputed_arr = self.scaler_.transform(x_imputed_arr)

        return pd.DataFrame(x_imputed_arr, columns=self.final_columns_, index=x.index)

    def fit_transform(
        self, x: pd.DataFrame, y: pd.Series, **fit_params
    ) -> pd.DataFrame:
        """
        Returns the leak-free, cross-fitted DataFrame during training.
        """
        self.fit(x, y)
        return self.x_fitted_

    def get_feature_names_out(
        self, input_features=None
    ) -> np.ndarray[tuple[int], np.dtype[np.str_]]:
        return self.feature_names_out_


class VehicleTargetProcessor(BaseEstimator, TransformerMixin):
    """
    Custom transformer for Vehicle dataset target preprocessing.
    Adheres to sklearn API for compatibility with Pipeline.
    """

    def __init__(self) -> None:
        super().__init__()
        self.scaler_ = None

    def fit(self, y: pd.Series, x=None) -> Self:
        self.scaler_ = StandardScaler()
        y_2d = np.asarray(y).reshape(-1, 1)
        self.scaler_.fit(y_2d)

        return self

    def transform(self, y: pd.Series) -> pd.Series:
        y_2d = np.asarray(y).reshape(-1, 1)
        scaled_arr = self.scaler_.transform(y_2d).ravel()
        return pd.Series(scaled_arr, index=y.index, name=y.name)

    def inverse_transform(self, y: pd.Series) -> pd.Series:
        y_2d = np.asarray(y).reshape(-1, 1)
        scaled_arr = self.scaler_.inverse_transform(y_2d).ravel()
        return pd.Series(scaled_arr, index=y.index, name=y.name)


def fetch_data(
    dataset: Literal["titanic", "spam", "obesity", "car-price"] = "titanic",
    data_dir: str = "../data",
) -> tuple[pd.DataFrame, pd.DataFrame] | pd.DataFrame | None:
    """Fetches one of the provided datasets. Downloads if it doesn't exist.

    Returns as dataframes in format: train, test.

    Args:
        dataset: Name of the dataset.
        data_dir: Local directory for download and extraction.

    Returns:
        A tuple of (train_df, test_df) for `"titanic"`, or a single `pd.DataFrame` otherwise.
    """
    dataset_configs = {
        "titanic": {
            "slug": "titanic",
            "is_competition": True,
            "dir": "titanic",
            "zip_name": "titanic.zip",
            "targets": ["train.csv", "test.csv"],
        },
        "spam": {
            "slug": "uciml/sms-spam-collection-dataset",
            "is_competition": False,
            "dir": "sms",
            "zip_name": "sms-spam-collection-dataset.zip",
            "targets": ["spam.csv"],
        },
        "obesity": {
            "slug": "fatemehmehrparvar/obesity-levels",
            "is_competition": False,
            "dir": "obesity",
            "zip_name": "obesity-levels.zip",
            "targets": ["ObesityDataSet_raw_and_data_sinthetic.csv"],
        },
        "car-price": {
            "slug": "nehalbirla/vehicle-dataset-from-cardekho",
            "is_competition": False,
            "dir": "car-price",
            "zip_name": "vehicle-dataset-from-cardekho.zip",
            "targets": ["car details v4.csv"],
        },
    }

    if dataset not in dataset_configs:
        raise ValueError(
            f"Incorrect dataset provided: {dataset!r}. Choose from {list(dataset_configs.keys())}"
        )

    data_path = Path(data_dir)

    config = dataset_configs[dataset]
    dir_raw = "raw"
    dataset_dir = data_path / config["dir"] / dir_raw
    zip_file = dataset_dir / config["zip_name"]
    target_files = [dataset_dir / file for file in config["targets"]]

    # ensure the target directory exists
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # check if files already exist
    if all([file.exists() for file in target_files]):
        logger.info("Dataset already exists. Skipping download")
    else:
        logger.info("Dataset not found. Starting download from Kaggle...")
        api = KaggleApi()
        api.authenticate()

        # use correct Kaggle endpoint
        if config["is_competition"]:
            api.competition_download_files(config["slug"], path=str(dataset_dir))
        else:
            api.dataset_download_files(
                config["slug"], path=str(dataset_dir), unzip=False
            )

        # extract zip archive
        logger.info("Unzipping files...")
        with zipfile.ZipFile(zip_file, "r") as zip_ref:
            zip_ref.extractall(dataset_dir)

        # clean up
        zip_file.unlink()
        logger.info(f"Done! Data is ready in: {dataset_dir.resolve()}")

    try:
        match dataset:
            case "titanic":
                return pd.read_csv(target_files[0]), pd.read_csv(target_files[1])
            case "spam":
                return pd.read_csv(target_files[0], encoding="ISO-8859-1")
            case "obesity":
                return pd.read_csv(target_files[0])
            case "car-price":
                return pd.read_csv(target_files[0])
    except Exception as e:
        raise RuntimeError(f"DataFrame reading went wrong for {dataset}") from e
