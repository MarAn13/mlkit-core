import logging
import zipfile
from pathlib import Path
from typing import Literal, Self

import joblib
import numpy as np
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder
from sklearn.utils.validation import check_is_fitted

from mlkit.preprocessing import StandardScaler
from mlkit.preprocessing.text import TFIDFVectorizer
from mlkit.preprocessing.text.tokenizer import BPETokenizer

logger = logging.getLogger(__name__)

type DatasetName = Literal["titanic", "spam", "obesity", "car-price"]


_DATASET_CONFIGS = {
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


def fetch_data(
    dataset: DatasetName,
    data_dir: str | Path = "data",
) -> tuple[pd.DataFrame, pd.DataFrame] | pd.DataFrame:
    """Fetch a dataset from local cache or download it from Kaggle.

    Downloads and extracts the dataset archive into `<data_dir>/<dataset>/raw` if the target CSV files are not already present locally.

    Args:
        dataset: Name of the dataset to fetch.
        data_dir: Local directory for dataset storage.

    Returns:
        A `(train_df, test_df)` tuple of DataFrames when `dataset="titanic"`, or a single DataFrame for all other datasets.
    """
    if dataset not in _DATASET_CONFIGS:
        raise ValueError(
            f"Expected one of {list(_DATASET_CONFIGS.keys())!r}, got {dataset!r}"
        )

    config = _DATASET_CONFIGS[dataset]
    dataset_dir = Path(data_dir) / config["dir"] / "raw"
    zip_file = dataset_dir / config["zip_name"]
    target_files = [dataset_dir / file for file in config["targets"]]

    dataset_dir.mkdir(parents=True, exist_ok=True)

    if all(file.exists() for file in target_files):
        logger.info(f"Dataset {dataset!r} already exists. Skipping download")
    else:
        logger.info(f"Dataset {dataset!r} not found. Downloading from Kaggle...")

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
        logger.info(f"Unzipping {zip_file.name!r}...")
        try:
            with zipfile.ZipFile(zip_file, "r") as zip_ref:
                zip_ref.extractall(dataset_dir)
        finally:
            zip_file.unlink(missing_ok=True)

        logger.info(f"Dataset ready at {dataset_dir.resolve()!r}")

    try:
        match dataset:
            case "titanic":
                return pd.read_csv(target_files[0]), pd.read_csv(target_files[1])
            case "spam":
                return pd.read_csv(target_files[0], encoding="ISO-8859-1")
            case "obesity" | "car-price":
                return pd.read_csv(target_files[0])

    except Exception as e:
        raise RuntimeError(f"Failed to read DataFrame for {dataset!r}") from e


class TitanicFeatureProcessor(BaseEstimator, TransformerMixin):
    """Custom transformer for Titanic dataset features preprocessing."""

    imputer_: KNNImputer
    encoder_: OneHotEncoder
    scaler_: StandardScaler
    final_columns_: list[str]
    feature_names_out_: np.ndarray[tuple[int], np.dtype[np.str_]]

    def __init__(self, n_neighbors: int = 17) -> None:
        self.n_neighbors = n_neighbors

    def _stateless_preprocess(self, x: pd.DataFrame) -> pd.DataFrame:
        x_clean = x.copy()

        cols_to_drop = ["PassengerId", "Name", "Ticket", "Embarked", "Cabin"]
        x_clean.drop(cols_to_drop, errors="ignore", inplace=True, axis=1)

        # invert SES proxy for better interpretability
        if "Pclass" in x_clean.columns:
            x_clean["Pclass"] = x_clean["Pclass"].replace({3: 1, 1: 3})

        return x_clean

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> Self:
        x_clean = self._stateless_preprocess(x)

        self.encoder_ = OneHotEncoder(drop="if_binary", sparse_output=False)
        encoded_sex = self.encoder_.fit_transform(x_clean[["Sex"]])
        sex_cols = self.encoder_.get_feature_names_out(["Sex"]).tolist()

        x_clean = x_clean.drop(columns=["Sex"])
        x_clean[sex_cols] = encoded_sex
        x_clean = x_clean.astype(np.float64)

        self.final_columns_ = x_clean.columns.tolist()
        self.feature_names_out_ = np.asarray(self.final_columns_, dtype=str)

        # scale before imputing to avoid large-magnitude feature domination
        self.scaler_ = StandardScaler()
        scaled_arr = self.scaler_.fit_transform(x_clean)

        self.imputer_ = KNNImputer(n_neighbors=self.n_neighbors)
        self.imputer_.fit(scaled_arr)

        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["imputer_", "encoder_", "scaler_", "final_columns_"])

        x_clean = self._stateless_preprocess(x)

        encoded_sex = self.encoder_.transform(x_clean[["Sex"]])
        sex_cols = self.encoder_.get_feature_names_out(["Sex"]).tolist()

        x_clean = x_clean.drop(columns=["Sex"])
        x_clean[sex_cols] = encoded_sex

        # enforce exact training column order and dtype
        x_clean = x_clean[self.final_columns_].astype(np.float64)

        scaled_arr = self.scaler_.transform(x_clean)
        imputed_arr = self.imputer_.transform(scaled_arr)

        return pd.DataFrame(imputed_arr, columns=self.final_columns_, index=x.index)

    def get_feature_names_out(
        self, input_features: list[str] | None = None
    ) -> np.ndarray[tuple[int], np.dtype[np.str_]]:
        check_is_fitted(self, ["feature_names_out_"])
        return self.feature_names_out_


class TitanicTargetProcessor(BaseEstimator, TransformerMixin):
    """Custom transformer for Titanic dataset target preprocessing."""

    def fit(self, y: pd.Series) -> Self:
        self.is_fitted_ = True
        return self

    def transform(self, y: pd.Series) -> pd.Series:
        return y.astype(np.int64)

    def inverse_transform(self, y: pd.Series) -> pd.Series:
        return y.copy()


class SMSFeatureProcessor(BaseEstimator, TransformerMixin):
    """Custom transfromer for SMS dataset features preprocessing."""

    tokenizer_: BPETokenizer
    embedder_: TFIDFVectorizer
    final_columns_: list[str]
    feature_names_out_: np.ndarray[tuple[int], np.dtype[np.str_]]

    def __init__(
        self,
        max_len: int = 80,
        vocab_size: int = 2000,
        max_features: int = 1000,
    ) -> None:
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.max_features = max_features

    def _stateless_preprocess(self, x: pd.DataFrame) -> pd.Series:
        return x["v2"].astype(str).rename("email")

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> Self:
        x_clean = self._stateless_preprocess(x)

        self.tokenizer_ = BPETokenizer(
            vocab_size=self.vocab_size,
            stop_words="english",
            max_len=self.max_len,
        )
        token_ids = self.tokenizer_.fit(x_clean).encode(x_clean)

        self.embedder_ = TFIDFVectorizer(
            max_df=0.95,  # drop most [PAD] tokens
            min_df=2,  # drop rare subwords
            max_features=self.max_features,
            norm="l2",
            smooth_idf=True,
        )
        embeddings = self.embedder_.fit_transform(token_ids)

        if hasattr(self.embedder_, "get_feature_names_out"):
            self.final_columns_ = list(self.embedder_.get_feature_names_out())
        else:
            self.final_columns_ = [f"token_{i}" for i in range(embeddings.shape[1])]

        self.feature_names_out_ = np.asarray(self.final_columns_, dtype=str)

        return self

    def transform(self, x: pd.DataFrame, y: pd.Series | None = None) -> csr_matrix:
        check_is_fitted(self, ["tokenizer_", "embedder_", "final_columns_"])

        x_clean = self._stateless_preprocess(x)
        token_ids = self.tokenizer_.encode(x_clean)
        return self.embedder_.transform(token_ids)

    def get_feature_names_out(
        self, input_features: list[str] | None = None
    ) -> np.ndarray[tuple[int], np.dtype[np.str_]]:
        check_is_fitted(self, ["feature_names_out_"])
        return self.feature_names_out_


class SMSTargetProcessor(BaseEstimator, TransformerMixin):
    """Custom transformer for SMS dataset target preprocessing."""

    encoder_: OneHotEncoder

    def fit(self, y: pd.Series) -> Self:
        y_2d = np.asarray(y).reshape(-1, 1)

        self.encoder_ = OneHotEncoder(drop="if_binary", sparse_output=False)
        self.encoder_.fit(y_2d)

        return self

    def transform(self, y: pd.Series) -> pd.Series:
        check_is_fitted(self, ["encoder_"])

        y_2d = np.asarray(y).reshape(-1, 1)
        y_clean = self.encoder_.transform(y_2d).ravel().astype(np.int64)

        return pd.Series(y_clean, index=y.index, name=y.name)


class VehicleFeatureProcessor(BaseEstimator, TransformerMixin):
    """Custom transformer for Vehicle dataset features preprocessing."""

    top_categories_: dict[str, set[str]]
    target_encoders_: dict[str, TargetEncoder]
    ordinal_encoders_: dict[str, OrdinalEncoder]
    onehot_encoders_: dict[str, OneHotEncoder]
    scaler_: StandardScaler
    imputer_: KNNImputer
    final_columns_: list[str]
    feature_names_out_: np.ndarray[tuple[int], np.dtype[np.str_]]

    _TARGET_COLS = ("Make", "Model", "Location", "Color")
    _ORDINAL_CATEGORIES = {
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
    _ONEHOT_COLS = ("Transmission", "Fuel Type", "Seller Type")

    def __init__(self, top_k: int = 20, n_neighbors: int = 17) -> None:
        self.top_k = top_k
        self.n_neighbors = n_neighbors

    def _stateless_preprocess(self, x: pd.DataFrame) -> pd.DataFrame:
        x_clean = x.copy()

        # clean strings and convert to numeric
        if "Engine" in x_clean.columns:
            x_clean["Engine"] = pd.to_numeric(
                x_clean["Engine"]
                .astype("string")
                .str.replace("cc", "", regex=False)
                .str.strip(),
                errors="coerce",
            )

        # extract the first matching number (for bhp/Nm)
        for col in ("Max Power", "Max Torque"):
            if col in x_clean.columns:
                x_clean[col] = pd.to_numeric(
                    x_clean[col]
                    .astype("string")
                    .str.extract(r"(\d+\.?\d*)", expand=False),
                    errors="coerce",
                )

        return x_clean

    def _fit_and_encode(self, x: pd.DataFrame, y: pd.Series) -> np.ndarray:
        x_clean = self._stateless_preprocess(x)

        self.top_categories_ = {}
        self.target_encoders_ = {}
        self.ordinal_encoders_ = {}
        self.onehot_encoders_ = {}

        # target encoding (top-k)
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        for col in self._TARGET_COLS:
            if col in x_clean.columns:
                top_vals = set(x_clean[col].value_counts().index[: self.top_k])
                self.top_categories_[col] = top_vals
                x_clean[col] = x_clean[col].where(x_clean[col].isin(top_vals), "Other")

                enc = TargetEncoder(target_type="continuous", cv=cv)
                x_clean[col] = enc.fit_transform(x_clean[[col]], y)
                self.target_encoders_[col] = enc

        # ordinal encoding
        for col, cats in self._ORDINAL_CATEGORIES.items():
            if col in x_clean.columns:
                enc = OrdinalEncoder(
                    categories=[cats],
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                )
                x_clean[col] = enc.fit_transform(x_clean[[col]])
                self.ordinal_encoders_[col] = enc

        # one-hot encoding
        for col in self._ONEHOT_COLS:
            if col in x_clean.columns:
                enc = (
                    OneHotEncoder(
                        categories=[["Manual", "Automatic"]],
                        drop="if_binary",
                        sparse_output=False,
                        handle_unknown="ignore",
                    )
                    if col == "Transmission"
                    else OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                )
                encoded = enc.fit_transform(x_clean[[col]])
                out_cols = enc.get_feature_names_out([col]).tolist()
                x_clean = x_clean.drop(columns=[col])
                x_clean[out_cols] = encoded
                self.onehot_encoders_[col] = enc

        x_clean = x_clean.astype(np.float64)
        self.final_columns_ = x_clean.columns.tolist()
        self.feature_names_out_ = np.asarray(self.final_columns_, dtype=str)

        # scale before imputing so large-magnitude features don't dominate KNN distances
        self.scaler_ = StandardScaler()
        scaled_arr = self.scaler_.fit_transform(x_clean)

        self.imputer_ = KNNImputer(n_neighbors=self.n_neighbors)
        return self.imputer_.fit_transform(scaled_arr)

    def fit(self, x: pd.DataFrame, y: pd.Series) -> Self:
        self._fit_and_encode(x, y)
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["imputer_", "scaler_", "final_columns_"])

        x_clean = self._stateless_preprocess(x)

        for col, enc in self.target_encoders_.items():
            if col in x_clean.columns:
                x_clean[col] = x_clean[col].where(
                    x_clean[col].isin(self.top_categories_[col]), "Other"
                )
                x_clean[col] = enc.transform(x_clean[[col]])

        for col, enc in self.ordinal_encoders_.items():
            if col in x_clean.columns:
                x_clean[col] = enc.transform(x_clean[[col]])

        for col, enc in self.onehot_encoders_.items():
            if col in x_clean.columns:
                encoded = enc.transform(x_clean[[col]])
                out_cols = enc.get_feature_names_out([col]).tolist()
                x_clean = x_clean.drop(columns=[col])
                x_clean[out_cols] = encoded

        # ensure any unseen missing columns exist and enforce exact training order/dtype
        x_clean = x_clean.reindex(columns=self.final_columns_, fill_value=0.0).astype(
            np.float64
        )

        scaled_arr = self.scaler_.transform(x_clean)
        imputed_arr = self.imputer_.transform(scaled_arr)

        return pd.DataFrame(imputed_arr, columns=self.final_columns_, index=x.index)

    def fit_transform(
        self, x: pd.DataFrame, y: pd.Series, **fit_params: object
    ) -> pd.DataFrame:
        """Leak-free fit+transform on training data (prevent target leakage)."""
        imputed_arr = self._fit_and_encode(x, y)
        return pd.DataFrame(imputed_arr, columns=self.final_columns_, index=x.index)

    def get_feature_names_out(
        self, input_features: list[str] | None = None
    ) -> np.ndarray[tuple[int], np.dtype[np.str_]]:
        check_is_fitted(self, ["feature_names_out_"])
        return self.feature_names_out_


class VehicleTargetProcessor(BaseEstimator, TransformerMixin):
    """Custom transformer for Vehicle dataset target preprocessing."""

    scaler_: StandardScaler

    def fit(self, y: pd.Series) -> Self:
        # convert to log-scale to reduce impact of right-skewed price distribution
        y_log = np.log1p(np.asarray(y, dtype=np.float64)).reshape(-1, 1)
        self.scaler_ = StandardScaler()
        self.scaler_.fit(y_log)

        return self

    def transform(self, y: pd.Series) -> pd.Series:
        check_is_fitted(self, ["scaler_"])
        y_log = np.log1p(np.asarray(y, dtype=np.float64)).reshape(-1, 1)
        scaled_arr = self.scaler_.transform(y_log).ravel()
        return pd.Series(scaled_arr, index=y.index, name=y.name)

    def inverse_transform(self, y: pd.Series) -> pd.Series:
        check_is_fitted(self, ["scaler_"])
        unscaled_log = self.scaler_.inverse_transform(
            np.asarray(y, dtype=np.float64).reshape(-1, 1)
        ).ravel()
        original_price = np.expm1(unscaled_log)
        return pd.Series(original_price, index=y.index, name=y.name)


class ObesityFeatureProcessor(BaseEstimator, TransformerMixin):
    """Custom transformer for Obesity Levels dataset features preprocessing."""

    ordinal_encoder_: OrdinalEncoder
    onehot_encoder_: OneHotEncoder
    scaler_: StandardScaler
    final_columns_: list[str]
    feature_names_out_: np.ndarray[tuple[int], np.dtype[np.str_]]

    _ORDINAL_COLS = ["CAEC", "CALC"]
    _ORDINAL_CATEGORIES = [
        ["no", "Sometimes", "Frequently", "Always"],
        ["no", "Sometimes", "Frequently", "Always"],
    ]
    _ONEHOT_COLS = [
        "Gender",
        "family_history_with_overweight",
        "FAVC",
        "SMOKE",
        "SCC",
        "MTRANS",
    ]

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> Self:
        x_clean = x.copy()

        # ordinal encoding for ranked frequency features
        self.ordinal_encoder_ = OrdinalEncoder(
            categories=self._ORDINAL_CATEGORIES,
            handle_unknown="use_encoded_value",
            unknown_value=np.nan,
        )
        x_clean[self._ORDINAL_COLS] = self.ordinal_encoder_.fit_transform(
            x_clean[self._ORDINAL_COLS]
        )

        # one-hot encoding for binary and nominal features
        self.onehot_encoder_ = OneHotEncoder(
            drop="if_binary",
            sparse_output=False,
            handle_unknown="ignore",
        )
        encoded_arr = self.onehot_encoder_.fit_transform(x_clean[self._ONEHOT_COLS])
        encoded_cols = self.onehot_encoder_.get_feature_names_out(
            self._ONEHOT_COLS
        ).tolist()

        x_clean = x_clean.drop(columns=self._ONEHOT_COLS)
        x_clean[encoded_cols] = encoded_arr
        x_clean = x_clean.astype(np.float64)

        self.final_columns_ = x_clean.columns.tolist()
        self.feature_names_out_ = np.asarray(self.final_columns_, dtype=str)

        self.scaler_ = StandardScaler()
        self.scaler_.fit(x_clean)

        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(
            self, ["ordinal_encoder_", "onehot_encoder_", "scaler_", "final_columns_"]
        )

        x_clean = x.copy()

        x_clean[self._ORDINAL_COLS] = self.ordinal_encoder_.transform(
            x_clean[self._ORDINAL_COLS]
        )

        encoded_arr = self.onehot_encoder_.transform(x_clean[self._ONEHOT_COLS])
        encoded_cols = self.onehot_encoder_.get_feature_names_out(
            self._ONEHOT_COLS
        ).tolist()

        x_clean = x_clean.drop(columns=self._ONEHOT_COLS)
        x_clean[encoded_cols] = encoded_arr

        # Enforce exact training column order and dtype
        x_clean = x_clean.reindex(columns=self.final_columns_, fill_value=0.0).astype(
            np.float64
        )

        scaled_arr = self.scaler_.transform(x_clean)

        return pd.DataFrame(scaled_arr, columns=self.final_columns_, index=x.index)

    def get_feature_names_out(
        self, input_features: list[str] | None = None
    ) -> np.ndarray[tuple[int], np.dtype[np.str_]]:
        check_is_fitted(self, ["feature_names_out_"])
        return self.feature_names_out_


class ObesityTargetProcessor(BaseEstimator, TransformerMixin):
    """Custom transformer for Obesity Levels dataset target preprocessing."""

    encoder_: OrdinalEncoder

    _CLASS_ORDER = [
        [
            "Insufficient_Weight",
            "Normal_Weight",
            "Overweight_Level_I",
            "Overweight_Level_II",
            "Obesity_Type_I",
            "Obesity_Type_II",
            "Obesity_Type_III",
        ]
    ]

    def fit(self, y: pd.Series) -> Self:
        self.encoder_ = OrdinalEncoder(categories=self._CLASS_ORDER)
        self.encoder_.fit(np.asarray(y).reshape(-1, 1))
        return self

    def transform(self, y: pd.Series) -> pd.Series:
        check_is_fitted(self, ["encoder_"])
        encoded_arr = (
            self.encoder_.transform(np.asarray(y).reshape(-1, 1))
            .ravel()
            .astype(np.int64)
        )
        return pd.Series(encoded_arr, index=y.index, name=y.name)

    def inverse_transform(self, y: pd.Series) -> pd.Series:
        check_is_fitted(self, ["encoder_"])
        decoded_arr = self.encoder_.inverse_transform(
            np.asarray(y).reshape(-1, 1)
        ).ravel()
        return pd.Series(decoded_arr, index=y.index, name=y.name)


def save_pipelines(
    dataset: DatasetName,
    pipeline_features: BaseEstimator,
    pipeline_target: BaseEstimator,
    pipelines_dir: str | Path = "pipelines",
) -> tuple[Path, Path]:
    """Serialize fitted feature and target preprocessing pipelines to disk.

    Args:
        dataset: Dataset identifier used as the subdirectory name.
        pipeline_features: Fitted feature preprocessing transformer or pipeline.
        pipeline_target: Fitted target preprocessing transformer or pipeline.
        pipelines_dir: Base directory where pipeline artifacts are stored.

    Returns:
        Tuple of `(features_path, target_path)` pointing to the saved `.joblib` files.
    """
    if dataset not in _DATASET_CONFIGS:
        raise ValueError(
            f"Expected one of {list(_DATASET_CONFIGS.keys())!r}, got {dataset!r}"
        )

    output_dir = Path(pipelines_dir) / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    features_path = output_dir / "pipeline_features.joblib"
    target_path = output_dir / "pipeline_target.joblib"

    joblib.dump(pipeline_features, features_path, compress=3)
    joblib.dump(pipeline_target, target_path, compress=3)

    logger.info(f"Saved pipelines for {dataset!r} to {output_dir.resolve()!r}")
    return features_path, target_path


def load_pipelines(
    dataset: DatasetName,
    pipelines_dir: str | Path = "pipelines",
) -> tuple[BaseEstimator, BaseEstimator]:
    """Load serialized feature and target preprocessing pipelines from disk.

    Args:
        dataset: Dataset identifier used as the subdirectory name.
        pipelines_dir: Base directory where pipeline artifacts are stored.

    Returns:
        Tuple of `(pipeline_features, pipeline_target)` loaded from `.joblib` files.
    """
    if dataset not in _DATASET_CONFIGS:
        raise ValueError(
            f"Expected one of {list(_DATASET_CONFIGS.keys())!r}, got {dataset!r}"
        )

    input_dir = Path(pipelines_dir) / dataset
    features_path = input_dir / "pipeline_features.joblib"
    target_path = input_dir / "pipeline_target.joblib"

    if not features_path.exists() or not target_path.exists():
        raise FileNotFoundError(
            f"Pipelines for {dataset!r} not found in {input_dir.resolve()!r}"
        )

    pipeline_features: BaseEstimator = joblib.load(features_path)
    pipeline_target: BaseEstimator = joblib.load(target_path)

    logger.info(f"Loaded pipelines for {dataset!r} from {input_dir.resolve()!r}")
    return pipeline_features, pipeline_target
