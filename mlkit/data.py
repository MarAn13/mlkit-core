import collections
import logging
import warnings
import zipfile
from pathlib import Path
from typing import Any, Literal, Self

import nltk
import numpy as np
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi
from sklearn.base import BaseEstimator, TransformerMixin
from transformers import AutoTokenizer

from .utils._ops import safe_divide
from .utils._typing import (
    Features,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    TargetLabels,
    TargetValues,
)

logger = logging.getLogger(__name__)


def norm_data(
    data: Features | TargetLabels | TargetValues, method="min-max"
) -> Features | TargetLabels | TargetValues:
    match method:
        case "min-max":
            min_val = data.min(axis=0)
            max_val = data.max(axis=0)
            data = safe_divide(data - min_val, max_val - min_val)
        case "z-score":
            data = safe_divide(data - data.mean(axis=0), data.std(axis=0))
        case _:
            msg = "Invalid argument for the method parameter was passed. Allowed arguments: 'min-max', 'z-score'."
            raise ValueError(msg)
    return data


def circle_fn(r: NonNegativeFloat, means: list[float], n_points: NonNegativeInt):
    # get circle
    angles = np.linspace(0, 2 * np.pi, n_points)
    x_1 = means[0] + r * np.cos(angles)
    x_2 = means[1] + r * np.sin(angles)
    # add some noise
    std = 0.01
    x_1 += np.random.normal(loc=0, scale=std, size=x_1.shape[0])
    x_2 += np.random.normal(loc=0, scale=std, size=x_2.shape[0])
    x = np.stack([x_1, x_2], axis=1)
    return x


def gen_data(
    problem: Literal["regression", "classification", "clustering", "projection"],
    n_samples: PositiveInt = 100,
    n_classes: PositiveInt = 2,
    sample_weights: np.ndarray[tuple[int], np.dtype[np.floating[Any]]] | None = None,
    norm: bool = True,
    linear: bool = True,
    random_state: NonNegativeInt | None = None,
):
    """
    Generates a dataset according to the specified problem type.
    If linear is 'True' then generates linearly/geometrically clean separable dataset.
    n_classes and sample_weights are ignored if problem='regression'.
    For 'clustering', n_classes determines the number of clusters.
    """
    if random_state is not None:
        # fix randomness if at all possible
        np.random.seed(random_state)

    match problem:
        case "regression":
            if linear:
                x = np.linspace(-3, 3, num=n_samples)
                # linear + add some noise
                y = x + np.random.normal(loc=0, scale=0.2, size=x.shape[0])
            else:
                x = np.linspace(-3, 3, num=n_samples)
                y = np.sin(x) + np.cos(x) * x
                # add some noise
                y += np.random.normal(loc=0, scale=0.2, size=x.shape[0])
            if norm:
                x = norm_data(x)
                y = norm_data(y)
        case "classification":
            if sample_weights is None:
                sample_weights = np.full(n_classes, 1 / n_classes)
            points = (sample_weights * n_samples).astype(int)
            x = []
            y = []
            if linear:
                means = []
                covs = np.array([[[1, 0], [0, 1]], [[1, 0], [0, 1]]])
                n_cols = 2

                for i in range(n_classes):
                    means.append([i % n_cols * 5, i // n_cols * 5])
                    gaussian = np.random.multivariate_normal(
                        mean=means[i], cov=covs[i % n_cols], size=points[i]
                    )
                    x.append(gaussian)
                    y.append([i] * points[i])
            else:
                means = [5.0, 5.0]
                r = 0.1
                r_inc = 0.1
                for i in range(n_classes):
                    circle = circle_fn(r, means, points[i])
                    r += r_inc
                    x.append(circle)
                    y.append([i] * points[i])

            x = np.concatenate(x, axis=0)
            y = np.concatenate(y, axis=0)
            # avoid sequencing classes
            indices = np.arange(x.shape[0])
            np.random.shuffle(indices)
            x = x[indices]
            y = y[indices]
            if norm:
                x = norm_data(x)
        case "clustering":
            if sample_weights is None:
                sample_weights = np.full(n_classes, 1 / n_classes)

            points = (sample_weights * n_samples).astype(int)
            x = []
            y = []
            if linear:
                means = []
                covs = np.array([[[1, 0], [0, 1]], [[1, 0], [0, 1]]])
                n_cols = 2

                for i in range(n_classes):
                    means.append([i % n_cols * 5, i // n_cols * 5])
                    gaussian = np.random.multivariate_normal(
                        mean=means[i], cov=covs[i % n_cols], size=points[i]
                    )
                    x.append(gaussian)
                    y.append([i] * points[i])
            else:
                # generate moons
                for i in range(n_classes):
                    theta = np.linspace(0, np.pi, points[i])
                    if i % 2 == 0:
                        out_x = np.sin(theta)
                        out_y = np.cos(theta)
                    else:
                        # mirroring and shifting a second moon
                        out_x = 0.1 - np.sin(theta)
                        out_y = 0.5 - np.cos(theta)

                    # shift each pair of moons
                    shift_x = (i // 2) * 2.5
                    out_x += shift_x

                    # add noise
                    noise = np.random.normal(loc=0.0, scale=0.05, size=(points[i], 2))
                    moon_data = np.stack([out_x, out_y], axis=1) + noise

                    x.append(moon_data)
                    y.append([i] * points[i])

            x = np.concatenate(x, axis=0)
            y = np.concatenate(y, axis=0)
            # avoid sequencing classes
            indices = np.arange(x.shape[0])
            np.random.shuffle(indices)
            x = x[indices]
            y = y[indices]

            if norm:
                x = norm_data(x)
        case "projection":
            if linear:
                # 3D blobs generation
                n_blobs = n_classes
                sizes = [n_samples // n_blobs] * n_blobs
                sizes[-1] += n_samples % n_blobs

                x_parts = []
                y_parts = []
                cov = np.eye(3) * 0.15  # inner-blob variance
                direction = np.array([3.0, 2.0, 4.0])

                for i in range(n_blobs):
                    center = direction * i

                    gaussian = np.random.multivariate_normal(
                        mean=center, cov=cov, size=sizes[i]
                    )
                    x_parts.append(gaussian)

                    blob_y = np.full(sizes[i], float(i))
                    y_parts.append(blob_y)

                x = np.concatenate(x_parts, axis=0)
                y = np.concatenate(y_parts, axis=0)
            else:
                # 3D Swiss Roll
                t = 1.5 * np.pi * (1 + 2 * np.random.rand(n_samples))
                out_x = t * np.cos(t)
                out_y = t * np.sin(t)
                out_z = 5.0 * np.random.rand(n_samples)

                noise = np.random.normal(loc=0.0, scale=0.1, size=(n_samples, 3))
                x = np.stack([out_x, out_y, out_z], axis=1) + noise
                y = t

            indices = np.arange(x.shape[0])
            np.random.shuffle(indices)
            x = x[indices]
            y = y[indices]

            if norm:
                x = norm_data(x)
                y = norm_data(y)
        case _:
            msg = "Wrong argument for the problem parameter was passed. Allowed arguments: 'regression', 'classification', 'clustering', 'projection'."
            raise ValueError(msg)
    return x, y


def fetch_data(
    dataset: Literal["titanic", "spam", "obesity", "car-price"] = "titanic",
    data_dir: str = "../data",
) -> tuple[pd.DataFrame, pd.DataFrame] | pd.DataFrame | None:
    """
    Fetches one of the provided datasets. Downloads if it doesn't exist.
    Returns as dataframes in format: train, test.

    Args:
        dataset: name of the dataset ("titanic", "spam", "car-price").
        data_dir: local directory for download and extraction.

    Returns:
        A tuple of (train_df, test_df) for "titanic", or a single pd.DataFrame otherwise.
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
            f"Incorrect dataset provided: '{dataset}'. Choose from {list(dataset_configs.keys())}"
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
        logger.info("Dataset already exists. Skipping download.")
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


class Tokenizer(BaseEstimator, TransformerMixin):
    """
    Tokenizer implementation.
    Inherits from sklearn to allow usage inside Pipeline objects.
    Inherits 'fit_transform' method.

    Args:
        tokenizer: lemmatization + whitespace or pre-trained transformer-based tokenizer {"classic", "modern"}
        max_len: maximum length of each sample for processing
    """

    def __init__(
        self, tokenizer_type: str = "modern", max_len: PositiveInt = 128
    ) -> None:
        self.tokenizer_type = tokenizer_type
        self.max_len = max_len

    def fit(self, x: list[str] | pd.DataFrame, y: None = None) -> Self:
        corpus = self._check_corpus(x)

        match self.tokenizer_type:
            case "classic":
                nltk.download("stopwords", quiet=True)
                self.stop_words = set(nltk.corpus.stopwords.words("english"))
            case "modern":
                # RoBERTa tokenizer
                self.tokenizer = AutoTokenizer.from_pretrained("roberta-base")
            case _:
                raise ValueError(
                    f"Incorrect tokenizer_type provided. Received {self.tokenizer_type}, expected one of {'classic', 'modern'}"
                )

        match self.tokenizer_type:
            case "classic":
                clean_tokens = self._normalize(self._pre_tokenizer(corpus))
                self.vocab = {"[PAD]": 0, "[UNK]": 1}
                for sample in clean_tokens:
                    for token in sample:
                        if token not in self.vocab:
                            self.vocab[token] = len(self.vocab)
            case "modern":
                # pre-trained vocab
                self.vocab = self.tokenizer.get_vocab()

        return self

    def transform(self, x: list[str] | pd.DataFrame, y: None = None) -> list:
        corpus = self._check_corpus(x)
        match self.tokenizer_type:
            case "classic":
                clean_tokens = self._normalize(self._pre_tokenizer(corpus))
                sample_length = []
                tokens_ids = []
                for sample in clean_tokens:
                    tokens_id = [
                        self.vocab.get(token, self.vocab["[UNK]"]) for token in sample
                    ]
                    sample_length.append(len(tokens_id))
                    if len(tokens_id) > self.max_len:
                        tokens_id = tokens_id[: self.max_len]
                    else:
                        tokens_id = tokens_id + [self.vocab["[PAD]"]] * (
                            self.max_len - len(tokens_id)
                        )
                    tokens_ids.append(tokens_id)
                sample_length = np.array(sample_length)
                if abs(sample_length.mean() - self.max_len) > self.max_len * 0.2:
                    warnings.warn(
                        f"The average representation length differs by at least 20% ({self.max_len * 0.2:.2f}) relative to the defined max_len. \nConsider tweaking the parameter. \nMean: {sample_length.mean():.4f} | Min: {sample_length.min()} | Max: {sample_length.max()}",
                        stacklevel=2,
                    )
            case "modern":
                tokens_ids = self.tokenizer(
                    corpus,
                    padding="max_length",
                    truncation=True,
                    max_length=self.max_len,
                    # return_tensors="pt",
                )["input_ids"]
        return tokens_ids

    def set_output(self, transform=None):
        return self

    def _normalize(self, raw_tokens: list[list[str]]) -> list[list[str]]:
        clean_tokens = []
        for sample in raw_tokens:
            clean_sample = list(map(lambda token: token.lower().strip(), sample))
            clean_sample = list(
                filter(
                    lambda token: len(token) > 0 and token not in self.stop_words,
                    clean_sample,
                )
            )
            clean_tokens.append(clean_sample)
        return clean_tokens

    def _pre_tokenizer(self, corpus: list[str]) -> list[list[str]]:
        return [sample.split() for sample in corpus]

    def _check_corpus(self, x: Any) -> list[str]:
        if isinstance(x, pd.DataFrame):
            corpus = x.iloc[:, 0].astype(str).tolist()
        elif isinstance(x, pd.Series):
            corpus = x.astype(str).tolist()
        else:
            corpus = list(x)

        return corpus


class TFIDFVectorizer(BaseEstimator, TransformerMixin):
    """
    TFIDF implementation.
    Inherits from sklearn to allow usage inside Pipeline objects.
    Inherits 'fit_transform' method.

    Args:
        max_features: maximum features allowed (only 'max_features' most common are processed)
    """

    def __init__(self, max_features: PositiveInt | None = None) -> None:
        self.max_features = max_features

        self.valid_tokens_ = None
        self.vocab_size_ = None
        self.idf_ = None

    def fit(self, x: list[list[NonNegativeInt]], y: None = None) -> Self:
        tokens_ids = x

        # token appearance in documents
        tok_doc = collections.Counter()
        for sample in tokens_ids:
            tok_doc.update(set(sample))

        # constrain features and remap token ids for compatibility
        if self.max_features is not None:
            most_common = tok_doc.most_common(self.max_features)
            self.valid_tokens_ = {
                token_id: i for i, (token_id, _) in enumerate(most_common)
            }
            self.vocab_size_ = len(self.valid_tokens_)
        else:
            valid_set = set(tok_doc.keys())
            self.valid_tokens_ = {token_id: token_id for token_id in valid_set}
            self.vocab_size_ = max(valid_set) + 1 if len(valid_set) > 0 else 0

        self.idf_ = {}
        for token_id in self.valid_tokens_:
            self.idf_[token_id] = np.log2(len(tokens_ids) / tok_doc[token_id])

        return self

    def transform(self, x: list[list[NonNegativeInt]], y: None = None) -> np.ndarray:
        tokens_ids = x
        tfidf = np.zeros((len(tokens_ids), self.vocab_size_))

        for i, sample in enumerate(tokens_ids):
            if len(sample) == 0:
                continue

            counts = collections.Counter(sample)
            for token_id in counts.keys():
                if token_id in self.valid_tokens_:
                    new_idx = self.valid_tokens_[token_id]
                    tf = counts[token_id] / len(sample)
                    tfidf[i, new_idx] = tf * self.idf_.get(token_id, 0.0)
        return tfidf

    def set_output(self, transform=None):
        return self
