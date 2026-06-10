import pandas as pd
import numpy as np
import logging
from pathlib import Path
import zipfile
from kaggle.api.kaggle_api_extended import KaggleApi

import collections

import nltk
from transformers import AutoTokenizer

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def fetch_data(
    dataset: str = "titanic", data_dir: str = "../data"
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
    data_path = Path(data_dir)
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
    dataset_dir = data_path / config["dir"]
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
            case "car-price":
                return pd.read_csv(target_files[0])
    except Exception as e:
        logger.critical(f"Failed to read DataFrames for dataset '{dataset}': {e}")
        raise RuntimeError(f"DataFrame reading went wrong for {dataset}") from e


class Tokenizer:
    """
    Tokenizer implementation.

    Args:
        tokenizer: lemmatization + whitespace or pre-trained transformer-based tokenizer {"classic", "modern"}
    """

    def __init__(self, tokenizer_type: str = "modern") -> None:
        self.tokenizer_type = tokenizer_type
        match self.tokenizer_type:
            case "classic":
                nltk.download("stopwords", quiet=True)
                self.stop_words = set(nltk.corpus.stopwords.words("english"))
            case "modern":
                # RoBERTa tokenizer
                self.tokenizer = AutoTokenizer.from_pretrained("roberta-base")
            case _:
                logger.critical(
                    f"{self.__class__.__name__}: Incorrect tokenizer_type provided. Received {tokenizer_type}, expected one of {'classic', 'modern'}"
                )
                raise ValueError(
                    f"Incorrect tokenizer_type provided. Received {tokenizer_type}, expected one of {'classic', 'modern'}"
                )

    def fit_transform(self, corpus: list[str], max_len=128) -> list:
        self.fit(corpus)
        return self.transform(corpus, max_len)

    def fit(self, corpus: list[str]) -> None:
        self._assert_corpus(corpus)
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

    def transform(self, corpus: list[str], max_len=128) -> list:
        self._assert_corpus(corpus)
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
                    if len(tokens_id) > max_len:
                        tokens_id = tokens_id[:max_len]
                    else:
                        tokens_id = tokens_id + [self.vocab["[PAD]"]] * (
                            max_len - len(tokens_id)
                        )
                    tokens_ids.append(tokens_id)
                sample_length = np.array(sample_length)
                if abs(sample_length.mean() - max_len) > max_len * 0.2:
                    logger.warning(
                        f"The average representation length differs by at least 20% ({max_len * 0.2:.2f}) relative to the defined max_len. \nConsider tweaking the parameter. \nMean: {sample_length.mean():.4f} | Min: {sample_length.min()} | Max: {sample_length.max()}"
                    )
            case "modern":
                tokens_ids = self.tokenizer(
                    corpus,
                    padding="max_length",
                    truncation=True,
                    max_length=max_len,
                    # return_tensors="pt",
                )["input_ids"]
        return tokens_ids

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

    def _assert_corpus(self, corpus: list[str]) -> None:
        try:
            assert_check = isinstance(corpus, list) and all(
                isinstance(text, str) for text in corpus
            )
            match assert_check:
                case False:
                    raise TypeError(
                        "Expected 1D list with all elements being of type 'str'."
                    )
                case True:
                    logger.debug(
                        f"{self.__class__.__name__}: corpus assertion success."
                    )
        except Exception as e:
            logger.critical("Expected 1D list with all elements being of type 'str'.")
            raise RuntimeError(
                "Expected 1D list with all elements being of type 'str'."
            ) from e


class TFIDFVectorizer:
    def __init__(self) -> None:
        pass

    def fit_transform(self, tokens_ids: list[list[int]], vocab_size: int) -> np.ndarray:
        self.fit(tokens_ids, vocab_size)
        return self.transform(tokens_ids)

    def fit(self, tokens_ids: list[list[int]], vocab_size: int) -> None:
        self.vocab_size = vocab_size
        # token appearance in documents
        tok_doc = collections.Counter()
        for i, sample in enumerate(tokens_ids):
            tok_doc.update(set(sample))
        self.idf = {}
        for token_id in tok_doc.keys():
            self.idf[token_id] = np.log2(len(tokens_ids) / tok_doc[token_id])

    def transform(self, tokens_ids: list[list[int]]) -> np.ndarray:
        tfidf = np.zeros((len(tokens_ids), self.vocab_size))
        for i, sample in enumerate(tokens_ids):
            counts = collections.Counter(sample)
            for token_id in counts.keys():
                tf = counts[token_id] / len(sample)
                tfidf[i, token_id] = tf * self.idf.get(token_id, 0.0)
        return tfidf
