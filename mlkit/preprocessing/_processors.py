import collections
import logging
import warnings
from typing import Any, Literal, Self

import nltk
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from transformers import AutoTokenizer

from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import Float1D, Float2D, Int1D, Int2D


class Binner:
    """Transform floating-valued 2D arrays into contiguous integer-valued bins.

    Args:
        max_bins: The maximum number of bins allowed. If the number of unique values is less than max_bins then they are used as the number of bins.
        method: Method to calculate the bins edges. `"linear"` divides the space linearly while `"quantile"` divides according to the data density.
    """

    bins_edges_: list[Float1D]
    bins_values_: list[Float1D]
    n_bins_per_feature_: list[int]
    n_features_in_: int

    def __init__(
        self, max_bins: int = 255, method: Literal["linear", "quantile"] = "quantile"
    ) -> None:
        self.max_bins = max_bins
        self.method = method

    def fit_transform(self, x: Float2D) -> Int2D:
        self.fit(x)
        return self.transform(x)

    def fit(self, x: Float2D) -> Self:
        self._fit(x)
        return self

    def _fit(self, x: Float2D) -> None:
        n_features = x.shape[1]

        self.bins_edges_ = []
        match self.method:
            case "linear":
                edges = np.linspace(x.min(axis=0), x.max(axis=0), self.max_bins + 1)
                for i in range(n_features):
                    self.bins_edges_.append(np.unique(edges[:, i]))

            case "quantile":
                p = np.linspace(0, 100, self.max_bins + 1)
                percentiles = np.percentile(x, p, axis=0)

                for i in range(n_features):
                    edges = np.unique(percentiles[:, i])
                    self.bins_edges_.append(edges)

        self.n_bins_per_feature_ = []
        for i in range(n_features):
            edges = self.bins_edges_[i]
            available_intervals = max(1, len(edges) - 1)
            n_bins = min(available_intervals, self.max_bins)
            self.n_bins_per_feature_.append(max(1, n_bins))

        bins_indices = self._transform(x)
        self.bins_values_ = []
        for i in range(n_features):
            edges = self.bins_edges_[i]
            n_bins = self.n_bins_per_feature_[i]

            # sum of values in each bin
            sum_x = np.bincount(bins_indices[:, i], weights=x[:, i], minlength=n_bins)
            # number of samples in each bin
            count_x = np.bincount(bins_indices[:, i], minlength=n_bins)

            mean_values = safe_divide(sum_x, count_x, fill_val=np.nan)
            # fill empty bins with bin-interval center value
            mask_nan = np.isnan(mean_values)
            if np.any(mask_nan):
                if len(edges) > 1:
                    bin_centers = (edges[:-1] + edges[1:]) / 2
                    mean_values[mask_nan] = bin_centers[mask_nan]
                else:
                    mean_values[mask_nan] = edges[0]

            self.bins_values_.append(mean_values)

        self.n_features_in_ = n_features

    def transform(self, x: Float2D) -> Int2D:
        n_features = x.shape[1]
        if n_features != self.n_features_in_:
            raise RuntimeError(
                f"Expected {self.n_features_in_} features, got {n_features}"
            )

        return self._transform(x)

    def _transform(self, x: Float2D) -> Int2D:
        n_samples, n_features = x.shape

        bins_indices = np.zeros((n_samples, n_features), dtype=np.uint8)
        for i in range(n_features):
            edges = self.bins_edges_[i]
            # [0, n_bins-1]
            bins = np.digitize(x[:, i], edges) - 1
            n_bins = self.n_bins_per_feature_[i]

            bins_indices[:, i] = np.clip(bins, 0, n_bins - 1)

        return bins_indices

    def inverse_transform(self, x: Int2D) -> Float2D:
        x = x.astype(np.uint8)
        n_features = x.shape[1]

        if n_features != self.n_features_in_:
            raise RuntimeError(
                f"Expected {self.n_features_in_}, got 'x' with {n_features}"
            )

        return self._inverse_transform(x)

    def _inverse_transform(self, x: Int2D) -> Float2D:
        x_real = np.stack(
            [self.bins_values_[i][x[:, i]] for i in range(self.n_features_in_)], axis=1
        )
        return x_real


class Tokenizer(BaseEstimator, TransformerMixin):
    """Tokenizer implementation.

    Inherits from sklearn to allow usage inside Pipeline objects.
    Inherits `fit_transform` method.

    Args:
        tokenizer: Lemmatization + whitespace or pre-trained transformer-based tokenizer {"classic", "modern"}.
        max_len: Maximum length of each sample for processing.
    """

    def __init__(self, tokenizer_type: str = "modern", max_len: int = 128) -> None:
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
                    f"Incorrect 'tokenizer_type' provided. Received {self.tokenizer_type!r}, expected one of {{'classic', 'modern'}}"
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
                        f"The average representation length differs by at least 20% ({self.max_len * 0.2:.2f}) relative to the defined 'max_len'. \nConsider tweaking the parameter. \nMean: {sample_length.mean():.4f} | Min: {sample_length.min()} | Max: {sample_length.max()}",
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
    """TFIDF implementation.

    Inherits from sklearn to allow usage inside Pipeline objects.
    Inherits `fit_transform` method.

    Args:
        max_features: Maximum features allowed (only `max_features` most common are processed).
    """

    def __init__(self, max_features: int | None = None) -> None:
        self.max_features = max_features

        self.valid_tokens_ = None
        self.vocab_size_ = None
        self.idf_ = None

    def fit(self, x: list[list[int]], y: None = None) -> Self:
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

    def transform(self, x: list[list[int]], y: None = None) -> np.ndarray:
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
