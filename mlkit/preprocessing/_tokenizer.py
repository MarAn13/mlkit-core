import collections
import logging
import warnings
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar, Literal, Protocol, Self

import nltk
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from mlkit.base import (
    BaseModel,
    _EstimatorProtocol,
    _fit_context,
)
from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import Float1D, Float2D, Int1D, Int2D, VerboseLevel
from mlkit.utils._validation import Interval, validate_params

type TextSeq = Sequence[str] | pd.Series
type TokenSeq = list[list[str]]


class _TextValidationMixin(ABC):
    """Mixin that provides string sequence data validation."""

    def _validate_data(self: _EstimatorProtocol, x: TextSeq) -> list[str]:
        """Validate input data.

        Args:
            x: Text dataset containing string sequences.

        Returns:
            A list of string documents.
        """
        # special case to exclude single string from Sequence
        if isinstance(x, str):
            raise ValueError("Expected an iterable or sequence of text strings")

        if not isinstance(x, (pd.Series, Sequence)):
            raise TypeError(
                "Expected x to be a list, tuple, pd.Series, or 1D array of strings"
            )

        if len(x) == 0:
            raise ValueError(
                "Found array with 0 samples. Can't process an empty sequence"
            )

        self.n_features_in_ = 1

        if isinstance(x, pd.Series):
            if not x.dropna().map(lambda el: isinstance(el, str)).all():
                raise TypeError(
                    "The pd.Series contains non-string elements or unhandled numerical types"
                )

            return x.astype(str).tolist()

        else:
            x_list = []
            for item in x:
                if not isinstance(item, str):
                    raise TypeError(
                        "Not all elements in the sequence are strings. Mixed types are not supported"
                    )

                x_list.append(item)

            return x_list


class BaseTokenizer(_TextValidationMixin, BaseModel):
    """Base abstraction for tokenization classes.

    Args:
        stop_words: words that should be filtered from the resulting tokens.
            - `None`: no stop words are used
            - `"english"`: nltk English stop words
            - `list[str]`: user-provided list of stop words
        max_len: Maximum length of each sample for processing.

    Attributes:
        stop_words_: Effective set of stop words. If `stop_words=None`, the set is empty.
        token_to_id_: `{token: id}` vocabulary built during the training phase. Special tokens: `["UNK"]` for unknown tokens and `["PAD"]` for padding.
        id_to_token_: `{id: token}` vocabulary built during the training phase.
    """

    _parameter_constraints: ClassVar[dict[str, tuple[Any, ...]]] = {
        "stop_words": ("english", list["str"], None),
        "max_len": (Interval(int, 1, None, "left"),),
    }

    stop_words_: set[str]
    token_to_id_: dict[str, int]
    id_to_token_: dict[int, str]

    def __init__(
        self,
        stop_words: Literal["english"] | list["str"] | None = None,
        max_len: int = 128,
    ) -> None:
        self.stop_words = stop_words
        self.max_len = max_len

    @_fit_context
    def fit(self, x: TextSeq) -> Self:
        x_seq = self._validate_data(x)

        self._fit(x_seq)
        self._is_fitted = True

        return self

    @abstractmethod
    def _fit(self, x: list[str]) -> None: ...

    def _normalize(self, x: list[str]) -> list[str]:
        """Normalization phase.

        Args:
            x: Raw unprocessed text.

        Returns:
            Lowered text with stripped whitespaces.
        """
        return [sample.lower().strip() for sample in x]

    def _pre_tokenize(self, x: list[str]) -> list[list[str]]:
        """Pre-tokenization phase.

        Args:
            x: Normalized text.

        Returns:
            Whitespace-processed tokens.
        """
        return [sample.split() for sample in x]

    def _filter_tokens(self, x: list[list[str]]) -> list[list[str]]:
        """Filter empty or invalid tokens.

        Args:
            x: Processed text.

        Returns:
            Cleaned tokens.
        """
        tokens_clean = []
        for sample in x:
            sample_clean = []
            for token in sample:
                if len(token) > 0 and token not in self.stop_words_:
                    sample_clean.append(token)

            tokens_clean.append(sample_clean)

        return tokens_clean

    def _post_processing(self, vocab: dict[str, int]) -> dict[str, int]:
        """Post-processing phase.

        Args:
            vocab: Vocabulary without special tokens.

        Returns:
            Vocabulary with special tokens included.
        """
        special_tokens = {"[PAD]": 0, "[UNK]": 1}

        return {
            **special_tokens,
            **{k: v + len(special_tokens) for k, v in vocab.items()},
        }

    def _pad_tokens(self, token_ids: list[list[int]]) -> list[list[int]]:
        sample_lengths = []
        for i, tokens in enumerate(token_ids):
            tokens_len = len(tokens)
            sample_lengths.append(tokens_len)

            if tokens_len > self.max_len:
                token_ids[i] = tokens[: self.max_len]
            else:
                token_ids[i] = tokens + [self.token_to_id_["[PAD]"]] * (
                    self.max_len - tokens_len
                )

        sample_lengths = np.array(sample_lengths, dtype=np.int64)
        if abs(sample_lengths.mean() - self.max_len) > self.max_len * 0.2:
            warnings.warn(
                f"The average representation length differs by at least 20% ({(self.max_len * 0.2):.2f}) relative to the defined max_len. \nConsider tweaking the parameter. \nMean: {sample_lengths.mean():.4f} | Min: {sample_lengths.min()} | Max: {sample_lengths.max()}",
                stacklevel=2,
            )

        return token_ids

    def encode(self, x: TextSeq) -> list[list[int]]:
        x_seq = self._validate_data(x)
        return self._encode(x_seq)

    @abstractmethod
    def _encode(self, x: list[str]) -> list[list[int]]: ...

    def decode(self, x: list[list[int]]) -> list[str]: ...

    @abstractmethod
    def _decode(self, x: list[list[int]]) -> list[str]: ...

    @validate_params({"tokens": (list[list[str]],)})
    def convert_tokens_to_ids(self, tokens: list[list[str]]) -> list[list[int]]:
        token_ids = []
        for sample in tokens:
            token_ids.append(
                [
                    self.token_to_id_.get(token, self.token_to_id_["[UNK]"])
                    for token in sample
                ]
            )

        return token_ids

    @validate_params({"token_ids": (list[list[int]],)})
    def convert_ids_to_tokens(self, token_ids: list[list[int]]) -> list[list[str]]:
        tokens = []
        for sample in token_ids:
            sample_tokens = []
            for token_id in sample:
                if token_id not in self.id_to_token_:
                    raise ValueError(
                        f"Unexpected token id encountered. Token id {token_id} is not in the vocabulary"
                    )

                sample_tokens.append(self.id_to_token_[token_id])

            tokens.append(sample_tokens)

        return tokens


class WhitespaceTokenizer(BaseTokenizer):
    """Whitespace tokenizer implementation.

    Args:
        stop_words: words that should be filtered from the resulting tokens.
            - `None`: no stop words are used
            - `"english"`: nltk English stop words
            - `list[str]`: user-provided list of stop words
        max_len: Maximum length of each sample for processing.

    Attributes:
        stop_words_: Effective set of stop words. If `stop_words=None`, the set is empty.
        token_to_id_: `{token: id}` vocabulary built during the training phase. Special tokens: `["UNK"]` for unknown tokens and `["PAD"]` for padding.
        id_to_token_: `{id: token}` vocabulary built during the training phase.
    """

    _parameter_constraints: ClassVar[dict[str, tuple[Any, ...]]] = {
        **BaseTokenizer._parameter_constraints,
    }

    def __init__(
        self,
        stop_words: Literal["english"] | list["str"] | None = None,
        max_len: int = 128,
    ) -> None:
        super().__init__(stop_words=stop_words, max_len=max_len)

    def _fit(self, x: list[str]) -> None:
        match self.stop_words:
            case None:
                self.stop_words_ = set()
            case "english":
                nltk.download("stopwords", quiet=True)
                self.stop_words_ = set(nltk.corpus.stopwords.words("english"))
            case list():
                self.stop_words_ = set(self.stop_words)

        x_norm = self._normalize(x)
        x_pt = self._pre_tokenize(x_norm)
        x_tokens = self._filter_tokens(x_pt)

        vocab = {}
        for sample in x_tokens:
            for token in sample:
                if token not in vocab:
                    vocab[token] = len(vocab)

        self.token_to_id_ = self._post_processing(vocab)
        self.id_to_token_ = {v: k for k, v in self.token_to_id_.items()}

    def _encode(self, x: list[str]) -> list[list[int]]:
        x_norm = self._normalize(x)
        x_pt = self._pre_tokenize(x_norm)
        x_tokens = self._filter_tokens(x_pt)

        token_ids = self.convert_tokens_to_ids(x_tokens)
        token_ids = self._pad_tokens(token_ids)
        return token_ids


class BPETokenizer(BaseTokenizer):
    """Byte-Pair Encoding (BPE) implementation.

    Args:
        stop_words: words that should be filtered from the resulting tokens.
            - `None`: no stop words are used
            - `"english"`: nltk English stop words
            - `list[str]`: user-provided list of stop words
        max_len: Maximum length of each sample for processing.

    Attributes:
        stop_words_: Effective set of stop words. If `stop_words=None`, the set is empty.
        token_to_id_: `{token: id}` vocabulary built during the training phase. Special tokens: `["UNK"]` for unknown tokens and `["PAD"]` for padding.
        id_to_token_: `{id: token}` vocabulary built during the training phase.
        rules_: Merge rules in the format `{(token_1, token_2): token_merged}` where `token_merged = token_1 + token_2` string concatenation.

    References:
        - Byte-pair encoding tokenization. (2026). Huggingface.Co.
          https://huggingface.co/learn/llm-course/chapter6/5
    """

    _parameter_constraints: ClassVar[dict[str, tuple[Any, ...]]] = {
        **BaseTokenizer._parameter_constraints,
    }

    rules_: dict[tuple[str, str], str]

    def __init__(
        self,
        stop_words: Literal["english"] | list["str"] | None = None,
        max_len: int = 128,
    ) -> None:
        super().__init__(stop_words=stop_words, max_len=max_len)

    def _fit(self, x: list[str]) -> None:
        match self.stop_words:
            case None:
                self.stop_words_ = set()
            case "english":
                nltk.download("stopwords", quiet=True)
                self.stop_words_ = set(nltk.corpus.stopwords.words("english"))
            case list():
                self.stop_words_ = set(self.stop_words)

        x_norm = self._normalize(x)
        x_pt = self._pre_tokenize(x_norm)
        x_tokens = self._filter_tokens(x_pt)

        vocab = set()
        token_freqs = defaultdict(int)
        for tokens in x_tokens:
            for token in tokens:
                token_freqs[token] += 1

                for c in token:
                    if c not in vocab:
                        vocab.add(c)

        splits = {token: [c for c in token] for token in token_freqs.keys()}

        self.rules_ = {}
        vocab_size = 50
        while len(vocab) > vocab_size:
            pair_freqs = defaultdict(int)
            for token, freq in token_freqs.items():
                split = splits[token]
                if len(split) == 1:
                    continue

                for i in range(len(split) - 1):
                    pair = (split[i], split[i + 1])
                    pair_freqs[pair] += freq

            best_pair = None
            max_freq = -np.inf
            for pair, freq in pair_freqs.items():
                if max_freq < freq:
                    best_pair = pair
                    max_freq = freq

            if best_pair is None:
                break

            # merge pair into splits
            for token in token_freqs:
                split = splits[token]
                if len(split) == 1:
                    continue

                i = 0
                while i < len(split) - 1:
                    if split[i] == best_pair[0] and split[i + 1] == best_pair[1]:
                        split = (
                            split[:i] + [best_pair[0] + best_pair[1]] + split[i + 2 :]
                        )
                    else:
                        i += 1

                splits[token] = split

            pair_merged = best_pair[0] + best_pair[1]
            self.rules_[best_pair] = pair_merged
            vocab.add(pair_merged)

        vocab = dict(zip(list(vocab), range(len(vocab))))

        self.token_to_id_ = self._post_processing(vocab)
        self.id_to_token_ = {v: k for k, v in self.token_to_id_.items()}

    def _encode(self, x: list[str]) -> list[list[int]]:
        x_norm = self._normalize(x)
        x_pt = self._pre_tokenize(x_norm)
        x_tokens = self._filter_tokens(x_pt)

        splits = [[c for c in token] for token in x_tokens]
        for pair, merge in self.rules_.items():
            for idx, split in enumerate(splits):
                i = 0
                while i < len(split) - 1:
                    if split[i] == pair[0] and split[i + 1] == pair[1]:
                        split = split[:i] + [merge] + split[i + 2 :]
                    else:
                        i += 1

                splits[idx] = split

        token_ids = self.convert_tokens_to_ids(splits)
        token_ids = self._pad_tokens(token_ids)
        return token_ids
