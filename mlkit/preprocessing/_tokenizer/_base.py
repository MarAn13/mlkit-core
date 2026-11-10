import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar, Literal, Self

import numpy as np
import pandas as pd

from mlkit.base import (
    BaseModel,
    _EstimatorProtocol,
    _fit_context,
)
from mlkit.utils._typing import VerboseLevel
from mlkit.utils._validation import Interval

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


class BaseTokenizer(_TextValidationMixin, BaseModel, ABC):
    """Base abstraction for tokenization classes.

    Args:
        stop_words: words that should be filtered from the resulting tokens.
            - `None`: no stop words are used
            - `"english"`: nltk English stop words
            - `list[str]`: user-provided list of stop words
        max_len: Maximum length of each sample for processing.

    Attributes:
        tokens_special_: Collection of special tokens (`"[PAD]"`, `"[UNK]"`, etc.).
        stop_words_: Effective set of stop words. If `stop_words=None`, the set is empty.
        token_to_id_: `{token: id}` vocabulary built during the training phase.
        id_to_token_: `{id: token}` vocabulary built during the training phase.
    """

    _parameter_constraints: ClassVar[dict[str, tuple[Any, ...]]] = {
        "stop_words": ("english", list["str"], None),
        "max_len": (Interval(int, 1, None, "left"),),
    }

    tokens_special_: dict[str, int]
    stop_words_: set[str]
    token_to_id_: dict[str, int]
    id_to_token_: dict[int, str]

    def __init__(
        self,
        stop_words: Literal["english"] | list["str"] | None = None,
        max_len: int = 128,
    ) -> None:
        BaseModel.__init__(self, random_state=None, verbose=VerboseLevel.SILENT)

        self.stop_words = stop_words
        self.max_len = max_len

        self.set_special_tokens({"[PAD]": 0, "[UNK]": 1})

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

    def _post_processing(self, unique_tokens: set[str]) -> dict[str, int]:
        """Post-processing phase.

        Args:
            unique_tokens: Unique tokens.

        Returns:
            Vocabulary with special tokens included.
        """
        taken_token_ids = set(self.tokens_special_.values())

        free_token_ids = []
        needed = len(unique_tokens)

        cur_id = 0
        while len(free_token_ids) != needed:
            if cur_id not in taken_token_ids:
                free_token_ids.append(cur_id)

            cur_id += 1

        return {
            **self.tokens_special_,
            **dict(zip(unique_tokens, free_token_ids)),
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

    def _validate_tokens(self, tokens: list[list[str]]) -> list[list[str]]:
        """Validate tokens.

        Args:
            x: Tokens.

        Returns:
            Tokens.
        """
        if len(tokens) == 0:
            raise ValueError(
                "Found tokens with 0 samples. Can't process an empty sequence"
            )

        for sample in tokens:
            for token in sample:
                if not isinstance(token, str):
                    raise TypeError(
                        "Not all elements in the tokens are strings. Mixed types are not supported"
                    )

                if token not in self.token_to_id_:
                    raise ValueError(
                        f"Unexpected token encountered. Token {token!r} is not in the vocabulary"
                    )

        return tokens

    def _validate_token_ids(self, token_ids: list[list[int]]) -> list[list[int]]:
        """Validate token IDs.

        Args:
            x: Token IDs.

        Returns:
            Token IDs.
        """
        if len(token_ids) == 0:
            raise ValueError(
                "Found token IDs with 0 samples. Can't process an empty sequence"
            )

        for sample in token_ids:
            for token_id in sample:
                if not isinstance(token_id, int):
                    raise TypeError(
                        "Not all elements in the tokens are integers. Mixed types are not supported"
                    )

                if token_id not in self.id_to_token_:
                    raise ValueError(
                        f"Unexpected token id encountered. Token id {token_id} is not in the vocabulary"
                    )

        return token_ids

    def encode(self, x: TextSeq) -> list[list[int]]:
        self._check_is_fitted()
        x_seq = self._validate_data(x)
        return self._encode(x_seq)

    @abstractmethod
    def _encode(self, x: list[str]) -> list[list[int]]: ...

    def decode(self, token_ids: list[list[int]]) -> list[str]:
        self._check_is_fitted()
        token_ids = self._validate_token_ids(token_ids)
        return self._decode(token_ids)

    @abstractmethod
    def _decode(self, token_ids: list[list[int]]) -> list[str]: ...

    def convert_tokens_to_ids(self, tokens: list[list[str]]) -> list[list[int]]:
        self._check_is_fitted()
        tokens = self._validate_tokens(tokens)

        token_ids = []
        for sample in tokens:
            token_ids.append([self.token_to_id_[token] for token in sample])

        return token_ids

    def convert_ids_to_tokens(self, token_ids: list[list[int]]) -> list[list[str]]:
        self._check_is_fitted()
        token_ids = self._validate_token_ids(token_ids)

        tokens = []
        for sample in token_ids:
            tokens.append([self.id_to_token_[token_id] for token_id in sample])

        return tokens

    def set_special_tokens(self, special_vocab: dict[str, int]) -> None:
        if len(special_vocab) == 0:
            raise ValueError(
                "Found tokens with 0 samples. Can't process an empty sequence"
            )

        for token, token_id in special_vocab.items():
            if not isinstance(token, str):
                raise TypeError(
                    "Not all elements in the tokens are strings. Mixed types are not supported"
                )

            if not isinstance(token_id, int):
                raise TypeError(
                    "Not all elements in the token IDs are integers. Mixed types are not supported"
                )

        self.tokens_special_ = special_vocab

        if self._is_fitted:
            warnings.warn(
                "Special vocabulary is reset while the tokenizer is already fitted. Refit the tokenizer to apply the new special vocabulary",
                stacklevel=2,
            )
            self._is_fitted = False
