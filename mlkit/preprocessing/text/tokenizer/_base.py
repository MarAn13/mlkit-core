import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar, Literal, Self

import numpy as np
import pandas as pd

from mlkit.base import (
    BaseEstimator,
    _EstimatorProtocol,
    _fit_context,
)
from mlkit.utils._validation import Interval

type TextSeq = Sequence[str] | pd.Series
type TokenSeq = list[list[str]]
type TokenIDSeq = list[list[int]]


class _TextValidationMixin(ABC):
    """Mixin class providing text sequence validation utilities for estimators."""

    def _validate_data(self: _EstimatorProtocol, x: TextSeq) -> list[str]:
        """Validate input text datasets and format them into a standard list of strings.

        Args:
            x: The input text dataset containing string sequences.

        Returns:
            1D list containing validated string documents.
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


class BaseTokenizer(_TextValidationMixin, BaseEstimator):
    """Base abstraction for tokenization classes.

    Args:
        stop_words: Words that should be filtered from the resulting tokens.
            - `None`: no stop words are used
            - `"english"`: nltk English stop words
            - `list[str]`: user-provided list of stop words
        max_len: Maximum length of each sample for processing. Longer sequences will be truncated, shorter ones will be padded.

    Attributes:
        tokens_special_: Collection of special tokens (`"[PAD]"`, `"[UNK]"`).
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
        super().__init__()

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
        """Normalize the input text documents.

        Args:
            x: Raw unprocessed text documents.

        Returns:
            Cleaned text documents.
        """
        return [sample.lower().strip() for sample in x]

    def _pre_tokenize(self, x: list[str]) -> TokenSeq:
        """Pre-tokenize the normalized text documents.

        Args:
            x: Normalized text documents.

        Returns:
            2D sequence where each document is represented as a list of raw tokens.
        """
        return [sample.split() for sample in x]

    def _normalize_for_filter(self, token: str) -> str:
        """Hook for subclasses to strip special prefixes/markers before stop-word lookup."""
        return token

    def _filter_tokens(self, tokens: TokenSeq) -> TokenSeq:
        """Filter out empty or invalid tokens.

        Args:
            tokens: Pre-tokenized text sequences.

        Returns:
            Cleaned 2D sequences containing only valid raw tokens.
        """
        tokens_clean = []
        for sample in tokens:
            sample_clean = []
            for token in sample:
                if (
                    len(token) > 0
                    and self._normalize_for_filter(token) not in self.stop_words_
                ):
                    sample_clean.append(token)

            tokens_clean.append(sample_clean)

        return tokens_clean

    def _post_processing(self, unique_tokens: set[str]) -> dict[str, int]:
        """Build the final vocabulary mapping by incorporating special tokens.

        Assigns unique integer identifiers to each token from the trained corpus, ensuring that predetermined special tokens (e.g padding and unknown markers) are preserved with their allocated IDs without conflicts.

        Args:
            unique_tokens: The set of unique vocabulary tokens extracted from the corpus during training.

        Returns:
            The complete token-to-ID mapping.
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

    def _pad_tokens(self, token_ids: TokenIDSeq) -> TokenIDSeq:
        """Pad or truncate token ID sequences to a fixed maximum length.

        Args:
            token_ids: 2D sequence of token IDs to be padded or truncated.

        Returns:
            2D sequence where every sample has a fixed length equal to `max_len`.
        """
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

    def _validate_tokens(self, tokens: TokenSeq) -> TokenSeq:
        """Validate the structure and vocabulary presence of token sequences.

        Args:
            tokens: 2D sequence of extracted token strings to validate.

        Returns:
            The validated 2D sequence of token strings.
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

    def _validate_token_ids(self, token_ids: TokenIDSeq) -> TokenIDSeq:
        """Validate the structure and vocabulary boundaries of token IDs sequences.

        Args:
            token_ids: 2D sequence of token IDs to validate.

        Returns:
            The validated 2D sequence of token IDs.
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

    def encode(self, x: TextSeq) -> TokenIDSeq:
        """Transform text documents into sequences of token identifiers.

        Args:
            x: The input text corpus containing string sequences to encode.

        Returns:
            2D sequence where each text document is transformed into a list of integer token identifiers.
        """
        self._check_is_fitted()
        x_seq = self._validate_data(x)
        return self._encode(x_seq)

    @abstractmethod
    def _encode(self, x: list[str]) -> TokenIDSeq: ...

    def decode(self, token_ids: TokenIDSeq) -> list[str]:
        """Reconstruct original text documents from sequences of token identifiers.

        Depending on the tokenizer type and the normalization steps applied during training, the original text may or may not be reconstructed losslessly.

        Args:
            token_ids: 2D sequence of token identifiers to be decoded back to text.

        Returns:
            A list of reconstructed string text documents.
        """
        self._check_is_fitted()
        token_ids = self._validate_token_ids(token_ids)
        return self._decode(token_ids)

    @abstractmethod
    def _decode(self, token_ids: TokenIDSeq) -> list[str]: ...

    def convert_tokens_to_ids(self, tokens: TokenSeq) -> TokenIDSeq:
        """Convert a 2D sequence of token strings into their corresponding vocabulary identifiers.

        Args:
            tokens: 2D sequence of tokens to be converted.

        Returns:
            2D sequence of token identifiers.
        """
        self._check_is_fitted()
        tokens = self._validate_tokens(tokens)

        token_ids = []
        for sample in tokens:
            token_ids.append([self.token_to_id_[token] for token in sample])

        return token_ids

    def convert_ids_to_tokens(self, token_ids: TokenIDSeq) -> TokenSeq:
        """Convert a 2D sequence of token identifiers back into their token strings.

        Args:
            token_ids: 2D sequence of token identifiers to be converted.

        Returns:
            2D sequence of reconstructed token strings.
        """
        self._check_is_fitted()
        token_ids = self._validate_token_ids(token_ids)

        tokens = []
        for sample in token_ids:
            tokens.append([self.id_to_token_[token_id] for token_id in sample])

        return tokens

    def set_special_tokens(self, special_vocab: dict[str, int]) -> None:
        """Configure or reset the set of special tokens and their reserved identifiers."""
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
