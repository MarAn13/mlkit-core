from collections import defaultdict
from typing import Any, ClassVar, Literal

import nltk
import numpy as np

from mlkit.utils._validation import Interval

from ._base import BaseTokenizer, TokenIDSeq, TokenSeq


class BPETokenizer(BaseTokenizer):
    """Byte-Pair Encoding (BPE) tokenizer implementation.

    Args:
        vocab_size: The target size of the vocabulary to reach during training.
        stop_words: Words that should be filtered from the resulting tokens.
            - `None`: no stop words are used
            - `"english"`: nltk English stop words
            - `list[str]`: user-provided list of stop words
        whitespace_token: Character placeholder for whitespace. By default it's 'Ġ'.
        max_len: Maximum length of each sample for processing. Longer sequences will be truncated, shorter ones will be padded.

    Attributes:
        tokens_special_: Collection of special tokens (`"[PAD]"`, `"[UNK]"`).
        stop_words_: Effective set of stop words. If `stop_words=None`, the set is empty.
        token_to_id_: `{token: id}` vocabulary built during the training phase. Special tokens: `["UNK"]` for unknown tokens and `["PAD"]` for padding.
        id_to_token_: `{id: token}` vocabulary built during the training phase.
        rules_: Merge rules in the format `{(token_1, token_2): token_merged}` where `token_merged = token_1 + token_2` string concatenation.

    References:
        - Byte-pair encoding tokenization. (2026). Huggingface.Co.
          [Huggingface](https://huggingface.co/learn/llm-course/chapter6/5)
    """

    _parameter_constraints: ClassVar[dict[str, tuple[Any, ...]]] = {
        **BaseTokenizer._parameter_constraints,
        "vocab_size": (Interval(int, 1, None, "left"),),
        "whitespace_token": (str,),
    }

    rules_: dict[tuple[str, str], str]

    def __init__(
        self,
        vocab_size: int = 2000,
        stop_words: Literal["english"] | list["str"] | None = None,
        whitespace_token: str = "\u0120",
        max_len: int = 128,
    ) -> None:
        super().__init__(stop_words=stop_words, max_len=max_len)

        self.vocab_size = vocab_size
        self.whitespace_token = whitespace_token

    def _fit(self, x: list[str]) -> None:
        match self.stop_words:
            case None:
                self.stop_words_ = set()
            case "english":
                nltk.download("stopwords", quiet=True)
                self.stop_words_ = set(nltk.corpus.stopwords.words("english"))
            case list():
                self.stop_words_ = set(self.stop_words)

        if len(self.whitespace_token) != 1:
            raise ValueError("whitespace_token must be exactly 1 character long")

        x_norm = self._normalize(x)
        x_pt = self._pre_tokenize(x_norm)
        x_tokens = self._filter_tokens(x_pt)

        unique_tokens = set()
        token_freqs = defaultdict(int)
        for tokens in x_tokens:
            for token in tokens:
                token_freqs[token] += 1

                for c in token:
                    unique_tokens.add(c)

        splits = {token: [c for c in token] for token in token_freqs.keys()}

        self.rules_ = {}
        target_vocab_size = self.vocab_size - len(self.tokens_special_)
        while len(unique_tokens) < target_vocab_size:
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
            unique_tokens.add(pair_merged)

        self.token_to_id_ = self._post_processing(unique_tokens)
        self.id_to_token_ = {v: k for k, v in self.token_to_id_.items()}

    def _pre_tokenize(self, x: list[str]) -> TokenSeq:
        tokens = []
        for sample in x:
            modified_sample = sample.replace(" ", f" {self.whitespace_token}")
            tokens.append(modified_sample.split())

        return tokens

    def _normalize_for_filter(self, token: str) -> str:
        return token.lstrip(self.whitespace_token).lower()

    def _encode(self, x: list[str]) -> TokenIDSeq:
        x_norm = self._normalize(x)
        x_pt = self._pre_tokenize(x_norm)
        x_tokens = self._filter_tokens(x_pt)

        splits = [[[c for c in token] for token in sample] for sample in x_tokens]
        for pair, merge in self.rules_.items():
            for sample_idx, sample in enumerate(splits):
                for token_idx, split in enumerate(sample):
                    i = 0
                    while i < len(split) - 1:
                        if split[i] == pair[0] and split[i + 1] == pair[1]:
                            split = split[:i] + [merge] + split[i + 2 :]
                        else:
                            i += 1

                    splits[sample_idx][token_idx] = split

        tokens_flat = []
        for sample in splits:
            tokens_flat.append([c for token in sample for c in token])

        token_ids = self.convert_tokens_to_ids(tokens_flat)
        token_ids = self._pad_tokens(token_ids)
        return token_ids

    def _decode(self, token_ids: TokenIDSeq) -> list[str]:
        x = []
        for sample in token_ids:
            sample_filtered = filter(
                lambda token_id: (
                    self.id_to_token_[token_id] not in self.tokens_special_
                ),
                sample,
            )

            text_raw = "".join(
                [self.id_to_token_[token_id] for token_id in sample_filtered]
            )
            text_clean = text_raw.replace(self.whitespace_token, " ")

            x.append(text_clean)

        return x
