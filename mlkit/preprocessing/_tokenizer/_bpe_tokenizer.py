from collections import defaultdict
from typing import Any, ClassVar, Literal

import nltk
import numpy as np

from ._base import BaseTokenizer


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
