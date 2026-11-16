from typing import Any, ClassVar, Literal

import nltk

from ._base import BaseTokenizer, TokenIDSeq


class WhitespaceTokenizer(BaseTokenizer):
    """Whitespace tokenizer implementation.

    Splits text documents into tokens based on whitespace characters.

    Args:
        stop_words: Words that should be filtered from the resulting tokens.
            - `None`: no stop words are used
            - `"english"`: nltk English stop words
            - `list[str]`: user-provided list of stop words
        max_len: Maximum length of each sample for processing. Longer sequences will be truncated, shorter ones will be padded.

    Attributes:
        tokens_special_: Collection of special tokens (`"[PAD]"`, `"[UNK]"`).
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

        unique_tokens = set()
        for sample in x_tokens:
            for token in sample:
                unique_tokens.add(token)

        self.token_to_id_ = self._post_processing(unique_tokens)
        self.id_to_token_ = {v: k for k, v in self.token_to_id_.items()}

    def _encode(self, x: list[str]) -> TokenIDSeq:
        x_norm = self._normalize(x)
        x_pt = self._pre_tokenize(x_norm)
        x_tokens = self._filter_tokens(x_pt)

        token_ids = self.convert_tokens_to_ids(x_tokens)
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

            x.append(
                " ".join([self.id_to_token_[token_id] for token_id in sample_filtered])
            )

        return x
