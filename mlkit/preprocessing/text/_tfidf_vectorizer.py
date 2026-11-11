import collections
from typing import Any, ClassVar, Self

import numpy as np
from scipy.sparse import csr_matrix

from mlkit.base import (
    BaseModel,
    _fit_context,
)
from mlkit.utils._ops import EPS, safe_divide
from mlkit.utils._typing import Float1D, VerboseLevel
from mlkit.utils._validation import Interval

from ._validation import _validate_2d_sequence
from .tokenizer._base import TokenIDSeq


class TFIDFVectorizer(BaseModel):
    """Term frequency-inverse document frequency (TF-IDF) vectorizer implementation.

    Convert a 2D sequence of processed token identifiers into a matrix of TF-IDF features.

    Args:
        max_features: Maximum number of features to keep. If not `None`, only the `max_features` most frequent tokens will be processed and retained in the vocabulary.

    Attributes:
        token_to_idx_: A mapping from token identifier to its column index in the feature matrix.
        vocab_size_: The total number of unique features in the vocabulary.
        idf_: The calculated Inverse Document Frequency (IDF) of shape `(vocab_size_,)`.
    """

    _parameter_constraints: ClassVar[dict[str, tuple[Any, ...]]] = {
        "max_features": (Interval(int, 1, None, "left"), None),
    }

    token_to_idx_: dict[int, int]
    vocab_size_: int
    idf_: Float1D

    def __init__(self, max_features: int | None = None) -> None:
        super().__init__(random_state=None, verbose=VerboseLevel.SILENT)

        self.max_features = max_features

    @_fit_context
    def fit(self, token_ids: TokenIDSeq) -> Self:
        token_ids_clean = _validate_2d_sequence(token_ids, ensure_type=int)

        self._fit(token_ids_clean)
        self._is_fitted = True

        return self

    def _fit(self, token_ids: TokenIDSeq) -> None:
        n_samples = len(token_ids)

        # token appearance in documents
        tok_doc = collections.Counter()
        for sample in token_ids:
            tok_doc.update(set(sample))

        # limit to most common tokens
        if self.max_features is not None:
            most_common = tok_doc.most_common(self.max_features)
            token_ids_kept = [token_id for token_id, _ in most_common]
        else:
            token_ids_kept = sorted(tok_doc.keys())

        # map token id to idf matrix id
        self.token_to_idx_ = {
            token_id: idx for idx, token_id in enumerate(token_ids_kept)
        }
        self.vocab_size_ = len(self.token_to_idx_)

        self.idf_ = np.zeros(self.vocab_size_, dtype=np.float64)
        for token_id, idx in self.token_to_idx_.items():
            self.idf_[idx] = np.log2(
                safe_divide(n_samples, tok_doc[token_id], fill_val=1.0)
            )

    def transform(self, token_ids: TokenIDSeq) -> csr_matrix:
        self._check_is_fitted()
        token_ids_clean = _validate_2d_sequence(token_ids)
        return self._transform(token_ids_clean)

    def _transform(self, token_ids: TokenIDSeq) -> csr_matrix:
        n_samples = len(token_ids)

        # sparce matrix builders
        rows = []
        cols = []
        data = []

        for i, sample in enumerate(token_ids):
            doc_len = len(sample)
            if doc_len == 0:
                continue

            counts = collections.Counter(sample)
            for token_id, count in counts.items():
                idf_idx = self.token_to_idx_.get(token_id, None)

                if idf_idx is not None:
                    tf = count / doc_len
                    tf_idf = tf * self.idf_[idf_idx]

                    rows.append(i)
                    cols.append(idf_idx)
                    data.append(tf_idf)

        return csr_matrix(
            (data, (rows, cols)), shape=(n_samples, self.vocab_size_), dtype=np.float64
        )
