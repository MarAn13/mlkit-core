import collections
from typing import Any, ClassVar, Literal, Self

import numpy as np
from scipy.sparse import csr_matrix

from mlkit.base import (
    BaseEstimator,
    _fit_context,
)
from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import Float1D
from mlkit.utils._validation import Interval

from ._validation import _validate_2d_sequence
from .tokenizer._base import TokenIDSeq


class TFIDFVectorizer(BaseEstimator):
    """Term frequency-inverse document frequency (TF-IDF) vectorizer implementation.

    Convert a 2D sequence of processed token identifiers into a matrix of TF-IDF features.

    Args:
        max_df: When building the vocabulary ignore terms that have a document frequency strictly higher than the given threshold. This parameter is ignored if `vocabulary` is not `None`.
            - if `float` in range `[0.0, 1.0]`, represents a proportion of documents
            - if `int`, represents absolute counts
        min_df: When building the vocabulary ignore terms that have a document frequency strictly lower than the given threshold. This parameter is ignored if `vocabulary` is not `None`.
            - if `float` in range of `[0.0, 1.0]`, represents a proportion of documents
            - if `int`, represents absolute counts
        max_features: Maximum number of features to keep. If not `None`, only the `max_features` most frequent tokens will be processed and retained in the vocabulary.
        vocabulary: Dictionary where keys are terms and values are indices in the feature matrix. If not given, a vocabulary is determined from the input token identifiers.
        norm: Each output row will have unit norm.
            - `None`: No normalization
            - `"l1"`: Sum of absolute values of vector elements is 1
            - `"l2"`: Sum of squares of vector elements is 1
        smooth_idf: Smooth idf weights by adding one to document frequencies, as if an extra document was seen containing every term in the collection exactly once.

    Attributes:
        token_to_idx_: A mapping from token identifier to its column index in the feature matrix.
        vocab_size_: The total number of unique features in the vocabulary.
        idf_: The calculated Inverse Document Frequency (IDF) of shape `(vocab_size_,)`.
    """

    _parameter_constraints: ClassVar[dict[str, tuple[Any, ...]]] = {
        "max_df": (Interval(float, 0.0, 1.0, "both"), Interval(int, 1, None, "left")),
        "min_df": (Interval(float, 0.0, 1.0, "both"), Interval(int, 0, None, "left")),
        "max_features": (Interval(int, 1, None, "left"), None),
        "vocabulary": (dict[int, int], None),
        "norm": ("l1", "l2", None),
        "smooth_idf": (bool,),
    }

    token_to_idx_: dict[int, int]
    vocab_size_: int
    idf_: Float1D

    def __init__(
        self,
        max_df: float | int = 1.0,
        min_df: float | int = 1,
        max_features: int | None = None,
        vocabulary: dict[int, int] | None = None,
        norm: Literal["l1", "l2"] | None = None,
        smooth_idf: bool = True,
    ) -> None:
        super().__init__()

        self.max_df = max_df
        self.min_df = min_df
        self.max_features = max_features
        self.vocabulary = vocabulary
        self.norm = norm
        self.smooth_idf = smooth_idf

    @_fit_context
    def fit(self, token_ids: TokenIDSeq) -> Self:
        token_ids_clean = _validate_2d_sequence(token_ids, ensure_type=int)

        self._fit(token_ids_clean)
        self._is_fitted = True

        return self

    def _fit(self, token_ids: TokenIDSeq) -> None:
        match self.norm:
            case None:
                ...
            case "l1":
                self.norm_ = 1
            case "l2":
                self.norm_ = 2

        n_samples = len(token_ids)

        # token appearance in documents
        tok_doc = collections.Counter()
        for sample in token_ids:
            tok_doc.update(set(sample))

        if self.vocabulary is not None:
            indices = set(self.vocabulary.values())
            n_items = len(indices)

            if indices != set(range(n_items)):
                raise ValueError(
                    f"Vocabulary values must be unique contiguous integers from 0 to {n_items - 1}"
                )

            self.token_to_idx_ = self.vocabulary
        else:
            match self.max_df:
                case int():
                    max_df_ = self.max_df
                case float():
                    max_df_ = max(1, int(n_samples * self.max_df))

            match self.min_df:
                case int():
                    min_df_ = self.min_df
                case float():
                    min_df_ = int(n_samples * self.min_df)

            if max_df_ < min_df_:
                raise ValueError(
                    f"max_df ({max_df_}) corresponds to fewer documents than min_df ({min_df_})"
                )

            # filter out tokens which are not in the allowed frequency range
            tok_doc = collections.Counter(
                {
                    token: count
                    for token, count in tok_doc.items()
                    if min_df_ <= count <= max_df_
                }
            )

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

        smooth_ = 1 if self.smooth_idf else 0
        self.idf_ = np.zeros(self.vocab_size_, dtype=np.float64)
        for token_id, idx in self.token_to_idx_.items():
            # shift all by 1.0 to differentiate between tokens that don't appear in any document
            # and tokens that appear in all documents
            self.idf_[idx] = np.log2(
                safe_divide(
                    n_samples + smooth_, tok_doc[token_id] + smooth_, fill_val=1.0
                )
                + 1.0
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

            doc_vals = []

            counts = collections.Counter(sample)
            for token_id, count in counts.items():
                idf_idx = self.token_to_idx_.get(token_id, None)

                if idf_idx is not None:
                    tf = count / doc_len
                    tf_idf = tf * self.idf_[idf_idx]

                    rows.append(i)
                    cols.append(idf_idx)

                    doc_vals.append(tf_idf)

            if not doc_vals:
                continue

            if self.norm is not None:
                doc_vals_arr = np.array(doc_vals, dtype=np.float64)
                doc_vals = safe_divide(
                    doc_vals_arr, np.linalg.norm(doc_vals_arr, ord=self.norm_)
                )

            data.extend(doc_vals)

        return csr_matrix(
            (data, (rows, cols)), shape=(n_samples, self.vocab_size_), dtype=np.float64
        )

    def fit_transform(self, token_ids: TokenIDSeq) -> csr_matrix:
        self.fit(token_ids)
        return self.transform(token_ids)
