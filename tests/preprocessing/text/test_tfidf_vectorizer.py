import numpy as np
import pytest
from scipy.sparse import csr_matrix

from mlkit.preprocessing.text import TFIDFVectorizer
from tests.utils import call_with_seed, check_model_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(TFIDFVectorizer, strategy="3-way")

KNOWN_VALIDATION_ERRORS = [
    "Vocabulary values must be unique contiguous integers",
    "corresponds to fewer documents than min_df",
]


@pytest.fixture(scope="session")
def data_token_ids():
    seed = 42
    rng = np.random.default_rng(seed)

    token_ids = []

    n_docs = rng.integers(1, 5)
    for _ in range(n_docs):
        doc_len = rng.integers(0, 20)
        doc_token_ids = rng.integers(0, 100, size=doc_len)
        token_ids.append(doc_token_ids.tolist())

    return token_ids


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_token_ids):
    token_ids = data_token_ids

    check_model_constraints(
        TFIDFVectorizer, params, token_ids, known_errors=KNOWN_VALIDATION_ERRORS
    )


def test_transform(data_token_ids):
    """Check whether the model can safely transform data."""
    x = data_token_ids

    model = call_with_seed(TFIDFVectorizer)
    model.fit(x)

    x_t = model.transform(x)
    assert isinstance(x_t, csr_matrix), "Expected csr_matrix after transformation"
    assert np.issubdtype(x_t.dtype, np.floating), (
        "Expected floating-valued csr_matrix after transformation"
    )
