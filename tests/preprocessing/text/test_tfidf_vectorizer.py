import numpy as np
import pytest
from scipy.sparse import csr_matrix

from mlkit.preprocessing.text import TFIDFVectorizer
from tests.utils import build_valid_param_grid, generate_cartesian_params

DYNAMIC_GRID = build_valid_param_grid(TFIDFVectorizer)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID)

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

    try:
        model = TFIDFVectorizer(**params)
        model.fit(token_ids)
    except ValueError as e:
        error_msg = str(e)

        if any(known_error in error_msg for known_error in KNOWN_VALIDATION_ERRORS):
            pytest.xfail(reason=error_msg)

        raise e

    assert model._is_fitted is True


@pytest.fixture
def context(data_token_ids):
    """Dynamically fit model and get metadata for the task."""
    token_ids = data_token_ids

    model = TFIDFVectorizer()
    model.fit(token_ids)

    return {
        "model": model,
        "token_ids": token_ids,
    }


def test_transform(context):
    """Check whether the model can safely transform data."""
    model = context["model"]
    x = context["token_ids"]

    x_t = model.transform(x)
    assert isinstance(x_t, csr_matrix), "Expected csr_matrix after transformation"
    assert np.issubdtype(x_t.dtype, np.floating), (
        "Expected floating-valued csr_matrix after transformation"
    )
