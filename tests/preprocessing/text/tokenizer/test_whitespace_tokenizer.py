import pytest

from mlkit.preprocessing.text.tokenizer import WhitespaceTokenizer
from tests.utils import build_valid_param_grid, generate_cartesian_params

DYNAMIC_GRID = build_valid_param_grid(WhitespaceTokenizer)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_sentences):
    x = data_sentences

    model = WhitespaceTokenizer(**params)
    model.fit(x)

    assert model._is_fitted is True
