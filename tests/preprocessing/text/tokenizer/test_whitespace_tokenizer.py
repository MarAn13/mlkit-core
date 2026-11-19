import pytest

from mlkit.preprocessing.text.tokenizer import WhitespaceTokenizer
from tests.utils import check_model_constraints, get_param_cases

TEST_CASES = get_param_cases(WhitespaceTokenizer)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_sentences):
    x = data_sentences

    check_model_constraints(WhitespaceTokenizer, params, x)
