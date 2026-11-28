import pytest

from mlkit.preprocessing.text.tokenizer import WhitespaceTokenizer
from tests.utils import check_model_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(WhitespaceTokenizer, strategy="3-way")


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_sentences):
    x = data_sentences

    check_model_constraints(WhitespaceTokenizer, params, x)
