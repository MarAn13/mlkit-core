import pytest

from mlkit.preprocessing.text.tokenizer import BPETokenizer
from tests.utils import check_model_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(BPETokenizer, strategy="3-way")

KNOWN_VALIDATION_ERRORS = ["whitespace_token must be exactly 1 character long"]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_sentences):
    x = data_sentences

    check_model_constraints(
        BPETokenizer, params, x, known_errors=KNOWN_VALIDATION_ERRORS
    )
