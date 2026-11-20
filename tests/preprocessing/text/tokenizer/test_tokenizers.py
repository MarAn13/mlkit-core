import pytest

from mlkit.preprocessing.text.tokenizer import BPETokenizer, WhitespaceTokenizer
from tests.utils import call_with_seed

_TOKENIZERS = [WhitespaceTokenizer, BPETokenizer]


@pytest.fixture(scope="session", params=_TOKENIZERS, ids=lambda cls: cls.__name__)
def tokenizer_cls(request):
    return request.param


@pytest.fixture(scope="session")
def context(tokenizer_cls, data_sentences):
    """Dynamically fit tokenizer and get metadata for the task."""
    x = data_sentences

    model = call_with_seed(tokenizer_cls)
    model.fit(x)

    return {
        "model": model,
        "x": x,
    }


def test_encode_decode(context):
    """Check whether the tokenizer can safely encode-decode data."""
    model = context["model"]
    x = context["x"]

    x_encode = model.encode(x)
    x_decode = model.decode(x_encode)
    assert len(x_decode) == len(x), (
        "Expected the same number of sentences after decode operation"
    )


def test_convert(context):
    """Check whether the tokenizer can safely convert from token IDs to tokens and vice versa."""
    model = context["model"]

    known_tokens = list(model.token_to_id_.keys())
    known_token_ids = list(model.token_to_id_.values())

    converted_tokens = model.convert_ids_to_tokens([known_token_ids])
    assert [known_tokens] == converted_tokens, (
        "Expected exact tokens match after conversion"
    )

    converted_token_ids = model.convert_tokens_to_ids(converted_tokens)
    assert [known_token_ids] == converted_token_ids, (
        "Expected exact token IDs after conversion"
    )
