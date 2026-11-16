import numpy as np
import pytest


@pytest.fixture(scope="session")
def data_sentences():
    words = [
        "hello",
        "world",
        "python",
        "language",
        "data",
        "matrix",
        "snake",
        "house",
        "quit",
        "mouse",
        "keeper",
        "ball",
        "goat",
        "lion",
        "pause",
        "proper",
        "New York",
        "London",
        "Pam",
        "pneumonoultramicroscopicsilicovolcanoconiosis",
        "a",
        "I",
        "is",
        "we",
        "part-time",
    ]
    seed = 42
    rng = np.random.default_rng(seed)

    snts = []

    n_snts = rng.integers(1, 5)
    for _ in range(n_snts):
        snt_len = rng.integers(0, 20)
        snt_list = rng.choice(words, size=snt_len).tolist()
        snt = " ".join(snt_list)
        snts.append(snt)

    return snts
