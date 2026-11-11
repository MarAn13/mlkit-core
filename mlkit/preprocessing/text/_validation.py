from typing import Sequence


def _validate_2d_sequence[T](
    x: Sequence[Sequence], ensure_type: type[T] | None = None
) -> list[list[T]]:
    """Validate and clean a 2D sequence, ensuring it's not empty and contains valid types.

    Args:
        x: The input data to validate. Expected to be a 2D sequence.
        ensure_type: Explicit type (e.g. int, str) to enforce for all inner items. If `None`, type validation is skipped.

    Returns:
        A copy of inner data structured strictly as a list of lists.
    """
    if isinstance(x, str):
        raise ValueError("Expected a 2D iterable sequence, got a single string instead")

    if not isinstance(x, Sequence):
        raise TypeError(
            "Expected x to be a Sequence (list, tuple), got {type(x).__name__}"
        )

    if len(x) == 0:
        raise ValueError("Found array with 0 samples. Can't process an empty sequence")

    x_clean = []
    has_type_check = ensure_type is not None

    for i, seq in enumerate(x):
        if isinstance(seq, str):
            raise ValueError(
                f"Expected a 2D sequence, but sample at index {i} is a string"
            )

        if not isinstance(seq, Sequence):
            raise TypeError(
                f"Expected sample at index {i} to be a Sequence, got {type(seq).__name__}"
            )

        if has_type_check:
            for item in seq:
                if type(item) is not ensure_type:
                    raise TypeError(
                        f"Expected x to be a 2D sequence of {ensure_type.__name__} elements. Found {type(item).__name__} at sample {i}"
                    )

        x_clean.append(list(seq))

    return x_clean
