import numpy as np


def _init_batch_size(n_samples: int) -> int:
    """Dynamically initialize the batch size.

    Takes 2% of `n_samples` and clips to the nearest power of 2.
    """
    min_size, max_size = 16, 512
    batch_size = int(n_samples * 0.02)
    batch_size = max(min_size, min(max_size, batch_size))

    return 2 ** int(np.log2(batch_size))
