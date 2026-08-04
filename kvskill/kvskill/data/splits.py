"""Generic deterministic shuffle-split helper."""

from __future__ import annotations

import random

SPLIT_SEED = 42
SPLIT_FRACS = (0.2, 0.1, 0.7)


def split_indices(n: int, seed: int = SPLIT_SEED, fracs=SPLIT_FRACS) -> dict[str, list[int]]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_train = round(n * fracs[0])
    n_val = round(n * fracs[1])
    return {
        "train": sorted(idx[:n_train]),
        "val": sorted(idx[n_train:n_train + n_val]),
        "test": sorted(idx[n_train + n_val:]),
    }
