"""Deterministic random seed for reproducibility."""

import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set all random seeds deterministically.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Make CuDNN deterministic (slower but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    """Worker init function for DataLoader (ensures deterministic shuffling)."""
    np.random.seed(np.random.get_state()[1][0] + worker_id)
