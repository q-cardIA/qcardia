"""Utility functions for the qcardia-models package."""

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Sets the random seeds of Python, NumPy and PyTorch for reproducible results.

    Also makes cuDNN use deterministic algorithms and disables the cuDNN benchmark mode.
    Other PyTorch operations can still be nondeterministic, because
    torch.use_deterministic_algorithms is not enabled for ease of use.

    Args:
        seed: The random seed to use.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # torch.use_deterministic_algorithms(True) # Disabled for ease of use.
    # When uncommented, some trainings may give a RuntimeError with this fix: To enable
    # deterministic behavior in this case, you must set an environment variable before
    # running your PyTorch application:
    # CUBLAS_WORKSPACE_CONFIG=:4096:8 or CUBLAS_WORKSPACE_CONFIG=:16:8
