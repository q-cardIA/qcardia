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
    # Seed the legacy global NumPy RNG, because other code and libraries (may) use it.
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # torch.use_deterministic_algorithms(True) is not enabled for ease of use, because
    # some operations then raise a RuntimeError. On CUDA, cuBLAS operations need the
    # environment variable CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8, set before
    # PyTorch starts. Other operations have no deterministic implementation and raise
    # anyway, for example the backward pass of nn.AdaptiveAvgPool2d in EncoderMLP2d.
    # With warn_only=True, these operations give a warning instead of an error.
