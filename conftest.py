"""Shared pytest setup for all packages in the workspace."""

import pytest
import torch


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip tests marked `gpu` when no CUDA GPU is available.

    A plain `pytest` run then works on any machine. CI deselects these tests with
    -m "not slow and not gpu".
    """
    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(reason="needs a CUDA GPU")
    for item in items:
        if item.get_closest_marker("gpu"):
            item.add_marker(skip_gpu)
