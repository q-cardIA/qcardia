"""Shared pytest setup for all packages in the workspace."""
import pytest


def pytest_collection_modifyitems(config, items):
    """Skip tests marked `gpu` when no CUDA GPU is available, so a plain `pytest` run works on any
    machine. CI deselects them with -m "not slow and not gpu"."""
    gpu_items = [item for item in items if item.get_closest_marker("gpu")]
    if not gpu_items:
        return
    import torch

    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(reason="needs a CUDA GPU")
    for item in gpu_items:
        item.add_marker(skip_gpu)
