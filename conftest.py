"""Shared pytest setup for all packages in the workspace."""

import pytest


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip tests marked `gpu` when no CUDA GPU is available.

    A plain `pytest` run then works on any machine. CI deselects these tests with
    -m "not slow and not gpu".
    """
    gpu_items = [item for item in items if item.get_closest_marker("gpu")]
    if not gpu_items:
        return
    # Here and not at the top: a run of the viewer's Qt tests must not load torch, see the
    # comment on the test step in .github/workflows/tests.yml.
    import torch  # noqa: PLC0415

    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(reason="needs a CUDA GPU")
    for item in gpu_items:
        item.add_marker(skip_gpu)
