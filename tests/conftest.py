"""Shared fixtures for the test suite."""

import pytest

from app.services import dataset as dataset_module


@pytest.fixture(autouse=True)
def _clear_in_memory_datasets() -> None:
    """The API stores uploads in a module-level dict; reset it so tests stay isolated."""
    dataset_module._datasets.clear()
    yield
    dataset_module._datasets.clear()
