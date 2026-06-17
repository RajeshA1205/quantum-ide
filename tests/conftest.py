import os
import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("QE_MODEL_PATH"):
        return
    skip = pytest.mark.skip(reason="set QE_MODEL_PATH to run artifact integration tests")
    for item in items:
        if "requires_artifact" in item.keywords:
            item.add_marker(skip)
