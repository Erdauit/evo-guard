import pytest

from evoguard.config import load_config


@pytest.fixture()
def mock_cfg(tmp_path):
    """Offline config (toy data + mock models) writing everything under a temp dir."""
    return load_config("configs/mock.yaml", [
        f"paths.processed_dir={tmp_path / 'processed'}",
        f"paths.artifacts_dir={tmp_path / 'artifacts'}",
        f"paths.runs_dir={tmp_path / 'runs'}",
        f"paths.cache_path={tmp_path / 'cache.sqlite'}",
        "sandbox.mode=inline",
        "search.generations=2",
        "search.candidates_per_generation=2",
    ])
