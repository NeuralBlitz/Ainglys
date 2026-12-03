import numpy as np
import pytest
from ai_hub.dataset_versioning import DatasetRepository


def test_failed_index_publication_preserves_previous_snapshot(tmp_path, monkeypatch):
    import ai_hub.dataset_versioning as module
    repo = DatasetRepository(str(tmp_path))
    first = repo.commit(np.arange(4), "sample")
    previous_index = (tmp_path / "index.json").read_bytes()
    previous_files = set(repo.data_dir.iterdir())
    def fail(*args):
        raise OSError("simulated index failure")
    monkeypatch.setattr(module.os, "replace", fail)
    with pytest.raises(OSError):
        repo.commit(np.arange(8), "sample")
    assert set(repo.versions) == {first}
    assert repo.branches[repo.current_branch] == first
    assert (tmp_path / "index.json").read_bytes() == previous_index
    assert set(repo.data_dir.iterdir()) == previous_files
    assert not list(tmp_path.glob(".index-*"))


def test_successful_index_reopens(tmp_path):
    repo = DatasetRepository(str(tmp_path))
    first = repo.commit(np.arange(4), "sample")
    assert first in DatasetRepository(str(tmp_path)).versions
