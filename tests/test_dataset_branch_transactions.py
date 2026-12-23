import pytest
from ai_hub.dataset_versioning import DatasetRepository

def test_branch_base_and_duplicate_validation(tmp_path):
    store=DatasetRepository(str(tmp_path))
    version=store.commit([1],"data")
    store.create_branch("experiment",version)
    with pytest.raises(ValueError):
        store.create_branch("experiment")
    with pytest.raises(ValueError):
        store.create_branch("unknown","missing")
    assert store.branches["experiment"]==version

def test_failed_branch_updates_restore_memory(tmp_path,monkeypatch):
    store=DatasetRepository(str(tmp_path))
    store.commit([1],"data")
    store.create_branch("experiment")
    def fail():
        raise OSError("write failed")
    monkeypatch.setattr(store,"_save_index",fail)
    with pytest.raises(OSError):
        store.create_branch("new")
    assert "new" not in store.branches
    with pytest.raises(OSError):
        store.switch_branch("experiment")
    assert store.current_branch=="main"
