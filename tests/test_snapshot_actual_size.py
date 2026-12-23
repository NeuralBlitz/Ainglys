import hashlib
import pytest
from ai_hub import dataset_version_manager as module

def test_snapshot_payload_size_is_checked(tmp_path,monkeypatch):
    manager=module.DatasetVersionManager(tmp_path)
    (tmp_path/"sample").write_bytes(b"123456789")
    version=manager.commit("test","author")
    monkeypatch.setattr(module,"MAX_FILE_BYTES",4)
    with pytest.raises(ValueError):
        manager._read_snapshot(manager.storage/version,"sample",hashlib.sha256(b"123456789").hexdigest())
    with pytest.raises(ValueError):
        manager.commit("test","author")
