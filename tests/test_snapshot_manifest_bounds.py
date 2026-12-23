import pytest
from ai_hub.dataset_version_manager import DatasetVersionManager

@pytest.mark.parametrize("payload", [b'{"files":{},"files":{}}', b"["*2000+b"]"*2000])
def test_ambiguous_or_recursive_manifest_rejected(tmp_path,payload):
    manager=DatasetVersionManager(tmp_path)
    (tmp_path/"file.txt").write_text("data")
    version=manager.commit("test","author")
    (manager.storage/version/"manifest.json").write_bytes(payload)
    with pytest.raises(ValueError):
        manager._manifest(version)
