import pytest
from pathlib import Path
from types import SimpleNamespace
from ai_hub import dataset_versioning as module

def test_checkout_caps_actual_bytes_even_if_stat_is_stale(tmp_path,monkeypatch):
    store=module.DatasetRepository(str(tmp_path))
    version=store.commit({"data":"sample"},"sample")
    monkeypatch.setattr(module,"MAX_DATASET_BYTES",4)
    original=Path.stat
    def stat(path,*args,**kwargs):
        result=original(path,*args,**kwargs)
        if path.name==store.versions[version].data_file:
            return SimpleNamespace(st_mode=result.st_mode,st_size=1)
        return result
    monkeypatch.setattr(Path,"stat",stat)
    with pytest.raises(ValueError,match="exceeds"):
        store.checkout(version)
